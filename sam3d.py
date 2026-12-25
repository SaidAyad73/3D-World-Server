"""SAM 3D Objects adapter for the serial CUDA worker. Heavy imports stay lazy."""

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from contracts import ModelResourceError

_LOG = logging.getLogger(__name__)
_MIB = 1024**2


def _host_rss_mib():
    """Report process peak or current RSS in MiB when available."""
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


def _module_bytes(module):
    """Estimate resident CUDA bytes for a top-level model or conditioner."""
    total = 0
    for tensor in (*module.parameters(), *module.buffers()):
        total += tensor.numel() * tensor.element_size()
    return total


@contextmanager
def _budget(cuda, budget_mib, stage, on_error=None):
    """Bound PyTorch CUDA allocations for a single serial operation."""
    _, total = cuda.mem_get_info()
    if not 0 < budget_mib <= total / _MIB:
        raise ValueError(
            f"OBJECT_VRAM_MIB must be positive and at most {total // _MIB}"
        )
    # Torch 2.5 has a setter only. This serial worker owns the allocator.
    getter = getattr(cuda, "get_per_process_memory_fraction", None)
    previous = getter() if getter else 1.0
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    cuda.set_per_process_memory_fraction(min(previous, budget_mib * _MIB / total))
    try:
        if cuda.memory_allocated() > budget_mib * _MIB:
            raise cuda.OutOfMemoryError("Existing allocation exceeds budget")
        yield
    except cuda.OutOfMemoryError as exc:
        if on_error is not None:
            on_error()
        free, _ = cuda.mem_get_info()
        raise ModelResourceError(
            f"SAM 3D ran out of memory at {stage()}: budget={budget_mib} MiB, "
            f"available={free // _MIB} MiB, peak={cuda.max_memory_allocated() // _MIB} MiB"
        ) from exc
    finally:
        cuda.set_per_process_memory_fraction(previous)
        _LOG.info(
            "SAM 3D peak CUDA allocation %.1f MiB", cuda.max_memory_allocated() / _MIB
        )
        cuda.empty_cache()


def _page_weights(pipeline, torch, budget_mib=None, headroom_mib=None):
    """Manage CUDA residency across top-level networks, evicting LRU weights only when needed."""
    resident = []
    footprints = {}
    budget_bytes = budget_mib * _MIB if budget_mib is not None else None
    if budget_mib is not None:
        reserve_mib = (
            headroom_mib
            if headroom_mib is not None
            else max(2048, int(budget_mib * 0.25))
        )
        headroom_bytes = reserve_mib * _MIB
    else:
        headroom_bytes = 0

    def evict_one(target=None):
        for idx, candidate in enumerate(resident):
            if candidate is target:
                continue
            resident.pop(idx)
            candidate.cpu()
            _LOG.info(
                "Offloaded SAM 3D %s to CPU, %.1f MiB allocated",
                candidate.stage_name,
                torch.cuda.memory_allocated() / _MIB,
            )
            return True
        return False

    def evict_inactive(active=None):
        changed = False
        while evict_one(target=active):
            changed = True
        if changed:
            torch.cuda.empty_cache()

    def activate(module, args):
        pipeline.stage = module.stage_name
        if budget_bytes is None:
            _LOG.info("Loading SAM 3D %s on CUDA", pipeline.stage)
            module.to(pipeline.device)
            return
        if module in resident:
            if pipeline.stage.startswith("slat_decoder"):
                evict_inactive(active=module)
            resident.remove(module)
            resident.append(module)
            return
        if pipeline.stage.startswith("slat_decoder"):
            evict_inactive(active=module)
        needed = footprints.get(module, 0) + headroom_bytes
        evicted = False
        while resident and torch.cuda.memory_allocated() + needed > budget_bytes:
            if not evict_one(target=module):
                break
            evicted = True
        if evicted:
            torch.cuda.empty_cache()
        _LOG.info("Loading SAM 3D %s on CUDA", pipeline.stage)
        module.to(pipeline.device)
        resident.append(module)

    def offload(module, args, output):
        if budget_bytes is None:
            module.cpu()
            _LOG.info(
                "Offloaded SAM 3D %s to CPU, %.1f MiB allocated",
                module.stage_name,
                torch.cuda.memory_allocated() / _MIB,
            )

    for name, model in {**pipeline.models, **pipeline.condition_embedders}.items():
        if model is None:
            continue
        # Only upstream sampling runs under autocast. Sparse mesh and Gaussian
        # decoding use custom operators outside autocast and keep their dtype.
        if name.startswith("ss_") and name.endswith(
            ("_generator", "_condition_embedder")
        ):
            for layer in model.modules():
                if isinstance(
                    layer, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Conv3d)
                ):
                    layer.to(dtype=torch.bfloat16)
        model.stage_name = name
        if budget_bytes is not None:
            footprints[model] = _module_bytes(model)
        model.register_forward_pre_hook(activate)
        model.register_forward_hook(offload, always_call=True)

    pipeline._evict_inactive = evict_inactive
    pipeline._evict_all = lambda: evict_inactive(active=None)
    pipeline._resident_modules = resident


def _load(config_path, torch, budget_mib=None):
    """Stage checkpoint tensors on host RAM instead of loading all weights on CUDA."""
    os.environ.setdefault("SPCONV_ALGO", "native")
    from hydra.utils import instantiate
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from safetensors.torch import load_file
    from sam3d_objects.pipeline.inference_pipeline_pointmap import (
        InferencePipelinePointMap,
    )

    def keep_sparse_weights_fp32(node):
        # The published checkpoint enables FP16 on a nested sparse backbone.
        if isinstance(node, DictConfig):
            if node.get("use_fp16", False):
                node.use_fp16 = False
            for value in node.values():
                keep_sparse_weights_fp32(value)
        elif isinstance(node, ListConfig):
            for value in node:
                keep_sparse_weights_fp32(value)

    class PagedPipeline(InferencePipelinePointMap):
        stage = "initialization"

        def instantiate_and_load_from_pretrained(
            self,
            config,
            ckpt_path,
            state_dict_fn=None,
            state_dict_key="state_dict",
            device=None,
        ):
            """Override the pinned upstream loader's explicit CUDA safetensors read."""
            # The released mesh and Gaussian configs request FP16 outside autocast.
            # Disable their internal casting to preserve FP32 sparse operations.
            keep_sparse_weights_fp32(config)
            with torch.device("cpu"):
                if not ckpt_path.endswith(".safetensors"):
                    return super().instantiate_and_load_from_pretrained(
                        config, ckpt_path, state_dict_fn, state_dict_key, device="cpu"
                    )
                model = instantiate(config)
                state = load_file(ckpt_path, device="cpu")
                if state_dict_fn is not None:
                    state = state_dict_fn(state)
                keys = model.load_state_dict(state, strict=False)
                if keys.missing_keys or keys.unexpected_keys:
                    _LOG.warning(
                        "SAM 3D checkpoint key differences for %s: %s", ckpt_path, keys
                    )
                return model.eval().cpu()

        def postprocess_slat_output(self, *args, **kwargs):
            """Free inactive CUDA weights before external gsplat/nvdiffrast baking."""
            self.stage = "mesh postprocessing and texture baking"
            if hasattr(self, "_evict_inactive"):
                self._evict_inactive(active=None)
            # The pinned helper defaults to an unbundled Inria rasterizer.
            # Select the installed gsplat backend only for this serial bake.
            from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

            render_frames = render_utils.render_frames

            def render_with_gsplat(sample, extrinsics, intrinsics, options, **settings):
                return render_frames(
                    sample,
                    extrinsics,
                    intrinsics,
                    {**options, "backend": "gsplat"},
                    **settings,
                )

            render_utils.render_frames = render_with_gsplat
            try:
                return super().postprocess_slat_output(*args, **kwargs)
            finally:
                render_utils.render_frames = render_frames

    config = OmegaConf.load(config_path)
    # This adapter always supplies aligned XYZ and never invokes a depth model.
    factory = instantiate(
        config,
        _partial_=True,
        workspace_dir=str(config_path.parent),
        rendering_engine="pytorch3d",
        compile_model=False,
        device="cuda",
        depth_model=None,
        # spconv fails to select a BF16 sparse-convolution kernel on the L4.
        dtype="float32",
        shape_model_dtype="bfloat16",
        slat_decoder_gs_4_config_path=None,
        slat_decoder_gs_4_ckpt_path=None,
        decode_formats=["mesh", "gaussian"],
    )
    if factory.func is not InferencePipelinePointMap:
        raise ValueError("OBJECT_MODEL_CONFIG must target InferencePipelinePointMap")
    pipeline = PagedPipeline(*factory.args, **factory.keywords)
    _page_weights(pipeline, torch, budget_mib=budget_mib)
    _LOG.info(
        "SAM 3D BF16 sparse structure sampling. FP32 retained for structured "
        "latent sampling (spconv), geometry, pose and custom decoding."
    )
    return pipeline


def _object_pipeline(
    device, config, budget_mib, texture_mode="baked", layout_postprocess=False
):
    """Construct a budgeted SAM 3D adapter for a trusted local checkpoint."""
    import torch

    if texture_mode not in ("baked", "vertex"):
        raise ValueError("OBJECT_TEXTURE_MODE must be 'baked' or 'vertex'")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("SAM 3D requires MODEL_DEVICE=cuda and an NVIDIA GPU")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("SAM 3D requires native BF16 support")
    started = time.monotonic()
    with _budget(torch.cuda, budget_mib, lambda: "checkpoint loading"):
        pipeline = _load(Path(config).resolve(strict=True), torch, budget_mib=budget_mib)
    _LOG.info(
        "SAM 3D cold initialization finished in %.2fs (host_rss=%s MiB)",
        time.monotonic() - started,
        _host_rss_mib(),
    )

    def reconstruct(image, mask, camera_xyz):
        """Apply the same memory ceiling to every object in the job."""
        pipeline.stage = "point map preparation"
        obj_started = time.monotonic()
        with (
            _budget(
                torch.cuda,
                budget_mib,
                lambda: pipeline.stage,
                on_error=getattr(pipeline, "_evict_all", None),
            ),
            torch.no_grad(),
        ):
            glb = _reconstruct(
                pipeline,
                image,
                mask,
                camera_xyz,
                texture_mode=texture_mode,
                layout_postprocess=layout_postprocess,
            )
        _LOG.info(
            "SAM 3D reconstructed object in %.2fs (mode=%s, host_rss=%s MiB)",
            time.monotonic() - obj_started,
            texture_mode,
            _host_rss_mib(),
        )
        return glb

    return reconstruct


_OPENCV_TO_SAM3D = np.array([-1, -1, 1], dtype=np.float32)


def _sam3d_pointmap(image, mask, camera_xyz):
    """Convert the full-frame camera axes while preserving native depth and scale."""
    if (
        camera_xyz.shape != image.shape
        or camera_xyz.dtype.kind != "f"
        or mask.shape != image.shape[:2]
        or not mask.any()
    ):
        raise ValueError(
            "Object reconstruction needs aligned RGB, floating XYZ and a nonempty mask"
        )
    # The upstream preprocessor normalizes the scene and passes its scale and
    # shift to the pose decoder. A per-object rescale here would break that frame.
    return np.asarray(camera_xyz, dtype=np.float32) * _OPENCV_TO_SAM3D


def _reconstruct(
    pipeline,
    image,
    mask,
    camera_xyz,
    texture_mode="baked",
    layout_postprocess=False,
):
    """Return a textured GLB with the predicted pose baked into OpenCV camera space."""
    import torch
    from sam3d_objects.utils.visualization import SceneVisualizer

    pointmap = _sam3d_pointmap(image, mask, camera_xyz)
    rgba = np.dstack([image, mask.astype(bool).astype(np.uint8) * 255])
    bake = texture_mode == "baked"
    out = pipeline.run(
        rgba,
        pointmap=torch.from_numpy(pointmap),
        with_mesh_postprocess=False,
        with_texture_baking=bake,
        with_layout_postprocess=bool(layout_postprocess),
        use_vertex_color=not bake,
    )
    pipeline.stage = "pose and GLB export"
    mesh = out["glb"]
    if mesh is None or mesh.is_empty:
        raise RuntimeError("Object model produced no mesh")
    # Undo to_glb's (x, y, z) -> (x, z, -y) before applying the learned pose.
    local = np.asarray(mesh.vertices)[:, [0, 2, 1]] * [1, -1, 1]
    device = out["rotation"].device
    with torch.no_grad():
        cloud = SceneVisualizer.object_pointcloud(
            points_local=torch.as_tensor(local, device=device, dtype=torch.float32)[
                None
            ],
            quat_l2c=out["rotation"].float(),
            trans_l2c=out["translation"].float(),
            scale_l2c=out["scale"].float(),
        )
        mesh.vertices = cloud.points_list()[0].cpu().numpy() * _OPENCV_TO_SAM3D
    return mesh.export(file_type="glb")
