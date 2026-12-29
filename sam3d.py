"""SAM 3D Objects adapter with CUDA memory budgeting and LRU weight paging."""

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from contracts import ModelResourceError

_LOG = logging.getLogger(__name__)
_MIB = 1024**2
_OPENCV_TO_SAM3D = np.array([-1, -1, 1], dtype=np.float32)


def _module_bytes(module) -> int:
    """Return the combined byte size of a module's parameters and buffers.

    Args:
        module: PyTorch ``nn.Module`` to measure.

    Returns:
        Total parameter and buffer storage size in bytes.
    """
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


@contextmanager
def _budget(cuda, budget_mib: int, stage, on_error=None):
    """Temporarily cap CUDA process memory fraction and map OOM errors to ``ModelResourceError``.

    Args:
        cuda: ``torch.cuda`` module interface.
        budget_mib: Allowed VRAM budget in MiB (must be positive and <= total GPU memory).
        stage: Zero-argument callable returning the active stage label for diagnostics.
        on_error: Optional cleanup callback invoked on ``OutOfMemoryError``.

    Yields:
        Control inside the budgeted CUDA memory context.

    Raises:
        ValueError: If ``budget_mib`` is non-positive or exceeds total GPU memory.
        ModelResourceError: If allocation exceeds the budget or CUDA raises OOM.
    """
    _, total = cuda.mem_get_info()
    if not 0 < budget_mib <= total / _MIB:
        raise ValueError(f"OBJECT_VRAM_MIB must be positive and at most {total // _MIB}")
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
        _LOG.info("SAM 3D peak CUDA allocation %.1f MiB", cuda.max_memory_allocated() / _MIB)
        cuda.empty_cache()


def _page_weights(pipeline, torch, budget_mib=None, headroom_mib=None):
    """Attach forward hooks that page SAM 3D submodules between CPU and CUDA with LRU eviction.

    Args:
        pipeline: Instantiated SAM 3D inference pipeline with ``models`` and ``condition_embedders``.
        torch: Imported ``torch`` module.
        budget_mib: Optional VRAM budget in MiB; when ``None``, modules offload immediately after forward.
        headroom_mib: Optional extra safety headroom in MiB reserved during LRU eviction.
    """
    resident, footprints = [], {}
    budget_bytes = budget_mib * _MIB if budget_mib is not None else None
    headroom_bytes = (headroom_mib if headroom_mib is not None else max(2048, int(budget_mib * 0.25))) * _MIB if budget_mib is not None else 0

    def evict_one(target=None) -> bool:
        for idx, cand in enumerate(resident):
            if cand is not target:
                resident.pop(idx).cpu()
                return True
        return False

    def evict_inactive(active=None):
        changed = False
        while evict_one(target=active):
            changed = True
        if changed:
            torch.cuda.empty_cache()

    def activate(module, _args):
        pipeline.stage = module.stage_name
        if budget_bytes is None:
            module.to(pipeline.device)
            return
        if pipeline.stage.startswith("slat_decoder"):
            evict_inactive(active=module)
        if module in resident:
            resident.remove(module)
            resident.append(module)
            return
        needed = footprints.get(module, 0) + headroom_bytes
        evicted = False
        while resident and torch.cuda.memory_allocated() + needed > budget_bytes and evict_one(target=module):
            evicted = True
        if evicted:
            torch.cuda.empty_cache()
        module.to(pipeline.device)
        resident.append(module)

    def offload(module, _args, _out):
        if budget_bytes is None:
            module.cpu()

    for name, model in {**pipeline.models, **pipeline.condition_embedders}.items():
        if model is None:
            continue
        if name.startswith("ss_") and name.endswith(("_generator", "_condition_embedder")):
            for layer in model.modules():
                if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Conv3d)):
                    layer.to(dtype=torch.bfloat16)
        model.stage_name = name
        if budget_bytes is not None:
            footprints[model] = _module_bytes(model)
        model.register_forward_pre_hook(activate)
        model.register_forward_hook(offload, always_call=True)

    pipeline._evict_inactive = evict_inactive
    pipeline._evict_all = lambda: evict_inactive(active=None)
    pipeline._resident_modules = resident


def _load(config_path: Path, torch, budget_mib=None):
    """Instantiate ``InferencePipelinePointMap`` on CPU with FP32 sparse layers, gsplat baking, and paging.

    Args:
        config_path: Path to the SAM 3D Hydra YAML configuration file.
        torch: Imported ``torch`` module.
        budget_mib: Optional VRAM budget in MiB forwarded to :func:`_page_weights`.

    Returns:
        Configured ``PagedPipeline`` instance ready for inference.

    Raises:
        ValueError: If ``config_path`` does not target ``InferencePipelinePointMap``.
    """
    os.environ.setdefault("SPCONV_ALGO", "native")
    os.environ.setdefault("LIDRA_SKIP_INIT", "true")
    # Structured latent sampling runs in FP32 (keep_sparse_fp32), which FlashAttention rejects.
    # Pre-initialize tdfy_dit attention modules with SDPA before inference_pipeline forces
    # ATTN_BACKEND/SPARSE_ATTN_BACKEND="flash_attn" on A100/H100/H200 GPUs.
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
    import sam3d_objects.model.backbone.tdfy_dit.modules.attention  # noqa: F401
    import sam3d_objects.model.backbone.tdfy_dit.modules.sparse  # noqa: F401
    from hydra.utils import instantiate
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from safetensors.torch import load_file
    from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap

    def keep_sparse_fp32(node):
        if isinstance(node, DictConfig):
            if node.get("use_fp16", False):
                node.use_fp16 = False
            for v in node.values():
                keep_sparse_fp32(v)
        elif isinstance(node, ListConfig):
            for v in node:
                keep_sparse_fp32(v)

    class PagedPipeline(InferencePipelinePointMap):
        stage = "initialization"

        def instantiate_and_load_from_pretrained(self, config, ckpt_path, state_dict_fn=None, state_dict_key="state_dict", device=None):
            keep_sparse_fp32(config)
            with torch.device("cpu"):
                if not ckpt_path.endswith(".safetensors"):
                    return super().instantiate_and_load_from_pretrained(config, ckpt_path, state_dict_fn, state_dict_key, device="cpu")
                model = instantiate(config)
                state = load_file(ckpt_path, device="cpu")
                keys = model.load_state_dict(state_dict_fn(state) if state_dict_fn else state, strict=False)
                if keys.missing_keys or keys.unexpected_keys:
                    _LOG.warning("SAM 3D checkpoint key differences for %s: %s", ckpt_path, keys)
                return model.eval().cpu()

        def postprocess_slat_output(self, *args, **kwargs):
            self.stage = "mesh postprocessing and texture baking"
            if hasattr(self, "_evict_inactive"):
                self._evict_inactive(active=None)
            from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

            orig_render = render_utils.render_frames
            render_utils.render_frames = lambda s, e, i, opts, **kw: orig_render(s, e, i, {**opts, "backend": "gsplat"}, **kw)
            try:
                return super().postprocess_slat_output(*args, **kwargs)
            finally:
                render_utils.render_frames = orig_render

    factory = instantiate(
        OmegaConf.load(config_path), _partial_=True, workspace_dir=str(config_path.parent),
        rendering_engine="pytorch3d", compile_model=False, device="cuda", depth_model=None,
        dtype="float32", shape_model_dtype="bfloat16",
        slat_decoder_gs_4_config_path=None, slat_decoder_gs_4_ckpt_path=None,
        decode_formats=["mesh", "gaussian"],
    )
    if factory.func is not InferencePipelinePointMap:
        raise ValueError("OBJECT_MODEL_CONFIG must target InferencePipelinePointMap")
    pipeline = PagedPipeline(*factory.args, **factory.keywords)
    _page_weights(pipeline, torch, budget_mib=budget_mib)
    return pipeline


def _object_pipeline(device, config, budget_mib, texture_mode="baked", layout_postprocess=False):
    """Validate CUDA/BF16 support, load the paged SAM 3D pipeline, and return a reconstruction callable.

    Args:
        device: Compute device string (must be ``"cuda"``).
        config: Path to the SAM 3D configuration file.
        budget_mib: CUDA VRAM budget in MiB.
        texture_mode: Texture export mode (``"baked"`` or ``"vertex"``).
        layout_postprocess: Whether to run SAM 3D layout postprocessing.

    Returns:
        Callable ``reconstruct(image, mask, camera_xyz) -> bytes`` returning GLB data.

    Raises:
        ValueError: If ``texture_mode`` is not ``"baked"`` or ``"vertex"``.
        RuntimeError: If CUDA is unavailable or native BF16 is unsupported.
    """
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
    _LOG.info("SAM 3D cold initialization finished in %.2fs", time.monotonic() - started)

    def reconstruct(image, mask, camera_xyz):
        pipeline.stage = "point map preparation"
        t0 = time.monotonic()
        with _budget(torch.cuda, budget_mib, lambda: pipeline.stage, on_error=getattr(pipeline, "_evict_all", None)), torch.no_grad():
            glb = _reconstruct(pipeline, image, mask, camera_xyz, texture_mode=texture_mode, layout_postprocess=layout_postprocess)
        _LOG.info("SAM 3D reconstructed object in %.2fs (mode=%s)", time.monotonic() - t0, texture_mode)
        return glb

    return reconstruct


def _sam3d_pointmap(image, mask, camera_xyz) -> np.ndarray:
    """Validate inputs and convert OpenCV camera XYZ coordinates into SAM 3D coordinates.

    Args:
        image: RGB frame as an ``H x W x 3`` ``np.ndarray``.
        mask: Non-empty boolean mask matching ``image.shape[:2]``.
        camera_xyz: Floating-point camera XYZ array matching ``image.shape``.

    Returns:
        ``float32`` point map scaled by ``(-1, -1, 1)`` for SAM 3D.

    Raises:
        ValueError: If shapes or dtypes are misaligned or ``mask`` is empty.
    """
    if camera_xyz.shape != image.shape or camera_xyz.dtype.kind != "f" or mask.shape != image.shape[:2] or not mask.any():
        raise ValueError("Object reconstruction needs aligned RGB, floating XYZ and a nonempty mask")
    return np.asarray(camera_xyz, dtype=np.float32) * _OPENCV_TO_SAM3D


def _reconstruct(pipeline, image, mask, camera_xyz, texture_mode="baked", layout_postprocess=False) -> bytes:
    """Run SAM 3D on a masked RGBA frame, transform vertices to camera space, and export GLB bytes.

    Args:
        pipeline: Loaded ``PagedPipeline`` instance.
        image: RGB frame as an ``H x W x 3`` ``np.ndarray``.
        mask: Non-empty boolean mask matching ``image.shape[:2]``.
        camera_xyz: Floating-point OpenCV camera-space XYZ map matching ``image.shape``.
        texture_mode: Texture export mode (``"baked"`` or ``"vertex"``).
        layout_postprocess: Whether to enable SAM 3D layout postprocessing.

    Returns:
        Exported binary GLB bytes positioned in OpenCV camera coordinates.

    Raises:
        RuntimeError: If the model produces no mesh or an empty mesh.
    """
    import torch
    from sam3d_objects.utils.visualization import SceneVisualizer

    pointmap = _sam3d_pointmap(image, mask, camera_xyz)
    rgba = np.dstack([image, mask.astype(bool).astype(np.uint8) * 255])
    bake = texture_mode == "baked"
    out = pipeline.run(
        rgba, pointmap=torch.from_numpy(pointmap), with_mesh_postprocess=False,
        with_texture_baking=bake, with_layout_postprocess=bool(layout_postprocess), use_vertex_color=not bake,
    )
    pipeline.stage = "pose and GLB export"
    mesh = out["glb"]
    if mesh is None or mesh.is_empty:
        raise RuntimeError("Object model produced no mesh")
    local = np.asarray(mesh.vertices)[:, [0, 2, 1]] * [1, -1, 1]
    dev = out["rotation"].device
    with torch.no_grad():
        cloud = SceneVisualizer.object_pointcloud(
            points_local=torch.as_tensor(local, device=dev, dtype=torch.float32)[None],
            quat_l2c=out["rotation"].float(), trans_l2c=out["translation"].float(), scale_l2c=out["scale"].float(),
        )
        mesh.vertices = cloud.points_list()[0].cpu().numpy() * _OPENCV_TO_SAM3D
    return mesh.export(file_type="glb")
