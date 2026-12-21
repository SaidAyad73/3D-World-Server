"""GPU adapters for the serial reconstruction worker. Import heavy packages on demand."""

import gc
import os
from pathlib import Path

import numpy as np
from PIL import Image


def required(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Configure {name} before using this model")
    return value


def _geometry_model(device):
    from vggt.models.vggt import VGGT

    return VGGT.from_pretrained(required("GEOMETRY_MODEL")).eval().to(device)


def _segmenter(device):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_hf

    model = build_sam2_hf(required("SEGMENTATION_MODEL"), device=device)
    return SAM2AutomaticMaskGenerator(model)


def _object_pipeline(device):
    import torch

    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Object reconstruction requires MODEL_DEVICE=cuda and an NVIDIA GPU"
        )
    config_path = Path(required("OBJECT_MODEL_CONFIG")).resolve(strict=True)
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    # Hydra configs instantiate Python classes. This path is trusted server input only.
    config = OmegaConf.load(config_path)
    config.workspace_dir = str(config_path.parent)
    config.rendering_engine = "pytorch3d"
    config.compile_model = False
    return instantiate(config)


def _pad(image, side):
    """Fit each view to the VGGT square grid, retaining the inverse crop."""
    frame = Image.fromarray(image)
    ratio = side / max(frame.size)
    w, h = (max(1, round(v * ratio)) for v in frame.size)
    left, top = (side - w) // 2, (side - h) // 2
    padded = Image.new("RGB", (side, side), "white")
    padded.paste(frame.resize((w, h), Image.Resampling.BICUBIC), (left, top))
    return np.asarray(padded), (left, top, w, h)


def _unproject(image, crop, depth, intrinsic, extrinsic):
    """Invert image padding and unproject each original pixel at predicted depth."""
    h, w = image.shape[:2]
    left, top, cw, ch = crop
    z = Image.fromarray(depth[top : top + ch, left : left + cw])
    depth = np.asarray(z.resize((w, h), Image.Resampling.BILINEAR))
    y, x = np.indices((h, w), dtype=np.float32)
    u = left + (x + 0.5) * cw / w - 0.5
    v = top + (y + 0.5) * ch / h - 0.5
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(intrinsic).T
    camera = rays * depth[..., None]
    pose = np.eye(4, dtype=np.float32)
    pose[:3] = extrinsic
    pose = np.linalg.inv(pose)
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    # Convert the padded-grid calibration back to original pixel centers.
    pixel_transform = np.array(
        [
            [cw / w, 0, left + 0.5 * cw / w - 0.5],
            [0, ch / h, top + 0.5 * ch / h - 0.5],
            [0, 0, 1],
        ]
    )
    return world, camera, pose, np.linalg.solve(pixel_transform, intrinsic)


class Models:
    """Keep only the current stage's model resident. Call from one worker."""

    def __init__(self):
        self._loader = None
        self._model = None

    def release(self):
        if self._model is not None:
            import torch

            self._loader = self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _use(self, loader):
        if loader is not self._loader:
            self.release()
            self._model = loader(required("MODEL_DEVICE"))
            self._loader = loader
        return self._model

    def geometry(self, images: list[np.ndarray]):
        import torch
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        model = self._use(_geometry_model)
        # VGGT's native grid spans 37 patches of 14 pixels.
        frames, crops = zip(*(_pad(image, 518) for image in images))
        batch = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        device = next(model.parameters()).device
        batch = batch.to(device, dtype=torch.float32) / 255
        with torch.inference_mode():
            use_cuda = device.type == "cuda"
            dtype = (
                torch.bfloat16
                if use_cuda and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            with torch.autocast("cuda", enabled=use_cuda, dtype=dtype):
                result = model(batch)
            extrinsics, intrinsics = pose_encoding_to_extri_intri(
                result["pose_enc"].float(), batch.shape[-2:]
            )
            depths = result["depth"][0, ..., 0].float().cpu().numpy()
            cameras = intrinsics[0].float().cpu().numpy()
            poses = extrinsics[0].float().cpu().numpy()
        return [
            _unproject(*view)
            for view in zip(images, crops, depths, cameras, poses, strict=True)
        ]

    def segment(self, image, points, box, prior):
        import torch

        generator = self._use(_segmenter)
        with torch.inference_mode():
            if not points and box is None and prior is None:
                return [entry["segmentation"] for entry in generator.generate(image)]
            predictor = generator.predictor
            mask_input = None
            if prior is not None:
                if prior.shape != image.shape[:2]:
                    raise ValueError(
                        "Prior mask and image must have the same pixel grid"
                    )
                # The decoder consumes low-resolution logits, not a full-size binary mask.
                logits = np.where(prior, 1, -1).astype(np.float32)
                shape = predictor.model.sam_prompt_encoder.mask_input_size
                mask_input = np.asarray(
                    Image.fromarray(logits).resize(
                        tuple(reversed(shape)), Image.Resampling.BILINEAR
                    )
                )[None].copy()
            predictor.set_image(image)
            try:
                masks, scores, _ = predictor.predict(
                    point_coords=np.asarray(points)[:, :2] if points else None,
                    point_labels=np.asarray(points)[:, 2] if points else None,
                    box=np.asarray(box) if box is not None else None,
                    mask_input=mask_input,
                    multimask_output=prior is None and box is None and len(points) == 1,
                )
                return [masks[scores.argmax()].astype(bool)]
            finally:
                predictor.reset_predictor()

    def object(self, image, mask, camera_xyz):
        """Return a textured GLB with the predicted pose baked into OpenCV camera space."""
        import torch

        if (
            camera_xyz.shape != image.shape
            or mask.shape != image.shape[:2]
            or not mask.any()
        ):
            raise ValueError(
                "Object reconstruction needs aligned RGB, XYZ and a nonempty mask"
            )
        pipeline = self._use(_object_pipeline)
        from sam3d_objects.utils.visualization import SceneVisualizer

        # External point maps must already be in PyTorch3D conventions (left, up, forward).
        axes = np.array([-1, -1, 1], dtype=np.float32)
        rgba = np.dstack([image, mask.astype(bool).astype(np.uint8) * 255])
        out = pipeline.run(
            rgba,
            pointmap=torch.from_numpy(camera_xyz.astype(np.float32) * axes),
            with_mesh_postprocess=False,
            with_texture_baking=True,
            with_layout_postprocess=False,
            use_vertex_color=False,
        )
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
            mesh.vertices = cloud.points_list()[0].cpu().numpy() * axes
        return mesh.export(file_type="glb")
