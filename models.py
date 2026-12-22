"""GPU adapters for the serial reconstruction worker. Import heavy packages on demand."""

import gc
import os
from pathlib import Path

import numpy as np
from PIL import Image

from contracts import (
    Capabilities,
    ObjectReconstructor,
    ObjectSegmenter,
    SceneReconstructor,
    View,
)


def required(name):
    """Read a nonempty server setting or report its name."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Configure {name} before using this model")
    return value


class VGGTAdapter(SceneReconstructor):
    capabilities = Capabilities(
        ("images",), (), ("camera_xyz", "world_xyz", "pose", "intrinsics")
    )

    def __init__(self, device, checkpoint):
        from vggt.models.vggt import VGGT

        self.model = VGGT.from_pretrained(checkpoint).eval().to(device)

    def __call__(self, images):
        self.capabilities.check(images=images)
        return [View(*view) for view in _vggt_views(self.model, images)]


class Sam3DAdapter(ObjectReconstructor):
    capabilities = Capabilities(("image", "mask"), ("camera_xyz",), ("glb",), 1)

    def __init__(self, device, config):
        self.predict = _object_pipeline(device, config)

    def __call__(self, image, mask=None, camera_xyz=None):
        self.capabilities.check(image=image, mask=mask, camera_xyz=camera_xyz)
        return _reconstruct(self.predict, image, mask, camera_xyz)


def grid_points(height, width, side):
    """Sample positive clicks at cell centers in source pixels."""
    y, x = np.indices((side, side))
    return [
        [[(i + 0.5) * width / side, (j + 0.5) * height / side]]
        for i, j in zip(x.flat, y.flat)
    ]


def proposals(masks, scores, confidence, overlap):
    """Keep distinct nonempty regions, preferring higher predicted IoU."""
    kept = []
    for index in np.argsort(-scores):
        mask = masks[index]
        if scores[index] < confidence or not mask.any():
            continue
        if all((mask & other).sum() < overlap * (mask | other).sum() for other in kept):
            kept.append(mask)
    return kept


class Sam3(ObjectSegmenter):
    """Prompt the SAM 3 tracker on a grid or with user corrections."""

    capabilities = Capabilities(
        ("image",), ("points", "box", "prior"), ("masks", "automatic"), 1
    )

    def __init__(self, device, checkpoint, side, confidence, overlap):
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        self.processor = Sam3TrackerProcessor.from_pretrained(checkpoint)
        self.model = Sam3TrackerModel.from_pretrained(checkpoint).eval().to(device)
        self.side, self.confidence, self.overlap = side, confidence, overlap

    def __call__(self, image, points=None, box=None, prior=None):
        """Decode prompts and return boolean masks on the original grid."""
        import torch

        self.capabilities.check(image=image, points=points, box=box, prior=prior)
        points = points or []
        shape = image.shape[:2]
        auto = not points and box is None and prior is None
        prompts = {}
        if auto:
            prompts["input_points"] = [grid_points(*shape, self.side)]
            prompts["input_labels"] = [[[1]] * self.side**2]
        elif points:
            prompts["input_points"] = [[[p[:2] for p in points]]]
            prompts["input_labels"] = [[[int(p[2]) for p in points]]]
        if box is not None:
            prompts["input_boxes"] = [[list(box)]]
        with torch.inference_mode():
            inputs = self.processor(
                images=Image.fromarray(image), return_tensors="pt", **prompts
            )
            inputs.pop("original_sizes")
            inputs = inputs.to(self.model.device)
            if prior is not None:
                if prior.shape != shape:
                    raise ValueError("Prior mask grid mismatch")
                inputs["input_masks"] = (
                    torch.as_tensor(prior, device=self.model.device).float()[None, None]
                    * 2
                    - 1
                )
            result = self.model(
                **inputs,
                multimask_output=auto
                or (len(points) == 1 and box is None and prior is None),
            )
            scores, best = result.iou_scores[0].max(dim=-1)
            logits = result.pred_masks[
                0, torch.arange(len(best), device=best.device), best
            ]
            if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite mask prediction")
            masks = [
                (
                    torch.nn.functional.interpolate(
                        m[None, None], size=shape, mode="bilinear", align_corners=False
                    )[0, 0]
                    > 0
                )
                .cpu()
                .numpy()
                for m in logits
            ]
            return (
                proposals(masks, scores.cpu().numpy(), self.confidence, self.overlap)
                if auto
                else masks
            )


def _object_pipeline(device, config):
    """Instantiate a trusted local SAM 3D pipeline on CUDA."""
    import torch

    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Object reconstruction requires MODEL_DEVICE=cuda and an NVIDIA GPU"
        )
    config_path = Path(config).resolve(strict=True)
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    # Hydra configs instantiate Python classes. This path is trusted server input only.
    config = OmegaConf.load(config_path)
    config.workspace_dir = str(config_path.parent)
    config.rendering_engine = "pytorch3d"
    config.compile_model = False
    return partial(_reconstruct, instantiate(config))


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

    def __init__(self, device, geometry, segmenter, objects):
        self.device = device
        self.geometry_loader, self.segment_loader, self.object_loader = (
            geometry,
            segmenter,
            objects,
        )
        self._loader = None
        self._model = None

    def release(self):
        """Drop the active model and reclaim unused GPU storage."""
        if self._model is not None:
            import torch

            self._loader = self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _use(self, loader):
        """Keep the current loader resident until the requested stage changes."""
        if loader is not self._loader:
            self.release()
            self._model = loader(self.device)
            self._loader = loader
        return self._model

    def geometry(self, images):
        """Delegate view estimation to the configured geometry adapter."""
        return self._use(self.geometry_loader)(images)

    def segment(self, image, points, box, prior):
        """Run the injected segmentation adapter on source pixels."""
        return self._use(self.segment_loader)(image, points, box, prior)

    def object(self, image, mask, camera_xyz):
        """Delegate mesh generation to the configured object adapter."""
        return self._use(self.object_loader)(image, mask, camera_xyz)


def _vggt_views(model, images: list[np.ndarray]):
    """Recover camera and world point maps for all input views."""
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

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


def _reconstruct(pipeline, image, mask, camera_xyz):
    """Return a textured GLB with the predicted pose baked into OpenCV camera space."""
    import torch

    if (
        (camera_xyz is not None and camera_xyz.shape != image.shape)
        or mask.shape != image.shape[:2]
        or not mask.any()
    ):
        raise ValueError(
            "Object reconstruction needs aligned RGB, XYZ and a nonempty mask"
        )
    from sam3d_objects.utils.visualization import SceneVisualizer

    # External point maps must already be in PyTorch3D conventions (left, up, forward).
    axes = np.array([-1, -1, 1], dtype=np.float32)
    rgba = np.dstack([image, mask.astype(bool).astype(np.uint8) * 255])
    out = pipeline.run(
        rgba,
        pointmap=None
        if camera_xyz is None
        else torch.from_numpy(camera_xyz.astype(np.float32) * axes),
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
