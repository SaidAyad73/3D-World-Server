"""GPU adapters for the serial reconstruction worker. Import heavy packages on demand."""

import gc
import os
from dataclasses import asdict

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

    def __init__(self, device, checkpoint, adapter_path=None, adapter_strength=1.0):
        from vggt.models.vggt import VGGT

        self.model = VGGT.from_pretrained(checkpoint).eval().to(device)
        self.adapter = None
        self.adapter_strength = float(adapter_strength)
        if adapter_path:
            if not np.isfinite(self.adapter_strength) or self.adapter_strength < 0:
                raise ValueError(
                    "GEOMETRY_ADAPTER_STRENGTH must be a non-negative finite number"
                )
            from crossview import load_crossview_adapter

            dim = self.model.aggregator.global_blocks[-1].attn.proj.in_features
            self.adapter = load_crossview_adapter(adapter_path, dim, device)

    def __call__(self, images):
        self.capabilities.check(images=images)
        return [
            View(*view)
            for view in _vggt_views(
                self.model,
                images,
                adapter=self.adapter,
                adapter_strength=self.adapter_strength,
            )
        ]


class Sam3DAdapter(ObjectReconstructor):
    capabilities = Capabilities(("image", "mask", "camera_xyz"), (), ("glb",), 1)

    def __init__(
        self,
        device,
        config,
        budget_mib,
        python=None,
        texture_mode="baked",
        layout_postprocess=False,
    ):
        if python:
            from object_worker import external_objects

            self.predict = external_objects(
                device,
                config,
                budget_mib,
                python,
                texture_mode=texture_mode,
                layout_postprocess=layout_postprocess,
            )
        else:
            from sam3d import _object_pipeline

            self.predict = _object_pipeline(
                device,
                config,
                budget_mib,
                texture_mode=texture_mode,
                layout_postprocess=layout_postprocess,
            )

    def __call__(self, image, mask=None, camera_xyz=None):
        self.capabilities.check(image=image, mask=mask, camera_xyz=camera_xyz)
        return self.predict(image, mask, camera_xyz)

    def close(self):
        close_fn = getattr(self.predict, "close", None)
        if callable(close_fn):
            close_fn()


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
    """Prompt SAM 3 on a grid, with text concepts, or with user corrections."""

    capabilities = Capabilities(
        ("image",), ("points", "box", "prior", "text"), ("masks", "automatic"), 1
    )

    def __init__(self, device, checkpoint, side, confidence, overlap):
        self.device = device
        self.checkpoint = checkpoint
        self.side, self.confidence, self.overlap = side, confidence, overlap
        self.processor = None
        self.model = None
        self.text_processor = None
        self.text_model = None

    def _ensure_tracker(self):
        if self.model is None:
            if self.text_model is not None:
                self.text_model = self.text_processor = None
                gc.collect()
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor

            self.processor = Sam3TrackerProcessor.from_pretrained(self.checkpoint)
            self.model = Sam3TrackerModel.from_pretrained(self.checkpoint).eval().to(self.device)

    def _ensure_text_model(self):
        if self.text_model is None:
            if self.model is not None:
                self.model = self.processor = None
                gc.collect()
            try:
                from transformers import Sam3Model, Sam3Processor
            except ImportError as exc:
                raise RuntimeError(
                    "Installed transformers version does not provide Sam3Model for text prompts"
                ) from exc
            self.text_processor = Sam3Processor.from_pretrained(self.checkpoint)
            self.text_model = Sam3Model.from_pretrained(self.checkpoint).eval().to(self.device)

    def close(self):
        self.model = self.processor = None
        self.text_model = self.text_processor = None

    def __call__(self, image, points=None, box=None, prior=None, text=None):
        """Decode prompts and return boolean masks on the original grid."""
        import torch

        self.capabilities.check(
            image=image, points=points, box=box, prior=prior, text=text
        )
        points = points or []
        shape = image.shape[:2]
        if text is not None:
            if points or box is not None or prior is not None:
                raise ValueError("Combine text prompts without spatial point/box prompts")
            phrase = str(text).strip()
            if not phrase:
                raise ValueError("Text prompt must be non-empty")
            self._ensure_text_model()
            with torch.inference_mode():
                inputs = self.text_processor(
                    images=Image.fromarray(image), text=phrase, return_tensors="pt"
                ).to(self.text_model.device)
                outputs = self.text_model(**inputs)
                target_sizes = inputs.get("original_sizes")
                sizes = (
                    target_sizes.tolist()
                    if target_sizes is not None
                    else [list(shape)]
                )
                results = self.text_processor.post_process_instance_segmentation(
                    outputs,
                    threshold=self.confidence,
                    mask_threshold=0.5,
                    target_sizes=sizes,
                )[0]
                masks_tensor = results["masks"]
                scores_tensor = results["scores"]
                raw_masks = [
                    m.detach().cpu().numpy().astype(bool) for m in masks_tensor
                ]
                scores = scores_tensor.detach().cpu().numpy()
                return proposals(raw_masks, scores, self.confidence, self.overlap)

        self._ensure_tracker()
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
        self.stages = {}
        for name, loader in (
            ("geometry", geometry),
            ("segmentation", segmenter),
            ("objects", objects),
        ):
            if loader is not None:
                self.stages[name] = getattr(loader, "func", loader).capabilities
        self._loader = None
        self._model = None

    def describe(self):
        """Expose declarations without loading weights."""
        return {name: asdict(cap) for name, cap in self.stages.items()}

    def release(self):
        """Drop the active model and reclaim unused GPU storage."""
        if self._model is not None:
            import sys

            torch = sys.modules.get("torch")
            close_fn = getattr(self._model, "close", None)
            if callable(close_fn):
                close_fn()
            self._loader = self._model = None
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _use(self, loader):
        """Keep the current loader resident until the requested stage changes."""
        if loader is None:
            raise ValueError("Requested model is disabled")
        if loader is not self._loader:
            self.release()
            self._model = loader(self.device)
            self._loader = loader
        return self._model

    def geometry(self, images):
        """Delegate view estimation to the configured geometry adapter."""
        cap = self.stages.get("geometry")
        if cap and cap.max_views and len(images) > cap.max_views:
            raise ValueError("Too many views for geometry adapter")
        return self._use(self.geometry_loader)(images)

    def segment(self, image, points, box, prior, text=None):
        """Run the injected segmentation adapter on source pixels."""
        cap = self.stages.get("segmentation")
        if cap is None:
            raise ValueError("Segmentation disabled")
        prompts = {
            k: v
            for k, v in {
                "points": points or None,
                "box": box,
                "prior": prior,
                "text": text,
            }.items()
            if v is not None
        }
        cap.check(image=image, **prompts)
        if not prompts and "automatic" not in cap.outputs:
            raise ValueError("Automatic segmentation unsupported")
        return self._use(self.segment_loader)(image, **prompts)

    def object(self, image, mask, camera_xyz):
        """Delegate mesh generation to the configured object adapter."""
        cap = self.stages.get("objects")
        if cap is None:
            raise ValueError("Object reconstruction disabled")
        args = {
            k: v
            for k, v in {"mask": mask, "camera_xyz": camera_xyz}.items()
            if cap.accepts(k) and v is not None
        }
        return self._use(self.object_loader)(image, **args)


def _vggt_views(
    model,
    images: list[np.ndarray],
    adapter=None,
    adapter_strength: float = 1.0,
):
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
        handles = []
        try:
            if adapter is not None and len(images) >= 2:
                height, width = batch.shape[-2:]
                context = {
                    "shape": (
                        len(images),
                        height // 14,
                        width // 14,
                        int(model.aggregator.patch_start_idx),
                    ),
                    "pool_size": 4,
                    "strength": float(adapter_strength),
                }
                if any(getattr(layer, "gated", False) for layer in adapter):
                    from crossview import confidence_quality_map

                    with torch.autocast("cuda", enabled=use_cuda, dtype=dtype):
                        base = model(batch)
                    context["quality"] = confidence_quality_map(base, height, width)
                blocks = model.aggregator.global_blocks[-len(adapter) :]
                for block, layer in zip(blocks, adapter, strict=True):
                    handles.append(
                        block.register_forward_hook(
                            lambda _block, _args, output, layer=layer: layer(
                                output, context
                            )
                        )
                    )
            with torch.autocast("cuda", enabled=use_cuda, dtype=dtype):
                result = model(batch)
        finally:
            for handle in handles:
                handle.remove()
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
