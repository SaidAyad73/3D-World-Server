"""GPU model adapters for the serial reconstruction worker."""

import gc
import os
import sys
from dataclasses import asdict

import numpy as np
from PIL import Image

from contracts import Capabilities, ObjectReconstructor, ObjectSegmenter, SceneReconstructor, View


def required(name: str) -> str:
    """Return a stripped non-empty environment variable or raise ``RuntimeError``.

    Args:
        name: Environment variable name to read.

    Returns:
        Stripped non-empty value of ``name``.

    Raises:
        RuntimeError: If the variable is unset, empty, or whitespace-only.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Configure {name} before using this model")
    return value


class VGGTAdapter(SceneReconstructor):
    """VGGT multi-view geometry reconstruction adapter with optional cross-view attention.

    Attributes:
        capabilities: Declares required ``images`` input and camera/world/pose/intrinsics outputs.
        model: Loaded ``VGGT`` network placed on the target device in eval mode.
        adapter: Optional frozen ``CrossViewAdapter`` module list hooked into global blocks.
    """

    capabilities = Capabilities(("images",), (), ("camera_xyz", "world_xyz", "pose", "intrinsics"))

    def __init__(self, device, checkpoint, adapter_source=None, cache_dir=None):
        """Load the pretrained VGGT model and optional cross-view attention adapter.

        Args:
            device: Target PyTorch device string or object.
            checkpoint: Pretrained model identifier or local checkpoint path for ``VGGT.from_pretrained``.
            adapter_source: Optional local path or HTTP(S) URL for a cross-view adapter checkpoint.
            cache_dir: Optional directory for caching downloaded adapter weights.
        """
        from vggt.models.vggt import VGGT

        self.model = VGGT.from_pretrained(checkpoint).eval().to(device)
        self.adapter = None
        if adapter_source:
            from crossview import load_crossview_adapter

            dim = self.model.aggregator.global_blocks[-1].attn.proj.in_features
            self.adapter = load_crossview_adapter(adapter_source, dim, device, cache_dir=cache_dir)

    def __call__(self, images):
        """Reconstruct camera geometry for a sequence of RGB images.

        Args:
            images: Sequence of RGB ``np.ndarray`` frames.

        Returns:
            List of ``View`` named tuples, one per input image.

        Raises:
            ValueError: If ``images`` is ``None`` or violates declared capabilities.
        """
        self.capabilities.check(images=images)
        return [View(*v) for v in _vggt_views(self.model, images, adapter=self.adapter)]


class Sam3DAdapter(ObjectReconstructor):
    """SAM 3D single-object mesh reconstruction adapter running in-process or in an isolated worker.

    Attributes:
        capabilities: Declares required ``image``, ``mask``, and ``camera_xyz`` inputs and ``glb`` output.
        predict: Callable executing single-object reconstruction and returning GLB bytes.
    """

    capabilities = Capabilities(("image", "mask", "camera_xyz"), (), ("glb",), 1)

    def __init__(self, device, config, budget_mib, python=None, texture_mode="baked", layout_postprocess=False):
        """Initialize the in-process SAM 3D pipeline or spawn a persistent isolated worker.

        Args:
            device: Compute device identifier (must be ``"cuda"`` for SAM 3D).
            config: Path to the SAM 3D Hydra pipeline configuration file.
            budget_mib: CUDA memory budget in MiB enforced during inference.
            python: Optional path to an isolated Python interpreter; when supplied,
                runs reconstruction through :func:`object_worker.external_objects`.
            texture_mode: Texture export mode (``"baked"`` or ``"vertex"``).
            layout_postprocess: Whether to enable SAM 3D layout postprocessing.
        """
        if python:
            from object_worker import external_objects

            self.predict = external_objects(device, config, budget_mib, python, texture_mode=texture_mode, layout_postprocess=layout_postprocess)
        else:
            from sam3d import _object_pipeline

            self.predict = _object_pipeline(device, config, budget_mib, texture_mode=texture_mode, layout_postprocess=layout_postprocess)

    def __call__(self, image, mask=None, camera_xyz=None):
        """Reconstruct a single masked object into GLB bytes.

        Args:
            image: RGB frame as an ``H x W x 3`` ``np.ndarray``.
            mask: Binary boolean mask matching ``image.shape[:2]``.
            camera_xyz: OpenCV camera-space XYZ point map matching ``image.shape``.

        Returns:
            Raw GLB binary payload bytes.

        Raises:
            ValueError: If required inputs are missing or invalid.
        """
        self.capabilities.check(image=image, mask=mask, camera_xyz=camera_xyz)
        return self.predict(image, mask, camera_xyz)

    def close(self):
        """Release the underlying reconstruction worker if it defines a ``close`` hook."""
        if callable(close_fn := getattr(self.predict, "close", None)):
            close_fn()


def grid_points(height: int, width: int, side: int) -> list:
    """Generate an evenly spaced ``side x side`` grid of single positive point prompts.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        side: Number of sample points along each axis.

    Returns:
        Nested list of ``[[x, y]]`` prompt coordinates suitable for ``Sam3TrackerProcessor``.
    """
    y, x = np.indices((side, side))
    return [[[(i + 0.5) * width / side, (j + 0.5) * height / side]] for i, j in zip(x.flat, y.flat)]


def proposals(masks, scores, confidence: float, overlap: float) -> list:
    """Filter non-empty masks by score threshold and apply greedy IoU suppression.

    Args:
        masks: Sequence of boolean ``H x W`` candidate masks.
        scores: Sequence of confidence scores aligned with ``masks``.
        confidence: Minimum score required to keep a mask.
        overlap: Maximum allowed IoU with any already-kept higher-scoring mask.

    Returns:
        List of retained boolean masks ordered by descending score.
    """
    kept = []
    for idx in np.argsort(-scores):
        m = masks[idx]
        if scores[idx] >= confidence and m.any() and all((m & o).sum() < overlap * (m | o).sum() for o in kept):
            kept.append(m)
    return kept


class Sam3(ObjectSegmenter):
    """SAM 3 adapter supporting automatic grid, spatial point/box/prior, and text-prompted segmentation.

    Attributes:
        capabilities: Declares required ``image`` input, optional prompt inputs, and mask outputs.
        device: Target PyTorch device string or object.
        checkpoint: Model identifier or path passed to Hugging Face ``from_pretrained``.
        side: Grid resolution per axis used for automatic segmentation prompts.
        confidence: Minimum score threshold for filtering predicted masks.
        overlap: Maximum IoU threshold for greedy duplicate suppression.
    """

    capabilities = Capabilities(("image",), ("points", "box", "prior", "text"), ("masks", "automatic"), 1)

    def __init__(self, device, checkpoint, side, confidence, overlap):
        """Configure lazy loading for SAM 3 tracker and text-prompted segmentation models.

        Args:
            device: Target PyTorch device string or object.
            checkpoint: Pretrained model identifier or local path.
            side: Grid side length for automatic point-grid segmentation.
            confidence: Minimum confidence threshold for mask filtering.
            overlap: Maximum IoU overlap threshold for duplicate suppression.
        """
        self.device, self.checkpoint = device, checkpoint
        self.side, self.confidence, self.overlap = side, confidence, overlap
        self.processor = self.model = self.text_processor = self.text_model = None

    def _ensure_mode(self, text_mode: bool):
        """Lazily load either the text-prompted or spatial tracker SAM 3 model, unloading the other.

        Args:
            text_mode: When ``True``, ensure ``Sam3Model`` is loaded; otherwise ensure
                ``Sam3TrackerModel`` is loaded.

        Raises:
            RuntimeError: If ``text_mode`` is ``True`` and ``transformers`` lacks ``Sam3Model``.
        """
        if text_mode and self.text_model is None:
            self.model = self.processor = None
            gc.collect()
            try:
                from transformers import Sam3Model, Sam3Processor
            except ImportError as exc:
                raise RuntimeError("Installed transformers version does not provide Sam3Model for text prompts") from exc
            self.text_processor = Sam3Processor.from_pretrained(self.checkpoint)
            self.text_model = Sam3Model.from_pretrained(self.checkpoint).eval().to(self.device)
        elif not text_mode and self.model is None:
            self.text_model = self.text_processor = None
            gc.collect()
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor

            self.processor = Sam3TrackerProcessor.from_pretrained(self.checkpoint)
            self.model = Sam3TrackerModel.from_pretrained(self.checkpoint).eval().to(self.device)

    def close(self):
        """Drop references to loaded SAM 3 tracker and text models."""
        self.model = self.processor = self.text_model = self.text_processor = None

    def __call__(self, image, points=None, box=None, prior=None, text=None):
        """Segment objects in ``image`` using automatic grid, spatial prompts, or text.

        Args:
            image: RGB frame as an ``H x W x 3`` ``np.ndarray``.
            points: Optional list of ``[x, y, label]`` point prompts (``label`` in ``{0, 1}``).
            box: Optional bounding box ``[x1, y1, x2, y2]``.
            prior: Optional prior boolean mask matching ``image.shape[:2]``.
            text: Optional non-empty text phrase (mutually exclusive with spatial prompts).

        Returns:
            List of boolean ``H x W`` instance masks.

        Raises:
            ValueError: If text is combined with spatial prompts, text is empty, or
                ``prior`` shape does not match ``image``.
            RuntimeError: If predicted scores or mask logits contain non-finite values.
        """
        import torch

        self.capabilities.check(image=image, points=points, box=box, prior=prior, text=text)
        points, shape = points or [], image.shape[:2]
        if text is not None:
            if points or box is not None or prior is not None:
                raise ValueError("Combine text prompts without spatial point/box prompts")
            if not (phrase := str(text).strip()):
                raise ValueError("Text prompt must be non-empty")
            self._ensure_mode(True)
            with torch.inference_mode():
                inputs = self.text_processor(images=Image.fromarray(image), text=phrase, return_tensors="pt").to(self.text_model.device)
                outputs = self.text_model(**inputs)
                sizes = inputs["original_sizes"].tolist() if inputs.get("original_sizes") is not None else [list(shape)]
                res = self.text_processor.post_process_instance_segmentation(outputs, threshold=self.confidence, mask_threshold=0.5, target_sizes=sizes)[0]
                raw = [m.detach().cpu().numpy().astype(bool) for m in res["masks"]]
                return proposals(raw, res["scores"].detach().cpu().numpy(), self.confidence, self.overlap)

        self._ensure_mode(False)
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
            inputs = self.processor(images=Image.fromarray(image), return_tensors="pt", **prompts)
            inputs.pop("original_sizes")
            inputs = inputs.to(self.model.device)
            if prior is not None:
                if prior.shape != shape:
                    raise ValueError("Prior mask grid mismatch")
                inputs["input_masks"] = torch.as_tensor(prior, device=self.model.device).float()[None, None] * 2 - 1
            result = self.model(**inputs, multimask_output=auto or (len(points) == 1 and box is None and prior is None))
            scores, best = result.iou_scores[0].max(dim=-1)
            logits = result.pred_masks[0, torch.arange(len(best), device=best.device), best]
            if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite mask prediction")
            interp = torch.nn.functional.interpolate
            masks = [(interp(m[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0] > 0).cpu().numpy() for m in logits]
            return proposals(masks, scores.cpu().numpy(), self.confidence, self.overlap) if auto else masks


def _pad(image: np.ndarray, side: int):
    """Aspect-preserving resize and center pad of an RGB image onto a square white canvas.

    Args:
        image: Input RGB ``H x W x 3`` array.
        side: Target square canvas side length in pixels.

    Returns:
        Tuple of ``(padded_array, (left, top, width, height))`` where the tuple
        records the active image region inside the padded canvas.
    """
    frame = Image.fromarray(image)
    ratio = side / max(frame.size)
    w, h = (max(1, round(v * ratio)) for v in frame.size)
    left, top = (side - w) // 2, (side - h) // 2
    padded = Image.new("RGB", (side, side), "white")
    padded.paste(frame.resize((w, h), Image.Resampling.BICUBIC), (left, top))
    return np.asarray(padded), (left, top, w, h)


def _unproject(image: np.ndarray, crop, depth: np.ndarray, intrinsic: np.ndarray, extrinsic: np.ndarray):
    """Resize predicted depth to image coordinates and unproject camera/world XYZ and intrinsics.

    Args:
        image: Original unpadded RGB frame.
        crop: ``(left, top, width, height)`` region produced by :func:`_pad`.
        depth: Predicted depth map on the padded square grid.
        intrinsic: ``3 x 3`` camera intrinsics matrix in padded pixel coordinates.
        extrinsic: ``3 x 4`` world-to-camera extrinsic matrix.

    Returns:
        Tuple of ``(world_xyz, camera_xyz, pose_c2w, unpadded_intrinsics)``.
    """
    h, w = image.shape[:2]
    left, top, cw, ch = crop
    depth = np.asarray(Image.fromarray(depth[top : top + ch, left : left + cw]).resize((w, h), Image.Resampling.BILINEAR))
    y, x = np.indices((h, w), dtype=np.float32)
    u = left + (x + 0.5) * cw / w - 0.5
    v = top + (y + 0.5) * ch / h - 0.5
    camera = (np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(intrinsic).T) * depth[..., None]
    pose = np.eye(4, dtype=np.float32)
    pose[:3] = extrinsic
    pose = np.linalg.inv(pose)
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    px_tf = np.array([[cw / w, 0, left + 0.5 * cw / w - 0.5], [0, ch / h, top + 0.5 * ch / h - 0.5], [0, 0, 1]])
    return world, camera, pose, np.linalg.solve(px_tf, intrinsic)


class Models:
    """Keep only the current stage's model resident on the serial worker.

    Attributes:
        device: Compute device passed to stage loaders when activated.
        stages: Mapping of configured stage name to its declared ``Capabilities``.
    """

    def __init__(self, device, geometry, segmenter, objects):
        """Register lazy loader callables for geometry, segmentation, and object stages.

        Args:
            device: Compute device passed when instantiating a stage loader.
            geometry: Loader factory or ``None`` for scene geometry reconstruction.
            segmenter: Loader factory or ``None`` for object segmentation.
            objects: Loader factory or ``None`` for single-object mesh reconstruction.
        """
        self.device = device
        self.geometry_loader, self.segment_loader, self.object_loader = geometry, segmenter, objects
        self.stages = {
            name: getattr(loader, "func", loader).capabilities
            for name, loader in (("geometry", geometry), ("segmentation", segmenter), ("objects", objects))
            if loader is not None
        }
        self._loader = self._model = None

    def describe(self) -> dict:
        """Return serialized capability metadata for each configured model stage.

        Returns:
            Dictionary mapping stage name to its dataclass ``Capabilities`` dict.
        """
        return {name: asdict(cap) for name, cap in self.stages.items()}

    def release(self):
        """Close and unload the currently resident model and clear CUDA caches if active."""
        if self._model is not None:
            torch = sys.modules.get("torch")
            if callable(close_fn := getattr(self._model, "close", None)):
                close_fn()
            self._loader = self._model = None
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _use(self, loader):
        """Ensure ``loader`` is instantiated as the active resident model, releasing any prior one.

        Args:
            loader: Registered stage loader callable.

        Returns:
            Instantiated stage adapter object.

        Raises:
            ValueError: If ``loader`` is ``None``.
        """
        if loader is None:
            raise ValueError("Requested model is disabled")
        if loader is not self._loader:
            self.release()
            self._model = loader(self.device)
            self._loader = loader
        return self._model

    def geometry(self, images):
        """Run the geometry reconstruction stage on the supplied RGB images.

        Args:
            images: Sequence of RGB frames.

        Returns:
            List of reconstructed ``View`` objects.

        Raises:
            ValueError: If the stage is disabled or ``len(images)`` exceeds ``max_views``.
        """
        if (cap := self.stages.get("geometry")) and cap.max_views and len(images) > cap.max_views:
            raise ValueError("Too many views for geometry adapter")
        return self._use(self.geometry_loader)(images)

    def segment(self, image, points, box, prior, text=None):
        """Run the segmentation stage with optional spatial or text prompts.

        Args:
            image: RGB frame as an ``H x W x 3`` ``np.ndarray``.
            points: Optional list of ``[x, y, label]`` point prompts.
            box: Optional bounding box ``[x1, y1, x2, y2]``.
            prior: Optional prior boolean mask.
            text: Optional text prompt phrase.

        Returns:
            List of predicted boolean instance masks.

        Raises:
            ValueError: If segmentation is disabled, inputs violate capabilities, or
                automatic segmentation is requested without adapter support.
        """
        if (cap := self.stages.get("segmentation")) is None:
            raise ValueError("Segmentation disabled")
        prompts = {k: v for k, v in {"points": points or None, "box": box, "prior": prior, "text": text}.items() if v is not None}
        cap.check(image=image, **prompts)
        if not prompts and "automatic" not in cap.outputs:
            raise ValueError("Automatic segmentation unsupported")
        return self._use(self.segment_loader)(image, **prompts)

    def object(self, image, mask, camera_xyz):
        """Run the object reconstruction stage with inputs accepted by the active adapter.

        Args:
            image: RGB frame as an ``H x W x 3`` ``np.ndarray``.
            mask: Optional binary mask accepted if declared by the adapter.
            camera_xyz: Optional camera XYZ map accepted if declared by the adapter.

        Returns:
            Reconstructed mesh payload (typically GLB bytes).

        Raises:
            ValueError: If object reconstruction is disabled.
        """
        if (cap := self.stages.get("objects")) is None:
            raise ValueError("Object reconstruction disabled")
        args = {k: v for k, v in {"mask": mask, "camera_xyz": camera_xyz}.items() if cap.accepts(k) and v is not None}
        return self._use(self.object_loader)(image, **args)


def _vggt_views(model, images: list[np.ndarray], adapter=None):
    """Run batched VGGT inference with optional cross-view adapter hooks and unproject each view.

    Args:
        model: Loaded ``VGGT`` model.
        images: List of RGB ``np.ndarray`` frames.
        adapter: Optional ``nn.ModuleList`` of ``CrossViewAdapter`` layers hooked into
            the trailing global attention blocks when two or more views are provided.

    Returns:
        List of unprojected ``(world_xyz, camera_xyz, pose_c2w, intrinsics)`` tuples.
    """
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    frames, crops = zip(*(_pad(im, 518) for im in images))
    device = next(model.parameters()).device
    batch = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255
    with torch.inference_mode():
        use_cuda = device.type == "cuda"
        dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
        handles = []
        try:
            if adapter is not None and len(images) >= 2:
                h, w = batch.shape[-2:]
                ctx = {"shape": (len(images), h // 14, w // 14, int(model.aggregator.patch_start_idx)), "pool_size": 4, "strength": 1.0}
                if any(getattr(layer, "gated", False) for layer in adapter):
                    from crossview import confidence_quality_map

                    with torch.autocast("cuda", enabled=use_cuda, dtype=dtype):
                        ctx["quality"] = confidence_quality_map(model(batch), h, w)
                for block, layer in zip(model.aggregator.global_blocks[-len(adapter) :], adapter, strict=True):
                    handles.append(block.register_forward_hook(lambda _b, _a, out, layer=layer: layer(out, ctx)))
            with torch.autocast("cuda", enabled=use_cuda, dtype=dtype):
                result = model(batch)
        finally:
            for handle in handles:
                handle.remove()
        extrinsics, intrinsics = pose_encoding_to_extri_intri(result["pose_enc"].float(), batch.shape[-2:])
        depths = result["depth"][0, ..., 0].float().cpu().numpy()
        return [_unproject(*v) for v in zip(images, crops, depths, intrinsics[0].float().cpu().numpy(), extrinsics[0].float().cpu().numpy(), strict=True)]
