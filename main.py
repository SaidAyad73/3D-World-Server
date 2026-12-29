"""Application composition root wiring configuration, adapters, and REST API."""

import os
from functools import partial

import uvicorn
from dotenv import load_dotenv

from api import create_app
from models import Models, Sam3, Sam3DAdapter, VGGTAdapter, required
from physics import DefaultPhysics, Physics, VisionSceneAnalyzer, component_schema
from pipeline import Pipeline


def default_models():
    """Construct the model adapter bundle from required environment configuration.

    Returns:
        Configured ``Models`` manager holding lazy loaders for VGGT, SAM 3, and SAM 3D.

    Raises:
        RuntimeError: If any required environment variable is missing or empty.
        ValueError: If grid side, confidence threshold, or duplicate IoU values are out of range.
    """
    side, conf, iou = int(required("MASK_GRID_SIDE")), float(required("MASK_MIN_SCORE")), float(required("MASK_DUPLICATE_IOU"))
    if side < 1 or not 0 <= conf <= 1 or not 0 < iou <= 1:
        raise ValueError("Set a positive grid size, score in [0,1] and IoU in (0,1]")
    tex = os.environ.get("OBJECT_TEXTURE_MODE", "baked").strip() or "baked"
    layout_pp = os.environ.get("OBJECT_LAYOUT_POSTPROCESS", "false").strip().lower() == "true"
    adapter_url = os.environ.get("GEOMETRY_ADAPTER_URL", "").strip() or None
    cache_dir = os.path.join(required("DATA_DIR"), "weights")
    return Models(
        required("MODEL_DEVICE"),
        partial(VGGTAdapter, checkpoint=required("GEOMETRY_MODEL"), adapter_source=adapter_url, cache_dir=cache_dir),
        partial(Sam3, checkpoint=required("SEGMENTATION_MODEL"), side=side, confidence=conf, overlap=iou),
        partial(
            Sam3DAdapter, config=required("OBJECT_MODEL_CONFIG"), budget_mib=int(required("OBJECT_VRAM_MIB")),
            python=os.environ.get("OBJECT_PYTHON"), texture_mode=tex, layout_postprocess=layout_pp,
        ),
    )


def default_physics():
    """Construct either the schema-default or OpenAI-compatible physics estimator from environment config.

    Returns:
        ``DefaultPhysics`` when ``PHYSICS_PROVIDER`` is ``"default"`` or no provider/base URL
        is configured, otherwise a ``Physics`` LLM-backed estimator.

    Raises:
        RuntimeError: If required environment variables for the selected provider are missing.
    """
    schema = component_schema(required("CLIENT_CONTRACT"))
    provider = os.environ.get("PHYSICS_PROVIDER", "").strip().lower()
    base = os.environ.get("OPENAI_BASE_URL", "").strip()
    if provider == "default" or (not provider and not base):
        return DefaultPhysics(schema)
    return Physics(required("OPENAI_BASE_URL"), required("OPENAI_API_KEY"), required("OPENAI_MODEL"), float(required("LLM_TIMEOUT_SECONDS")), schema)


def default_analyzer():
    """Construct the VLM scene analyzer when guided segmentation mode is enabled.

    Returns:
        ``VisionSceneAnalyzer`` if ``SEGMENTATION_MODE`` is ``"guided"``, otherwise ``None``.

    Raises:
        RuntimeError: If guided mode is enabled and required OpenAI-compatible settings are missing.
    """
    if os.environ.get("SEGMENTATION_MODE", "auto").strip().lower() != "guided":
        return None
    return VisionSceneAnalyzer(required("OPENAI_BASE_URL"), required("OPENAI_API_KEY"), required("OPENAI_MODEL"), float(required("LLM_TIMEOUT_SECONDS")))


def build(models_factory=default_models, physics_factory=default_physics, analyzer_factory=default_analyzer):
    """Load environment configuration, assemble the pipeline, and return the FastAPI app.

    Args:
        models_factory: Zero-argument callable returning a ``Models`` instance.
        physics_factory: Zero-argument callable returning a ``PhysicsEstimator``.
        analyzer_factory: Zero-argument callable returning a ``SceneAnalyzer`` or ``None``.

    Returns:
        Configured ``FastAPI`` application ready to serve via Uvicorn.

    Raises:
        RuntimeError: If any required environment variable is missing or empty.
        ValueError: If ``MAX_FRAMES`` is not positive or ``SEGMENTATION_MODE`` is invalid.
    """
    load_dotenv()
    max_frames = int(required("MAX_FRAMES"))
    if max_frames < 1:
        raise ValueError("MAX_FRAMES must be positive")
    seg_mode = os.environ.get("SEGMENTATION_MODE", "auto").strip().lower() or "auto"
    if seg_mode not in ("auto", "guided"):
        raise ValueError("SEGMENTATION_MODE must be 'auto' or 'guided'")
    core = Pipeline(
        required("DATA_DIR"), models_factory(), physics_factory(), required("MODEL_REVISION"),
        max_frames, scene_analyzer=analyzer_factory(), segmentation_mode=seg_mode,
    )
    return create_app(core, required("SESSION_TOKEN"), required("CLIENT_ORIGIN"), int(required("UPLOAD_BYTES")))


if __name__ == "__main__":
    uvicorn.run(build(), host=required("HOST"), port=int(required("PORT")))
