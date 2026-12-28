import os
from functools import partial

import uvicorn
from dotenv import load_dotenv

from api import create_app
from models import Models, Sam3, Sam3DAdapter, VGGTAdapter, required
from physics import (
    DefaultPhysics,
    Physics,
    VisionSceneAnalyzer,
    component_schema,
)
from pipeline import Pipeline


def default_models():
    """Configure the bundled adapters for a default deployment."""
    side = int(required("MASK_GRID_SIDE"))
    confidence = float(required("MASK_MIN_SCORE"))
    overlap = float(required("MASK_DUPLICATE_IOU"))
    if side < 1 or not 0 <= confidence <= 1 or not 0 < overlap <= 1:
        raise ValueError("Set a positive grid size, score in [0,1] and IoU in (0,1]")
    texture_mode = os.environ.get("OBJECT_TEXTURE_MODE", "baked").strip() or "baked"
    layout_postprocess = (
        os.environ.get("OBJECT_LAYOUT_POSTPROCESS", "false").strip().lower() == "true"
    )
    geometry_adapter_path = os.environ.get("GEOMETRY_ADAPTER_PATH", "").strip() or None
    geometry_adapter_strength = float(
        os.environ.get("GEOMETRY_ADAPTER_STRENGTH", "1.0").strip() or "1.0"
    )
    return Models(
        required("MODEL_DEVICE"),
        partial(
            VGGTAdapter,
            checkpoint=required("GEOMETRY_MODEL"),
            adapter_path=geometry_adapter_path,
            adapter_strength=geometry_adapter_strength,
        ),
        partial(
            Sam3,
            checkpoint=required("SEGMENTATION_MODEL"),
            side=side,
            confidence=confidence,
            overlap=overlap,
        ),
        partial(
            Sam3DAdapter,
            config=required("OBJECT_MODEL_CONFIG"),
            budget_mib=int(required("OBJECT_VRAM_MIB")),
            python=os.environ.get("OBJECT_PYTHON"),
            texture_mode=texture_mode,
            layout_postprocess=layout_postprocess,
        ),
    )


def default_physics():
    """Bind the LLM estimator when configured, otherwise use schema defaults."""
    schema = component_schema(required("CLIENT_CONTRACT"))
    provider = os.environ.get("PHYSICS_PROVIDER", "").strip().lower()
    base = os.environ.get("OPENAI_BASE_URL", "").strip()
    if provider == "default" or (not provider and not base):
        return DefaultPhysics(schema)
    return Physics(
        required("OPENAI_BASE_URL"),
        required("OPENAI_API_KEY"),
        required("OPENAI_MODEL"),
        float(required("LLM_TIMEOUT_SECONDS")),
        schema,
    )


def default_analyzer():
    """Build the optional Vision-LLM scene analyzer when guided segmentation is enabled."""
    mode = os.environ.get("SEGMENTATION_MODE", "auto").strip().lower()
    if mode != "guided":
        return None
    return VisionSceneAnalyzer(
        required("OPENAI_BASE_URL"),
        required("OPENAI_API_KEY"),
        required("OPENAI_MODEL"),
        float(required("LLM_TIMEOUT_SECONDS")),
    )


def build(
    models_factory=default_models,
    physics_factory=default_physics,
    analyzer_factory=default_analyzer,
):
    """Wire an application using provider factories supplied by the deployment."""
    load_dotenv()
    max_frames = int(required("MAX_FRAMES"))
    if max_frames < 1:
        raise ValueError("MAX_FRAMES must be positive")
    segmentation_mode = os.environ.get("SEGMENTATION_MODE", "auto").strip().lower() or "auto"
    if segmentation_mode not in ("auto", "guided"):
        raise ValueError("SEGMENTATION_MODE must be 'auto' or 'guided'")
    pipeline = Pipeline(
        required("DATA_DIR"),
        models_factory(),
        physics_factory(),
        required("MODEL_REVISION"),
        max_frames,
        scene_analyzer=analyzer_factory(),
        segmentation_mode=segmentation_mode,
    )
    return create_app(
        pipeline,
        required("SESSION_TOKEN"),
        required("CLIENT_ORIGIN"),
        int(required("UPLOAD_BYTES")),
    )


if __name__ == "__main__":
    uvicorn.run(build(), host=required("HOST"), port=int(required("PORT")))
