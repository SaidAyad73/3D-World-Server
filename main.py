import os
from functools import partial

import uvicorn
from dotenv import load_dotenv

from api import create_app
from models import Models, Sam3, Sam3DAdapter, VGGTAdapter, required
from physics import Physics, component_schema
from pipeline import Pipeline


def default_models():
    """Configure the bundled adapters for a default deployment."""
    side = int(required("MASK_GRID_SIDE"))
    confidence = float(required("MASK_MIN_SCORE"))
    overlap = float(required("MASK_DUPLICATE_IOU"))
    if side < 1 or not 0 <= confidence <= 1 or not 0 < overlap <= 1:
        raise ValueError("Set a positive grid size, score in [0,1] and IoU in (0,1]")
    return Models(
        required("MODEL_DEVICE"),
        partial(VGGTAdapter, checkpoint=required("GEOMETRY_MODEL")),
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
        ),
    )


def default_physics():
    """Bind the optional-attribute estimator to client-owned schema."""
    return Physics(
        required("OPENAI_BASE_URL"),
        required("OPENAI_API_KEY"),
        required("OPENAI_MODEL"),
        float(required("LLM_TIMEOUT_SECONDS")),
        component_schema(required("CLIENT_CONTRACT")),
    )


def build(models_factory=default_models, physics_factory=default_physics):
    """Wire an application using provider factories supplied by the deployment."""
    load_dotenv()
    max_frames = int(required("MAX_FRAMES"))
    if max_frames < 1:
        raise ValueError("MAX_FRAMES must be positive")
    pipeline = Pipeline(
        required("DATA_DIR"),
        models_factory(),
        physics_factory(),
        required("MODEL_REVISION"),
        max_frames,
    )
    return create_app(
        pipeline,
        required("SESSION_TOKEN"),
        required("CLIENT_ORIGIN"),
        int(required("UPLOAD_BYTES")),
    )


if __name__ == "__main__":
    uvicorn.run(build(), host=required("HOST"), port=int(required("PORT")))
