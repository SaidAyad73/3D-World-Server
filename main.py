import uvicorn
from dotenv import load_dotenv

from api import create_app
from models import Models, required
from physics import Physics
from pipeline import Pipeline


def build():
    load_dotenv()
    for name in (
        "GEOMETRY_MODEL",
        "SEGMENTATION_MODEL",
        "OBJECT_MODEL_CONFIG",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "MODEL_DEVICE",
    ):
        required(name)
    if int(required("MAX_FRAMES")) < 1:
        raise ValueError("MAX_FRAMES must be positive")
    pipeline = Pipeline(
        required("DATA_DIR"),
        Models(),
        Physics(),
        required("MODEL_REVISION"),
        int(required("MAX_FRAMES")),
    )
    return create_app(
        pipeline,
        required("SESSION_TOKEN"),
        required("CLIENT_ORIGIN"),
        int(required("UPLOAD_BYTES")),
    )


if __name__ == "__main__":
    uvicorn.run(build(), host=required("HOST"), port=int(required("PORT")))
