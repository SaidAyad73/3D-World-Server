"""REST API binding routes to a single serial inference worker."""

import json
import logging
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as HTTPError

from contracts import Estimate, ModelResourceError, Selection
from pipeline import Pipeline, rgb


def create_app(core: Pipeline, token: str, origin: str, limit: int):
    """Build the FastAPI app with bearer auth, upload limits, CORS, and a serial worker pool.

    Args:
        core: Pipeline instance managing job state, artifacts, and model stages.
        token: Required Bearer session token validated with constant-time comparison.
        origin: Allowed CORS origin for the client application.
        limit: Maximum accepted HTTP ``Content-Length`` in bytes for POST/PUT requests.

    Returns:
        Configured ``FastAPI`` application exposing scene, geometry, segmentation,
        object reconstruction, physics estimation, health, and artifact routes.

    Raises:
        ValueError: If ``token`` or ``origin`` is empty or ``limit`` is not positive.
    """
    if not token or not origin or limit <= 0:
        raise ValueError("Set session token, client origin and upload limit")
    pool = ThreadPoolExecutor(max_workers=1)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        if callable(release := getattr(core.models, "release", None)):
            release()
        pool.shutdown()

    app = FastAPI(lifespan=lifespan)

    def error(status: int, message) -> JSONResponse:
        return JSONResponse({"stage": "request", "code": str(status), "message": str(message)}, status_code=status)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if not secrets.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
            return error(401, "Session token rejected")
        length = request.headers.get("content-length")
        if request.method in ("POST", "PUT") and (not length or not length.isdecimal()):
            return error(411, "Supply Content-Length")
        if length and int(length) > limit:
            return error(413, "Upload too large")
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_headers=["Authorization", "Content-Type", "ngrok-skip-browser-warning"],
        allow_methods=["GET", "POST", "PUT"],
    )

    @app.exception_handler(HTTPError)
    async def http_error(_req, exc):
        return error(exc.status_code, exc.detail)

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValueError)
    async def bad_input(_req, exc):
        return error(422, str(exc))

    def submit(job, stage: str, action, *args):
        job.info.update(stage=stage, status="queued")

        def run():
            job.info["status"] = "building"
            try:
                action(job, *args)
            except Exception as exc:
                logging.getLogger(__name__).exception("Failed job %s at %s", job.id, job.info["stage"])
                msg = str(exc) if isinstance(exc, (ValueError, ModelResourceError)) else f"Stage failed. Check server logs for job {job.id}"
                job.info.update(status="failed", error={"stage": job.info["stage"], "code": type(exc).__name__, "message": msg})

        pool.submit(run)
        return job.info.copy()

    def lookup(key: str):
        if key not in core.jobs:
            raise HTTPException(404, "Unknown or expired job")
        return core.jobs[key]

    async def prepare(images, video, full: bool):
        if bool(images) == bool(video):
            raise ValueError("Choose images or one video")
        if images and len(images) > core.max_frames:
            raise ValueError("Too many images for this server")
        j, path = core.new(), None
        if video:
            path = j.dir / "source.video"
            with path.open("wb") as out:
                while chunk := await video.read(1024 * 1024):
                    out.write(chunk)
        return submit(j, "decode", core.prepare, [await f.read() for f in images or []], path, full)

    async def source(j, image: UploadFile | None, frame: str) -> str:
        if bool(image) == bool(frame):
            raise ValueError("Provide image or frame reference")
        if image:
            return j.save("frame.png", rgb(await image.read()))
        core.artifact(frame)
        return frame

    @app.get("/health")
    def health():
        caps = core.models.describe()
        if core.physics is not None:
            caps["physics"] = {"components": list(core.physics.schema["properties"])} if hasattr(core.physics, "schema") else {}
        return {"version": "2.0.0", "capabilities": caps}

    @app.get("/jobs/{id}")
    @app.get("/scenes/{id}")
    def status(id: str):
        return lookup(id).info.copy()

    @app.get("/jobs/{id}/artifacts/{name}")
    @app.get("/scenes/{id}/assets/{name}")
    def artifact(id: str, name: str):
        if name not in lookup(id).assets:
            raise HTTPException(404, "Unknown artifact")
        return FileResponse(core.artifact(f"{id}/{name}"), media_type="application/octet-stream")

    @app.get("/scenes/{id}/manifest")
    def scene(id: str):
        j = lookup(id)
        if j.info["status"] != "ready" or j.scene is None:
            raise HTTPException(409, "Scene unavailable")
        return j.scene

    @app.post("/scenes", status_code=202)
    async def build(images: list[UploadFile] | None = None, video: UploadFile | None = None):
        return await prepare(images, video, True)

    @app.post("/geometry", status_code=202)
    async def geometry(images: list[UploadFile]):
        return await prepare(images, None, False)

    @app.put("/scenes/{id}/selection", status_code=202)
    async def confirm(id: str, selection: Selection):
        j = lookup(id)
        if j.info["status"] != "awaiting_selection":
            raise HTTPException(409, "Not awaiting selection")
        seen = set()
        for item in selection.objects:
            if item.frame not in j.frames or item.id in seen:
                raise ValueError("Invalid selection")
            seen.add(item.id)
            if item.mask:
                core.read_mask(item.mask, item.frame)
        return submit(j, "objects", core.finish, selection)

    @app.post("/segmentations", status_code=202)
    async def segment(
        image: UploadFile | None = None, frame: str = Form(""), points: str = Form("[]"),
        box: str = Form("null"), prior: str = Form(""), text: str = Form(""),
    ):
        j = core.new()
        return submit(j, "segmentation", core.segment, await source(j, image, frame), json.loads(points), json.loads(box), prior, text.strip() or None)

    @app.post("/objects", status_code=202)
    async def reconstruct(
        image: UploadFile | None = None, frame: str = Form(""),
        mask: UploadFile | None = None, mask_ref: str = Form(""),
        points: UploadFile | None = None, points_ref: str = Form(""),
    ):
        if (mask and mask_ref) or (points and points_ref):
            raise ValueError("Supply mask and camera XYZ uploads or references")
        if not (cap := core.models.stages.get("objects")):
            raise ValueError("Object reconstruction disabled")
        if (mask or mask_ref) and not cap.accepts("mask"):
            raise ValueError("Object adapter does not accept a mask")
        if (points or points_ref) and not cap.accepts("camera_xyz"):
            raise ValueError("Object adapter does not accept camera points")
        j = core.new()
        ref = await source(j, image, frame)
        if mask_ref:
            core.artifact(mask_ref)
        binary = rgb(await mask.read())[:, :, 0] > 0 if mask else core.read_mask(mask_ref, ref) if mask_ref else None
        data = await points.read() if points else core.camera_bytes(points_ref, ref) if points_ref else None
        return submit(j, "objects", core.object, ref, binary, data)

    @app.post("/physics-estimates", status_code=202)
    def estimate(data: Estimate):
        return submit(core.new(), "physics", lambda j: j.ready(core.physics(**data.model_dump())))

    return app
