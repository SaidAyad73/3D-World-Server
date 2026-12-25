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
    """Bind the REST API to a single serial inference worker."""
    if not token or not origin or limit <= 0:
        raise ValueError("Set session token, client origin and upload limit")
    pool = ThreadPoolExecutor(max_workers=1)

    @asynccontextmanager
    async def lifespan(app):
        """Close the worker and model processes after serving requests."""
        yield
        release_fn = getattr(core.models, "release", None)
        if callable(release_fn):
            release_fn()
        pool.shutdown()

    app = FastAPI(lifespan=lifespan)

    def error(status, message):
        """Build the common request error envelope."""
        return JSONResponse(
            {"stage": "request", "code": str(status), "message": str(message)},
            status_code=status,
        )

    @app.middleware("http")
    async def auth(request: Request, call_next):
        """Enforce authorization and the configured upload size."""
        if not secrets.compare_digest(
            request.headers.get("authorization", ""), "Bearer " + token
        ):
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
        allow_headers=["Authorization", "Content-Type"],
        allow_methods=["GET", "POST", "PUT"],
    )

    @app.exception_handler(HTTPError)
    async def http_error(request, exc):
        """Map HTTP failures to the common error envelope."""
        return error(exc.status_code, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def validation(request, exc):
        """Report request schema errors."""
        return error(422, str(exc))

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        """Report invalid values supplied by the client."""
        return error(422, str(exc))

    def submit(job, stage, action, *args):
        """Queue an operation and expose failures through job state."""
        job.info.update(stage=stage, status="queued")

        def run():
            """Run the selected stage and record any failure."""
            job.info["status"] = "building"
            try:
                action(job, *args)
            except Exception as exc:
                logging.getLogger(__name__).exception(
                    "Failed job %s at %s", job.id, job.info["stage"]
                )
                message = (
                    str(exc)
                    if isinstance(exc, (ValueError, ModelResourceError))
                    else "Stage failed. Check server logs for job " + job.id
                )
                job.info.update(
                    status="failed",
                    error={
                        "stage": job.info["stage"],
                        "code": type(exc).__name__,
                        "message": message,
                    },
                )

        pool.submit(run)
        return job.info.copy()

    def lookup(key):
        """Resolve a job or return an HTTP error."""
        if key not in core.jobs:
            raise HTTPException(404, "Unknown or expired job")
        return core.jobs[key]

    @app.get("/health")
    def health():
        """Report protocol compatibility."""
        caps = core.models.describe()
        if core.physics is not None:
            caps["physics"] = (
                {"components": list(core.physics.schema["properties"])}
                if hasattr(core.physics, "schema")
                else {}
            )
        return {"version": "2.0.0", "capabilities": caps}

    @app.get("/jobs/{id}")
    @app.get("/scenes/{id}")
    def status(id: str):
        """Read a snapshot of job state."""
        return lookup(id).info.copy()

    @app.get("/jobs/{id}/artifacts/{name}")
    @app.get("/scenes/{id}/assets/{name}")
    def artifact(id: str, name: str):
        """Serve a published job artifact."""
        job = lookup(id)
        if name not in job.assets:
            raise HTTPException(404, "Unknown artifact")
        return FileResponse(
            core.artifact(id + "/" + name), media_type="application/octet-stream"
        )

    @app.get("/scenes/{id}/manifest")
    def scene(id: str):
        """Serve a completed scene manifest."""
        j = lookup(id)
        if j.info["status"] != "ready" or j.scene is None:
            raise HTTPException(409, "Scene unavailable")
        return j.scene

    async def prepare(images, video, full):
        """Stage uploads for the worker."""
        if bool(images) == bool(video):
            raise ValueError("Choose images or one video")
        if images and len(images) > core.max_frames:
            raise ValueError("Too many images for this server")
        j = core.new()
        path = None
        if video:
            path = j.dir / "source.video"
            with path.open("wb") as out:
                while chunk := await video.read(1024 * 1024):
                    out.write(chunk)
        return submit(
            j,
            "decode",
            core.prepare,
            [await f.read() for f in images or []],
            path,
            full,
        )

    @app.post("/scenes", status_code=202)
    async def build(
        images: list[UploadFile] | None = None, video: UploadFile | None = None
    ):
        """Start an interactive scene reconstruction."""
        return await prepare(images, video, True)

    @app.post("/geometry", status_code=202)
    async def geometry(images: list[UploadFile]):
        """Queue geometry without segmentation."""
        return await prepare(images, None, False)

    @app.put("/scenes/{id}/selection", status_code=202)
    async def confirm(id: str, selection: Selection):
        """Check selection ownership before scheduling mesh generation."""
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

    async def source(j, image, frame):
        """Resolve exactly one uploaded image or existing frame."""
        if bool(image) == bool(frame):
            raise ValueError("Provide image or frame reference")
        if image:
            return j.save("frame.png", rgb(await image.read()))
        core.artifact(frame)
        return frame

    @app.post("/segmentations", status_code=202)
    async def segment(
        image: UploadFile | None = None,
        frame: str = Form(""),
        points: str = Form("[]"),
        box: str = Form("null"),
        prior: str = Form(""),
        text: str = Form(""),
    ):
        """Queue automatic, text-guided, or spatial-prompted segmentation."""
        j = core.new()
        return submit(
            j,
            "segmentation",
            core.segment,
            await source(j, image, frame),
            json.loads(points),
            json.loads(box),
            prior,
            text.strip() or None,
        )

    @app.post("/objects", status_code=202)
    async def reconstruct(
        image: UploadFile | None = None,
        frame: str = Form(""),
        mask: UploadFile | None = None,
        mask_ref: str = Form(""),
        points: UploadFile | None = None,
        points_ref: str = Form(""),
    ):
        """Submit aligned image, mask and geometry inputs."""
        if (mask and mask_ref) or (points and points_ref):
            raise ValueError("Supply mask and camera XYZ uploads or references")
        cap = core.models.stages.get("objects")
        if not cap:
            raise ValueError("Object reconstruction disabled")
        if (mask or mask_ref) and not cap.accepts("mask"):
            raise ValueError("Object adapter does not accept a mask")
        if (points or points_ref) and not cap.accepts("camera_xyz"):
            raise ValueError("Object adapter does not accept camera points")
        j = core.new()
        ref = await source(j, image, frame)
        if mask_ref:
            core.artifact(mask_ref)
        binary = (
            rgb(await mask.read())[:, :, 0] > 0
            if mask
            else core.read_mask(mask_ref, ref)
            if mask_ref
            else None
        )
        data = (
            await points.read()
            if points
            else core.camera_bytes(points_ref, ref)
            if points_ref
            else None
        )
        return submit(j, "objects", core.object, ref, binary, data)

    @app.post("/physics-estimates", status_code=202)
    def estimate(data: Estimate):
        """Queue a physics request independently of reconstruction."""
        return submit(
            core.new(), "physics", lambda j: j.ready(core.physics(**data.model_dump()))
        )

    return app
