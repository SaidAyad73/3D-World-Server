import io
import json
import os
import time
from typing import ClassVar

import cv2
import jsonschema
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from api import create_app
from contracts import Capabilities, ObjectReconstructor
from pipeline import Pipeline


class Fixture:
    stages: ClassVar = {
        "objects": Capabilities(("image", "mask", "camera_xyz"), (), ("glb",), 1),
        "segmentation": Capabilities(("image",), (), ("masks", "automatic")),
    }

    def describe(self):
        return {}

    def geometry(self, images):
        results = []
        for image in images:
            y, x = np.indices(image.shape[:2], dtype=np.float32)
            xyz = np.stack([(x - 32) / 16, (y - 32) / 16, 3 + x / 256], axis=-1)
            results.append((xyz, xyz, np.eye(4), np.eye(3)))
        return results

    def segment(self, image, points, box, prior, text=None):
        mask = np.zeros(image.shape[:2], bool)
        mask[20:42, 22:44] = True
        if points:
            mask[20:22] = False
        if text == "cup":
            mask = np.zeros(image.shape[:2], bool)
            mask[24:32, 24:32] = True
        return [mask]

    def object(self, image, mask, camera_xyz):
        return trimesh.creation.box().export(file_type="glb")


def physics(label, size, **kwargs):
    return {
        "rigid_body": {"body_type": "dynamic", "mass_kg": 1.0},
        "contact": {"friction": 0.45, "restitution": 0.3},
    }


def wait(client, response):
    assert response.status_code == 202, response.text
    for _ in range(500):
        data = client.get("/jobs/" + response.json()["id"]).json()
        if data["status"] not in ("queued", "building"):
            assert data["status"] != "failed", data
            return data
        time.sleep(0.01)
    pytest.fail("job timed out")


@pytest.mark.parametrize("kind", ["photo", "pair", "clip"])
def test_scene(tmp_path, kind):
    core = Pipeline(tmp_path, Fixture(), physics, "fixture", 2)
    app = create_app(core, "test", "http://test", 1000000)
    with open(os.environ["CLIENT_CONTRACT"], encoding="utf8") as stream:
        spec = json.load(stream)
    paths = {(route.path, m.lower()) for route in app.routes for m in route.methods}
    for path, methods in spec["paths"].items():
        for method in methods:
            assert (path, method) in paths
    with TestClient(app) as c:
        assert c.get("/health").status_code == 401
        c.headers["Authorization"] = "Bearer test"

        def post(path, **kwargs):
            return wait(c, c.post(path, **kwargs))

        assert c.get("/health").json()["version"] == spec["info"]["version"]
        assert c.post("/scenes").status_code == 422
        frame = np.zeros((64, 64, 3), np.uint8)
        data = io.BytesIO()
        Image.fromarray(frame).save(data, format="PNG")
        photo = ("sample.png", data.getvalue(), "image/png")
        files = [("images", photo)] * (2 if kind == "pair" else 1)
        if kind == "clip":
            path = tmp_path / "clip.avi"
            out = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 64)
            )
            for _ in range(3):
                out.write(frame)
            out.release()
            files = [("video", ("clip.avi", path.read_bytes(), "video/avi"))]
        job = post("/scenes", files=files)
        assert job["status"] == "awaiting_selection"
        assert len(job["candidates"]) == 1
        candidate = job["candidates"][0]
        refined = post(
            "/segmentations",
            data={
                "frame": candidate["frame"],
                "prior": candidate["mask"],
                "points": "[[30,30,1]]",
            },
        )["candidates"][0]
        root = "/scenes/" + job["id"]
        ready = wait(c, c.put(root + "/selection", json={"objects": [refined]}))
        assert ready["status"] == "ready"
        manifest = c.get(root + "/manifest").json()
        jsonschema.validate(
            manifest,
            {
                **spec["components"]["schemas"]["Scene"],
                "components": spec["components"],
            },
        )
        assets = [o["asset"] for o in manifest["objects"] if "asset" in o]
        assert len(assets) == 1 and c.get(
            root + "/assets/" + assets[0]
        ).content.startswith(b"glTF")
        view = post("/geometry", files=[("images", photo)])["result"]["views"][0]
        for frame, points_ref in [
            (candidate["frame"], view["camera"]),
            (view["frame"], view["world"]),
        ]:
            response = c.post(
                "/objects",
                data={
                    "frame": frame,
                    "mask_ref": candidate["mask"]
                    if frame == candidate["frame"]
                    else post("/segmentations", data={"frame": frame})["candidates"][0][
                        "mask"
                    ],
                    "points_ref": points_ref,
                },
            )
            assert response.status_code == 422
            assert "Camera point map" in response.text
        mask = post("/segmentations", data={"frame": view["frame"]})["candidates"][0]
        assert post(
            "/objects",
            data={
                "frame": view["frame"],
                "mask_ref": mask["mask"],
                "points_ref": view["camera"],
            },
        )["result"]["asset"]
        assert (
            post(
                "/physics-estimates",
                json={"label": "ball", "size": [1, 1, 1], "units": "relative"},
            )["result"]["rigid_body"]["mass_kg"]
            == 1
        )
        assert (
            c.get("/jobs/" + job["id"] + "/artifacts/source.video").status_code == 404
        )


def test_prompt_grid_and_duplicate_filter():
    from models import grid_points, proposals

    assert grid_points(4, 8, 2) == [[[2, 1]], [[6, 1]], [[2, 3]], [[6, 3]]]
    mask = np.eye(3, dtype=bool)
    result = proposals(
        [mask, mask.copy(), ~mask, mask & False],
        np.array([0.8, 0.9, 0.2, 0.95]),
        0.5,
        0.8,
    )
    assert len(result) == 1
    np.testing.assert_array_equal(result[0], mask)


def test_injected_segmenter():
    from models import Models

    calls = []

    def load(device):
        calls.append(device)
        return lambda image, **kw: Fixture().segment(
            image, kw.get("points"), kw.get("box"), kw.get("prior")
        )

    load.capabilities = Capabilities(("image",), (), ("masks", "automatic"))
    models = Models("test-device", None, load, None)
    for _ in range(2):
        assert models.segment(np.zeros((64, 64, 3)), [], None, None)[0].any()
    assert calls == ["test-device"]


def test_reject_invalid_provider_outputs(tmp_path):
    core = Pipeline(tmp_path, Fixture(), physics, "test", 2)
    job = core.new()
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    frame = job.save("frame.png", image)
    with pytest.raises(ValueError, match="Invalid point"):
        core.segment(job, frame, [None], None, None)
    with pytest.raises(ValueError, match="Invalid artifact"):
        core.read_mask("bad", frame)
    xyz = np.ones_like(image, dtype=float)
    xyz[1, 1, 2] = np.nan
    data = io.BytesIO()
    np.save(data, xyz)
    with pytest.raises(ValueError, match="positive-depth"):
        core.object(job, frame, np.ones((4, 5), bool), data.getvalue())
    core.models.segment = lambda *args: [np.ones((5, 4), bool)]
    with pytest.raises(ValueError, match="misaligned"):
        core.segment(job, frame, [], None, None)


class ImageMesh(ObjectReconstructor):
    capabilities = Capabilities(("image",), (), ("glb",), 1)

    def __init__(self, device):
        self.device = device

    def __call__(self, image, mask=None, camera_xyz=None):
        self.capabilities.check(image=image, mask=mask, camera_xyz=camera_xyz)
        return Fixture().object(image, mask, camera_xyz)


def test_rgb_only_skips_unused_stages(tmp_path):
    from models import Models

    models = Models("cpu", None, None, ImageMesh)
    core = Pipeline(tmp_path, models, None, "test", 1)
    job = core.new()
    ref = job.save("frame.png", np.zeros((8, 8, 3), np.uint8))
    core.object(job, ref, None, None)
    assert job.info["status"] == "ready"
    assert models.object(
        core.image(ref), np.ones((8, 8)), np.ones((8, 8, 3))
    ).startswith(b"glTF")


def test_optional_generation_and_reuse(tmp_path):
    class OptionalMesh(Fixture):
        stages: ClassVar = {
            "objects": Capabilities(("image",), ("mask", "camera_xyz"), ("glb",)),
            "geometry": Capabilities(("images",), (), ("camera_xyz",)),
            "segmentation": Capabilities(("image",), (), ("automatic", "masks")),
        }

        def object(self, image, mask, camera_xyz):
            assert mask.any() and camera_xyz.shape == image.shape
            return super().object(image, mask, camera_xyz)

    core = Pipeline(tmp_path, OptionalMesh(), None, "test", 1)
    job = core.new()
    ref = job.save("frame.png", np.zeros((64, 64, 3), np.uint8))
    core.object(job, ref, None, None)
    assert job.info["status"] == "ready"
    core.models.geometry = lambda *args: pytest.fail("recomputed")
    core.models.segment = lambda *args: pytest.fail("recomputed")
    xyz = io.BytesIO()
    np.save(xyz, np.ones((64, 64, 3)))
    core.object(job, ref, np.ones((64, 64), bool), xyz.getvalue())


def test_calibrated_volume(tmp_path):
    from assembly import assemble

    data = Fixture()
    image = np.zeros((64, 64, 3), np.uint8)
    mask = data.segment(image, [], None, None)[0]
    views = [data.geometry([image])[0][:3]]
    instances = [("prop", "test", 0, mask, data.object(image, mask, None))]

    def save(name, raw):
        (tmp_path / name).write_bytes(raw)

    assert "volume_m3" not in assemble(views, instances, save, physics)["objects"][1]
    assert assemble(views, instances, save, physics, "m")["objects"][1]["volume_m3"] > 0


def test_missing_required_and_unsupported_prompts():
    from models import Models, Sam3, Sam3DAdapter

    adapter = Sam3DAdapter.__new__(Sam3DAdapter)
    with pytest.raises(ValueError, match="Missing required input: mask"):
        adapter(np.zeros((3, 4, 3)))

    class Boxes(Sam3):
        capabilities = Capabilities(("image",), ("box",), ("masks",))

        def __init__(self, device):
            pytest.fail("Do not load a model for an unsupported request")

    with pytest.raises(ValueError, match="Unsupported input: points"):
        Models("cpu", None, Boxes, None).segment(
            np.ones((3, 4, 3)), [[1, 1, 1]], None, None
        )


def test_scene_without_segmentation(tmp_path):
    class FullFrame(Fixture):
        stages: ClassVar = {"objects": ImageMesh.capabilities}

        def segment(self, *args):
            pytest.fail("No segmentation provider configured")

        def object(self, image, mask, camera_xyz):
            assert mask is None
            return super().object(image, mask, camera_xyz)

    app = create_app(
        Pipeline(tmp_path, FullFrame(), physics, "test", 1),
        "test",
        "http://test",
        100000,
    )
    with TestClient(app, headers={"Authorization": "Bearer test"}) as c:
        photo = io.BytesIO()
        Image.new("RGB", (64, 64)).save(photo, format="PNG")
        pending = wait(
            c, c.post("/scenes", files={"images": ("frame.png", photo.getvalue())})
        )
        selected = pending["candidates"][0]
        assert "mask" not in selected
        result = wait(
            c,
            c.put(
                "/scenes/" + pending["id"] + "/selection", json={"objects": [selected]}
            ),
        )
        assert result["status"] == "ready"


def test_guided_segmentation_text_prompt_and_audit_artifact(tmp_path):
    from models import Models
    from physics import DefaultPhysics, component_schema

    class FakeAnalyzer:
        def __call__(self, image):
            return ["cup", "sofa"]

    class FakeSeg:
        capabilities = Capabilities(("image",), ("points", "box", "prior", "text"), ("masks", "automatic"), 1)

        def __init__(self, device):
            self.device = device

        def __call__(self, image, points=None, box=None, prior=None, text=None):
            m = np.zeros(image.shape[:2], bool)
            if text == "cup":
                m[22:28, 22:28] = True
            else:
                m[16:40, 16:40] = True
            return [m]

    class FakeGeom:
        capabilities = Capabilities(("images",), (), ("camera_xyz", "world_xyz", "pose", "intrinsics"))

        def __init__(self, device):
            self.device = device

        def __call__(self, images):
            return Fixture().geometry(images)

    class FakeObj:
        capabilities = Capabilities(("image", "mask", "camera_xyz"), (), ("glb",), 1)

        def __init__(self, device):
            self.device = device

        def __call__(self, image, mask=None, camera_xyz=None):
            return trimesh.creation.box(extents=[0.4, 0.4, 0.4]).export(file_type="glb")

    models = Models("cpu", FakeGeom, FakeSeg, FakeObj)
    schema = component_schema(os.environ["CLIENT_CONTRACT"])
    core = Pipeline(
        tmp_path,
        models,
        DefaultPhysics(schema),
        "guided-test",
        2,
        scene_analyzer=FakeAnalyzer(),
        segmentation_mode="guided",
    )
    app = create_app(core, "test", "http://test", 1000000)
    with TestClient(app, headers={"Authorization": "Bearer test"}) as c:
        photo = io.BytesIO()
        Image.new("RGB", (64, 64)).save(photo, format="PNG")
        pending = wait(
            c, c.post("/scenes", files={"images": ("frame.png", photo.getvalue())})
        )
        labels = {item["label"] for item in pending["candidates"]}
        assert labels == {"cup", "sofa"}

        text_seg = wait(
            c,
            c.post(
                "/segmentations",
                data={"frame": pending["candidates"][0]["frame"], "text": "cup"},
            ),
        )
        assert text_seg["candidates"][0]["label"] == "cup"

        ready = wait(
            c,
            c.put(
                "/scenes/" + pending["id"] + "/selection",
                json={"objects": pending["candidates"]},
            ),
        )
        audit_ref = ready["result"]["audit"]
        job_id, name = audit_ref.split("/")
        audit_resp = c.get(f"/jobs/{job_id}/artifacts/{name}")
        assert audit_resp.status_code == 200
        audit_json = audit_resp.json()
        assert "before" in audit_json and "after" in audit_json
