"""Serial job orchestration and session-scoped artifact persistence."""

import json
import re
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps

from assembly import assemble, associate, clean_nested_masks
from contracts import PhysicsEstimator, SceneAnalyzer, View
from physics import validate_components


def rgb(data: bytes) -> np.ndarray:
    """Decode raw image bytes into an EXIF-oriented RGB NumPy array."""
    with Image.open(BytesIO(data)) as frame:
        return np.array(ImageOps.exif_transpose(frame).convert("RGB"))


def video_frames(path, limit: int):
    """Yield up to limit evenly spaced RGB frames decoded from a video file."""
    stream = cv2.VideoCapture(str(path))
    try:
        count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1:
            raise ValueError("Video has no readable frames")
        for i in np.linspace(0, count - 1, min(count, limit), dtype=int):
            stream.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = stream.read()
            if not ok:
                raise ValueError(f"Cannot decode video frame {i}")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        stream.release()


class Job:
    """Tracks execution state, artifact paths, masks, and scene manifest for one pipeline job."""

    def __init__(self, root: Path, revision: str):
        self.id = uuid4().hex
        self.dir = root / self.id
        self.dir.mkdir(parents=True)
        self.info = {"id": self.id, "status": "queued", "stage": "upload", "revision": revision}
        self.frames, self.views = [], []
        self.assets: set[str] = set()
        self.masks: dict[str, str] = {}
        self.camera_frames: dict[str, str] = {}
        self.scene = None

    def save(self, name: str, data) -> str:
        """Persist bytes, PNG image, or NumPy array under the job directory and return its reference."""
        path = self.dir / name
        if isinstance(data, bytes):
            path.write_bytes(data)
        elif name.endswith(".png"):
            Image.fromarray(data).save(path)
        else:
            np.save(path, data, allow_pickle=False)
        self.assets.add(name)
        return f"{self.id}/{name}"

    def mask(self, frame: str, data: np.ndarray, label: str = "unknown") -> dict:
        """Save a non-empty binary mask PNG tied to frame and return a candidate descriptor."""
        if not data.any():
            raise ValueError("Mask is empty")
        ref = self.save(f"{uuid4().hex}.png", data.astype("uint8") * 255)
        self.masks[ref] = frame
        return {"id": uuid4().hex, "frame": frame, "mask": ref, "label": label}

    def ready(self, result: dict):
        """Mark the job as ready with the supplied result payload."""
        self.info.update(result=result, status="ready")


class Pipeline:
    """Coordinates geometry, segmentation, object reconstruction, assembly, and physics jobs."""

    def __init__(
        self, root, models, physics: PhysicsEstimator, revision: str, max_frames: int,
        scene_analyzer: SceneAnalyzer | None = None, segmentation_mode: str = "auto",
    ):
        self.root = Path(root)
        self.models, self.physics, self.revision, self.max_frames = models, physics, revision, max_frames
        self.scene_analyzer, self.segmentation_mode = scene_analyzer, segmentation_mode
        self.jobs: dict[str, Job] = {}

    def new(self) -> Job:
        """Create, register, and return a new job scoped to the pipeline data directory."""
        j = Job(self.root, self.revision)
        self.jobs[j.id] = j
        return j

    def artifact(self, ref: str) -> Path:
        """Validate a '<job_id>/<filename>' artifact reference and return its local path."""
        if not re.fullmatch(r"[a-f0-9]{32}/[a-zA-Z0-9_-]+[.](png|npy|glb|json)", ref):
            raise ValueError("Invalid artifact reference")
        key, name = ref.split("/")
        if key not in self.jobs or name not in self.jobs[key].assets:
            raise ValueError("Unknown or expired artifact")
        return self.jobs[key].dir / name

    def image(self, ref: str) -> np.ndarray:
        """Load a stored image artifact as an RGB NumPy array."""
        return rgb(self.artifact(ref).read_bytes())

    def read_mask(self, ref: str, frame: str) -> np.ndarray:
        """Load a binary mask artifact after verifying it belongs to the specified frame."""
        self.artifact(ref)
        if self.jobs[ref.split("/")[0]].masks.get(ref) != frame:
            raise ValueError("Mask belongs to a different frame")
        return self.image(ref)[:, :, 0] > 0

    def camera_bytes(self, ref: str, frame: str) -> bytes:
        """Read a camera XYZ artifact after verifying it belongs to the specified frame."""
        path = self.artifact(ref)
        if self.jobs[ref.split("/")[0]].camera_frames.get(ref) != frame:
            raise ValueError("Camera point map does not belong to this frame")
        return path.read_bytes()

    def prepare(self, j: Job, files, video, full: bool):
        """Decode inputs, reconstruct camera geometry, and optionally generate object candidates."""
        images = list(video_frames(video, self.max_frames)) if video else [rgb(d) for d in files]
        j.frames = [j.save(f"frame{i}.png", im) for i, im in enumerate(images)]
        j.info["stage"] = "geometry"
        raw_geom = self.models.geometry(images)
        if len(raw_geom) != len(images):
            raise ValueError("Geometry must return one view per frame")
        geometry = [v if isinstance(v, View) else View(*v) for v in raw_geom]
        if len({v.units for v in geometry}) != 1 or geometry[0].units not in ("relative", "m"):
            raise ValueError("Inconsistent or unsupported geometry units")

        views = [v[:3] for v in geometry]
        records = []
        for i, (world, cam, pose) in enumerate(views):
            if cam.shape != images[i].shape or world.shape != cam.shape:
                raise ValueError("Geometry grid mismatch")
            k = geometry[i].intrinsics
            if pose.shape != (4, 4) or k.shape != (3, 3) or not np.isfinite(pose).all() or not np.isfinite(k).all():
                raise ValueError("Invalid camera pose or calibration")
            records.append({
                "frame": j.frames[i],
                "camera": j.save(f"camera{i}.npy", cam),
                "world": j.save(f"world{i}.npy", world),
                "pose": pose.tolist(),
                "intrinsics": k.tolist(),
                "units": geometry[i].units,
                "valid": j.save(f"valid{i}.png", geometry[i].valid.astype("uint8") * 255),
            })
        j.camera_frames = {r["camera"]: r["frame"] for r in records}
        if not full:
            return j.ready({"views": records})

        j.views = records
        obj_cap, seg_cap = self.models.stages.get("objects"), self.models.stages.get("segmentation")
        candidates = []
        if self.segmentation_mode == "guided" and self.scene_analyzer and seg_cap and seg_cap.accepts("text"):
            j.info["stage"] = "segmentation"
            masks, labels = [], []
            for im in images:
                f_masks, f_labels = [], []
                for phrase in self.scene_analyzer(im):
                    for m in self.models.segment(im, [], None, None, text=phrase):
                        if not any((m & o).sum() >= 0.8 * (m | o).sum() for o in f_masks):
                            f_masks.append(m)
                            f_labels.append(phrase)
                masks.append(f_masks)
                labels.append(f_labels)
            for track in associate(views, masks):
                i, k = max(track, key=lambda p: masks[p[0]][p[1]].sum())
                candidates.append(j.mask(j.frames[i], masks[i][k], label=labels[i][k]))
        elif seg_cap and "automatic" in seg_cap.outputs:
            j.info["stage"] = "segmentation"
            masks = [self.models.segment(im, [], None, None) for im in images]
            for track in associate(views, masks):
                i, k = max(track, key=lambda p: masks[p[0]][p[1]].sum())
                candidates.append(j.mask(j.frames[i], masks[i][k]))
        elif obj_cap and "mask" not in obj_cap.required:
            candidates = [{"id": uuid4().hex, "frame": f, "label": "unknown"} for f in j.frames]
        j.info.update(candidates=candidates, result={"frames": j.frames}, status="awaiting_selection")

    def finish(self, j: Job, selection):
        """Reconstruct selected objects, assemble the scene with physics, and store the audit report."""
        j.info["stage"] = "objects"
        views = [(np.load(self.artifact(v["world"])), np.load(self.artifact(v["camera"])), np.asarray(v["pose"])) for v in j.views]
        raw_items, by_frame = [], {}
        for pos, item in enumerate(selection.objects):
            idx = j.frames.index(item.frame)
            mask = self.read_mask(item.mask, item.frame) if item.mask else None
            raw_items.append([item, idx, mask])
            if mask is not None:
                by_frame.setdefault(idx, []).append(pos)

        hygiene_logs = []
        for idx, positions in by_frame.items():
            if len(positions) >= 2:
                cleaned, changes = clean_nested_masks(views[idx], [raw_items[p][2] for p in positions])
                for p, cm in zip(positions, cleaned):
                    raw_items[p][2] = cm
                hygiene_logs.extend({"frame": idx, **c} for c in changes)

        schema = getattr(self.physics, "schema", None)
        for it, _, _ in raw_items:
            if it.physics is not None and schema is not None:
                validate_components(it.physics, schema)

        total = len(raw_items)
        instances = []
        for pos, (it, idx, m) in enumerate(raw_items, 1):
            j.info["stage"] = f"objects ({pos}/{total}: {it.label})"
            instances.append((it.id, it.label, idx, m, self.models.object(self.image(it.frame), m, views[idx][1])))

        j.info["stage"] = "assembly-and-physics"
        audit = {"mask_hygiene": hygiene_logs}
        item_iter = iter(it for it, _, _ in raw_items)

        def resolve_physics(label, size, units="relative"):
            cur = next(item_iter)
            if cur.physics is not None:
                return cur.physics
            return self.physics(label, size, units=units, material=cur.material or "unknown")

        j.scene = assemble(views, instances, j.save, resolve_physics, j.views[0]["units"], audit_out=audit)
        audit_ref = j.save("placement-audit.json", json.dumps(audit, indent=2).encode("utf8"))
        json.dumps(j.scene, allow_nan=False)
        j.ready({"manifest": f"/scenes/{j.id}/manifest", "audit": audit_ref})

    def segment(self, j: Job, frame: str, points, box, prior: str, text: str | None = None):
        """Validate prompts, run segmentation on a stored frame, and save resulting mask candidates."""
        image = self.image(frame)
        h, w = image.shape[:2]
        if not isinstance(points, list) or any(
            not isinstance(p, list) or len(p) != 3 or not all(type(v) in (int, float) for v in p)
            or not (0 <= p[0] < w and 0 <= p[1] < h and p[2] in (0, 1))
            for p in points
        ):
            raise ValueError("Invalid point coordinates or sign")
        if box is not None and not (
            isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) for v in box)
            and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
        ):
            raise ValueError("Invalid box")
        prior_mask = self.read_mask(prior, frame) if prior else None
        masks = self.models.segment(image, points, box, prior_mask, text=text) if text is not None else self.models.segment(image, points, box, prior_mask)
        if any(m.shape != (h, w) for m in masks):
            raise ValueError("Segmentation returned a misaligned mask")
        label = text.strip() if isinstance(text, str) and text.strip() else "unknown"
        j.info["candidates"] = [j.mask(frame, m, label=label) for m in masks]
        j.ready({"frame": frame})

    def object(self, j: Job, frame: str, mask, points):
        """Reconstruct a single object mesh from a frame, optional mask, and optional camera XYZ map."""
        image = self.image(frame)
        cap = self.models.stages["objects"]
        if mask is None and cap.accepts("mask"):
            if (seg := self.models.stages.get("segmentation")) and "automatic" in seg.outputs:
                j.info["stage"] = "segmentation"
                masks = self.models.segment(image, [], None, None)
                if len(masks) != 1:
                    raise ValueError("Supply an explicit mask for object reconstruction when detection is ambiguous")
                mask = masks[0]
        data = np.load(BytesIO(points), allow_pickle=False) if points is not None else None
        if data is None and cap.accepts("camera_xyz") and "geometry" in self.models.stages:
            j.info["stage"] = "geometry"
            data = self.models.geometry([image])[0][1]
        j.info["stage"] = "objects"
        if mask is not None and (mask.shape != image.shape[:2] or not mask.any()):
            raise ValueError("Expected nonempty mask on image grid")
        if data is not None:
            if not isinstance(data, np.ndarray) or data.shape != image.shape or data.dtype.kind != "f":
                raise ValueError("Expected floating camera XYZ on image grid")
            sel = data[mask] if mask is not None else data
            if not np.isfinite(sel).all() or (sel[..., 2] <= 0).any():
                raise ValueError("Expected finite, positive-depth camera points")
        mesh = self.models.object(image, mask, data)
        j.ready({"asset": j.save("object.glb", mesh), "space": "opencv-camera", "transform": np.eye(4).tolist()})
