"""One serial worker owns inference. Artifacts stay local to the session."""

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


def rgb(data):
    """Decode an image and apply its EXIF orientation."""
    with Image.open(BytesIO(data)) as frame:
        return np.array(ImageOps.exif_transpose(frame).convert("RGB"))


def video_frames(path, limit):
    """Sample evenly spaced RGB frames and always close the decoder."""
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
    def __init__(self, root: Path, revision):
        self.id = uuid4().hex
        self.dir = root / self.id
        self.dir.mkdir(parents=True)
        self.info = {
            "id": self.id,
            "status": "queued",
            "stage": "upload",
            "revision": revision,
        }
        self.frames = []
        self.assets = set()
        self.masks = {}
        self.camera_frames = {}
        self.scene = None

    def save(self, name, data):
        """Write a job artifact and return its public reference."""
        path = self.dir / name
        if isinstance(data, bytes):
            path.write_bytes(data)
        elif name.endswith(".png"):
            Image.fromarray(data).save(path)
        else:
            np.save(path, data, allow_pickle=False)
        self.assets.add(name)
        return self.id + "/" + name

    def mask(self, frame, data, label="unknown"):
        """Persist a nonempty mask with its source frame."""
        if not data.any():
            raise ValueError("Mask is empty")
        ref = self.save(uuid4().hex + ".png", data.astype("uint8") * 255)
        self.masks[ref] = frame
        return {"id": uuid4().hex, "frame": frame, "mask": ref, "label": label}

    def ready(self, result):
        """Publish the completed job result."""
        self.info.update(result=result, status="ready")


class Pipeline:
    def __init__(
        self,
        root,
        models,
        physics: PhysicsEstimator,
        revision,
        max_frames,
        scene_analyzer: SceneAnalyzer | None = None,
        segmentation_mode: str = "auto",
    ):
        self.root = Path(root)
        self.models = models
        self.physics = physics
        self.revision = revision
        self.max_frames = max_frames
        self.scene_analyzer = scene_analyzer
        self.segmentation_mode = segmentation_mode
        self.jobs = {}

    def new(self):
        """Register a job under a unique session identifier."""
        j = Job(self.root, self.revision)
        self.jobs[j.id] = j
        return j

    def artifact(self, ref):
        """Resolve only published artifacts of known jobs."""
        if not re.fullmatch(r"[a-f0-9]{32}/[a-zA-Z0-9_-]+[.](png|npy|glb|json)", ref):
            raise ValueError("Invalid artifact reference")
        key, name = ref.split("/")
        if key not in self.jobs or name not in self.jobs[key].assets:
            raise ValueError("Unknown or expired artifact")
        return self.jobs[key].dir / name

    def image(self, ref):
        """Read a published RGB frame."""
        return rgb(self.artifact(ref).read_bytes())

    def read_mask(self, ref, frame):
        """Verify mask ownership before decoding it."""
        self.artifact(ref)
        owner = self.jobs[ref.split("/")[0]]
        if owner.masks.get(ref) != frame:
            raise ValueError("Mask belongs to a different frame")
        return self.image(ref)[:, :, 0] > 0

    def camera_bytes(self, ref, frame):
        """Only serve camera-space XYZ recorded for this exact frame."""
        path = self.artifact(ref)
        owner = self.jobs[ref.split("/")[0]]
        if owner.camera_frames.get(ref) != frame:
            raise ValueError("Camera point map does not belong to this frame")
        return path.read_bytes()

    def prepare(self, j, files, video, full):
        """Decode views, estimate geometry and optionally propose objects."""
        images = (
            list(video_frames(video, self.max_frames))
            if video
            else [rgb(data) for data in files]
        )
        j.frames = [j.save(f"frame{i}.png", im) for i, im in enumerate(images)]
        j.info["stage"] = "geometry"
        geometry = self.models.geometry(images)
        if len(geometry) != len(images):
            raise ValueError("Geometry must return one view per frame")
        geometry = [v if isinstance(v, View) else View(*v) for v in geometry]
        if len({v.units for v in geometry}) != 1 or geometry[0].units not in (
            "relative",
            "m",
        ):
            raise ValueError("Inconsistent or unsupported geometry units")
        views = [view[:3] for view in geometry]
        records = []
        for i, (world, cam, pose) in enumerate(views):
            if cam.shape != images[i].shape or world.shape != cam.shape:
                raise ValueError("Geometry grid mismatch")
            k = geometry[i].intrinsics
            if (
                pose.shape != (4, 4)
                or k.shape != (3, 3)
                or not np.isfinite(pose).all()
                or not np.isfinite(k).all()
            ):
                raise ValueError("Invalid camera pose or calibration")
            records.append(
                {
                    "frame": j.frames[i],
                    "camera": j.save(f"camera{i}.npy", cam),
                    "world": j.save(f"world{i}.npy", world),
                    "pose": pose.tolist(),
                    "intrinsics": geometry[i][3].tolist(),
                    "units": geometry[i].units,
                    "valid": j.save(
                        f"valid{i}.png",
                        geometry[i].valid.astype("uint8") * 255,
                    ),
                }
            )
        j.camera_frames = {record["camera"]: record["frame"] for record in records}
        if not full:
            j.ready({"views": records})
            return
        j.views = records
        object_cap = self.models.stages.get("objects")
        segment_cap = self.models.stages.get("segmentation")
        candidates = []
        if (
            self.segmentation_mode == "guided"
            and self.scene_analyzer is not None
            and segment_cap
            and segment_cap.accepts("text")
        ):
            j.info["stage"] = "segmentation"
            masks = []
            labels = []
            for im in images:
                phrases = self.scene_analyzer(im)
                frame_masks = []
                frame_labels = []
                for phrase in phrases:
                    for m in self.models.segment(im, [], None, None, text=phrase):
                        if any(
                            (m & other).sum() >= 0.8 * (m | other).sum()
                            for other in frame_masks
                        ):
                            continue
                        frame_masks.append(m)
                        frame_labels.append(phrase)
                masks.append(frame_masks)
                labels.append(frame_labels)
            for track in associate(views, masks):
                i, k = max(track, key=lambda pair: masks[pair[0]][pair[1]].sum())
                candidates.append(j.mask(j.frames[i], masks[i][k], label=labels[i][k]))
        elif segment_cap and "automatic" in segment_cap.outputs:
            j.info["stage"] = "segmentation"
            masks = [self.models.segment(im, [], None, None) for im in images]
            for track in associate(views, masks):
                i, k = max(track, key=lambda pair: masks[pair[0]][pair[1]].sum())
                candidates.append(j.mask(j.frames[i], masks[i][k]))
        elif object_cap and "mask" not in object_cap.required:
            candidates = [
                {"id": uuid4().hex, "frame": frame, "label": "unknown"}
                for frame in j.frames
            ]
        j.info.update(
            candidates=candidates,
            result={"frames": j.frames},
            status="awaiting_selection",
        )

    def finish(self, j, selection):
        """Reconstruct the approved objects and assemble a playable scene."""
        j.info["stage"] = "objects"
        views = [
            (
                np.load(self.artifact(v["world"])),
                np.load(self.artifact(v["camera"])),
                np.asarray(v["pose"]),
            )
            for v in j.views
        ]
        raw_items = []
        by_frame = {}
        for pos, item in enumerate(selection.objects):
            idx = j.frames.index(item.frame)
            mask = self.read_mask(item.mask, item.frame) if item.mask else None
            raw_items.append([item, idx, mask])
            if mask is not None:
                by_frame.setdefault(idx, []).append(pos)

        hygiene_logs = []
        for idx, positions in by_frame.items():
            if len(positions) < 2:
                continue
            cleaned, changes = clean_nested_masks(
                views[idx], [raw_items[p][2] for p in positions]
            )
            for p, clean_mask in zip(positions, cleaned):
                raw_items[p][2] = clean_mask
            for change in changes:
                hygiene_logs.append({"frame": idx, **change})

        instances = []
        for item, idx, mask in raw_items:
            mesh = self.models.object(self.image(item.frame), mask, views[idx][1])
            instances.append((item.id, item.label, idx, mask, mesh))
        j.info["stage"] = "assembly-and-physics"
        audit = {"mask_hygiene": hygiene_logs}
        j.scene = assemble(
            views,
            instances,
            j.save,
            self.physics,
            j.views[0]["units"],
            audit_out=audit,
        )
        audit_ref = j.save(
            "placement-audit.json", json.dumps(audit, indent=2).encode("utf8")
        )
        json.dumps(j.scene, allow_nan=False)
        j.ready({"manifest": f"/scenes/{j.id}/manifest", "audit": audit_ref})

    def segment(self, j, frame, points, box, prior, text=None):
        """Validate user prompts and publish masks on the source grid."""
        image = self.image(frame)
        h, w = image.shape[:2]
        if not isinstance(points, list) or any(
            not isinstance(p, list)
            or not all(type(v) in (int, float) for v in p)
            or len(p) != 3
            or not (0 <= p[0] < w and 0 <= p[1] < h and p[2] in (0, 1))
            for p in points
        ):
            raise ValueError("Invalid point coordinates or sign")
        if box is not None and not (
            isinstance(box, list)
            and all(type(v) in (int, float) for v in box)
            and len(box) == 4
            and 0 <= box[0] < box[2] <= w
            and 0 <= box[1] < box[3] <= h
        ):
            raise ValueError("Invalid box")
        prior_mask = self.read_mask(prior, frame) if prior else None
        if text is not None:
            masks = self.models.segment(image, points, box, prior_mask, text=text)
        else:
            masks = self.models.segment(image, points, box, prior_mask)
        if any(m.shape != image.shape[:2] for m in masks):
            raise ValueError("Segmentation returned a misaligned mask")
        label = text.strip() if isinstance(text, str) and text.strip() else "unknown"
        j.info["candidates"] = [j.mask(frame, m, label=label) for m in masks]
        j.ready({"frame": frame})

    def object(self, j, frame, mask, points):
        """Validate uploaded point maps and produce a camera-space mesh."""
        image = self.image(frame)
        # The standalone mesh endpoint has no assembly or review consumers.
        cap = self.models.stages["objects"]
        if mask is None and cap.accepts("mask"):
            segmenter = self.models.stages.get("segmentation")
            if segmenter and "automatic" in segmenter.outputs:
                j.info["stage"] = "segmentation"
                masks = self.models.segment(image, [], None, None)
                if len(masks) != 1:
                    raise ValueError(
                        "Supply an explicit mask for object reconstruction when detection is ambiguous"
                    )
                mask = masks[0]
        data = (
            np.load(BytesIO(points), allow_pickle=False) if points is not None else None
        )
        if (
            data is None
            and cap.accepts("camera_xyz")
            and "geometry" in self.models.stages
        ):
            j.info["stage"] = "geometry"
            data = self.models.geometry([image])[0][1]
        j.info["stage"] = "objects"
        if mask is not None and (mask.shape != image.shape[:2] or not mask.any()):
            raise ValueError("Expected nonempty mask on image grid")
        if data is not None:
            if (
                not isinstance(data, np.ndarray)
                or data.shape != image.shape
                or data.dtype.kind != "f"
            ):
                raise ValueError("Expected floating camera XYZ on image grid")
            selected = data[mask] if mask is not None else data
            if not np.isfinite(selected).all() or (selected[..., 2] <= 0).any():
                raise ValueError("Expected finite, positive-depth camera points")
        mesh = self.models.object(image, mask, data)
        j.ready(
            {
                "asset": j.save("object.glb", mesh),
                "space": "opencv-camera",
                "transform": np.eye(4).tolist(),
            }
        )
