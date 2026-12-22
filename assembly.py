"""Fit a playable scene in the point maps' native, relative units."""

import re
from io import BytesIO

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _points(view, mask=None):
    """Select finite, visible world points on the source image grid."""
    world, camera, _ = view
    if world.ndim != 3 or world.shape[-1] != 3 or camera.shape != world.shape:
        raise ValueError("World and camera maps must share an H x W x 3 grid")
    valid = (
        np.isfinite(world).all(-1) & np.isfinite(camera).all(-1) & (camera[..., 2] > 0)
    )
    if mask is not None:
        if mask.shape != valid.shape:
            raise ValueError("Mask and point map must have matching dimensions")
        valid &= mask
    return world[valid]


def _sample(points, count):
    """Select at most count points deterministically, independent of scene scale."""
    return points[:: max(1, (len(points) + count - 1) // count)]


def _span(points):
    """Measure the bounding diagonal after trimming depth outliers."""
    lo, hi = np.percentile(points, [2, 98], axis=0)
    return np.linalg.norm(hi - lo)


def _overlap(first, second):
    """Require reciprocal surface coverage to avoid merging a part with a whole."""
    a, ta, sa = first
    b, tb, sb = second
    radius = min(sa, sb) * 0.07
    if radius <= 0 or max(sa, sb) > 2 * min(sa, sb):
        return 0
    if np.any(np.maximum(ta.mins, tb.mins) > np.minimum(ta.maxes, tb.maxes) + radius):
        return 0
    return min(np.mean(ta.query(b)[0] < radius), np.mean(tb.query(a)[0] < radius))


def associate(views, masks) -> list[list[tuple[int, int]]]:
    """Greedily pair instances across views, at most once per frame per track."""
    tracks = []
    last = []
    for frame, (view, frame_masks) in enumerate(zip(views, masks, strict=True)):
        samples = []
        pairs = []
        for index, mask in enumerate(frame_masks):
            points = _sample(_points(view, mask), 1024)
            sample = (points, cKDTree(points), _span(points)) if len(points) else None
            samples.append(sample)
            if sample is not None:
                for track, previous in enumerate(last):
                    if previous is not None:
                        score = _overlap(previous, sample)
                        if score >= 0.45:
                            pairs.append((score, track, index))
        used, matched = set(), set()
        for _, track, index in sorted(pairs, reverse=True):
            if track in used or index in matched:
                continue
            tracks[track].append((frame, index))
            last[track] = samples[index]
            used.add(track)
            matched.add(index)
        for index, sample in enumerate(samples):
            if index not in matched:
                tracks.append([(frame, index)])
                last.append(sample)
    return tracks


def _basis(views):
    """Level the scene with horizontal surfaces visible to upright cameras."""
    up = -np.mean([pose[:3, 1] for _, _, pose in views], axis=0)
    if not np.isfinite(up).all() or np.linalg.norm(up) < 1e-6:
        raise ValueError("Camera poses do not define a consistent up direction")
    up /= np.linalg.norm(up)
    votes = []
    for xyz, camera, _ in views:
        valid = np.isfinite(xyz).all(-1) & (camera[..., 2] > 0)
        corners = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
        origin = xyz[:-1, :-1][corners]
        normals = np.cross(
            xyz[:-1, 1:][corners] - origin, xyz[1:, :-1][corners] - origin
        )
        normals = _sample(normals, 8192)
        length = np.linalg.norm(normals, axis=1)
        normals = normals[length > 0] / length[length > 0, None]
        dot = normals @ up
        horizontal = np.abs(dot) > 0.8
        votes.extend(normals[horizontal] * np.sign(dot[horizontal, None]))
    if votes:
        up = np.median(votes, axis=0)
        up /= np.linalg.norm(up)
    right = np.cross(views[0][2][:3, 2], up)
    if np.linalg.norm(right) < 1e-6:
        raise ValueError(
            "First view looks straight up or down; use a forward-facing view"
        )
    right /= np.linalg.norm(right)
    return np.stack((right, up, np.cross(right, up)))


def _place(view, mask, glb, basis, key):
    """Fit a camera-space mesh to its observed surface and return local geometry."""
    points = _sample(_points(view, mask), 4096) @ basis.T
    if len(points) < 3 or _span(points) <= 0:
        raise ValueError(f"{key}: insufficient depth under the selected mask")
    mesh = trimesh.load_scene(BytesIO(glb), file_type="glb")
    transform = np.eye(4)
    transform[:3, :3] = basis
    mesh.apply_transform(transform @ view[2])
    if mesh.is_empty or not np.isfinite(mesh.bounds).all() or np.any(mesh.extents <= 0):
        raise ValueError(f"{key}: expected finite, non-degenerate mesh bounds")

    # Retain the predicted pose when observed surface points agree with it.
    # Otherwise align the dominant visible dimension and center, preserving aspect.
    lo, hi = np.percentile(points, [2, 98], axis=0)
    size = mesh.extents
    center = mesh.bounds.mean(0)
    ratio = np.max(hi - lo) / np.max(size)
    outside = np.abs(points - center) - size / 2
    if ratio > 1.3 or ratio < 0.5 or np.mean(outside.max(1) > size.max() * 0.1) > 0.3:
        mesh.apply_translation(-center)
        mesh.apply_scale(ratio)
        mesh.apply_translation((lo + hi) / 2)
        size = mesh.extents
        center = mesh.bounds.mean(0)
    if np.mean((np.abs(points - center) <= size / 2 + size.max() * 0.12).all(1)) < 0.6:
        raise ValueError(
            f"{key}: object does not fit observed points; check mask and pose"
        )
    mesh.apply_translation(-center)
    return mesh, center, size


def _body(key, label, center, size, color, physics):
    """Describe an axis-aligned collider and its visual properties."""
    return {
        "id": key,
        "label": label,
        "position": center.tolist(),
        "size": size.tolist(),
        "rotation": [0, 0, 0, 1],
        "color": color,
        "physics": physics,
    }


def _ground(low, high, height):
    """Provide a flat support for gameplay without inferring unseen boundaries."""
    thickness = height * 0.025
    middle = (low + high) / 2
    size = high - low
    fixed = {"rigid_body": {"body_type": "fixed"}}
    floor = np.array([middle[0], -thickness / 2, middle[1]])
    floor_size = np.array([size[0], thickness, size[1]])
    return _body("shell-floor", "Ground", floor, floor_size, "#b89979", fixed)


def assemble(views, instances, write, physics, units="relative") -> dict:
    """Write local meshes and return an open scene with a clear spawn near camera one."""
    if not views:
        raise ValueError("At least one view is required")
    samples = [_sample(_points(view), 16384) for view in views]
    basis = _basis(views)
    points = np.concatenate(samples) @ basis.T
    if len(points) < 3 or _span(points) <= 0:
        raise ValueError("Cannot estimate scene bounds from the available depth")
    cameras = np.stack([pose[:3, 3] for _, _, pose in views]) @ basis.T
    if not np.isfinite(cameras).all():
        raise ValueError("Invalid camera positions")
    lower, upper = np.percentile(points, [1, 99], axis=0)
    floor = lower[1]
    low = np.minimum(lower[[0, 2]], cameras[:, [0, 2]].min(0))
    high = np.maximum(upper[[0, 2]], cameras[:, [0, 2]].max(0))
    height = max(upper[1] - floor, (high - low).max() / 3)
    objects = []
    occupied = []
    seen = set()
    for key, label, index, mask, glb in instances:
        if key in seen or key.startswith("shell-") or not re.fullmatch(r"[\w-]+", key):
            raise ValueError(f"Duplicate or invalid object ID: {key}")
        seen.add(key)
        mesh, center, size = _place(views[index], mask, glb, basis, key)
        center[1] = max(size[1] / 2, center[1] - floor)
        height = max(height, center[1] + size[1] / 2)
        corner = center[[0, 2]]
        half = size[[0, 2]] / 2
        low, high = np.minimum(low, corner - half), np.maximum(high, corner + half)
        occupied.append((corner, half))
        body = _body(
            key,
            label,
            center,
            size,
            "#dad4c8",
            physics(label, size.tolist(), units=units),
        )
        if units == "m":
            solid = mesh.to_geometry()
            if (
                isinstance(solid, trimesh.Trimesh)
                and solid.is_volume
                and len(solid.split(only_watertight=False)) == 1
                and np.isfinite(solid.volume)
                and solid.volume > 0
            ):
                body["volume_m3"] = float(solid.volume)
        body["asset"] = f"{key}.glb"
        write(body["asset"], mesh.export(file_type="glb"))
        objects.append(body)

    low -= height * 0.25
    high += height * 0.25
    margin = height * 0.12
    grid = np.linspace(low + margin, high - margin, 21)
    candidates = np.array(np.meshgrid(*grid.T)).reshape(2, -1).T
    for corner, half in occupied:
        candidates = candidates[(np.abs(candidates - corner) > half + margin).any(1)]
    if not len(candidates):
        raise ValueError("No unobstructed avatar spawn location")
    distance = np.linalg.norm(candidates - cameras[0, [0, 2]], axis=1)
    spawn = np.insert(candidates[distance.argmin()], 1, 0)
    return {
        "version": 2,
        "units": units,
        "spawn": spawn.tolist(),
        "objects": [_ground(low, high, height), *objects],
    }
