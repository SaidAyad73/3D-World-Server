"""Fit a playable scene in the point maps' native, relative units."""

import logging
import re
from io import BytesIO

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

_LOG = logging.getLogger(__name__)


def _points(view, mask=None) -> np.ndarray:
    """Extract finite, positive-depth world XYZ points from a view, optionally filtered by a mask.

    Args:
        view: Sequence whose first three entries are ``(world, camera, pose)`` arrays.
        mask: Optional boolean array matching the ``H x W`` grid of the point maps.

    Returns:
        Array of shape ``(N, 3)`` containing valid world-space points.

    Raises:
        ValueError: If world and camera maps are not aligned ``H x W x 3`` grids or
            ``mask`` does not match their spatial shape.
    """
    world, camera, _ = view[:3]
    if world.ndim != 3 or world.shape[-1] != 3 or camera.shape != world.shape:
        raise ValueError("World and camera maps must share an H x W x 3 grid")
    valid = np.isfinite(world).all(-1) & np.isfinite(camera).all(-1) & (camera[..., 2] > 0)
    if mask is not None:
        if mask.shape != valid.shape:
            raise ValueError("Mask and point map must have matching dimensions")
        valid &= mask
    return world[valid]


def _sample(points: np.ndarray, count: int) -> np.ndarray:
    """Uniformly stride-sample at most ``count`` rows from ``points``.

    Args:
        points: Input array of points or normals along axis 0.
        count: Target maximum number of rows to retain.

    Returns:
        Subsampled slice of ``points``.
    """
    return points[:: max(1, (len(points) + count - 1) // count)]


def _span(points: np.ndarray) -> float:
    """Compute the Euclidean diagonal between the 2nd and 98th percentile corners.

    Args:
        points: Array of shape ``(N, 3)``.

    Returns:
        Robust spatial span as a float.
    """
    lo, hi = np.percentile(points, [2, 98], axis=0)
    return float(np.linalg.norm(hi - lo))


def _overlap(first, second) -> float:
    """Compute symmetric nearest-neighbor overlap ratio between two sampled point clouds.

    Args:
        first: Tuple of ``(points, cKDTree, span)`` for the first instance.
        second: Tuple of ``(points, cKDTree, span)`` for the second instance.

    Returns:
        Minimum directional fraction of points within 7% of the smaller span, or
        ``0.0`` when scale ratios exceed 2x or bounding boxes do not intersect.
    """
    a, ta, sa = first
    b, tb, sb = second
    radius = min(sa, sb) * 0.07
    if radius <= 0 or max(sa, sb) > 2 * min(sa, sb):
        return 0.0
    if np.any(np.maximum(ta.mins, tb.mins) > np.minimum(ta.maxes, tb.maxes) + radius):
        return 0.0
    return float(min(np.mean(ta.query(b)[0] < radius), np.mean(tb.query(a)[0] < radius)))


def associate(views, masks) -> list[list[tuple[int, int]]]:
    """Greedily pair instances across views, at most once per frame per track.

    Args:
        views: Per-frame view tuples containing world, camera, and pose arrays.
        masks: Per-frame sequences of boolean instance masks aligned with ``views``.

    Returns:
        List of tracks, each a list of ``(frame_index, mask_index)`` pairs.
    """
    tracks, last = [], []
    for frame, (view, frame_masks) in enumerate(zip(views, masks, strict=True)):
        samples, pairs = [], []
        for idx, mask in enumerate(frame_masks):
            pts = _sample(_points(view, mask), 1024)
            sample = (pts, cKDTree(pts), _span(pts)) if len(pts) else None
            samples.append(sample)
            if sample is not None:
                for track, prev in enumerate(last):
                    if prev is not None and (score := _overlap(prev, sample)) >= 0.45:
                        pairs.append((score, track, idx))
        used, matched = set(), set()
        for _, track, idx in sorted(pairs, reverse=True):
            if track not in used and idx not in matched:
                tracks[track].append((frame, idx))
                last[track] = samples[idx]
                used.add(track)
                matched.add(idx)
        for idx, sample in enumerate(samples):
            if idx not in matched:
                tracks.append([(frame, idx)])
                last.append(sample)
    return tracks


def clean_nested_masks(view, masks):
    """Subtract closer foreground masks from background support masks using VGGT depth.

    Args:
        view: View tuple whose camera XYZ map provides pixel depths.
        masks: Sequence of boolean instance masks for a single frame.

    Returns:
        Tuple of ``(cleaned_masks, changes)``, where ``cleaned_masks`` contains
        the updated boolean masks and ``changes`` lists dicts describing each
        foreground subtraction applied.
    """
    _, camera, _ = view[:3]
    valid = np.isfinite(camera).all(-1) & (camera[..., 2] > 0)
    depth = camera[..., 2]
    cleaned = [np.asarray(m, dtype=bool).copy() for m in masks]
    orig_areas = [int(m.sum()) for m in cleaned]
    order = sorted(range(len(cleaned)), key=orig_areas.__getitem__)
    changes = []

    for pos, fg_idx in enumerate(order):
        fg = cleaned[fg_idx]
        if (fg_area := int(fg.sum())) < 16:
            continue
        eroded = ndimage.binary_erosion(fg, iterations=2)
        fg_sample = (eroded if eroded.any() else fg) & valid
        if fg_sample.sum() < 8:
            continue
        fg_depth = float(np.median(depth[fg_sample]))
        fg_dilated = ndimage.binary_dilation(fg, iterations=1)
        ring = ndimage.binary_dilation(fg, iterations=12) & ~fg

        for bg_idx in order[pos + 1 :]:
            bg = cleaned[bg_idx]
            bg_area = int(bg.sum())
            if bg_area <= 0 or fg_area >= 0.70 * bg_area or float((fg & bg).sum()) / fg_area < 0.80:
                continue
            ring_sample = bg & ring & valid
            if ring_sample.sum() < 16:
                ring_sample = (bg & ~fg) & valid
            if ring_sample.sum() < 8:
                continue
            bg_depth = float(np.median(depth[ring_sample]))
            if fg_depth <= bg_depth * 1.02:
                cand = bg & ~fg_dilated
                if int(cand.sum()) >= max(64, int(0.25 * orig_areas[bg_idx])) and (rem := bg_area - int(cand.sum())) > 0:
                    cleaned[bg_idx] = cand
                    changes.append({
                        "foreground_index": fg_idx, "background_index": bg_idx, "removed_pixels": rem,
                        "depth_fg": round(fg_depth, 4), "depth_bg": round(bg_depth, 4),
                    })
    return cleaned, changes


def _basis(views) -> np.ndarray:
    """Compute an orthonormal (right, up, forward) basis aligned with camera poses and horizontal surfaces.

    Args:
        views: Non-empty sequence of view tuples with ``(world, camera, pose)``.

    Returns:
        Array of shape ``(3, 3)`` whose rows are right, up, and forward unit vectors.

    Raises:
        ValueError: If camera poses do not define a finite up vector or the first
            view looks straight up or down.
    """
    up = -np.mean([pose[:3, 1] for _, _, pose in (v[:3] for v in views)], axis=0)
    if not np.isfinite(up).all() or np.linalg.norm(up) < 1e-6:
        raise ValueError("Camera poses do not define a consistent up direction")
    up /= np.linalg.norm(up)
    votes = []
    for view in views:
        xyz, camera, _ = view[:3]
        valid = np.isfinite(xyz).all(-1) & (camera[..., 2] > 0)
        corners = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
        origin = xyz[:-1, :-1][corners]
        normals = _sample(np.cross(xyz[:-1, 1:][corners] - origin, xyz[1:, :-1][corners] - origin), 8192)
        length = np.linalg.norm(normals, axis=1)
        normals = normals[length > 0] / length[length > 0, None]
        dot = normals @ up
        horiz = np.abs(dot) > 0.82
        votes.extend(normals[horiz] * np.sign(dot[horiz, None]))
    if len(votes) >= 32:
        up = np.median(votes, axis=0)
        up /= np.linalg.norm(up)
    right = np.cross(views[0][2][:3, 2], up)
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("First view looks straight up or down; use a forward-facing view")
    right /= np.linalg.norm(right)
    return np.stack((right, up, np.cross(right, up)))


def _to_trimesh(scene_or_mesh) -> trimesh.Trimesh:
    """Convert a trimesh ``Scene`` to a single ``Trimesh`` or return it unchanged.

    Args:
        scene_or_mesh: ``trimesh.Trimesh`` or ``trimesh.Scene`` instance.

    Returns:
        Single ``trimesh.Trimesh`` geometry.
    """
    return scene_or_mesh if isinstance(scene_or_mesh, trimesh.Trimesh) else scene_or_mesh.to_geometry()


def _obb_extents(mesh_or_scene, fallback_size) -> np.ndarray:
    """Compute sorted oriented bounding-box extents, falling back to axis-aligned size.

    Args:
        mesh_or_scene: ``trimesh.Trimesh`` or ``trimesh.Scene`` geometry.
        fallback_size: Axis-aligned extents used when OBB computation fails or is degenerate.

    Returns:
        Three positive extents sorted in descending order.
    """
    try:
        geom = _to_trimesh(mesh_or_scene)
        if len(geom.vertices) >= 4:
            ext = np.asarray(geom.bounding_box_oriented.extents, dtype=float)
            if np.isfinite(ext).all() and (ext > 1e-6).all():
                return np.sort(ext)[::-1]
    except Exception:
        pass
    return np.sort(np.asarray(fallback_size, dtype=float))[::-1]


def _place(view, mask, glb, basis, key):
    """Load an object GLB, transform it into the scene basis, and return its centered mesh, center, and extents.

    Args:
        view: Source camera view tuple.
        mask: Optional boolean mask used to check coverage against predicted depth points.
        glb: Raw GLB bytes exported by the object reconstructor.
        basis: Orthonormal scene basis matrix of shape ``(3, 3)``.
        key: Object identifier used in error and warning messages.

    Returns:
        Tuple of ``(centered_scene, center, size)``.

    Raises:
        ValueError: If insufficient depth lies under the mask or the mesh bounds are
            empty, non-finite, or degenerate.
    """
    points = _sample(_points(view, mask), 4096) @ basis.T
    if len(points) < 3 or _span(points) <= 0:
        raise ValueError(f"{key}: insufficient depth under the selected mask")
    mesh = trimesh.load_scene(BytesIO(glb), file_type="glb")
    tf = np.eye(4)
    tf[:3, :3] = basis
    mesh.apply_transform(tf @ view[2])
    if mesh.is_empty or not np.isfinite(mesh.bounds).all() or np.any(mesh.extents <= 0):
        raise ValueError(f"{key}: expected finite, non-degenerate mesh bounds")
    size, center = mesh.extents, mesh.bounds.mean(0)
    if (cov := np.mean((np.abs(points - center) <= size / 2 + size.max() * 0.12).all(1))) < 0.6:
        _LOG.warning("%s: predicted pose covers %.1f%% of masked points; preserving the model transform", key, cov * 100)
    mesh.apply_translation(-center)
    return mesh, center, size


def _ray_mesh_hits(geom: trimesh.Trimesh, origins: np.ndarray, dirs: np.ndarray, multiple_hits: bool = False):
    """Intersect rays with a triangle mesh using slab culling and Moller-Trumbore intersection.

    Args:
        geom: Triangle mesh to intersect.
        origins: Ray origin coordinates of shape ``(R, 3)``.
        dirs: Ray direction vectors of shape ``(R, 3)``.
        multiple_hits: When ``True``, return all unique positive-distance intersections
            per ray instead of only the closest hit.

    Returns:
        Tuple of ``(locations, ray_indices)`` with shapes ``(H, 3)`` and ``(H,)``.
    """
    if not len(origins) or not len(geom.faces):
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=int)
    tris = np.asarray(geom.triangles, dtype=np.float64)
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    tri_lo, tri_hi = tris.min(axis=1) - 1e-6, tris.max(axis=1) + 1e-6
    g_lo, g_hi = geom.bounds[0] - 1e-6, geom.bounds[1] + 1e-6
    orig, d = np.asarray(origins, dtype=np.float64), np.asarray(dirs, dtype=np.float64)
    inv_d = np.where(np.abs(d) > 1e-12, 1.0 / np.where(np.abs(d) > 1e-12, d, 1.0), 1e30)

    all_locs, all_rays = [], []
    for r_idx, (o, dr, id_r) in enumerate(zip(orig, d, inv_d)):
        t1, t2 = (g_lo - o) * id_r, (g_hi - o) * id_r
        if np.minimum(t1, t2).max() > np.maximum(t1, t2).min() or np.maximum(t1, t2).min() < 0:
            continue
        tx1, tx2 = (tri_lo - o) * id_r, (tri_hi - o) * id_r
        cand = np.maximum(tx1, tx2).min(axis=1) >= np.maximum(0.0, np.minimum(tx1, tx2).max(axis=1))
        if not cand.any():
            continue
        cv0, ce1, ce2 = v0[cand], e1[cand], e2[cand]
        h = np.cross(dr, ce2)
        a = np.einsum("ij,ij->i", ce1, h)
        np_mask = np.abs(a) > 1e-7
        if not np_mask.any():
            continue
        f = 1.0 / a[np_mask]
        s = o - cv0[np_mask]
        u = f * np.einsum("ij,ij->i", s, h[np_mask])
        v_u = (u >= -1e-6) & (u <= 1.0 + 1e-6)
        if not v_u.any():
            continue
        q = np.cross(s[v_u], ce1[np_mask][v_u])
        v = f[v_u] * (q @ dr)
        v_uv = (v >= -1e-6) & (u[v_u] + v <= 1.0 + 1e-6)
        if not v_uv.any():
            continue
        t = f[v_u][v_uv] * np.einsum("ij,ij->i", ce2[np_mask][v_u][v_uv], q[v_uv])
        t = t[t > 1e-6]
        if not len(t):
            continue
        if multiple_hits:
            ts = np.sort(t)
            th = ts[np.concatenate([[True], np.diff(ts) > 1e-5])]
            all_locs.append(o + th[:, None] * dr)
            all_rays.append(np.full(len(th), r_idx, dtype=int))
        else:
            all_locs.append((o + float(t.min()) * dr)[None])
            all_rays.append(np.array([r_idx], dtype=int))
    return (np.concatenate(all_locs), np.concatenate(all_rays)) if all_locs else (np.zeros((0, 3)), np.zeros(0, int))


def _masked_ray_depth_metrics(item, world_to_cam, geom):
    """Compare observed masked camera depths against predicted mesh ray-hit depths.

    Args:
        item: Assembled object record containing ``view`` and optional ``mask``.
        world_to_cam: 4x4 transform mapping scene world coordinates into camera space.
        geom: Object ``trimesh.Trimesh`` placed in scene world coordinates.

    Returns:
        Dictionary of ray recall, median depths, median error, MAD, and radial scale
        ratio ``radial_alpha``, or ``None`` when no mask or insufficient valid points exist.
    """
    if (mask := item["mask"]) is None:
        return None
    cam_xyz = item["view"][1]
    valid = np.isfinite(cam_xyz).all(-1) & (cam_xyz[..., 2] > 0)
    eroded = ndimage.binary_erosion(mask, iterations=1)
    cam_pts = cam_xyz[(eroded if eroded.any() else mask) & valid]
    if len(cam_pts) < 8:
        return None
    cam_pts = _sample(cam_pts, 96)
    norms = np.linalg.norm(cam_pts, axis=1, keepdims=True)
    good = norms[:, 0] > 1e-6
    cam_pts, dirs = cam_pts[good], cam_pts[good] / norms[good]
    if len(dirs) < 4:
        return None
    cam_geom = geom.copy()
    cam_geom.apply_transform(world_to_cam)
    locs, ray_idx = _ray_mesh_hits(cam_geom, np.zeros_like(dirs), dirs, multiple_hits=False)
    recall = float(len(ray_idx)) / len(dirs)
    if len(ray_idx) < 4:
        return {"ray_recall": round(recall, 4), "depth_obs_median": round(float(np.median(cam_pts[:, 2])), 4), "depth_pred_median": None, "radial_alpha": None}
    obs_z, pred_z = cam_pts[ray_idx, 2], locs[:, 2]
    pos = (pred_z > 1e-5) & (obs_z > 1e-5)
    if not pos.any():
        return None
    obs_z, pred_z = obs_z[pos], pred_z[pos]
    err = pred_z - obs_z
    return {
        "ray_recall": round(recall, 4), "depth_obs_median": round(float(np.median(obs_z)), 4),
        "depth_pred_median": round(float(np.median(pred_z)), 4), "depth_error_median": round(float(np.median(err)), 4),
        "depth_mad": round(float(np.median(np.abs(err - np.median(err)))), 4), "radial_alpha": round(float(np.median(obs_z / pred_z)), 4),
    }


def _mesh_contains_points(geom: trimesh.Trimesh, pts: np.ndarray) -> np.ndarray:
    """Test point containment using odd-even ray parity voting along all three axes.

    Args:
        geom: Closed or near-closed triangle mesh.
        pts: Query coordinates of shape ``(N, 3)``.

    Returns:
        Boolean array of shape ``(N,)`` where ``True`` means at least 2 of 3 axes
        report an odd intersection count.
    """
    if not len(pts):
        return np.zeros(0, dtype=bool)
    votes = np.zeros(len(pts), dtype=int)
    for axis in np.eye(3):
        _, ray_idx = _ray_mesh_hits(geom, pts, np.broadcast_to(axis, pts.shape), multiple_hits=True)
        votes += (np.bincount(ray_idx, minlength=len(pts)) % 2 == 1).astype(int)
    return votes >= 2


def _pair_penetration(geom_a: trimesh.Trimesh, geom_b: trimesh.Trimesh) -> dict | None:
    """Estimate mutual vertex containment and vertical AABB overlap between two meshes.

    Args:
        geom_a: First world-space triangle mesh.
        geom_b: Second world-space triangle mesh.

    Returns:
        Dictionary with ``a_in_b_fraction``, ``b_in_a_fraction``, and ``aabb_overlap_y``,
        or ``None`` if bounding boxes are disjoint or no sampled vertices penetrate.
    """
    lo, hi = np.maximum(geom_a.bounds[0], geom_b.bounds[0]), np.minimum(geom_a.bounds[1], geom_b.bounds[1])
    if np.any(lo >= hi):
        return None
    pts_a, pts_b = _sample(np.asarray(geom_a.vertices), 160), _sample(np.asarray(geom_b.vertices), 160)
    in_a = _mesh_contains_points(geom_b, pts_a[((pts_a >= geom_b.bounds[0]) & (pts_a <= geom_b.bounds[1])).all(1)])
    in_b = _mesh_contains_points(geom_a, pts_b[((pts_b >= geom_a.bounds[0]) & (pts_b <= geom_a.bounds[1])).all(1)])
    if not in_a.any() and not in_b.any():
        return None
    return {
        "a_in_b_fraction": round(float(in_a.sum()) / max(1, len(pts_a)), 4),
        "b_in_a_fraction": round(float(in_b.sum()) / max(1, len(pts_b)), 4),
        "aabb_overlap_y": round(float(hi[1] - lo[1]), 4),
    }


def _world_geom(item) -> trimesh.Trimesh:
    """Return a copy of an item's mesh translated to its current world-space center.

    Args:
        item: Assembled object record with ``mesh`` and ``center``.

    Returns:
        World-space ``trimesh.Trimesh`` copy.
    """
    g = _to_trimesh(item["mesh"]).copy()
    g.apply_translation(item["center"])
    return g


def _audit_items(items, basis, floor_shift: float = 0.0) -> dict:
    """Record per-object depth alignment, occlusion links, and pairwise mesh penetrations.

    Args:
        items: List of placed object records.
        basis: Orthonormal scene basis matrix of shape ``(3, 3)``.
        floor_shift: Vertical offset already subtracted from object centers.

    Returns:
        Dictionary with ``objects`` audit records and ``overlaps`` pair reports.
    """
    geoms = [_world_geom(it) for it in items]
    overlaps = [
        {"a": items[i]["id"], "b": items[j]["id"], **pen}
        for i in range(len(items))
        for j in range(i + 1, len(items))
        if (pen := _pair_penetration(geoms[i], geoms[j])) is not None
    ]
    pose_basis = np.eye(4)
    pose_basis[:3, :3] = basis
    records = []
    for idx, item in enumerate(items):
        c2w = pose_basis @ item["view"][2]
        c2w[1, 3] -= floor_shift
        depth_metrics = _masked_ray_depth_metrics(item, np.linalg.inv(c2w), geoms[idx])
        occluded_by = []
        if item["mask"] is not None:
            cam_pos = c2w[:3, 3].astype(float)
            valid = np.isfinite(item["view"][0]).all(-1) & (item["view"][1][..., 2] > 0) & item["mask"]
            w_pts = _sample(item["view"][0][valid] @ basis.T, 24)
            if len(w_pts):
                w_pts[:, 1] -= floor_shift
                dirs = w_pts - cam_pos
                dists = np.linalg.norm(dirs, axis=1)
                if (keep := dists > 1e-5).any():
                    dirs = dirs[keep] / dists[keep, None]
                    origins = np.broadcast_to(cam_pos, dirs.shape)
                    s_locs, s_idx = _ray_mesh_hits(geoms[idx], origins, dirs)
                    if len(s_idx):
                        s_d = np.linalg.norm(s_locs - cam_pos, axis=1)
                        for o_idx, o_geom in enumerate(geoms):
                            if o_idx != idx:
                                o_locs, h_idx = _ray_mesh_hits(o_geom, origins[s_idx], dirs[s_idx])
                                if len(h_idx) and np.mean(np.linalg.norm(o_locs - cam_pos, axis=1) < s_d[h_idx] - 1e-3) > 0.35:
                                    occluded_by.append(items[o_idx]["id"])
        records.append({
            "id": item["id"], "label": item["label"],
            "center": [round(float(v), 4) for v in item["center"]],
            "size": [round(float(v), 4) for v in item["size"]],
            "depth": depth_metrics, "occluded_by": occluded_by,
        })
    return {"objects": records, "overlaps": overlaps}


def _apply_radial_depth_alignment(items, basis) -> list:
    """Rescale objects radially from their camera origin when doing so improves masked depth error.

    Args:
        items: Placed object records updated in place when an adjustment is accepted.
        basis: Orthonormal scene basis matrix of shape ``(3, 3)``.

    Returns:
        List of dictionaries summarizing each accepted radial scale adjustment.
    """
    applied, pose_basis = [], np.eye(4)
    pose_basis[:3, :3] = basis
    for item in items:
        if item["mask"] is None:
            continue
        c2w = pose_basis @ item["view"][2]
        w2c = np.linalg.inv(c2w)
        before = _masked_ray_depth_metrics(item, w2c, _world_geom(item))
        if not before or (alpha := before.get("radial_alpha")) is None:
            continue
        if before["ray_recall"] < 0.25 or abs(alpha - 1.0) <= 0.10 or not (0.60 <= alpha <= 1.65):
            continue
        cam_origin = c2w[:3, 3]
        cand = item["mesh"].copy()
        cand.apply_translation(item["center"] - cam_origin)
        cand.apply_scale(alpha)
        cand.apply_translation(cam_origin)
        after = _masked_ray_depth_metrics(item, w2c, _to_trimesh(cand))
        if after and after.get("depth_error_median") is not None:
            if abs(after["depth_error_median"]) < 0.70 * abs(before["depth_error_median"]) and after["ray_recall"] >= before["ray_recall"] - 0.05:
                new_center, new_size = cand.bounds.mean(0), cand.extents
                cand.apply_translation(-new_center)
                item.update(mesh=cand, center=new_center, size=new_size)
                applied.append({"id": item["id"], "alpha": round(float(alpha), 4), "depth_error_before": before["depth_error_median"], "depth_error_after": after["depth_error_median"]})
    return applied


def _support_surface_y(support_geom: trimesh.Trimesh, t_lo: np.ndarray, t_hi: np.ndarray):
    """Estimate a supporting surface height below an object's XZ footprint via downward ray casting.

    Args:
        support_geom: Candidate supporting mesh in world space.
        t_lo: Minimum world-space corner of the supported object's AABB.
        t_hi: Maximum world-space corner of the supported object's AABB.

    Returns:
        Tuple of ``(support_y, hit_fraction)`` where ``support_y`` is the 80th-percentile
        hit height or ``None`` if fewer than 35% of rays hit below ``t_hi[1]``.
    """
    w, h, d = np.maximum(1e-5, t_hi - t_lo)
    gx, gz = np.meshgrid(np.linspace(t_lo[0] + 0.15 * w, t_hi[0] - 0.15 * w, 7), np.linspace(t_lo[2] + 0.15 * d, t_hi[2] - 0.15 * d, 7))
    start_y = max(float(t_hi[1]), float(support_geom.bounds[1][1])) + 0.1 * h + 1e-3
    origins = np.column_stack([gx.ravel(), np.full(gx.size, start_y), gz.ravel()])
    locs, ray_idx = _ray_mesh_hits(support_geom, origins, np.tile([0.0, -1.0, 0.0], (len(origins), 1)), multiple_hits=True)
    if not len(locs) or not (keep := locs[:, 1] <= t_hi[1]).any():
        return None, 0.0
    hit_frac = len(set(ray_idx[keep].tolist())) / len(origins)
    return (float(np.percentile(locs[keep, 1], 80)), hit_frac) if hit_frac >= 0.35 else (None, hit_frac)


def _resolve_contacts(items, scene_scale: float) -> list:
    """Settle objects onto supports or the floor and push apart laterally interpenetrating pairs.

    Args:
        items: Placed object records adjusted in place.
        scene_scale: Positive reference vertical scale used for clearance epsilons.

    Returns:
        List of dictionaries describing each applied support settle, floor settle,
        or lateral separation adjustment.
    """
    eps, adjustments = max(1e-4, 1e-3 * scene_scale), []
    bounds_of = lambda it: (it["center"] - it["size"] / 2, it["center"] + it["size"] / 2)
    xz_area = lambda it: float(it["size"][0] * it["size"][2])
    v_span = max([float(it["center"][1] + it["size"][1] / 2) for it in items] + [scene_scale])

    for _ in range(3):
        moved = False
        geoms = [_world_geom(it) for it in items]
        order = sorted(range(len(items)), key=lambda i: (float(items[i]["center"][1] - items[i]["size"][1] / 2), -xz_area(items[i])))
        for pos, i in enumerate(order):
            a = items[i]
            a_lo, a_hi = bounds_of(a)
            a_h, a_floor = float(a["size"][1]), float(a_lo[1]) <= 0.08 * v_span
            best_y = best_sup = None
            for j in order[:pos]:
                b = items[j]
                b_lo, b_hi = bounds_of(b)
                if a_hi[0] < b_lo[0] or a_lo[0] > b_hi[0] or a_hi[2] < b_lo[2] or a_lo[2] > b_hi[2]:
                    continue
                if b_lo[1] >= a_lo[1] and xz_area(b) <= 1.35 * xz_area(a):
                    continue
                y_sup, hit_frac = _support_surface_y(geoms[j], a_lo, a_hi)
                if y_sup is None or (a_floor and float(b_lo[1]) <= 0.08 * v_span and not (hit_frac >= 0.65 and xz_area(b) > 2.0 * xz_area(a))):
                    continue
                if best_y is None or y_sup > best_y:
                    best_y, best_sup = y_sup, b["id"]
            if best_y is not None:
                gap = float(a_lo[1]) - best_y
                dy = (-gap + eps) if ((gap < 0 and abs(gap) <= 0.90 * a_h) or (0 < gap <= 0.08 * a_h)) else 0.0
                if abs(dy) > 1e-5:
                    a["center"][1] += dy
                    geoms[i], moved = _world_geom(a), True
                    adjustments.append({"id": a["id"], "type": "support_settle", "support": best_sup, "dy": round(float(dy), 4)})
        if not moved:
            break

    for i, a in enumerate(items):
        a_lo, a_hi = bounds_of(a)
        under = any(
            j != i and (b_lo := bounds_of(items[j])[0])[1] < a_lo[1]
            and a_hi[0] >= b_lo[0] and a_lo[0] <= (b_hi := bounds_of(items[j])[1])[0]
            and a_hi[2] >= b_lo[2] and a_lo[2] <= b_hi[2]
            for j in range(len(items))
        )
        if not under and 1e-5 < abs(a_lo[1]) <= 0.08 * v_span:
            dy = -float(a_lo[1])
            a["center"][1] += dy
            adjustments.append({"id": a["id"], "type": "floor_settle", "dy": round(dy, 4)})

    geoms = [_world_geom(it) for it in items]
    for _ in range(2):
        separated = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                (a_lo, a_hi), (b_lo, b_hi) = bounds_of(a), bounds_of(b)
                if min(a_hi[1], b_hi[1]) - max(a_lo[1], b_lo[1]) <= 0.35 * min(a["size"][1], b["size"][1]):
                    continue
                pen = _pair_penetration(geoms[i], geoms[j])
                if not pen or max(pen["a_in_b_fraction"], pen["b_in_a_fraction"]) < 0.02:
                    continue
                dxz = a["center"][[0, 2]] - b["center"][[0, 2]]
                if (dist := float(np.linalg.norm(dxz))) < 1e-6:
                    continue
                ox, oz = min(a_hi[0], b_hi[0]) - max(a_lo[0], b_lo[0]), min(a_hi[2], b_hi[2]) - max(a_lo[2], b_lo[2])
                step = min(max(0.0, min(ox, oz) * 0.5), 0.25 * min(a["size"][0], a["size"][2], b["size"][0], b["size"][2]))
                if step <= 1e-5:
                    continue
                wa = xz_area(b) / (xz_area(a) + xz_area(b))
                u = (dxz / dist) * step
                a["center"][[0, 2]] += u * wa
                b["center"][[0, 2]] -= u * (1.0 - wa)
                geoms[i], geoms[j], separated = _world_geom(a), _world_geom(b), True
                adjustments.append({"pair": [a["id"], b["id"]], "type": "lateral_separate", "push": round(float(step), 4)})
        if not separated:
            break
    return adjustments


def _body(key: str, label: str, center: np.ndarray, size: np.ndarray, color: str, physics: dict) -> dict:
    """Build a serialized scene manifest body dictionary with identity rotation."""
    return {"id": key, "label": label, "position": center.tolist(), "size": size.tolist(), "rotation": [0, 0, 0, 1], "color": color, "physics": physics}


def _ground(low: np.ndarray, high: np.ndarray, height: float) -> dict:
    """Create the fixed ground slab body spanning the scene XZ bounds."""
    t, mid, sz = height * 0.025, (low + high) / 2, high - low
    return _body("shell-floor", "Ground", np.array([mid[0], -t / 2, mid[1]]), np.array([sz[0], t, sz[1]]), "#b89979", {"rigid_body": {"body_type": "fixed"}})


def assemble(views, instances, write, physics, units: str = "relative", audit_out: dict | None = None) -> dict:
    """Write local meshes and return an open scene with a clear spawn near camera one.

    Args:
        views: Non-empty sequence of view tuples with ``(world, camera, pose)``.
        instances: Sequence of ``(id, label, view_index, mask, glb_bytes)`` tuples.
        write: Callable ``(filename, bytes)`` used to persist each exported object GLB.
        physics: Callable ``(label, size, units=...) -> dict`` returning component physics.
        units: Length unit label stored in the manifest (``"relative"`` or ``"m"``).
        audit_out: Optional dictionary populated in place with pre/post placement audits
            and applied radial/contact adjustments.

    Returns:
        Version-2 scene manifest dictionary containing ``units``, ``spawn``, and ``objects``.

    Raises:
        ValueError: If no views are supplied, depth/camera positions are invalid, an
            object ID is duplicated or invalid, or no unobstructed spawn point exists.
    """
    if not views:
        raise ValueError("At least one view is required")
    samples = [_sample(_points(v), 16384) for v in views]
    basis = _basis(views)
    points = np.concatenate(samples) @ basis.T
    if len(points) < 3 or _span(points) <= 0:
        raise ValueError("Cannot estimate scene bounds from the available depth")
    cameras = np.stack([pose[:3, 3] for _, _, pose in (v[:3] for v in views)]) @ basis.T
    if not np.isfinite(cameras).all():
        raise ValueError("Invalid camera positions")
    lower, upper = np.percentile(points, [1, 99], axis=0)
    floor = float(lower[1])
    low = np.minimum(lower[[0, 2]], cameras[:, [0, 2]].min(0))
    high = np.maximum(upper[[0, 2]], cameras[:, [0, 2]].max(0))

    items, seen = [], set()
    for key, label, index, mask, glb in instances:
        if key in seen or key.startswith("shell-") or not re.fullmatch(r"[\w-]+", key):
            raise ValueError(f"Duplicate or invalid object ID: {key}")
        seen.add(key)
        mesh, center, size = _place(views[index], mask, glb, basis, key)
        items.append({"id": key, "label": label, "view_index": index, "view": views[index], "mask": mask, "mesh": mesh, "center": center, "size": size})

    raw_audit = _audit_items(items, basis) if items else {"objects": [], "overlaps": []}
    radial_fixes = _apply_radial_depth_alignment(items, basis) if items else []
    for it in items:
        floor = min(floor, float(it["center"][1] - it["size"][1] / 2))
    for it in items:
        it["center"][1] -= floor

    scene_scale = max(float(upper[1] - floor), float(_span(points) * 0.25), 1e-4)
    contact_fixes = _resolve_contacts(items, scene_scale) if items else []
    post_audit = _audit_items(items, basis, floor_shift=floor) if items else {"objects": [], "overlaps": []}
    if audit_out is not None:
        audit_out.update({"floor_offset": round(float(floor), 5), "before": raw_audit, "radial_depth_adjustments": radial_fixes, "contact_adjustments": contact_fixes, "after": post_audit})

    if items:
        obj_top = max(float(it["center"][1] + it["size"][1] / 2) for it in items)
        height = max(obj_top, min(max(max(0.0, float(cameras[0, 1] - floor)) * 1.8, obj_top), float((high - low).max() / 3)))
    else:
        height = float(max(upper[1] - floor, (high - low).max() / 3))

    objects, footprint_pts = [], []
    for it in items:
        center, size = it["center"], it["size"]
        height = max(height, float(center[1] + size[1] / 2))
        corner, half = center[[0, 2]], size[[0, 2]] / 2
        low, high = np.minimum(low, corner - half), np.maximum(high, corner + half)

        geom = _to_trimesh(it["mesh"])
        low_verts = (_sample(np.asarray(geom.vertices), 512) + center)
        low_verts = low_verts[low_verts[:, 1] <= height * 1.1]
        footprint_pts.append(low_verts[:, [0, 2]] if len(low_verts) else np.array([corner]))

        body = _body(it["id"], it["label"], center, size, "#dad4c8", physics(it["label"], _obb_extents(it["mesh"], size).tolist(), units=units))
        if units == "m" and isinstance(geom, trimesh.Trimesh) and geom.is_volume and len(geom.split(only_watertight=False)) == 1 and np.isfinite(geom.volume) and geom.volume > 0:
            body["volume_m3"] = float(geom.volume)
        body["asset"] = f"{it['id']}.glb"
        write(body["asset"], it["mesh"].export(file_type="glb"))
        objects.append(body)

    low -= height * 0.25
    high += height * 0.25
    margin = height * 0.12
    candidates = np.array(np.meshgrid(*np.linspace(low + margin, high - margin, 21).T)).reshape(2, -1).T
    if footprint_pts:
        candidates = candidates[cKDTree(np.concatenate(footprint_pts, axis=0)).query(candidates)[0] > margin]
    if not len(candidates):
        raise ValueError("No unobstructed avatar spawn location")
    spawn = np.insert(candidates[np.linalg.norm(candidates - cameras[0, [0, 2]], axis=1).argmin()], 1, 0)
    return {"version": 2, "units": units, "spawn": spawn.tolist(), "objects": [_ground(low, high, height), *objects]}
