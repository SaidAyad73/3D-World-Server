"""Fit a playable scene in the point maps' native, relative units."""

import logging
import re
from io import BytesIO

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

_LOG = logging.getLogger(__name__)


def _points(view, mask=None):
    """Select finite, visible world points on the source image grid."""
    world, camera, _ = view[:3]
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


def clean_nested_masks(view, masks):
    """Subtract closer foreground masks from background support masks using VGGT depth."""
    _, camera, _ = view[:3]
    valid = np.isfinite(camera).all(-1) & (camera[..., 2] > 0)
    depth = camera[..., 2]
    cleaned = [np.asarray(m, dtype=bool).copy() for m in masks]
    orig_areas = [int(m.sum()) for m in cleaned]
    order = sorted(range(len(cleaned)), key=lambda i: orig_areas[i])
    changes = []

    for pos, fg_idx in enumerate(order):
        fg = cleaned[fg_idx]
        fg_area = int(fg.sum())
        if fg_area < 16:
            continue
        eroded = ndimage.binary_erosion(fg, iterations=2)
        fg_sample = (eroded if eroded.any() else fg) & valid
        if fg_sample.sum() < 8:
            continue
        fg_depth = float(np.median(depth[fg_sample]))
        fg_dilated = ndimage.binary_dilation(fg, iterations=1)
        ring_zone = ndimage.binary_dilation(fg, iterations=12) & ~fg

        for bg_idx in order[pos + 1 :]:
            bg = cleaned[bg_idx]
            bg_area = int(bg.sum())
            if bg_area <= 0 or fg_area >= 0.70 * bg_area:
                continue
            containment = float((fg & bg).sum()) / fg_area
            if containment < 0.80:
                continue
            ring_sample = bg & ring_zone & valid
            if ring_sample.sum() < 16:
                ring_sample = (bg & ~fg) & valid
            if ring_sample.sum() < 8:
                continue
            bg_depth = float(np.median(depth[ring_sample]))
            if fg_depth <= bg_depth * 1.02:
                candidate = bg & ~fg_dilated
                min_keep = max(64, int(0.25 * orig_areas[bg_idx]))
                if int(candidate.sum()) >= min_keep:
                    removed = bg_area - int(candidate.sum())
                    if removed > 0:
                        cleaned[bg_idx] = candidate
                        changes.append(
                            {
                                "foreground_index": fg_idx,
                                "background_index": bg_idx,
                                "removed_pixels": removed,
                                "depth_fg": round(fg_depth, 4),
                                "depth_bg": round(bg_depth, 4),
                            }
                        )
    return cleaned, changes


def _basis(views):
    """Level the scene with horizontal surfaces visible to upright cameras."""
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
        normals = np.cross(
            xyz[:-1, 1:][corners] - origin, xyz[1:, :-1][corners] - origin
        )
        normals = _sample(normals, 8192)
        length = np.linalg.norm(normals, axis=1)
        normals = normals[length > 0] / length[length > 0, None]
        dot = normals @ up
        horizontal = np.abs(dot) > 0.82
        votes.extend(normals[horizontal] * np.sign(dot[horizontal, None]))
    if len(votes) >= 32:
        up = np.median(votes, axis=0)
        up /= np.linalg.norm(up)
    right = np.cross(views[0][2][:3, 2], up)
    if np.linalg.norm(right) < 1e-6:
        raise ValueError(
            "First view looks straight up or down; use a forward-facing view"
        )
    right /= np.linalg.norm(right)
    return np.stack((right, up, np.cross(right, up)))


def _scene_to_trimesh(scene_or_mesh) -> trimesh.Trimesh:
    """Flatten a loaded GLB Scene or Trimesh into one geometry for ray/overlap checks."""
    if isinstance(scene_or_mesh, trimesh.Trimesh):
        return scene_or_mesh
    return scene_or_mesh.to_geometry()


def _obb_extents(mesh_or_scene, fallback_size):
    """Return oriented bounding box extents, falling back cleanly on degenerate geometry."""
    try:
        geom = _scene_to_trimesh(mesh_or_scene)
        if len(geom.vertices) >= 4:
            extents = np.asarray(geom.bounding_box_oriented.extents, dtype=float)
            if np.isfinite(extents).all() and (extents > 1e-6).all():
                return np.sort(extents)[::-1]
    except Exception:
        pass
    return np.sort(np.asarray(fallback_size, dtype=float))[::-1]


def _place(view, mask, glb, basis, key):
    """Transform the predicted camera-space mesh once and keep its pose and scale."""
    points = _sample(_points(view, mask), 4096) @ basis.T
    if len(points) < 3 or _span(points) <= 0:
        raise ValueError(f"{key}: insufficient depth under the selected mask")
    mesh = trimesh.load_scene(BytesIO(glb), file_type="glb")
    transform = np.eye(4)
    transform[:3, :3] = basis
    mesh.apply_transform(transform @ view[2])
    if mesh.is_empty or not np.isfinite(mesh.bounds).all() or np.any(mesh.extents <= 0):
        raise ValueError(f"{key}: expected finite, non-degenerate mesh bounds")

    size = mesh.extents
    center = mesh.bounds.mean(0)
    coverage = np.mean((np.abs(points - center) <= size / 2 + size.max() * 0.12).all(1))
    if coverage < 0.6:
        _LOG.warning(
            "%s: predicted pose covers %.1f%% of masked points; preserving the model transform",
            key,
            coverage * 100,
        )

    # Rebase the exported asset for the collider. The manifest restores this center.
    mesh.apply_translation(-center)
    return mesh, center, size


def _ray_mesh_hits(
    geom: trimesh.Trimesh,
    origins: np.ndarray,
    dirs: np.ndarray,
    multiple_hits: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Moller-Trumbore ray-triangle intersections without requiring rtree."""
    if not len(origins) or not len(geom.faces):
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=int)
    tris = np.asarray(geom.triangles, dtype=np.float64)
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    tri_lo = tris.min(axis=1) - 1e-6
    tri_hi = tris.max(axis=1) + 1e-6

    orig = np.asarray(origins, dtype=np.float64)
    d = np.asarray(dirs, dtype=np.float64)
    inv_d = np.where(np.abs(d) > 1e-12, 1.0 / np.where(np.abs(d) > 1e-12, d, 1.0), np.inf)

    # Broad-phase ray-box culling against triangle AABBs in chunks to bound memory.
    g_lo, g_hi = geom.bounds
    eps = 1e-7
    all_locs = []
    all_rays = []
    for r_idx in range(len(orig)):
        o = orig[r_idx]
        dr = d[r_idx]
        id_r = inv_d[r_idx]
        # Ray-mesh AABB quick reject
        fin = np.isfinite(id_r)
        safe_id = np.where(fin, id_r, 1.0)
        t1 = (g_lo - o) * safe_id
        t2 = (g_hi - o) * safe_id
        tmin = np.where(fin, np.minimum(t1, t2), np.where((o >= g_lo) & (o <= g_hi), -np.inf, np.inf))
        tmax = np.where(fin, np.maximum(t1, t2), np.where((o >= g_lo) & (o <= g_hi), np.inf, -np.inf))
        if np.max(tmin) > np.min(tmax) or np.min(tmax) < 0:
            continue

        # Ray-triangle AABB culling
        tx1 = (tri_lo - o) * safe_id
        tx2 = (tri_hi - o) * safe_id
        parallel = ~fin
        if parallel.any():
            inside_p = ((o >= tri_lo) & (o <= tri_hi))[:, parallel].all(axis=1)
        else:
            inside_p = np.ones(len(tris), dtype=bool)
        if not parallel.all():
            active_axes = ~parallel
            lo_t = np.minimum(tx1[:, active_axes], tx2[:, active_axes]).max(axis=1)
            hi_t = np.maximum(tx1[:, active_axes], tx2[:, active_axes]).min(axis=1)
            cand = inside_p & (hi_t >= np.maximum(0.0, lo_t))
        else:
            cand = inside_p
        if not cand.any():
            continue

        c_v0 = v0[cand]
        c_e1 = e1[cand]
        c_e2 = e2[cand]
        h = np.cross(dr, c_e2)
        a = np.einsum("ij,ij->i", c_e1, h)
        non_par = np.abs(a) > eps
        if not non_par.any():
            continue
        f = 1.0 / a[non_par]
        s = o - c_v0[non_par]
        u = f * np.einsum("ij,ij->i", s, h[non_par])
        valid = (u >= -1e-6) & (u <= 1.0 + 1e-6)
        if not valid.any():
            continue
        q = np.cross(s[valid], c_e1[non_par][valid])
        v = f[valid] * np.dot(q, dr)
        valid2 = (v >= -1e-6) & (u[valid] + v <= 1.0 + 1e-6)
        if not valid2.any():
            continue
        t = f[valid][valid2] * np.einsum("ij,ij->i", c_e2[non_par][valid][valid2], q[valid2])
        t = t[t > 1e-6]
        if not len(t):
            continue
        if multiple_hits:
            # Deduplicate shared-edge hits within 1e-5
            t_sorted = np.sort(t)
            keep = np.concatenate([[True], np.diff(t_sorted) > 1e-5])
            t_hits = t_sorted[keep]
            all_locs.append(o + t_hits[:, None] * dr)
            all_rays.append(np.full(len(t_hits), r_idx, dtype=int))
        else:
            t_min = float(t.min())
            all_locs.append((o + t_min * dr)[None])
            all_rays.append(np.array([r_idx], dtype=int))

    if not all_locs:
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=int)
    return np.concatenate(all_locs, axis=0), np.concatenate(all_rays, axis=0)


def _masked_ray_depth_metrics(item, world_to_cam, geom):
    """Compare front-surface mesh depth along masked pixel rays against VGGT depth."""
    mask = item["mask"]
    if mask is None:
        return None
    camera_xyz = item["view"][1]
    valid = np.isfinite(camera_xyz).all(-1) & (camera_xyz[..., 2] > 0)
    eroded = ndimage.binary_erosion(mask, iterations=1)
    sample_mask = (eroded if eroded.any() else mask) & valid
    cam_pts = camera_xyz[sample_mask]
    if len(cam_pts) < 8:
        return None
    cam_pts = _sample(cam_pts, 96)
    norms = np.linalg.norm(cam_pts, axis=1, keepdims=True)
    good = norms[:, 0] > 1e-6
    cam_pts = cam_pts[good]
    dirs = cam_pts / norms[good]
    if len(dirs) < 4:
        return None

    cam_geom = geom.copy()
    cam_geom.apply_transform(world_to_cam)
    origins = np.zeros_like(dirs)
    locs, ray_idx = _ray_mesh_hits(cam_geom, origins, dirs, multiple_hits=False)
    ray_recall = float(len(ray_idx)) / len(dirs)
    if len(ray_idx) < 4:
        return {
            "ray_recall": round(ray_recall, 4),
            "depth_obs_median": round(float(np.median(cam_pts[:, 2])), 4),
            "depth_pred_median": None,
            "radial_alpha": None,
        }
    obs_z = cam_pts[ray_idx, 2]
    pred_z = locs[:, 2]
    pos = (pred_z > 1e-5) & (obs_z > 1e-5)
    if not pos.any():
        return None
    obs_z, pred_z = obs_z[pos], pred_z[pos]
    alpha = float(np.median(obs_z / pred_z))
    err = pred_z - obs_z
    return {
        "ray_recall": round(ray_recall, 4),
        "depth_obs_median": round(float(np.median(obs_z)), 4),
        "depth_pred_median": round(float(np.median(pred_z)), 4),
        "depth_error_median": round(float(np.median(err)), 4),
        "depth_mad": round(float(np.median(np.abs(err - np.median(err)))), 4),
        "radial_alpha": round(alpha, 4),
    }


def _mesh_contains_points(geom: trimesh.Trimesh, pts: np.ndarray) -> np.ndarray:
    """Test 3D mesh containment via dependency-free 3-axis ray-parity."""
    if not len(pts):
        return np.zeros(0, dtype=bool)
    inside_votes = np.zeros(len(pts), dtype=int)
    for axis in (
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ):
        dirs = np.broadcast_to(axis, pts.shape)
        _, ray_idx = _ray_mesh_hits(geom, pts, dirs, multiple_hits=True)
        counts = np.bincount(ray_idx, minlength=len(pts))
        inside_votes += (counts % 2 == 1).astype(int)
    return inside_votes >= 2


def _pair_penetration(geom_a: trimesh.Trimesh, geom_b: trimesh.Trimesh) -> dict | None:
    """Measure narrow-phase 3D mesh interpenetration between two AABB-overlapping meshes."""
    lo = np.maximum(geom_a.bounds[0], geom_b.bounds[0])
    hi = np.minimum(geom_a.bounds[1], geom_b.bounds[1])
    if np.any(lo >= hi):
        return None
    pts_a = _sample(np.asarray(geom_a.vertices), 160)
    pts_b = _sample(np.asarray(geom_b.vertices), 160)
    mask_a = ((pts_a >= geom_b.bounds[0]) & (pts_a <= geom_b.bounds[1])).all(1)
    mask_b = ((pts_b >= geom_a.bounds[0]) & (pts_b <= geom_a.bounds[1])).all(1)
    in_a = _mesh_contains_points(geom_b, pts_a[mask_a])
    in_b = _mesh_contains_points(geom_a, pts_b[mask_b])
    frac_a = float(in_a.sum()) / max(1, len(pts_a))
    frac_b = float(in_b.sum()) / max(1, len(pts_b))
    if not in_a.any() and not in_b.any():
        return None
    return {
        "a_in_b_fraction": round(frac_a, 4),
        "b_in_a_fraction": round(frac_b, 4),
        "aabb_overlap_y": round(float(hi[1] - lo[1]), 4),
    }


def _audit_items(items, basis, floor_shift=0.0):
    """Compute per-object depth, occlusion, and narrow-phase mesh overlap metrics."""
    geoms = []
    for item in items:
        g = _scene_to_trimesh(item["mesh"]).copy()
        g.apply_translation(item["center"])
        geoms.append(g)

    overlaps = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            pen = _pair_penetration(geoms[i], geoms[j])
            if pen is not None:
                overlaps.append({"a": items[i]["id"], "b": items[j]["id"], **pen})

    records = []
    for idx, item in enumerate(items):
        pose_basis = np.eye(4)
        pose_basis[:3, :3] = basis
        cam_to_world = pose_basis @ item["view"][2]
        cam_to_world[1, 3] -= floor_shift
        world_to_cam = np.linalg.inv(cam_to_world)
        depth_metrics = _masked_ray_depth_metrics(item, world_to_cam, geoms[idx])
        occluded_by = []
        if item["mask"] is not None:
            cam_pos = cam_to_world[:3, 3].astype(float)
            valid = (
                np.isfinite(item["view"][0]).all(-1)
                & (item["view"][1][..., 2] > 0)
                & item["mask"]
            )
            world_pts = _sample(item["view"][0][valid] @ basis.T, 24)
            if len(world_pts):
                world_pts[:, 1] -= floor_shift
                dirs = world_pts - cam_pos
                dists = np.linalg.norm(dirs, axis=1)
                keep = dists > 1e-5
                if keep.any():
                    dirs = dirs[keep] / dists[keep, None]
                    origins = np.broadcast_to(cam_pos, dirs.shape)
                    self_locs, self_idx = _ray_mesh_hits(
                        geoms[idx], origins, dirs, multiple_hits=False
                    )
                    if len(self_idx):
                        self_d = np.linalg.norm(self_locs - cam_pos, axis=1)
                        for other_idx, other_geom in enumerate(geoms):
                            if other_idx == idx:
                                continue
                            o_locs, o_idx = _ray_mesh_hits(
                                other_geom,
                                origins[self_idx],
                                dirs[self_idx],
                                multiple_hits=False,
                            )
                            if not len(o_idx):
                                continue
                            o_d = np.linalg.norm(o_locs - cam_pos, axis=1)
                            # Map o_idx back into self_idx positions
                            if np.mean(o_d < self_d[o_idx] - 1e-3) > 0.35:
                                occluded_by.append(items[other_idx]["id"])
        rec = {
            "id": item["id"],
            "label": item["label"],
            "center": [round(float(v), 4) for v in item["center"]],
            "size": [round(float(v), 4) for v in item["size"]],
            "depth": depth_metrics,
            "occluded_by": occluded_by,
        }
        records.append(rec)
    return {"objects": records, "overlaps": overlaps}


def _apply_radial_depth_alignment(items, basis):
    """Scale severely depth-mismatched meshes around their camera origin (2D-invariant)."""
    applied = []
    pose_basis = np.eye(4)
    pose_basis[:3, :3] = basis
    for idx, item in enumerate(items):
        if item["mask"] is None:
            continue
        cam_to_world = pose_basis @ item["view"][2]
        world_to_cam = np.linalg.inv(cam_to_world)
        geom = _scene_to_trimesh(item["mesh"]).copy()
        geom.apply_translation(item["center"])
        before = _masked_ray_depth_metrics(item, world_to_cam, geom)
        if not before or before.get("radial_alpha") is None:
            continue
        alpha = before["radial_alpha"]
        if before["ray_recall"] < 0.25 or abs(alpha - 1.0) <= 0.10 or not (0.60 <= alpha <= 1.65):
            continue
        cam_origin = cam_to_world[:3, 3]
        candidate = item["mesh"].copy()
        candidate.apply_translation(item["center"] - cam_origin)
        candidate.apply_scale(alpha)
        candidate.apply_translation(cam_origin)
        new_center = candidate.bounds.mean(0)
        new_size = candidate.extents
        cand_geom = _scene_to_trimesh(candidate)
        after = _masked_ray_depth_metrics(item, world_to_cam, cand_geom)
        if not after or after.get("depth_error_median") is None:
            continue
        if abs(after["depth_error_median"]) < 0.70 * abs(before["depth_error_median"]) and after["ray_recall"] >= before["ray_recall"] - 0.05:
            candidate.apply_translation(-new_center)
            item["mesh"] = candidate
            item["center"] = new_center
            item["size"] = new_size
            applied.append(
                {
                    "id": item["id"],
                    "alpha": round(float(alpha), 4),
                    "depth_error_before": before["depth_error_median"],
                    "depth_error_after": after["depth_error_median"],
                }
            )
    return applied


def _support_surface_y(
    support_geom: trimesh.Trimesh, target_bounds: np.ndarray
) -> tuple[float | None, float]:
    """Raycast downward onto the exact triangle surface of a candidate support below target."""
    t_lo, t_hi = target_bounds
    w = max(1e-5, t_hi[0] - t_lo[0])
    d = max(1e-5, t_hi[2] - t_lo[2])
    h = max(1e-5, t_hi[1] - t_lo[1])
    xs = np.linspace(t_lo[0] + 0.15 * w, t_hi[0] - 0.15 * w, 7)
    zs = np.linspace(t_lo[2] + 0.15 * d, t_hi[2] - 0.15 * d, 7)
    gx, gz = np.meshgrid(xs, zs)
    start_y = max(float(t_hi[1]), float(support_geom.bounds[1][1])) + 0.1 * h + 1e-3
    origins = np.column_stack([gx.ravel(), np.full(gx.size, start_y), gz.ravel()])
    dirs = np.tile(np.array([[0.0, -1.0, 0.0]]), (len(origins), 1))
    locs, ray_idx = _ray_mesh_hits(support_geom, origins, dirs, multiple_hits=True)
    if not len(locs):
        return None, 0.0
    # Ignore high overhanging parts of the support above target's top.
    cutoff = t_hi[1]
    keep = locs[:, 1] <= cutoff
    if not keep.any():
        return None, 0.0
    hit_fraction = len(set(ray_idx[keep].tolist())) / len(origins)
    if hit_fraction < 0.35:
        return None, hit_fraction
    return float(np.percentile(locs[keep, 1], 80)), hit_fraction


def _resolve_contacts(items, scene_scale):
    """Settle floor-resting items, resolve support contact, and separate lateral overlaps."""
    eps = max(1e-4, 1e-3 * scene_scale)
    adjustments = []

    def world_geom(item):
        g = _scene_to_trimesh(item["mesh"]).copy()
        g.apply_translation(item["center"])
        return g

    def bounds_of(item):
        half = item["size"] / 2
        return item["center"] - half, item["center"] + half

    def xz_area(item):
        return float(item["size"][0] * item["size"][2])

    v_span = max(
        [float(it["center"][1] + it["size"][1] / 2) for it in items] + [scene_scale]
    )

    # 1. Support-surface contact & vertical de-penetration (multi-level topological passes).
    for _ in range(3):
        moved = False
        geoms = [world_geom(it) for it in items]
        order = sorted(
            range(len(items)),
            key=lambda i: (float(items[i]["center"][1] - items[i]["size"][1] / 2), -xz_area(items[i])),
        )
        for pos, i in enumerate(order):
            a = items[i]
            a_lo, a_hi = bounds_of(a)
            a_h = float(a["size"][1])
            a_on_floor = float(a_lo[1]) <= 0.08 * v_span
            best_y = None
            best_support = None
            for j in order[:pos]:
                b = items[j]
                b_lo, b_hi = bounds_of(b)
                if a_hi[0] < b_lo[0] or a_lo[0] > b_hi[0] or a_hi[2] < b_lo[2] or a_lo[2] > b_hi[2]:
                    continue
                # Only treat j as a support if j starts below a or has a significantly larger footprint.
                if b_lo[1] >= a_lo[1] and xz_area(b) <= 1.35 * xz_area(a):
                    continue
                y_sup, hit_frac = _support_surface_y(geoms[j], np.stack([a_lo, a_hi]))
                if y_sup is None:
                    continue
                # Avoid stacking co-grounded side-by-side furniture unless A sits solidly on a much larger B.
                b_on_floor = float(b_lo[1]) <= 0.08 * v_span
                if a_on_floor and b_on_floor and not (
                    hit_frac >= 0.65 and xz_area(b) > 2.0 * xz_area(a)
                ):
                    continue
                if best_y is None or y_sup > best_y:
                    best_y = y_sup
                    best_support = b["id"]
            if best_y is None:
                continue
            gap = float(a_lo[1]) - best_y
            dy = 0.0
            if gap < 0 and abs(gap) <= 0.90 * a_h:
                dy = -gap + eps
            elif 0 < gap <= 0.08 * a_h:
                dy = -gap + eps
            if abs(dy) > 1e-5:
                a["center"][1] += dy
                geoms[i] = world_geom(a)
                moved = True
                adjustments.append(
                    {"id": a["id"], "type": "support_settle", "support": best_support, "dy": round(float(dy), 4)}
                )
        if not moved:
            break

    # 2. Selective floor settling only for unsupported objects already near y = 0.
    for i, a in enumerate(items):
        a_lo, a_hi = bounds_of(a)
        has_under = any(
            j != i
            and items[j]["center"][1] - items[j]["size"][1] / 2 < a_lo[1]
            and a_hi[0] >= items[j]["center"][0] - items[j]["size"][0] / 2
            and a_lo[0] <= items[j]["center"][0] + items[j]["size"][0] / 2
            and a_hi[2] >= items[j]["center"][2] - items[j]["size"][2] / 2
            and a_lo[2] <= items[j]["center"][2] + items[j]["size"][2] / 2
            for j in range(len(items))
        )
        if not has_under and abs(a_lo[1]) <= 0.08 * v_span and abs(a_lo[1]) > 1e-5:
            dy = -float(a_lo[1])
            a["center"][1] += dy
            adjustments.append({"id": a["id"], "type": "floor_settle", "dy": round(dy, 4)})

    # 3. Bounded lateral de-penetration for side-by-side overlapping neighbors (2 passes).
    geoms = [world_geom(it) for it in items]
    for _ in range(2):
        separated = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                a_lo, a_hi = bounds_of(a)
                b_lo, b_hi = bounds_of(b)
                y_ov = min(a_hi[1], b_hi[1]) - max(a_lo[1], b_lo[1])
                if y_ov <= 0.35 * min(a["size"][1], b["size"][1]):
                    continue
                pen = _pair_penetration(geoms[i], geoms[j])
                if not pen or max(pen["a_in_b_fraction"], pen["b_in_a_fraction"]) < 0.02:
                    continue
                delta_xz = np.array([a["center"][0] - b["center"][0], a["center"][2] - b["center"][2]])
                dist = float(np.linalg.norm(delta_xz))
                if dist < 1e-6:
                    continue
                u_xz = delta_xz / dist
                ox = min(a_hi[0], b_hi[0]) - max(a_lo[0], b_lo[0])
                oz = min(a_hi[2], b_hi[2]) - max(a_lo[2], b_lo[2])
                push_cap = 0.25 * min(a["size"][0], a["size"][2], b["size"][0], b["size"][2])
                step = min(max(0.0, min(ox, oz) * 0.5), push_cap)
                if step <= 1e-5:
                    continue
                area_a, area_b = xz_area(a), xz_area(b)
                wa = area_b / (area_a + area_b)
                wb = 1.0 - wa
                a["center"][0] += float(u_xz[0] * step * wa)
                a["center"][2] += float(u_xz[1] * step * wa)
                b["center"][0] -= float(u_xz[0] * step * wb)
                b["center"][2] -= float(u_xz[1] * step * wb)
                geoms[i] = world_geom(a)
                geoms[j] = world_geom(b)
                separated = True
                adjustments.append(
                    {
                        "pair": [a["id"], b["id"]],
                        "type": "lateral_separate",
                        "push": round(float(step), 4),
                    }
                )
        if not separated:
            break
    return adjustments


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


def assemble(views, instances, write, physics, units="relative", audit_out=None) -> dict:
    """Write local meshes and return an open scene with a clear spawn near camera one."""
    if not views:
        raise ValueError("At least one view is required")
    samples = [_sample(_points(view), 16384) for view in views]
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

    items = []
    seen = set()
    for key, label, index, mask, glb in instances:
        if key in seen or key.startswith("shell-") or not re.fullmatch(r"[\w-]+", key):
            raise ValueError(f"Duplicate or invalid object ID: {key}")
        seen.add(key)
        mesh, center, size = _place(views[index], mask, glb, basis, key)
        items.append(
            {
                "id": key,
                "label": label,
                "view_index": index,
                "view": views[index],
                "mask": mask,
                "mesh": mesh,
                "center": center,
                "size": size,
            }
        )

    raw_audit = _audit_items(items, basis) if items else {"objects": [], "overlaps": []}
    radial_fixes = _apply_radial_depth_alignment(items, basis) if items else []

    for item in items:
        floor = min(floor, float(item["center"][1] - item["size"][1] / 2))
    for item in items:
        item["center"][1] -= floor

    scene_scale = max(float(upper[1] - floor), float(_span(points) * 0.25), 1e-4)
    contact_fixes = _resolve_contacts(items, scene_scale) if items else []
    post_audit = (
        _audit_items(items, basis, floor_shift=floor)
        if items
        else {"objects": [], "overlaps": []}
    )

    if audit_out is not None:
        audit_out.update(
            {
                "floor_offset": round(float(floor), 5),
                "before": raw_audit,
                "radial_depth_adjustments": radial_fixes,
                "contact_adjustments": contact_fixes,
                "after": post_audit,
            }
        )

    if items:
        obj_top = max(float(it["center"][1] + it["size"][1] / 2) for it in items)
        cam_h = max(0.0, float(cameras[0, 1] - floor))
        height = max(obj_top, min(max(cam_h * 1.8, obj_top), float((high - low).max() / 3)))
    else:
        height = float(max(upper[1] - floor, (high - low).max() / 3))

    objects = []
    footprint_pts = []
    for item in items:
        center = item["center"]
        size = item["size"]
        height = max(height, float(center[1] + size[1] / 2))
        corner = center[[0, 2]]
        half = size[[0, 2]] / 2
        low, high = np.minimum(low, corner - half), np.maximum(high, corner + half)

        geom = _scene_to_trimesh(item["mesh"])
        verts_world = _sample(np.asarray(geom.vertices), 512) + center
        low_verts = verts_world[verts_world[:, 1] <= height * 1.1]
        if len(low_verts):
            footprint_pts.append(low_verts[:, [0, 2]])
        else:
            footprint_pts.append(np.array([corner]))

        obb_size = _obb_extents(item["mesh"], size)
        body = _body(
            item["id"],
            item["label"],
            center,
            size,
            "#dad4c8",
            physics(item["label"], obb_size.tolist(), units=units),
        )
        if units == "m":
            solid = geom
            if (
                isinstance(solid, trimesh.Trimesh)
                and solid.is_volume
                and len(solid.split(only_watertight=False)) == 1
                and np.isfinite(solid.volume)
                and solid.volume > 0
            ):
                body["volume_m3"] = float(solid.volume)
        body["asset"] = f"{item['id']}.glb"
        write(body["asset"], item["mesh"].export(file_type="glb"))
        objects.append(body)

    low -= height * 0.25
    high += height * 0.25
    margin = height * 0.12
    grid = np.linspace(low + margin, high - margin, 21)
    candidates = np.array(np.meshgrid(*grid.T)).reshape(2, -1).T
    if footprint_pts:
        tree = cKDTree(np.concatenate(footprint_pts, axis=0))
        dist, _ = tree.query(candidates)
        candidates = candidates[dist > margin]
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
