import os

import numpy as np
import pytest
import trimesh

from assembly import _place, assemble, clean_nested_masks
from models import _pad, _unproject
from physics import DefaultPhysics, component_schema, default_physics_from_schema, validate_components
from sam3d import _sam3d_pointmap


def test_camera_calibration_survives_padding():
    """Projection after cropping must line up with the original pixel grid."""
    image = np.zeros((48, 96, 3), dtype=np.uint8)
    padded, crop = _pad(image, 518)
    depth = np.ones(padded.shape[:2], dtype=np.float32)
    k = np.array([[505, 0, 258], [0, 505, 258], [0, 0, 1]], dtype=np.float32)
    world, camera, pose, original_k = _unproject(image, crop, depth, k, np.eye(4)[:3])
    np.testing.assert_allclose(world, camera)
    np.testing.assert_allclose(pose, np.eye(4))
    y, x = np.indices(image.shape[:2])
    pixels = camera @ original_k.T
    np.testing.assert_allclose(pixels[:, :, 0], x, atol=1e-4)
    np.testing.assert_allclose(pixels[:, :, 1], y, atol=1e-4)


@pytest.mark.parametrize("mass", [-1, 0, float("nan")])
def test_invalid_dynamic_mass(mass):
    """Reject nonpositive and invalid masses before physics simulation."""
    with pytest.raises(ValueError):
        validate_components(
            {"rigid_body": {"body_type": "dynamic", "mass_kg": mass}},
            component_schema(os.environ["CLIENT_CONTRACT"]),
        )


@pytest.mark.parametrize("scale", [0.01, 1, 100])
def test_open_scene(scale):
    """An unobstructed scan should produce only ground, with spawn on its surface."""
    y, x = np.indices((12, 20))
    points = np.stack((x - 10, np.ones_like(x), y + 1), axis=-1) * scale
    scene = assemble([(points, points, np.eye(4))], [], None, None)
    (ground,) = scene["objects"]
    assert ground["id"] == "shell-floor"
    assert ground["physics"]["rigid_body"]["body_type"] == "fixed"
    offset = np.subtract(scene["spawn"], ground["position"])
    half = np.array(ground["size"]) / 2
    assert offset[1] == pytest.approx(half[1])
    assert np.all(np.abs(offset[[0, 2]]) < half[[0, 2]])
    assert ground["size"][0] == pytest.approx((19 + 19 / 6) * scale)


def test_mismatched_camera_grid():
    """A broadcastable camera grid must not select unrelated world points."""
    with pytest.raises(ValueError, match="grid"):
        assemble([(np.ones((3, 4, 3)), np.ones((1, 4, 3)), np.eye(4))], [], None, None)


def test_component_extension():
    schema = component_schema(os.environ["CLIENT_CONTRACT"])
    schema["properties"]["test_only"] = {
        "type": "object",
        "properties": {"value": {"type": "number"}},
    }
    for data in [
        {},
        {"contact": {"friction": 0}},
        {"test_only": {"value": 2}},
        {"other": {"a": 1}},
    ]:
        assert validate_components(data, schema) == data
    with pytest.raises(ValueError, match="test_only.value"):
        validate_components({"test_only": {"value": "bad"}}, schema)


def test_sam3d_pointmap_reuses_full_frame_and_native_depth():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    xyz = np.array(
        [[[2.0, 3.0, 15.0], [1.0, 4.0, 12.0]], [[4.0, 3.0, 9.0], [2.0, -1.0, 30.0]]]
    )
    first = np.array([[True, False], [False, False]])
    second = ~first
    camera = _sam3d_pointmap(image, first, xyz)
    np.testing.assert_array_equal(camera, _sam3d_pointmap(image, second, xyz))
    np.testing.assert_array_equal(camera, xyz * [-1, -1, 1])
    np.testing.assert_array_equal(_sam3d_pointmap(image, first, xyz * 2), camera * 2)


def test_placement_keeps_model_pose_when_observations_disagree(caplog):
    box = trimesh.creation.box(extents=[1, 2, 3])
    box.apply_translation([4, 5, 8])
    raw = box.export(file_type="glb")
    camera = np.array(
        [[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], [[0.0, 1.0, 1.0], [1.0, 1.0, 2.0]]]
    )
    pose = np.eye(4)
    pose[:3, 3] = [10.0, 20.0, 30.0]
    mesh, center, size = _place(
        (camera + pose[:3, 3], camera, pose), None, raw, np.eye(3), "fixture"
    )
    np.testing.assert_allclose(center, [14, 25, 38])
    np.testing.assert_allclose(size, [1, 2, 3])
    np.testing.assert_allclose(mesh.bounds.mean(axis=0), [0, 0, 0])
    assert "preserving the model transform" in caplog.text


def test_assembly_keeps_vertical_spacing_with_common_floor_shift():
    y, x = np.indices((12, 20))
    points = np.stack((x - 10, np.zeros_like(x), y + 1), axis=-1).astype(float)
    pose = np.eye(4)
    one = trimesh.creation.box(extents=[1, 1, 1])
    two = one.copy()
    one.apply_translation([-1, 2, 4])
    two.apply_translation([1, -2, 4])
    rows = [
        ("one", "One", 0, None, one.export(file_type="glb")),
        ("two", "Two", 0, None, two.export(file_type="glb")),
    ]
    scene = assemble(
        [(points, points, pose)], rows, lambda *a: None, lambda *a, **k: {}
    )
    assert scene["objects"][2]["position"][1] - scene["objects"][1]["position"][
        1
    ] == pytest.approx(4)


def test_default_physics_schema_covers_all_components():
    schema = component_schema(os.environ["CLIENT_CONTRACT"])
    defaults = default_physics_from_schema(schema)
    assert set(defaults) == set(schema["properties"])
    estimator = DefaultPhysics(schema)
    out = estimator("chair", [1.0, 0.8, 0.9], units="relative")
    assert out == defaults
    out["rigid_body"]["body_type"] = "dynamic"
    # Returns a fresh copy each call
    assert estimator("chair", [1.0, 0.8, 0.9])["rigid_body"]["body_type"] == "fixed"


def test_clean_nested_masks_subtracts_only_closer_foreground():
    cam = np.zeros((40, 40, 3), dtype=np.float32)
    cam[..., 2] = 3.0
    bg = np.zeros((40, 40), dtype=bool)
    bg[4:36, 4:36] = True
    fg = np.zeros((40, 40), dtype=bool)
    fg[12:22, 12:22] = True
    cam[12:22, 12:22, 2] = 2.0  # closer than background
    cleaned, logs = clean_nested_masks((cam, cam, np.eye(4)), [fg, bg])
    assert len(logs) == 1
    assert not (cleaned[1] & fg).any()
    assert cleaned[1].sum() > 400

    # Farther nested region must not be subtracted from closer foreground
    cam[12:22, 12:22, 2] = 5.0
    cleaned2, logs2 = clean_nested_masks((cam, cam, np.eye(4)), [fg, bg])
    assert logs2 == []
    assert cleaned2[1][fg].all()


def test_concave_support_and_multi_level_stack_depenetration():
    y, x = np.indices((20, 24))
    points = np.stack((x - 12, np.zeros_like(x), y + 1), axis=-1).astype(float)
    pose = np.eye(4)

    # L-shaped concave bench in OpenCV camera coordinates (+Y down, so upward is -Y):
    # seat at y in [-0.5, 0], tall backrest at z in [3.5, 4.0], y in [-2.0, 0]
    seat = trimesh.creation.box(extents=[4.0, 0.5, 2.0])
    seat.apply_translation([0.0, -0.25, 3.0])
    back = trimesh.creation.box(extents=[4.0, 2.0, 0.5])
    back.apply_translation([0.0, -1.0, 3.75])
    sofa = trimesh.util.concatenate([seat, back])

    # Cushion sunk halfway into the seat (y in [-0.6, -0.1], inside backrest AABB height 2.0!)
    cushion = trimesh.creation.box(extents=[0.8, 0.5, 0.8])
    cushion.apply_translation([0.0, -0.35, 2.8])

    # Cup sunk into the cushion top (y in [-1.10, -0.80] => in world [0.80, 1.10] overlapping cushion top 1.0)
    cup = trimesh.creation.box(extents=[0.2, 0.3, 0.2])
    cup.apply_translation([0.0, -0.95, 2.8])

    # Elevated wall frame with no support below must stay high
    frame = trimesh.creation.box(extents=[1.0, 0.8, 0.1])
    frame.apply_translation([0.0, -2.6, 3.9])

    rows = [
        ("sofa", "sofa", 0, None, sofa.export(file_type="glb")),
        ("cushion", "cushion", 0, None, cushion.export(file_type="glb")),
        ("cup", "cup", 0, None, cup.export(file_type="glb")),
        ("frame", "frame", 0, None, frame.export(file_type="glb")),
    ]
    audit = {}
    scene = assemble(
        [(points, points, pose)],
        rows,
        lambda *a: None,
        lambda *a, **k: {},
        audit_out=audit,
    )
    by_id = {o["id"]: o for o in scene["objects"]}
    # Cushion settles onto seat top y=0.5 (NOT backrest top y=2.0!)
    cushion_bottom = by_id["cushion"]["position"][1] - by_id["cushion"]["size"][1] / 2
    assert cushion_bottom == pytest.approx(0.5, abs=0.02)
    # Cup settles onto cushion top (~1.0)
    cup_bottom = by_id["cup"]["position"][1] - by_id["cup"]["size"][1] / 2
    assert cup_bottom == pytest.approx(1.0, abs=0.02)
    # Elevated wall frame remains elevated
    frame_bottom = by_id["frame"]["position"][1] - by_id["frame"]["size"][1] / 2
    assert frame_bottom > 2.0
    assert audit["after"]["overlaps"] == []


def test_radial_depth_alignment_and_lateral_separation():
    h, w = 48, 48
    y, x = np.indices((h, w), dtype=np.float32)
    # Camera XYZ at depth 4.0 across view, floor at y=0 in world via pose y=1
    cam_xyz = np.stack([(x - 24) / 20.0, (y - 24) / 20.0, np.full((h, w), 4.0)], axis=-1)
    pose = np.eye(4)
    pose[:3, 3] = [0.0, 1.0, 0.0]
    world_xyz = cam_xyz + pose[:3, 3]

    mask = np.zeros((h, w), dtype=bool)
    mask[16:32, 16:32] = True
    # Put box at depth 2.0 instead of 4.0 along the same camera rays (alpha = 2.0? Use 0.7 -> 2.8 so within [0.6, 1.65])
    # Depth 3.0 -> observed 4.0 => alpha = 1.333
    box = trimesh.creation.box(extents=[0.6, 0.6, 0.6])
    box.apply_translation([0.0, 0.0, 3.3])
    audit = {}
    scene = assemble(
        [(world_xyz, cam_xyz, pose)],
        [("prop", "prop", 0, mask, box.export(file_type="glb"))],
        lambda *a: None,
        lambda *a, **k: {},
        audit_out=audit,
    )
    assert len(audit["radial_depth_adjustments"]) == 1
    assert abs(audit["after"]["objects"][0]["depth"]["depth_error_median"]) < abs(
        audit["before"]["objects"][0]["depth"]["depth_error_median"]
    )

    # Lateral separation on two overlapping boxes at the same height
    b1 = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    b1.apply_translation([-0.2, 0.5, 4.0])
    b2 = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    b2.apply_translation([0.2, 0.5, 4.0])
    pts = np.stack((x - 24, np.zeros_like(x), y + 1), axis=-1).astype(float)
    lat_audit = {}
    assemble(
        [(pts, pts, np.eye(4))],
        [
            ("b1", "b1", 0, None, b1.export(file_type="glb")),
            ("b2", "b2", 0, None, b2.export(file_type="glb")),
        ],
        lambda *a: None,
        lambda *a, **k: {},
        audit_out=lat_audit,
    )
    assert any(a["type"] == "lateral_separate" for a in lat_audit["contact_adjustments"])


def test_non_aabb_spawn_allows_l_shaped_cutout():
    y, x = np.indices((20, 20))
    points = np.stack((x - 10, np.zeros_like(x), y - 10), axis=-1).astype(float)
    # L-shaped mesh whose AABB covers the whole [-4, 4] x [-4, 4] square around camera (0, 0),
    # while leaving the quadrant x < 0, z > 0 completely open.
    arm1 = trimesh.creation.box(extents=[8.0, 0.8, 2.0])
    arm1.apply_translation([0.0, 0.4, -3.0])
    arm2 = trimesh.creation.box(extents=[2.0, 0.8, 8.0])
    arm2.apply_translation([3.0, 0.4, 0.0])
    l_shape = trimesh.util.concatenate([arm1, arm2])
    scene = assemble(
        [(points, points, np.eye(4))],
        [("lshape", "L", 0, None, l_shape.export(file_type="glb"))],
        lambda *a: None,
        lambda *a, **k: {},
    )
    assert len(scene["spawn"]) == 3


def test_side_by_side_floor_objects_separate_laterally_without_stacking():
    y, x = np.indices((20, 24))
    points = np.stack((x - 12, np.zeros_like(x), y + 1), axis=-1).astype(float)
    pose = np.eye(4)
    # Two floor-resting furniture blocks overlapping slightly at a shared edge
    chair = trimesh.creation.box(extents=[1.2, 1.0, 1.2])
    chair.apply_translation([-0.55, -0.5, 4.0])
    table = trimesh.creation.box(extents=[1.0, 0.9, 1.0])
    table.apply_translation([0.38, -0.45, 4.0])
    audit = {}
    scene = assemble(
        [(points, points, pose)],
        [
            ("chair", "chair", 0, None, chair.export(file_type="glb")),
            ("table", "table", 0, None, table.export(file_type="glb")),
        ],
        lambda *a: None,
        lambda *a, **k: {},
        audit_out=audit,
    )
    by_id = {o["id"]: o for o in scene["objects"]}
    table_bottom = by_id["table"]["position"][1] - by_id["table"]["size"][1] / 2
    assert table_bottom == pytest.approx(0.0, abs=0.05)
    assert any(a["type"] == "lateral_separate" for a in audit["contact_adjustments"])
    assert not any(
        a["type"] == "support_settle" and a["id"] == "table"
        for a in audit["contact_adjustments"]
    )
