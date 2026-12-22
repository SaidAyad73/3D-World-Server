import os

import numpy as np
import pytest

from assembly import assemble
from models import _pad, _unproject
from physics import component_schema, validate_components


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
