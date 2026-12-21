import numpy as np
import pytest
from pydantic import ValidationError

from models import _pad, _unproject
from physics import Properties


def test_camera_calibration_survives_padding():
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
    with pytest.raises(ValidationError):
        Properties(body_type="dynamic", mass_kg=mass, friction=0.3, restitution=0.1)
