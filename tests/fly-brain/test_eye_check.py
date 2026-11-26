import numpy as np
import pytest

from fly_brain.experiments.eye_check import pixel_of_angles, unit_to_angles


def test_unit_vectors_invert_to_azimuth_and_elevation() -> None:
    # fly-vision's to_unit: (forward, right, up).
    az, el = unit_to_angles(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, np.sqrt(0.75)]]))
    assert az == pytest.approx([0.0, 90.0, 0.0])
    assert el == pytest.approx([0.0, 0.0, 60.0])


def test_angles_map_back_to_the_frame_caches_pixel_coordinates() -> None:
    x, y = pixel_of_angles(
        np.array([0.0, -155.0]), np.array([0.0, 90.0]), factor=8, width=2480, height=1280
    )
    assert x == pytest.approx([155.0, 0.0])
    assert y == pytest.approx([90.0, 0.0])
