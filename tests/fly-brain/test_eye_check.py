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


def test_rgb_channels_sample_linear_colour_through_the_same_eye() -> None:
    from fly_brain.datasets.frames import FrameCache
    from fly_brain.experiments.eye_check import sample_cache
    from fly_vision.spectral import srgb_to_linear

    labels = {"split": np.array(["train"])}
    cache = FrameCache(
        np.full((1, 16, 31, 3), 128, np.uint8), np.zeros((1, 16, 31), np.uint8), labels, {}
    )
    values, coverage, (eye, _) = sample_cache(cache, channels="rgb")
    valid = np.asarray(eye.sm.valid, bool)
    assert values.shape[2] == 3
    assert values[0, valid] == pytest.approx(float(srgb_to_linear(np.array(128 / 255))), rel=1e-4)
    assert coverage.max() == 0.0
