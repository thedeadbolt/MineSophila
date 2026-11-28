"""Perception diagnostics: why the fly does not see the honey (live and offline)."""

import numpy as np
import pytest

from fly_brain.tasks.perception_diagnosis import (
    FloorGroups,
    breakdown,
    distance_band,
    image_context,
    size_band,
    size_deg_from_pixels,
    wilson,
    worst_moments,
)


def test_honey_size_from_pixels_uses_the_panorama_scale_at_the_horizon() -> None:
    # PANORAMA_310: 310 degrees over 2480 pixels, 0.125 degrees a pixel.
    np.testing.assert_allclose(size_deg_from_pixels(np.array([0.0, 64.0, 400.0])), [0.0, 1.0, 2.5])


def test_bands_label_distance_and_size() -> None:
    assert [distance_band(d) for d in (1.0, 6.0, 12.0, 30.0)] == ["0-6", "6-10", "10-16", "16+"]
    assert [size_band(s) for s in (0.0, 1.0, 3.0, 7.0, 20.0)] == [
        "not visible",
        "<2.5°",
        "2.5-5°",
        "5-10°",
        "10°+",
    ]


def test_image_context_reads_floor_and_sky_ignoring_empty_cells() -> None:
    images = np.zeros((2, 64, 128, 3), np.uint8)
    images[:, :32] = (200, 190, 180)  # sky
    images[0, 32:] = (40, 20, 60)  # a dark floor
    images[1, 32:] = (150, 90, 160)  # a light floor
    images[:, 60, :10] = 0  # cells outside the eye's field
    floor, sky = image_context(images)
    np.testing.assert_allclose(floor, [[40, 20, 60], [150, 90, 160]])
    np.testing.assert_allclose(sky, [[200, 190, 180], [200, 190, 180]])


def test_floor_groups_are_numbered_dark_to_light_and_assign_new_colours() -> None:
    rng = np.random.default_rng(0)
    dark = rng.normal((30, 20, 40), 2.0, (50, 3))
    light = rng.normal((160, 100, 170), 2.0, (50, 3))
    groups = FloorGroups.fit(np.concatenate([light, dark]), k=2, seed=0)
    assert groups.assign(np.array([[32.0, 21.0, 41.0], [158.0, 99.0, 171.0]])).tolist() == [0, 1]
    assert groups.brightness(0) < groups.brightness(1)


def test_wilson_interval_brackets_the_rate() -> None:
    low, high = wilson(7, 20)
    assert low < 0.35 < high
    assert wilson(0, 0) == (0.0, 1.0)


def test_breakdown_uses_the_standard_metrics_per_group() -> None:
    from fly_brain.tasks.perception_score import unit_direction

    groups = np.array(["a", "a", "a", "b", "b", "b"])
    visible = np.array([True, True, False, True, False, False])
    seen = np.array([0.9, 0.2, 0.9, 0.9, 0.1, 0.1])
    truth = unit_direction(np.zeros(6), np.zeros(6))
    # Frame 1 is missed with a 50 degree error: the standard scores it anyway.
    predicted = unit_direction(np.array([10.0, 50.0, 0.0, 30.0, 0.0, 0.0]), np.zeros(6))
    rows = {row.group: row for row in breakdown(groups, seen, predicted, truth, visible)}
    assert (rows["a"].visible, rows["a"].detected, rows["a"].absent, rows["a"].false_alarms) == (
        2,
        1,
        1,
        1,
    )
    assert rows["a"].detection_rate == pytest.approx(0.5)
    assert rows["a"].azimuth_error_median == pytest.approx(30.0)  # median of 10 and 50
    assert rows["b"].false_alarm_rate == pytest.approx(0.0)
    assert rows["b"].azimuth_error_median == pytest.approx(30.0)
    assert rows["b"].elevation_error_median == pytest.approx(0.0)


def test_worst_moments_pick_large_missed_honey_and_confident_false_alarms() -> None:
    size = np.array([0.0, 8.0, 3.0, 0.0, 12.0, 0.0])
    seen = np.array([0.1, 0.2, 0.9, 0.95, 0.9, 0.6])
    missed, false = worst_moments(size, seen, k=2)
    assert missed == [1]  # 12° was detected; 3° was too
    assert false == [3, 5]
