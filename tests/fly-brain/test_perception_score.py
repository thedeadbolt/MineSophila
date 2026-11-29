"""Endgame E1d: one standard set of perception metrics for every model and report."""

import numpy as np
import pytest

from fly_brain.tasks.perception_score import (
    IN_VIEW_MIN_DEGREES,
    angles_deg,
    in_view,
    score_perception,
    unit_direction,
)


def test_directions_and_their_angles_follow_forward_right_up() -> None:
    vectors = unit_direction(np.array([30.0, -45.0]), np.array([0.0, 20.0]))
    azimuth, elevation = angles_deg(vectors)
    np.testing.assert_allclose(azimuth, [30.0, -45.0], atol=1e-9)
    np.testing.assert_allclose(elevation, [0.0, 20.0], atol=1e-9)
    assert vectors[0, 1] > 0  # positive azimuth is to the right


def test_in_view_is_the_teachers_sighting_rule() -> None:
    assert IN_VIEW_MIN_DEGREES == 2.5
    assert in_view(np.array([True, True, False]), np.array([2.5, 2.4, 9.0])).tolist() == [
        True,
        False,
        False,
    ]


def test_direction_errors_are_scored_on_every_in_view_frame_detected_or_not() -> None:
    truth = unit_direction(np.zeros(4), np.zeros(4))
    predicted = unit_direction(np.array([10.0, 0.0, 40.0, 90.0]), np.array([0.0, 30.0, 0.0, 0.0]))
    seen = np.array([0.9, 0.9, 0.1, 0.9])  # frame 2 is missed but still scored
    view = np.array([True, True, True, False])  # frame 3 has no honey in view

    score = score_perception(seen, predicted, truth, view, np.array([3.0, 3.0, 12.0, np.nan]))

    assert score["in_view_frames"] == 3
    assert score["azimuth_error_deg_mean"] == pytest.approx((10 + 0 + 40) / 3)
    assert score["azimuth_error_deg_median"] == pytest.approx(10.0)
    assert score["elevation_error_deg_median"] == pytest.approx(0.0)
    assert score["angular_error_deg_mean"] == pytest.approx((10 + 30 + 40) / 3)
    assert score["detection_rate"] == pytest.approx(2 / 3)
    assert score["false_alarm_rate"] == pytest.approx(1.0)
    assert score["balanced_accuracy"] == pytest.approx((2 / 3 + 0.0) / 2)
    low, high = score["detection_rate_interval"]
    assert low < 2 / 3 < high
    assert score["by_distance"]["0-6"]["in_view_frames"] == 2
    assert score["by_distance"]["10-16"]["azimuth_error_deg_median"] == pytest.approx(40.0)
    assert score["threshold"] == 0.5


def test_a_model_without_a_direction_is_scored_on_detection_only() -> None:
    truth = unit_direction(np.zeros(2), np.zeros(2))
    score = score_perception(
        np.array([0.8, 0.2]), None, truth, np.array([True, False]), np.array([2.0, 2.0])
    )
    assert score["azimuth_error_deg_mean"] is None
    assert score["detection_rate"] == 1.0
    assert score["false_alarm_rate"] == 0.0


def test_error_intervals_are_bootstrapped_over_scenes() -> None:
    n = 40
    truth = unit_direction(np.zeros(n), np.zeros(n))
    predicted = unit_direction(np.linspace(0, 20, n), np.zeros(n))
    score = score_perception(
        np.ones(n),
        predicted,
        truth,
        np.ones(n, bool),
        np.full(n, 3.0),
        scene_ids=np.repeat(np.arange(8), 5),
    )
    low, high = score["azimuth_error_deg_median_interval"]
    assert low <= score["azimuth_error_deg_median"] <= high
    assert high > low


def test_the_detection_rate_has_an_interval_over_scenes() -> None:
    n = 40
    truth = unit_direction(np.zeros(n), np.zeros(n))
    seen = np.tile([0.9, 0.9, 0.9, 0.1, 0.9], 8)  # 80% detected
    score = score_perception(
        seen, truth, truth, np.ones(n, bool), np.full(n, 3.0), scene_ids=np.repeat(np.arange(8), 5)
    )
    low, high = score["detection_rate_scene_interval"]
    assert low <= 0.8 <= high
    assert (
        score_perception(seen, truth, truth, np.ones(n, bool), np.full(n, 3.0))[
            "detection_rate_scene_interval"
        ]
        is None
    )


def test_the_confusion_counts_and_the_detected_only_yaw_error_are_reported_too() -> None:
    """The deck asks for the counts behind the rates, and (beside the all-in-view headline)
    the median yaw error on each model's correctly detected positives, with its count."""
    truth = unit_direction(np.zeros(5), np.zeros(5))
    predicted = unit_direction(np.array([10.0, 20.0, 80.0, 0.0, 0.0]), np.zeros(5))
    seen = np.array([0.9, 0.9, 0.1, 0.9, 0.1])  # frame 2 missed; frame 3 a false alarm
    view = np.array([True, True, True, False, False])

    score = score_perception(seen, predicted, truth, view, np.full(5, 3.0))

    assert score["true_positives"] == 2
    assert score["false_negatives"] == 1
    assert score["false_positives"] == 1
    assert score["true_negatives"] == 1
    assert score["azimuth_error_deg_median"] == pytest.approx(20.0)  # all in view: 10, 20, 80
    assert score["azimuth_error_deg_median_detected"] == pytest.approx(15.0)  # 10 and 20
    assert score["detected_direction_frames"] == 2
    assert score["by_distance"]["0-6"]["true_positives"] == 2


def test_a_model_that_detects_nothing_has_no_detected_only_yaw_error() -> None:
    truth = unit_direction(np.zeros(2), np.zeros(2))
    score = score_perception(
        np.array([0.1, 0.1]), truth, truth, np.array([True, True]), np.array([2.0, 2.0])
    )
    assert score["azimuth_error_deg_median_detected"] is None
    assert score["detected_direction_frames"] == 0
