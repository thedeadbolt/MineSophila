import numpy as np
import pytest

from fly_brain.tasks.heatmap_eval import (
    SIZE_BANDS,
    best_threshold,
    evaluate_frames,
    visible_degrees,
)

W, H = 2480, 1280


def test_visible_degrees_is_the_side_of_the_equal_area_square() -> None:
    # A pixel is 0.125 degrees at the horizon: 400 pixels span 2.5 degrees.
    # At 60 degrees up a pixel has half the area.
    assert visible_degrees(np.array([400.0, 400.0]), np.array([0.0, 60.0]), W, H) == pytest.approx(
        [2.5, 2.5 * np.sqrt(0.5)]
    )


def test_the_threshold_maximises_balanced_accuracy() -> None:
    presence = np.array([0.1, 0.2, 0.6, 0.7, 0.9, 0.3])
    truth = np.array([False, False, True, True, True, False])
    assert 0.3 <= best_threshold(presence, truth) <= 0.6


def _labels(n: int) -> dict[str, np.ndarray]:
    lon = np.linspace(-100, 100, n)
    return {
        "visible": np.arange(n) % 2 == 0,
        "visible_pixels": np.where(np.arange(n) % 2 == 0, 900.0, 0.0),
        "centroid_lon": np.where(np.arange(n) % 2 == 0, lon, np.nan),
        "centroid_el": np.where(np.arange(n) % 2 == 0, 0.0, np.nan),
        "distance": np.linspace(2, 20, n),
        "scene_id": np.array([f"s{i // 4}" for i in range(n)]),
    }


def test_a_perfect_prediction_scores_perfectly_in_every_band() -> None:
    labels = _labels(40)
    # Predicted pixel positions at 1/8 resolution that map back to the true centroids.
    x = (labels["centroid_lon"] + 155.0) / 310.0 * W / 8
    y = np.full(40, (90.0 / 160.0) * H / 8)
    presence = labels["visible"].astype(float)
    report = evaluate_frames(
        presence,
        np.nan_to_num(x),
        y,
        labels,
        threshold=0.5,
        factor=8,
        width=W,
        height=H,
        bootstrap=50,
    )
    assert report["all"]["presence_balanced_accuracy"] == pytest.approx(1.0)
    assert report["all"]["direction_error_deg"]["median"] == pytest.approx(0.0, abs=1e-6)
    assert report["by_size"][SIZE_BANDS[2][0]]["visible_frames"] == 20  # 900 pixels: 3.75 degrees
    assert set(report["by_distance"]) == {"0-6", "6-10", "10-16", "16+"}
    assert report["intervals"]["scenes"] == 10
    assert report["intervals"]["presence_balanced_accuracy"][0] == pytest.approx(1.0)


def test_misses_and_false_alarms_are_counted() -> None:
    labels = _labels(8)
    presence = np.array(
        [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    )  # frame 0 missed, frame 1 false alarm
    report = evaluate_frames(
        presence,
        np.zeros(8),
        np.zeros(8),
        labels,
        threshold=0.5,
        factor=8,
        width=W,
        height=H,
        bootstrap=10,
    )
    assert report["all"]["recall"] == pytest.approx(3 / 4)
    assert report["all"]["false_alarm_rate"] == pytest.approx(1 / 4)
