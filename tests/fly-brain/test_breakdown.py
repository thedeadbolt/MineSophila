import numpy as np
import pytest

from fly_brain.models import TemporalBatch, TemporalPrediction
from fly_brain.tasks.breakdown import DISTANCE_BANDS, by_distance, scene_intervals

AHEAD = np.array([1.0, 0.0, 0.0], dtype=np.float32)
RIGHT = np.array([0.0, 1.0, 0.0], dtype=np.float32)


def fixture() -> tuple[TemporalPrediction, TemporalBatch, np.ndarray]:
    """Two clips of 4 frames: clip 0 near (4 blocks) and right; clip 1 far (12) and 90° off."""
    direction = np.tile(AHEAD, (2, 4, 1))
    batch = TemporalBatch(
        features=np.zeros((2, 4, 1), dtype=np.float32),
        time_mask=np.ones((2, 4), dtype=np.bool_),
        presence=np.ones((2, 4), dtype=np.float32),
        direction=direction,
    )
    predicted = direction.copy()
    predicted[1] = RIGHT
    prediction = TemporalPrediction(
        presence_probability=np.full((2, 4), 0.9, dtype=np.float32),
        direction=predicted,
        time_mask=np.ones((2, 4), dtype=np.bool_),
    )
    distance = np.array([[4.0] * 4, [12.0] * 4], dtype=np.float32)
    return prediction, batch, distance


def test_metrics_are_broken_down_by_distance_band() -> None:
    # Dataset bias 6: the honey covers less than one ommatidium beyond about 10 blocks.
    prediction, batch, distance = fixture()
    visible = np.ones((2, 4), dtype=np.bool_)

    result = by_distance(
        prediction, batch, 0.5, lambda low, high: (distance >= low) & (distance < high), visible
    )

    assert [label for label, _ in DISTANCE_BANDS] == ["0-6", "6-10", "10-16", "16+"]
    near, far = result["0-6"], result["10-16"]
    assert near is not None
    assert far is not None
    assert near["all"]["mean_bearing_error_deg"] == pytest.approx(0.0, abs=1e-4)
    assert far["visible"]["mean_bearing_error_deg"] == pytest.approx(90.0, abs=1e-3)
    assert result["6-10"] is None
    assert near["frames"] == 4


def test_intervals_resample_scenes_not_frames() -> None:
    # Dataset bias 12: frames of one scene are correlated; count scenes.
    prediction, batch, _ = fixture()

    one_scene = scene_intervals(prediction, batch, 0.5, ["s0", "s0"], samples=200, seed=1)
    two_scenes = scene_intervals(prediction, batch, 0.5, ["s0", "s1"], samples=200, seed=1)

    assert one_scene["scenes"] == 1
    assert one_scene["frames"] == 8
    low, high = one_scene["mean_bearing_error_deg"]
    assert low == pytest.approx(45.0, abs=1e-3)
    assert high == pytest.approx(45.0, abs=1e-3)
    low, high = two_scenes["mean_bearing_error_deg"]
    assert low < 45.0 < high, "two scenes disagree, so the interval is wide"
    assert two_scenes["scenes"] == 2
