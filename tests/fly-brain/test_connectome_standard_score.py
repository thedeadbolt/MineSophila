"""Endgame E1d: connectome clip reports carry the standard perception metrics."""

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from fly_brain.cli.connectome_clips import standard_clip_score
from fly_brain.models.temporal import TemporalBatch, TemporalPrediction
from fly_brain.tasks.perception_score import unit_direction


def test_the_standard_score_lines_frames_up_through_the_padding() -> None:
    # Two clips: 3 frames and 2 frames, padded to (2, 3).
    truth = unit_direction(np.zeros(5), np.zeros(5))
    dataset = SimpleNamespace(
        padded_frame_index=lambda split: np.array([[0, 1, 2], [3, 4, -1]]),  # pyright: ignore[reportUnknownLambdaType]
        visible=np.array([True, True, False, True, True]),
        visible_degrees=np.array([10.0, 1.0, 0.0, 10.0, 10.0]),  # frame 1 is too small
        direction=truth.astype(np.float32),
        distance=np.array([3.0, 3.0, np.nan, 8.0, 8.0], np.float32),
        offsets=np.array([0, 3, 5]),
        scene_ids=("s0", "s1"),
    )
    mask = np.array([[True, True, True], [True, True, False]])
    predicted = np.zeros((2, 3, 3), np.float32)
    predicted[..., :] = unit_direction(np.array([20.0]), np.array([0.0]))[0]
    prediction = TemporalPrediction(
        np.array([[0.9, 0.9, 0.2], [0.4, 0.9, 0.0]], np.float32), predicted, mask
    )
    batch = TemporalBatch(
        np.zeros((2, 3, 1), np.float32), mask, np.ones((2, 3), np.float32), predicted
    )

    score = standard_clip_score(cast(Any, dataset), "test", prediction, batch, threshold=0.3)

    standard = score["at_0.5"]
    assert standard["in_view_frames"] == 3  # frames 0, 3, 4
    assert standard["detection_rate"] == pytest.approx(2 / 3)  # frame 3 at 0.4 is missed
    assert standard["azimuth_error_deg_median"] == pytest.approx(20.0)
    assert score["at_selected_threshold"]["detection_rate"] == pytest.approx(1.0)
    assert score["selected_threshold"] == 0.3
