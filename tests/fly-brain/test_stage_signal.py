"""Approach issue 7: how much of the honey's signal survives each stage of the brain."""

import numpy as np
import pytest

from fly_brain.tasks.stage_signal import stage_signal


def test_a_stage_that_responds_to_the_honey_has_a_signal_and_one_that_does_not_has_none() -> None:
    # Two stages of two neurons; the first doubles when the honey is visible.
    visible = np.array([[True, False, True, False]])
    activity = np.ones((1, 4, 4), np.float32)
    activity[0, visible[0], :2] = 2.0
    mask = np.ones((1, 4), bool)

    report = stage_signal(
        activity, {"eye": np.array([0, 1]), "deep": np.array([2, 3])}, visible, mask
    )

    assert report["eye"]["visible_mean_abs"] == pytest.approx(2.0)
    assert report["eye"]["absent_mean_abs"] == pytest.approx(1.0)
    assert report["eye"]["relative_signal"] == pytest.approx(1.0 / 1.5)
    assert report["deep"]["relative_signal"] == pytest.approx(0.0)


def test_decodability_finds_a_stage_that_carries_the_honey_and_not_one_that_does_not() -> None:
    from fly_brain.tasks.stage_signal import decodability

    rng = np.random.default_rng(0)
    clips = np.repeat(np.arange(20), 30)
    labels = rng.random(clips.size) < 0.5
    noise = rng.normal(size=(clips.size, 16))
    carrying = noise.copy()
    carrying[:, 0] += 3.0 * labels

    assert decodability(carrying, labels, clips) > 0.9
    assert abs(decodability(noise, labels, clips) - 0.5) < 0.1
