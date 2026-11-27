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


def test_principal_components_keep_the_strongest_directions_whatever_the_stage_size() -> None:
    from fly_brain.tasks.stage_signal import PrincipalProjection

    rng = np.random.default_rng(0)
    signal = rng.normal(size=(400, 1))
    big = np.concatenate([signal * 5.0, rng.normal(size=(400, 999)) * 0.1], axis=1)

    projection = PrincipalProjection.fit(big, components=16)
    projected = projection.apply(big)

    assert projected.shape == (400, 16)
    # The first component is the strong direction.
    assert abs(np.corrcoef(projected[:, 0], signal[:, 0])[0, 1]) > 0.99
    small = PrincipalProjection.fit(rng.normal(size=(400, 5)), components=16)
    assert small.apply(rng.normal(size=(3, 5))).shape == (3, 5)  # never more than the neurons


def test_decodability_interval_brackets_the_estimate() -> None:
    from fly_brain.tasks.stage_signal import decodability_interval

    rng = np.random.default_rng(1)
    clips = np.repeat(np.arange(40), 20)
    labels = rng.random(clips.size) < 0.5
    features = np.stack(
        [labels + rng.normal(scale=1.5, size=labels.size), rng.normal(size=labels.size)], axis=1
    )

    auc, low, high = decodability_interval(features, labels, clips, bootstrap=200)

    assert 0.5 < low < auc < high < 1.0
