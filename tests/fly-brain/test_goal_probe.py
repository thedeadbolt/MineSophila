import numpy as np
import pytest

from fly_brain.connectome.goal_probe import (
    error_by_time_since_occlusion,
    goal_hold_metrics,
    onset_frames,
    stored_pattern_phase,
)


def test_onset_frames_mark_the_first_hidden_frame_after_a_sighting() -> None:
    visible = np.array([[False, True, True, False, False, True, False]])
    presence = np.ones_like(visible)

    onsets = onset_frames(visible, presence, np.ones_like(visible))

    assert onsets.tolist() == [[False, False, False, True, False, False, True]]


def test_error_by_time_since_occlusion_bins_hidden_frames() -> None:
    visible = np.array([[True, False, False, False, False]])
    error = np.array([[5.0, 10.0, 20.0, 30.0, 40.0]])

    bins = error_by_time_since_occlusion(error, visible, np.ones_like(visible), edges=(1, 3, 10))

    assert bins == [
        {"from_frame": 1, "to_frame": 3, "mean_error_deg": 15.0, "frames": 2},
        {"from_frame": 3, "to_frame": 10, "mean_error_deg": 35.0, "frames": 2},
    ]


def test_goal_hold_metrics_separate_writing_holding_and_decoding() -> None:
    # Heading turns 10 deg/frame (bump gain k = 0.5, so the bump turns 5 deg/frame); the honey
    # sits still in the world, so its bearing falls 10 deg/frame. A perfect goal store holds
    # bump + k * bearing constant: here 0 deg.
    t = np.arange(6)
    bump = np.radians(5.0 * t)[None]
    bearing = np.radians(30.0 - 10.0 * t)[None]
    k = 0.5
    perfect_goal = bump + k * bearing
    visible = np.array([[True, True, True, False, False, False]])

    metrics = goal_hold_metrics(perfect_goal, bump, bearing, visible, np.ones_like(visible), k)

    assert metrics["write_error_deg"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["hold_drift_deg"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["hold_decoded_error_deg"] == pytest.approx(0.0, abs=1e-9)
    drifting = goal_hold_metrics(bump, bump, bearing, visible, np.ones_like(visible), k)
    assert drifting["hold_drift_deg"] > 4.0
    assert drifting["hold_decoded_error_deg"] > 5.0


def test_stored_pattern_phase_reads_the_weight_profile_over_goal_columns() -> None:
    angles = np.radians(np.arange(8) * 45.0)
    # Plastic weights onto 8 goal neurons, peaking at the 90-degree column.
    weight = np.maximum(np.cos(angles - np.radians(90.0)), 0.0)[None, None]
    target = np.arange(8)

    phase = stored_pattern_phase(weight, target, angles)

    assert np.degrees(phase[0, 0]) == pytest.approx(90.0, abs=1e-6)
