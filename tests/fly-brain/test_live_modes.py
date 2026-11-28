"""Audit 12: live start modes, scoring with intervals, and a report that says how it was run."""

import pytest

from fly_brain.cli.live import check_live_seed, live_breakdown, start_plan, wilson_interval
from fly_brain.live.episode import EpisodeResult


def test_each_start_mode_sets_the_turn_the_honey_and_the_episode_length() -> None:
    turned = start_plan("turned", seed=7, scene_index=2, turn_deg=90.0, max_steps=None)
    behind = start_plan("behind", seed=7, scene_index=2, turn_deg=90.0, max_steps=None)
    empty = start_plan("no_honey", seed=7, scene_index=2, turn_deg=90.0, max_steps=None)
    headings = {
        start_plan("random", seed=7, scene_index=i, turn_deg=90.0, max_steps=None).turn_deg
        for i in range(6)
    }

    assert abs(turned.turn_deg) == 90.0
    assert turned.honey
    assert turned.max_steps == 200
    assert abs(behind.turn_deg) == 175.0  # the honey in the 50° blind sector behind
    assert behind.max_steps == 400
    assert not empty.honey
    assert empty.max_steps == 400
    assert len(headings) == 6
    assert all(-180.0 < h < 180.0 for h in headings)
    assert start_plan("behind", seed=7, scene_index=2, turn_deg=90.0, max_steps=50).max_steps == 50
    with pytest.raises(ValueError, match="start mode"):
        start_plan("sideways", seed=7, scene_index=2, turn_deg=90.0, max_steps=None)


def test_success_rates_come_with_a_wilson_interval() -> None:
    low, high = wilson_interval(9, 10)

    assert low is not None
    assert 0.59 < low < 0.6
    assert high == pytest.approx(0.982, abs=1e-3)
    assert wilson_interval(0, 0) == (None, None)


def episode(reached: bool, start: float, height: float) -> EpisodeResult:
    trace: list[dict[str, float | str | None]] = [
        {"distance": start, "x": 0.0, "y": 64.0, "z": 0.0, "honey_y": 64.5 + height},
        {"distance": start - 1.0, "x": 1.0, "y": 64.0, "z": 0.0, "honey_y": 64.5 + height},
    ]
    return EpisodeResult(
        {}, 1, 0, 2, reached, 1 if reached else None, None, start - 1, start, trace
    )


def test_the_live_report_splits_success_by_start_distance_and_honey_height() -> None:
    results = [
        episode(True, 5.0, 0.0).summary(),
        episode(False, 12.0, 0.0).summary(),
        episode(True, 12.0, 2.0).summary(),
    ]

    assert results[0]["start_distance"] == 5.0
    assert results[2]["honey_height_blocks"] == pytest.approx(2.0)
    assert results[0]["path_blocks"] == pytest.approx(1.0)
    breakdown = live_breakdown(results)
    assert breakdown["by_start_distance"]["0-6"]["episodes"] == 1
    assert breakdown["by_start_distance"]["10-16"]["success_rate"] == 0.5
    assert breakdown["by_honey_height"]["2"]["success_rate"] == 1.0
    assert breakdown["success_interval"][0] < 2 / 3 < breakdown["success_interval"][1]


def test_a_live_seed_must_not_replay_the_training_scenes() -> None:
    report = {"dataset": {"source_seed": 2026112501}}

    check_live_seed(7, report)
    with pytest.raises(ValueError, match="training"):
        check_live_seed(2026112501, report)
