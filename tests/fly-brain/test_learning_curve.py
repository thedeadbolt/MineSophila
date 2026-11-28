"""Endgame E2: how many scenes a level needs, from a learning curve and a set stopping rule."""

from pathlib import Path

import numpy as np
import pytest

from fly_brain.tasks.learning_curve import fit_power_law, stopping_decision


def test_the_fit_recovers_a_power_law() -> None:
    n = np.array([25, 50, 100, 200, 400], float)
    error = 0.4 * n**-0.5 + 0.05
    fit = fit_power_law(n, error)
    assert fit.floor == pytest.approx(0.05, abs=0.01)
    assert fit.predict(800) == pytest.approx(0.4 * 800**-0.5 + 0.05, abs=0.005)


def test_stop_when_doubling_gains_less_than_a_point_or_the_test_precision() -> None:
    n = np.array([25, 50, 100, 200, 400], float)
    flat = 0.02 * n**-0.5 + 0.05  # doubling 400 -> 800 gains well under 1 point
    steep = 2.0 * n**-0.5 + 0.05  # still falling fast
    stop = stopping_decision(fit_power_law(n, flat), 400, half_width=0.02)
    more = stopping_decision(fit_power_law(n, steep), 400, half_width=0.005)
    assert stop["stop"] is True
    assert more["stop"] is False
    assert more["gain_from_doubling"] > 0.01
    assert more["scenes_needed"] > 400


def test_the_command_reads_the_runs_and_writes_a_decision_per_level(tmp_path: Path) -> None:
    import json

    from fly_brain.cli import main

    for n in (25, 50, 100, 200):
        for seed in (0, 1):
            run = tmp_path / "runs" / f"l1-n{n}-s{seed}"
            run.mkdir(parents=True)
            rate = 1.0 - (0.5 * n**-0.5 + 0.03) + 0.002 * seed
            standard = {
                "balanced_accuracy": rate - 0.01,
                "detection_rate": rate,
                "detection_rate_scene_interval": [rate - 0.02, rate + 0.02],
                "false_alarm_rate": 0.05,
                "azimuth_error_deg_median": 5.0,
            }
            (run / "report.json").write_text(json.dumps({"test": {"standard": standard}}))
    out = tmp_path / "curve"
    assert main(["learning-curve", str(tmp_path / "runs"), "--out", str(out)]) == 0
    decision = json.loads((out / "learning-curve.json").read_text())["l1"]
    assert decision["sizes"] == [25, 50, 100, 200]
    assert decision["seeds"] == 2
    assert "stop" in decision["decision"]
    # The rule holds for detection and for balanced accuracy (false alarms count too).
    assert set(decision["by_metric"]) == {"detection_error", "balanced_error"}
    assert decision["decision"]["stop"] == all(
        d["stop"] for d in decision["by_metric"].values()
    )
    assert (out / "learning-curve.md").is_file()
    assert (out / "learning-curve.png").is_file()
