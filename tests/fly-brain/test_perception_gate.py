"""Endgame E5: the offline gate, set before results, on the standard metrics (ADR 0040)."""

from pathlib import Path
from typing import Any

from fly_brain.tasks.perception_gate import GATE, gate


def standard(detection: float, false_alarm: float, azimuth: float) -> dict[str, Any]:
    band = {"detection_rate": detection, "in_view_frames": 100}
    return {
        "detection_rate": detection,
        "false_alarm_rate": false_alarm,
        "azimuth_error_deg_median": azimuth,
        "by_distance": {"0-6": band, "6-10": band, "10-16": band},
    }


def test_the_gate_values_are_the_ones_set_before_results() -> None:
    assert GATE == {
        "detection_rate_min_per_band": 0.95,
        "bands": ("0-6", "6-10", "10-16"),
        "false_alarm_rate_max": 0.05,
        "azimuth_error_deg_median_max": 10.0,
    }


def test_a_model_passes_only_when_every_check_passes() -> None:
    assert gate(standard(0.97, 0.03, 4.0))["pass"] is True
    failed = gate(standard(0.97, 0.08, 4.0))
    assert failed["pass"] is False
    assert failed["checks"]["false_alarm_rate"]["pass"] is False
    weak_band = standard(0.97, 0.03, 4.0)
    weak_band["by_distance"]["10-16"] = {"detection_rate": 0.9, "in_view_frames": 50}
    result = gate(weak_band)
    assert result["pass"] is False
    assert result["checks"]["detection_rate 10-16"]["pass"] is False


def test_a_band_with_no_in_view_frames_fails_rather_than_passing_silently() -> None:
    empty = standard(0.97, 0.03, 4.0)
    empty["by_distance"].pop("10-16")
    assert gate(empty)["checks"]["detection_rate 10-16"]["pass"] is False


def test_the_command_gates_the_connectome_at_its_own_threshold(tmp_path: Path) -> None:
    import json

    from fly_brain.cli import main

    connectome, cnn = tmp_path / "connectome", tmp_path / "cnn"
    connectome.mkdir()
    cnn.mkdir()
    (connectome / "report.json").write_text(
        json.dumps(
            {
                "test_standard": {
                    "at_0.5": standard(0.80, 0.01, 6.0),
                    "at_selected_threshold": standard(0.96, 0.04, 6.0),
                    "selected_threshold": 0.3,
                }
            }
        )
    )
    (cnn / "report.json").write_text(json.dumps({"test": {"standard": standard(0.99, 0.01, 2.0)}}))
    out = tmp_path / "gate.md"
    code = main(
        ["perception-gate", "--connectome", str(connectome), "--cnn", str(cnn), "--out", str(out)]
    )
    assert code == 0
    assert "connectome: PASS (threshold 0.300)" in out.read_text()
