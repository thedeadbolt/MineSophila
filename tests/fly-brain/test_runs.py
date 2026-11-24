import json
from pathlib import Path

import pytest

from fly_brain.experiments.runs import finish_run, list_runs, start_run


def test_a_run_folder_records_config_manifest_and_summary(tmp_path: Path) -> None:
    config = tmp_path / "config.source.json"
    config.write_text(json.dumps({"format": "x", "model": {"a": 1}}))
    data = tmp_path / "data.npz"
    data.write_bytes(b"data")
    run = tmp_path / "runs" / "goal-store-v4"

    manifest = start_run(run, ["fly-brain", "train"], config, {"cache": data})
    (run / "report.json").write_text(
        json.dumps(
            {
                "test": {"presence_balanced_accuracy": 0.8, "mean_bearing_error_deg": 40.0},
                "test_occluded": {"mean_bearing_error_deg": 50.0},
                "test_visible": {"mean_bearing_error_deg": 30.0},
            }
        )
    )
    finish_run(run, manifest, exit_code=0)

    saved = json.loads((run / "manifest.json").read_text())
    assert json.loads((run / "config.json").read_text()) == {"format": "x", "model": {"a": 1}}
    assert saved["format"] == "fly-brain-run-v1"
    assert saved["command"] == ["fly-brain", "train"]
    assert saved["inputs"]["cache"]["sha256"]
    assert saved["exit_code"] == 0
    assert saved["summary"] == {"presence": 0.8, "occluded_deg": 50.0, "visible_deg": 30.0}
    assert saved["finished"] >= saved["started"]


def test_list_runs_reads_every_run_folder(tmp_path: Path) -> None:
    config = tmp_path / "c.json"
    config.write_text("{}")
    for name, occluded in (("b-run", 60.0), ("a-run", 50.0)):
        run = tmp_path / name
        manifest = start_run(run, ["x"], config, {})
        (run / "report.json").write_text(
            json.dumps({"test_occluded": {"mean_bearing_error_deg": occluded}})
        )
        finish_run(run, manifest, exit_code=0)
    (tmp_path / "not-a-run").mkdir()

    rows = list_runs(tmp_path)

    assert [row["name"] for row in rows] == ["a-run", "b-run"]
    assert rows[0]["occluded_deg"] == pytest.approx(50.0)


def test_start_run_refuses_to_overwrite_a_finished_run(tmp_path: Path) -> None:
    config = tmp_path / "c.json"
    config.write_text("{}")
    run = tmp_path / "done"
    finish_run(run, start_run(run, ["x"], config, {}), exit_code=0)

    with pytest.raises(FileExistsError, match="already"):
        start_run(run, ["x"], config, {})


def test_a_report_without_occluded_frames_still_summarises(tmp_path: Path) -> None:
    config = tmp_path / "c.json"
    config.write_text("{}")
    run = tmp_path / "level2"
    manifest = start_run(run, ["x"], config, {})
    (run / "report.json").write_text(
        json.dumps({"test_occluded": None, "test_visible": {"mean_bearing_error_deg": 20.0}})
    )

    finish_run(run, manifest, exit_code=0)

    assert json.loads((run / "manifest.json").read_text())["summary"] == {"visible_deg": 20.0}
