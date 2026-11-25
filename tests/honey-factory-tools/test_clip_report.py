import json
from pathlib import Path

import pytest

from honey_factory_tools.cli import main
from honey_factory_tools.clip_report import report
from honey_factory_tools.schemas import Schemas


def test_report_counts_the_fixture(contract_dir: Path, schemas: Schemas) -> None:
    result = report([contract_dir / "clips"], schemas)
    dataset = result["datasets"][0]
    assert dataset["clips"] == 4
    assert dataset["frames"] == 52
    assert dataset["types"] == {"approach": 2, "no_honey": 2}
    assert dataset["fallbacks"] == {}
    assert dataset["approach"] == {
        "clips": 2,
        "reachable": 2,
        "reached": 0,
        "without_drift": 2,
        "reached_without_drift": 0,
    }
    assert dataset["realizability_violations"] == 0
    # The re-acquire clip remembers the honey for one tick; the no-honey clips search.
    assert dataset["ticks_by_mode"] == {"track": 7, "reacquire": 1, "search": 8}
    assert dataset["search_coverage"]["4"] == 0.4
    assert dataset["statuses"]["absent"] == 26
    assert dataset["video_bytes"] > 0
    assert dataset["raw_ratio"] > 1.0
    assert result["totals"]["clips"] == 4


def test_report_counts_a_realizability_violation(
    contract_dir: Path, schemas: Schemas, tmp_path: Path
) -> None:
    import shutil

    copy = tmp_path / "clips"
    shutil.copytree(contract_dir / "clips", copy)
    clip = json.loads((copy / "clips.jsonl").read_text(encoding="utf-8").splitlines()[2])
    frames = copy / clip["files"]["frames"]["path"]
    lines = frames.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[12])
    record["tick_labels"]["belief"]["source"] = "seen"
    lines[12] = json.dumps(record)
    frames.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert report([copy], schemas)["datasets"][0]["realizability_violations"] == 1


def test_cli_writes_the_report(
    contract_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "clip-report.json"
    assert main(["clip-report", "--output", str(output), str(contract_dir / "clips")]) == 0
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["totals"]["clips"] == 4
    out = capsys.readouterr().out
    assert "approach reached" in out
    assert "reach approach 0/2; misses timeout 2" in out


def test_report_counts_ticks_by_driver(contract_dir: Path, schemas: Schemas) -> None:
    from honey_factory_tools import clip_report

    result = clip_report.report([contract_dir / "clips"], schemas)
    assert result["datasets"][0]["ticks_by_driver"] == {
        "teacher": 16,
        "teacher_drift": 0,
        "script": 0,
    }


def test_report_counts_guarded_ticks(contract_dir: Path, schemas: Schemas) -> None:
    from honey_factory_tools import clip_report

    result = clip_report.report([contract_dir / "clips"], schemas)
    assert result["datasets"][0]["guarded_ticks"] == 0
    assert result["totals"]["guarded_ticks"] == 0


def test_report_counts_reach_misses_and_falls(contract_dir: Path, schemas: Schemas) -> None:
    from honey_factory_tools import clip_report

    result = clip_report.report([contract_dir / "clips"], schemas)
    dataset = result["datasets"][0]
    assert dataset["reach"] == {"approach": {"clips": 2, "reachable": 2, "reached": 0}}
    assert dataset["miss_reasons"] == {"timeout": 2}
    assert dataset["falls"] == 0
    assert result["totals"]["teacher_failures"] == 0
    assert result["totals"]["falls"] == 0


def test_reach_leaves_out_clips_with_no_way_to_the_honey(
    contract_dir: Path, schemas: Schemas, tmp_path: Path
) -> None:
    import shutil

    copy = tmp_path / "clips"
    shutil.copytree(contract_dir / "clips", copy)
    index = copy / "clips.jsonl"
    clips = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    first = next(clip for clip in clips if clip["clip_type"] == "approach")
    first["summary"]["miss_reason"] = "unreachable"
    index.write_text("".join(json.dumps(clip) + "\n" for clip in clips), encoding="utf-8")
    dataset = report([copy], schemas)["datasets"][0]
    assert dataset["approach"]["reachable"] == 1
    assert dataset["reach"]["approach"] == {"clips": 2, "reachable": 1, "reached": 0}


def test_gate_reach_leaves_out_fallbacks(
    contract_dir: Path, schemas: Schemas, tmp_path: Path
) -> None:
    # A detour or search with no qualifying start falls back to approach from a draw that may
    # hide the honey, so the teacher searches first: not the planned approach the gate measures.
    import shutil

    copy = tmp_path / "clips"
    shutil.copytree(contract_dir / "clips", copy)
    index = copy / "clips.jsonl"
    clips = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    first = next(clip for clip in clips if clip["clip_type"] == "approach")
    first["requested_type"] = "detour"
    index.write_text("".join(json.dumps(clip) + "\n" for clip in clips), encoding="utf-8")
    dataset = report([copy], schemas)["datasets"][0]
    assert dataset["fallbacks"] == {"detour->approach": 1}
    assert dataset["approach"]["clips"] == 1
    assert dataset["reach"]["approach"]["clips"] == 2


def test_the_mix_compares_requested_and_delivered_clips_and_checks_shortfalls(
    contract_dir: Path, schemas: Schemas, tmp_path: Path
) -> None:
    # Dataset bias 9: clip types silently fall back to approach, or are skipped; the report
    # counts both against the requested mix and can fail a dataset that falls too far short.
    import shutil

    from honey_factory_tools import clip_report

    copy = tmp_path / "clips"
    shutil.copytree(contract_dir / "clips", copy)
    index = copy / "clips.jsonl"
    clips = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    next(clip for clip in clips if clip["clip_type"] == "approach")["requested_type"] = "detour"
    index.write_text("".join(json.dumps(clip) + "\n" for clip in clips), encoding="utf-8")
    manifest = json.loads((copy / "dataset.json").read_text(encoding="utf-8"))
    manifest["counts"]["clip_redraws"] = {"skipped/detour": 1, "no_start/detour": 7}
    (copy / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")

    dataset = report([copy], schemas)["datasets"][0]
    assert dataset["mix"]["detour"] == {"requested": 2, "delivered": 0, "skipped": 1}
    assert dataset["mix"]["approach"] == {"requested": 1, "delivered": 2, "skipped": 0}
    result = report([copy], schemas)
    assert clip_report.mix_shortfalls(result, 0.5) == [
        f"{copy.name}: detour clips delivered 0 of 2 requested (short by 100%)"
    ]
    assert clip_report.mix_shortfalls(result, 1.0) == []
    assert main(["clip-report", str(copy), "--max-mix-shortfall", "0.5"]) == 1


def test_reports_count_honey_present_scenes_by_honey_height(
    contract_dir: Path, schemas: Schemas, tmp_path: Path
) -> None:
    # Dataset bias 8: viewpoint rejection can skew which honey heights a dataset keeps.
    import shutil

    from honey_factory_tools.records import honey_heights

    copy = tmp_path / "clips"
    shutil.copytree(contract_dir / "clips", copy)
    index = copy / "scenes.jsonl"
    scenes = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    present = [scene for scene in scenes if scene["target"]["present"]]
    assert present
    present[0]["generation"]["parameters"]["layout"]["target_height_blocks"] = 2
    assert (
        honey_heights(scenes) == {"0": len(present) - 1, "2": 1} if len(present) > 1 else {"2": 1}
    )
    index.write_text("".join(json.dumps(scene) + "\n" for scene in scenes), encoding="utf-8")
    dataset = report([copy], schemas)["datasets"][0]
    assert dataset["honey_heights"] == honey_heights(scenes)


def test_reports_the_start_distance_of_each_clip_type(contract_dir: Path, schemas: Schemas) -> None:
    # Dataset bias 7: starts are 3-16 blocks from the honey, skewed near the arena's edge.
    dataset = report([contract_dir / "clips"], schemas)["datasets"][0]

    approach = dataset["start_distance_blocks"]["approach"]
    assert approach["count"] == 2
    assert 0 < approach["min"] <= approach["max"]
    assert "no_honey" not in dataset["start_distance_blocks"]
