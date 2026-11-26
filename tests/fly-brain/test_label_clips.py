"""Audit 10: label-only clip caches (senses and labels, no eye) for the compass refit."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from fly_brain.cli.parser import build_parser
from fly_brain.datasets.clips import LABELS_ONLY_KIND, convert_honey_factory_clips


def command(forward: float, turn: float) -> dict[str, Any]:
    return {
        "forward": forward,
        "strafe": 0.0,
        "turn_rate": turn,
        "pitch_rate": 0.0,
        "jump": False,
        "delay_ticks": 0,
    }


def frame(tick: int, yaw_rate: float, turn: float | None) -> dict[str, Any]:
    labels: dict[str, Any] = {
        "senses": {
            **dict.fromkeys(
                ("forward_speed", "strafe_speed", "vertical_speed", "pitch_rate", "pitch"), 0.0
            ),
            "yaw_rate": yaw_rate,
            "on_ground": True,
            "bumped": False,
            "in_water": False,
            "last_command": command(0.0, 0.0),
        },
        "teacher": None if turn is None else command(1.0, turn),
        "belief": None if turn is None else {"source": "none", "observed_tick": -1},
    }
    return {
        "tick": tick,
        "target": {"target_present": False, "visible_pixels": 0},
        "tick_labels": labels,
    }


def dataset(root: Path) -> Path:
    clip = root / "clips" / "train" / "a"
    clip.mkdir(parents=True)
    records = [frame(0, 0.0, None), frame(1, -1.8, -9.0), frame(2, -3.6, -9.0)]
    (clip / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    record = {
        "clip_id": "a",
        "scene_id": "s",
        "split": "train",
        "clip_type": "no_honey",
        "files": {
            "frames": {"path": "clips/train/a/frames.jsonl"},
            "rgb": {"width": 8, "height": 4},
        },
    }
    (root / "clips.jsonl").write_text(json.dumps(record) + "\n")
    (root / "dataset.json").write_text(
        json.dumps(
            {
                "dataset_id": "fixture",
                "lifecycle": "complete",
                "kind": "clips",
                "capture": {"mode": "PANORAMA_310", "width": 8, "height": 4},
                "integrity": {"indexes": {"clips": {"sha256": "ab"}}},
                "generator": {"clips": {"teacher": {"min_visible_degrees": 2.5}}},
            }
        )
    )
    return root


def test_a_label_cache_keeps_every_label_and_sense_without_the_eye(tmp_path: Path) -> None:
    cached = convert_honey_factory_clips(
        dataset(tmp_path / "data"), tmp_path / "labels.npz", matrix_cache=tmp_path, labels_only=True
    )

    assert cached.sensory_features.shape == (3, 1)
    assert not cached.sensory_features.any()
    assert cached.metadata["sensory_features"]["kind"] == LABELS_ONLY_KIND
    # The yaw rate senses (motion-context column 3) and the aligned teacher commands.
    np.testing.assert_allclose(cached.motion_context[:, 3], [0.0, -1.8, -3.6])
    assert cached.teacher_action_mask.tolist() == [True, True, False]
    assert cached.belief.tolist() == [0, 0, -1]


def test_the_compass_fit_needs_no_archived_checkpoint() -> None:
    args = build_parser().parse_args(
        [
            "fit-compass-integrator",
            "y.npz",
            "--connectome-root",
            "c",
            "--config",
            "c.json",
            "--fit-config",
            "f.json",
            "--out",
            "o.json",
            "--maximum-edge-gain",
            "8",
        ]
    )

    assert args.initial_checkpoint is None
    assert args.maximum_edge_gain == 8.0


def test_a_stopped_runs_finished_clips_convert_only_when_asked(tmp_path: Path) -> None:
    import pytest

    root = dataset(tmp_path / "data")
    manifest = json.loads((root / "dataset.json").read_text())
    manifest["lifecycle"] = "generating"
    del manifest["integrity"]
    (root / "dataset.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="allow_partial"):
        convert_honey_factory_clips(
            root, tmp_path / "a.npz", matrix_cache=tmp_path, labels_only=True
        )
    cached = convert_honey_factory_clips(
        root, tmp_path / "b.npz", matrix_cache=tmp_path, labels_only=True, allow_partial=True
    )
    assert cached.metadata["partial_dataset"] is True
