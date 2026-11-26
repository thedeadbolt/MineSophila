"""Audit 3: a cache's input kind must match the model that trains or runs on it."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fly_brain.cli import main
from fly_brain.cli.inputs import check_cache_frontend
from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import OBSERVATION_ALIGNMENT
from fly_brain.models import ConnectomeModelConfig


def port_manifest(kind: str, sha: str | None = None) -> dict[str, Any]:
    frontend: dict[str, Any] = {"kind": kind}
    if sha is not None:
        frontend["checkpoint_sha256"] = sha
    return {"kind": "connectome_port_values", "frontend": frontend}


def test_a_receptor_config_refuses_a_spatial_coverage_cache() -> None:
    receptor = ConnectomeModelConfig(input_transform="receptor")

    check_cache_frontend(receptor, port_manifest("direct_receptor"))
    with pytest.raises(ValueError, match="frozen_spatial_coverage"):
        check_cache_frontend(receptor, port_manifest("frozen_spatial_coverage", "ab"))
    with pytest.raises(ValueError, match="frontend"):
        check_cache_frontend(receptor, {"kind": "connectome_port_values"})


def test_a_learned_frontend_must_be_the_one_the_cache_was_built_with() -> None:
    spatial = ConnectomeModelConfig(input_transform="spatial_coverage")
    cache = port_manifest("frozen_spatial_coverage", "ab")

    check_cache_frontend(spatial, cache, frontend_sha256="ab")
    with pytest.raises(ValueError, match="checkpoint"):
        check_cache_frontend(spatial, cache, frontend_sha256="cd")


def frontend_cache(tmp_path: Path) -> Path:
    frames = 6
    cached = CachedClipDataset(
        sensory_features=np.zeros((frames, 4), np.float32),
        motion_context=np.zeros((frames, 17), np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=np.ones(frames, bool),
        teacher_actions=np.zeros((frames, 6), np.float32),
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, 2, 4, 6]),
        clip_ids=("a", "b", "c"),
        scene_ids=("a", "b", "c"),
        splits=("train", "validation", "test"),
        clip_types=("approach",) * 3,
        metadata={
            "action_alignment": OBSERVATION_ALIGNMENT,
            # prepare-clips: the frozen frontend's presence and direction.
            "sensory_features": [
                "presence_probability",
                "direction_x",
                "direction_y",
                "direction_z",
            ],
        },
    )
    path = tmp_path / "frontend.fly-brain.npz"
    cached.save(path)
    return path


def test_the_gru_refuses_frontend_outputs_unless_named_as_a_shortcut_arm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = frontend_cache(tmp_path)
    config: dict[str, Any] = {
        "format": "fly-brain-recurrent-action-experiment-v1",
        "model": {"hidden_width": 2, "include_context": False, "action_scales": [1.0] * 6},
        "training": {"steps": 1, "batch_size": 1, "truncation_steps": 2},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    argv = ["train-recurrent-actions", str(cache), "--config", str(path)]

    assert main([*argv, "--run-dir", str(tmp_path / "run")]) == 1
    assert "shortcut" in capsys.readouterr().err

    config["model"]["shortcut_arm"] = True
    path.write_text(json.dumps(config))
    assert main([*argv, "--run-dir", str(tmp_path / "arm")]) == 0
    report = json.loads((tmp_path / "arm" / "report.json").read_text())
    assert report["model"]["input_kind"] == "frozen_spatial_coverage_outputs"
    assert report["model"]["shortcut_arm"] is True
