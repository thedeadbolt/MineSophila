"""Audit 6: which body senses an action model reads, and the senses-only baseline."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fly_brain.cli import main
from fly_brain.cli.actions import DEFAULT_CONTEXT_COLUMNS, load_action_config
from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import OBSERVATION_ALIGNMENT, RAW_RECEPTOR_KIND
from fly_brain.models.connectome_clips import action_metrics

CONFIGS = Path(__file__).parents[2] / "packages" / "fly-brain" / "configs"


def config(tmp_path: Path, **model: Any) -> Path:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "format": "fly-brain-recurrent-action-experiment-v1",
                "model": {"hidden_width": 2, "action_scales": [1.0] * 6, **model},
                "training": {"steps": 2, "batch_size": 2, "truncation_steps": 2},
            }
        )
    )
    return path


def test_action_models_read_the_connectomes_body_senses_by_default(tmp_path: Path) -> None:
    loaded = load_action_config(config(tmp_path))

    assert loaded.context_columns == DEFAULT_CONTEXT_COLUMNS
    assert DEFAULT_CONTEXT_COLUMNS == ("yaw_rate", "touch_left", "touch_front", "touch_right")


def test_the_last_command_is_only_read_by_a_named_copycat_arm(tmp_path: Path) -> None:
    named = ["yaw_rate", "last_turn_rate"]
    with pytest.raises(ValueError, match="copycat"):
        load_action_config(config(tmp_path, context_columns=named))
    loaded = load_action_config(config(tmp_path, context_columns=named, copycat_arm=True))
    assert loaded.context_columns == tuple(named)
    with pytest.raises(ValueError, match="context_columns"):
        load_action_config(config(tmp_path, include_context=True))
    with pytest.raises(ValueError, match="unknown"):
        load_action_config(config(tmp_path, context_columns=["yaw"]))


def test_no_shipped_action_config_reads_the_last_command_outside_a_copycat_arm() -> None:
    for path in CONFIGS.glob("*.json"):
        values = json.loads(path.read_text())
        if "action-experiment" not in str(values.get("format")):
            continue
        model = values["model"]
        assert "include_context" not in model, path.name
        columns = model.get("context_columns", DEFAULT_CONTEXT_COLUMNS)
        if any(str(c).startswith("last_") for c in columns):
            assert model.get("copycat_arm") is True, path.name


def test_turn_agreement_is_also_scored_where_the_teacher_turns_the_other_way() -> None:
    # One clip: the teacher turns +5, +5, -5, -5. A copy of the current motion is right
    # except on the tick the sign changes.
    actions = np.zeros((1, 4, 6), np.float32)
    actions[0, :, 2] = [5.0, 5.0, -5.0, -5.0]
    predicted = np.array([[[5.0], [5.0], [5.0], [-5.0]]], np.float32)
    mask = np.ones((1, 4), bool)

    metrics = action_metrics(predicted, actions, mask, columns=(2,), names=("turn_rate",))

    assert metrics["turn_direction_agreement"] == 0.75
    assert metrics["turn_sign_change_frames"] == 1
    assert metrics["turn_direction_agreement_on_sign_changes"] == 0.0


def receptor_cache(tmp_path: Path) -> Path:
    frames, rng = 12, np.random.default_rng(0)
    actions = np.zeros((frames, 6), np.float32)
    actions[:, 2] = rng.normal(size=frames)
    cached = CachedClipDataset(
        sensory_features=rng.normal(size=(frames, 6)).astype(np.float32),
        motion_context=rng.normal(size=(frames, 17)).astype(np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=np.ones(frames, bool),
        teacher_actions=actions,
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, 4, 8, 12]),
        clip_ids=("a", "b", "c"),
        scene_ids=("a", "b", "c"),
        splits=("train", "validation", "test"),
        clip_types=("approach",) * 3,
        metadata={
            "action_alignment": OBSERVATION_ALIGNMENT,
            "sensory_features": {"kind": RAW_RECEPTOR_KIND, "width": 6},
        },
    )
    path = tmp_path / "receptors.fly-brain.npz"
    cached.save(path)
    return path


def test_every_action_report_carries_the_senses_only_baseline(tmp_path: Path) -> None:
    cache = receptor_cache(tmp_path)
    run = tmp_path / "run"

    argv = ["train-recurrent-actions", str(cache), "--config", str(config(tmp_path))]
    code = main([*argv, "--run-dir", str(run)])

    assert code == 0
    report = json.loads((run / "report.json").read_text())
    assert report["model"]["context_columns"] == list(DEFAULT_CONTEXT_COLUMNS)
    baseline = report["senses_only_baseline"]
    assert baseline["model"]["context_columns"] == list(DEFAULT_CONTEXT_COLUMNS)
    assert baseline["model"]["input_width"] == len(DEFAULT_CONTEXT_COLUMNS)
    assert "turn_rate" in report["gain_over_senses_only"]["mean_absolute_error"]
