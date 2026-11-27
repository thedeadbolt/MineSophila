"""Audit 9: one action evaluator for every model, and results over several seeds."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fly_brain.cli import main
from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import OBSERVATION_ALIGNMENT, RAW_RECEPTOR_KIND
from fly_brain.tasks.action_eval import evaluate_clip_actions, summarize_seeds


def cache() -> CachedClipDataset:
    # Test split: an approach clip (honey visible, 6 blocks away, last frame lingering) and a
    # no-honey clip with no visible frame, which the GRU used to drop from its test set.
    frames, rng = 16, np.random.default_rng(0)
    actions = np.zeros((frames, 6), np.float32)
    actions[:, 2] = rng.normal(size=frames) * 5
    visible = np.zeros(frames, bool)
    visible[8:12] = True
    distance = np.full(frames, np.nan, np.float32)
    distance[8:12] = 8.0
    linger = np.zeros(frames, bool)
    linger[11] = True
    return CachedClipDataset(
        sensory_features=rng.normal(size=(frames, 4)).astype(np.float32),
        motion_context=rng.normal(size=(frames, 17)).astype(np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=visible,
        teacher_actions=actions,
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, 4, 8, 12, 16]),
        clip_ids=("a", "b", "c", "d"),
        scene_ids=("a", "b", "c", "d"),
        splits=("train", "validation", "test", "test"),
        clip_types=("approach", "approach", "approach", "no_honey"),
        metadata={
            "action_alignment": OBSERVATION_ALIGNMENT,
            "sensory_features": {"kind": RAW_RECEPTOR_KIND, "width": 4},
        },
        distance=distance,
        linger=linger,
        belief=np.where(visible, 2, 0).astype(np.int8),
    )


def test_every_model_is_scored_on_every_test_clip_with_the_same_masks() -> None:
    cached = cache()
    layout = cached.action_evaluation("test")
    predicted = np.zeros((*layout.mask.shape, 3), np.float32)

    report = evaluate_clip_actions(predicted, layout, bootstrap=50)

    # Both test clips, every labelled frame but the lingering one.
    assert layout.mask.sum() == 7
    assert report["all"]["frames"] == 7
    assert report["by_clip_type"]["no_honey"]["frames"] == 4
    assert report["visible"]["frames"] == 3
    assert report["by_belief"]["seen"]["frames"] == 3
    assert report["by_distance"]["6-10"]["frames"] == 3
    assert report["by_distance"]["0-6"] is None
    assert report["scene_intervals"]["scenes"] == 2
    low, high = report["scene_intervals"]["turn_rate_mean_absolute_error"]
    assert low <= report["all"]["mean_absolute_error"]["turn_rate"] <= high


def config(tmp_path: Path, steps: int = 2) -> Path:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "format": "fly-brain-recurrent-action-experiment-v1",
                "model": {"hidden_width": 2, "action_scales": [1.0] * 6},
                "training": {"steps": steps, "batch_size": 2, "truncation_steps": 2},
            }
        )
    )
    return path


def test_the_gru_report_uses_the_shared_evaluator_and_states_its_budget(tmp_path: Path) -> None:
    path = tmp_path / "cache.npz"
    cache().save(path)
    run = tmp_path / "run"

    argv = ["train-recurrent-actions", str(path), "--config", str(config(tmp_path))]
    assert main([*argv, "--run-dir", str(run), "--seed", "3"]) == 0

    report = json.loads((run / "report.json").read_text())
    assert report["training"]["seed"] == 3
    assert report["training"]["clip_draws"] == 4
    assert report["test_actions"]["all"]["frames"] == 7
    assert report["test_actions"]["evaluator"] == "fly-brain-action-evaluation-v1"


def test_seed_summaries_need_three_seeds_and_give_the_spread(tmp_path: Path) -> None:
    reports: list[dict[str, Any]] = []
    for seed, error in enumerate((1.0, 2.0, 3.0)):
        reports.append(
            {
                "training": {"seed": seed},
                "test_actions": {"all": {"mean_absolute_error": {"turn_rate": error}}},
            }
        )

    with pytest.raises(ValueError, match="three"):
        summarize_seeds(reports[:2])
    summary = summarize_seeds(reports)

    turn = summary["all.mean_absolute_error.turn_rate"]
    assert turn["seeds"] == 3
    assert turn["mean"] == pytest.approx(2.0)
    assert turn["std"] == pytest.approx(1.0)
    assert (turn["min"], turn["max"]) == (1.0, 3.0)


def test_a_level_head_model_is_scored_on_forward_and_turn_only() -> None:
    # Vision-to-steering issue 5: a model that holds its head level drives no pitch.
    layout = cache().action_evaluation("test")
    predicted = np.zeros((*layout.mask.shape, 2))

    report = evaluate_clip_actions(
        predicted, layout, bootstrap=20, columns=(0, 2), names=("forward", "turn_rate")
    )

    assert report["columns"] == ["forward", "turn_rate"]
    assert set(report["all"]["mean_absolute_error"]) == {"forward", "turn_rate"}
    assert "pitch_rate_mean_absolute_error" not in report["scene_intervals"]
    with pytest.raises(ValueError, match="turn_rate"):
        evaluate_clip_actions(predicted[..., :1], layout, columns=(0,), names=("forward",))
