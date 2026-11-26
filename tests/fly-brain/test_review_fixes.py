"""Fixes from the whole-branch review of the audit work (2026-11-26)."""

import json
from pathlib import Path

import numpy as np
import pytest

from fly_brain.cli.actions import load_action_config
from fly_brain.cli.connectome_clips import (
    _knockout_summary,  # pyright: ignore[reportPrivateUsage]
    senses_only_config,
    training_target_batch,
)
from fly_brain.datasets import CachedClipDataset
from fly_brain.models import ConnectomeClipTrainingConfig, ConnectomeModelConfig, TemporalBatch


def cache() -> CachedClipDataset:
    frames = 6
    actions = np.zeros((frames, 6), np.float32)
    actions[:, 0] = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]  # frames 1 and 4 stand still
    return CachedClipDataset(
        sensory_features=np.zeros((frames, 2), np.float32),
        motion_context=np.zeros((frames, 17), np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=np.ones(frames, bool),
        teacher_actions=actions,
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, 3, 6]),
        clip_ids=("a", "b"),
        scene_ids=("a", "b"),
        splits=("train", "train"),
        clip_types=("approach", "no_honey"),
        metadata={},
        linger=np.array([False, False, True, False, False, False]),
    )


def test_the_still_weight_multiplies_the_clip_type_weight() -> None:
    cached = cache()
    shares = {"approach": 0.5, "no_honey": 0.5}

    shared = cached.action_targets("train", clip_type_shares=shares)
    both = cached.action_targets("train", clip_type_shares=shares, still_weight=0.5)

    assert shared.weights is not None
    assert both.weights is not None
    np.testing.assert_allclose(both.weights[0, 1], 0.5 * shared.weights[0, 1])
    np.testing.assert_allclose(both.weights[1, 1], 0.5 * shared.weights[1, 1])


def test_action_batch_leaves_lingering_frames_out_like_every_other_path() -> None:
    batch = cache().action_batch("train", include_hidden=True)

    assert batch.action_mask.tolist() == [[True, True, False], [True, True, True]]


def test_reported_frame_shares_count_the_frames_the_loss_reweights() -> None:
    # The lingering frame is not trained on, so it is not counted either.
    assert cache().clip_type_frame_shares("train") == {"approach": 0.4, "no_honey": 0.6}


def test_the_knockout_summary_tolerates_a_split_without_hidden_frames() -> None:
    result = {
        "test_occluded": None,
        "test_visible": None,
        "test_actions": {"visible": {"mean_absolute_error": {"turn_rate": 1.0}}, "hidden": None},
    }

    summary = _knockout_summary({"intact": result})

    assert summary["intact"]["visible_turn_mae"] == 1.0
    assert summary["intact"]["hidden_turn_mae"] is None


def test_unknown_action_model_settings_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "format": "fly-brain-recurrent-action-experiment-v1",
                "model": {"hidden_width": 2, "action_scales": [1.0] * 6, "clip_type_share": {}},
                "training": {"steps": 1},
            }
        )
    )

    with pytest.raises(ValueError, match="clip_type_share"):
        load_action_config(path)


def test_the_connectomes_senses_only_baseline_trains_like_the_connectome() -> None:
    config = ConnectomeModelConfig(
        components=("photoreceptors", "visual_projection", "compass"),
        self_motion_input="pen_yaw",
        action_clip_type_shares={"approach": 0.5, "no_honey": 0.5},
        action_beliefs=("seen",),
    )
    training = ConnectomeClipTrainingConfig(steps=400, batch_size=20, truncation_steps=128, seed=3)

    baseline = senses_only_config(config, training)

    assert baseline.context_columns == ("yaw_rate",)
    assert baseline.clip_type_shares == {"approach": 0.5, "no_honey": 0.5}
    assert baseline.action_beliefs == ("seen",)
    assert baseline.training.truncation_steps == 128
    assert baseline.training.steps * baseline.training.batch_size == 400 * 20
    assert baseline.training.seed == 3


def test_localisation_is_also_scored_against_what_it_was_trained_on() -> None:
    batch = TemporalBatch(
        np.zeros((1, 3, 1), np.float32),
        np.ones((1, 3), bool),
        np.ones((1, 3), np.float32),
        np.tile(np.array([1.0, 0.0, 0.0], np.float32), (1, 3, 1)),
    )
    presence = np.array([[0.0, 1.0, 1.0]], np.float32)
    mask = np.array([[False, True, True]])

    scored = training_target_batch(batch, presence, mask)

    assert scored.presence.tolist() == [[0.0, 1.0, 1.0]]
    assert scored.time_mask.tolist() == [[False, True, True]]
