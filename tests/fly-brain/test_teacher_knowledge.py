"""Audit 7: training targets limited to what the teacher knew, and reports split by it."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import (
    BELIEF_CODES,
    align_commands_to_observations,
    clip_beliefs,
    teacher_visibility,
)
from fly_brain.models import ConnectomeClipTrainingConfig


def tick(index: int, belief: str | None, pixels: int = 0, y: float = 720.0) -> dict[str, Any]:
    labels: dict[str, Any] = {"senses": {}}
    if belief is not None:
        labels["teacher"] = {"turn_rate": 0.0}
        labels["belief"] = {"source": belief, "observed_tick": index - 1}
    return {
        "tick": index,
        "tick_labels": labels,
        "target": {"visible_pixels": pixels, "visible_centroid_xy": [100.0, y]},
    }


def test_each_row_carries_the_belief_its_command_was_chosen_with() -> None:
    records = [tick(0, None), tick(1, "seen"), tick(2, "memory"), tick(3, "none")]
    actions = np.zeros((4, 6), np.float32)
    _, _, source = align_commands_to_observations(records, actions, np.array([0, 1, 1, 1], bool))

    beliefs = clip_beliefs(records, source)

    # Row 0's command came with tick 1's labels: the teacher saw the honey in frame 0.
    assert beliefs.tolist() == [BELIEF_CODES["seen"], BELIEF_CODES["memory"], 0, -1]


def test_visibility_follows_the_teachers_angle_rule() -> None:
    # 2480 x 1280 panorama: a horizon pixel is 0.125 x 0.125 degrees, so 400 pixels are 2.5.
    records = [tick(0, None, 399), tick(1, None, 401), tick(2, None, 0)]

    degrees, visible = teacher_visibility(
        records, width=2480, height=1280, min_pixels=50, min_degrees=2.5
    )

    np.testing.assert_allclose(degrees[:2], [2.4969, 2.5031], atol=1e-3)
    assert degrees[2] == 0.0
    assert visible.tolist() == [False, True, False]


def cache(beliefs: list[int]) -> CachedClipDataset:
    frames = len(beliefs)
    return CachedClipDataset(
        sensory_features=np.zeros((frames, 2), np.float32),
        motion_context=np.zeros((frames, 17), np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=np.ones(frames, bool),
        teacher_actions=np.zeros((frames, 6), np.float32),
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, frames]),
        clip_ids=("a",),
        scene_ids=("a",),
        splits=("train",),
        clip_types=("approach",),
        metadata={},
        belief=np.asarray(beliefs, np.int8),
        visible_degrees=np.linspace(0.0, 5.0, frames).astype(np.float32),
    )


def test_belief_and_visible_angle_round_trip(tmp_path: Path) -> None:
    original = cache([-1, 0, 1, 2])
    path = tmp_path / "clips.npz"
    original.save(path)

    loaded = CachedClipDataset.load(path)

    assert loaded.belief.tolist() == [-1, 0, 1, 2]
    np.testing.assert_allclose(loaded.visible_degrees, original.visible_degrees)
    assert loaded.belief_mask("train", "seen").tolist() == [[False, False, False, True]]


def test_teacher_belief_targets_ask_only_for_what_the_teacher_knew() -> None:
    cached = cache([-1, 0, 1, 2])

    known = cached.localisation_targets("train", "teacher_belief")
    truth = cached.localisation_targets("train", "truth")

    # Presence means "the teacher knows where honey is"; unknown beliefs are not scored.
    assert known.presence.tolist() == [[0.0, 0.0, 1.0, 1.0]]
    assert known.mask.tolist() == [[False, True, True, True]]
    assert truth.presence.tolist() == [[1.0, 1.0, 1.0, 1.0]]
    assert truth.mask.all()
    with pytest.raises(ValueError, match="belief"):
        replace(cached, belief=np.zeros(0, np.int8)).localisation_targets("train", "teacher_belief")


def test_the_localisation_weight_and_targets_are_explicit_settings() -> None:
    assert ConnectomeClipTrainingConfig().localisation_weight == 1.0
    assert ConnectomeClipTrainingConfig().localisation_targets == "teacher_belief"
    assert ConnectomeClipTrainingConfig(localisation_weight=0.0).localisation_weight == 0.0
    with pytest.raises(ValueError, match="localisation"):
        ConnectomeClipTrainingConfig(localisation_weight=-1.0)
    with pytest.raises(ValueError, match="localisation"):
        ConnectomeClipTrainingConfig(localisation_targets="guess")


def test_localisation_loss_only_scores_frames_the_teacher_knew(clip_parts: Any) -> None:
    from fly_brain.models import ConnectomeClipModel, train_connectome_clips
    from fly_brain.models.connectome_clips import LocalisationTargets

    model = ConnectomeClipModel(clip_parts.brain, 2)
    batch = clip_parts.batch
    config = ConnectomeClipTrainingConfig(steps=3, batch_size=2, truncation_steps=3)
    nothing = LocalisationTargets(batch.presence, np.zeros_like(batch.time_mask))

    result = train_connectome_clips(model, batch, config, localisation=nothing)

    assert result.losses == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="nothing"):
        train_connectome_clips(model, batch, replace(config, localisation_weight=0.0))


def test_an_arm_can_leave_search_frames_out_of_the_action_loss() -> None:
    from fly_brain.models import ConnectomeModelConfig

    cached = cache([-1, 0, 1, 2])

    every = cached.action_targets("train")
    known = cached.action_targets("train", beliefs=("seen", "memory"))

    assert every.mask.tolist() == [[True, True, True, True]]
    assert known.mask.tolist() == [[False, False, True, True]]
    assert cached.action_source("train", beliefs=("seen",)).gather().action_mask.tolist() == [
        [False, False, False, True]
    ]
    assert ConnectomeModelConfig(action_beliefs=("seen",)).action_beliefs == ("seen",)
    with pytest.raises(ValueError, match="belief"):
        ConnectomeModelConfig(action_beliefs=("guess",))


def test_visible_targets_ask_for_the_honey_in_view_at_the_sighting_angle() -> None:
    # Endgame E3: presence is the honey in view (visible, at least 2.5 degrees: the standard
    # in-view rule, ADR 0040), on every frame; the direction is trained where presence is 1.
    cached = cache([-1, 0, 1, 2])  # visible on every frame, at 0, 1.7, 3.3 and 5 degrees
    targets = cached.localisation_targets("train", "visible")
    assert targets.presence.tolist() == [[0.0, 0.0, 1.0, 1.0]]
    assert targets.mask.all()
    assert ConnectomeClipTrainingConfig(localisation_targets="visible").localisation_targets == (
        "visible"
    )
