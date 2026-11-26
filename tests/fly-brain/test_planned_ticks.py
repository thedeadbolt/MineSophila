"""Approach issue 4: the teacher's A* ticks are labelled, reported apart, and can be left out."""

from pathlib import Path
from typing import Any

import numpy as np

from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import align_commands_to_observations, clip_planned
from fly_brain.models import ConnectomeModelConfig
from fly_brain.tasks.action_eval import evaluate_clip_actions


def tick(index: int, planned: bool | None) -> dict[str, Any]:
    labels: dict[str, Any] = {"senses": {}}
    if planned is not None:
        labels["teacher"] = {"turn_rate": 0.0}
        if planned:
            labels["planned"] = True
    return {"tick": index, "tick_labels": labels}


def test_planned_flags_move_with_their_command() -> None:
    records = [tick(0, None), tick(1, False), tick(2, True), tick(3, True)]
    _, _, source = align_commands_to_observations(
        records, np.zeros((4, 6), np.float32), np.array([0, 1, 1, 1], bool)
    )

    # Row 1's command is tick 2's, which the planner gave.
    assert clip_planned(records, source).tolist() == [False, True, True, False]


def cache() -> CachedClipDataset:
    frames = 4
    return CachedClipDataset(
        sensory_features=np.zeros((frames, 1), np.float32),
        motion_context=np.zeros((frames, 17), np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=np.ones(frames, bool),
        teacher_actions=np.zeros((frames, 6), np.float32),
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, frames]),
        clip_ids=("a",),
        scene_ids=("a",),
        splits=("test",),
        clip_types=("approach",),
        metadata={},
        planned=np.array([False, True, True, False]),
    )


def test_planned_flags_round_trip_and_an_arm_leaves_them_out(tmp_path: Path) -> None:
    path = tmp_path / "clips.npz"
    cache().save(path)
    loaded = CachedClipDataset.load(path)

    assert loaded.planned.tolist() == [False, True, True, False]
    assert loaded.action_targets("test", exclude_planned=True).mask.tolist() == [
        [True, False, False, True]
    ]
    assert loaded.clip_type_frame_shares("test") == {"approach": 1.0}
    assert loaded.planned_share("test") == 0.5
    assert ConnectomeModelConfig().action_exclude_planned is False


def test_the_evaluator_scores_planned_ticks_apart() -> None:
    cached = cache()
    layout = cached.action_evaluation("test")

    report = evaluate_clip_actions(np.zeros((1, 4, 3), np.float32), layout, bootstrap=0)

    assert report["planned"]["frames"] == 2
    assert report["not_planned"]["frames"] == 2
