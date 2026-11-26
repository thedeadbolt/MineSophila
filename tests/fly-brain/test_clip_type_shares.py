# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Audit 8: the action loss share of each clip type, and how long the brain's state matters."""

import jax.numpy as jnp
import numpy as np
import pytest

from fly_brain.datasets import CachedClipDataset
from fly_brain.models.temporal import ActionTemporalBatch, scaled_action_loss
from fly_brain.tasks.memory import state_memory


def cache() -> CachedClipDataset:
    # Two short approach clips (2 frames each) and one long no-honey clip (6 frames).
    frames = 10
    return CachedClipDataset(
        sensory_features=np.zeros((frames, 2), np.float32),
        motion_context=np.zeros((frames, 17), np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=np.ones(frames, bool),
        teacher_actions=np.zeros((frames, 6), np.float32),
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, 2, 4, 10]),
        clip_ids=("a", "b", "c"),
        scene_ids=("a", "b", "c"),
        splits=("train",) * 3,
        clip_types=("approach", "approach", "no_honey"),
        metadata={},
    )


def test_the_frame_share_per_clip_type_is_measured() -> None:
    assert cache().clip_type_frame_shares("train") == {"approach": 0.4, "no_honey": 0.6}


def test_each_clip_type_gets_its_chosen_share_of_the_action_loss() -> None:
    cached = cache()

    targets = cached.action_targets("train", clip_type_shares={"approach": 0.75, "no_honey": 0.25})

    assert targets.weights is not None
    weights = targets.weights[targets.mask]
    types = np.repeat(["approach", "approach", "no_honey"], [2, 2, 6])
    share = {t: weights[types == t].sum() / weights.sum() for t in ("approach", "no_honey")}
    assert share == pytest.approx({"approach": 0.75, "no_honey": 0.25})
    with pytest.raises(ValueError, match="no_honey"):
        cached.action_targets("train", clip_type_shares={"approach": 1.0})


def test_the_gru_source_carries_the_same_weights() -> None:
    source = cache().action_source("train", clip_type_shares={"approach": 0.5, "no_honey": 0.5})

    batch = source.gather()

    assert batch.action_weights is not None
    by_clip = (batch.action_weights * batch.action_mask).sum(axis=1)
    assert by_clip[:2].sum() == pytest.approx(by_clip[2])


def test_weights_scale_the_scaled_action_loss() -> None:
    raw = jnp.zeros((1, 2, 1), jnp.float32)
    targets = jnp.array([[[1.0], [0.0]]], jnp.float32)  # error only on the first frame
    jmask = jnp.ones((1, 2), bool)
    plain = float(scaled_action_loss(raw, jmask, targets, (1.0,)))
    weighted = float(scaled_action_loss(raw, jmask, targets, (1.0,), jnp.array([[3.0, 1.0]])))
    mask = np.ones((1, 2), bool)
    assert weighted == pytest.approx(plain * 2 * 3.0 / 4.0)
    ActionTemporalBatch(
        np.zeros((1, 2, 1), np.float32), mask, mask, np.zeros((1, 2, 6), np.float32),
        np.ones((1, 2), np.float32),
    )  # fmt: skip


def test_state_memory_is_how_long_a_reset_changes_the_output() -> None:
    # A running mean over the last 3 frames forgets a reset after 3 frames.
    def run(features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.zeros_like(features)
        for t in range(features.shape[1]):
            out[:, t] = features[:, max(0, t - 2) : t + 1].mean(axis=1)
        return out

    features = np.random.default_rng(0).uniform(1.0, 2.0, (4, 20, 1)).astype(np.float32)

    memory = state_memory(run, features, np.ones((4, 20), bool), starts=(8,), lags=6)

    curve = memory["starts"]["8"]["relative_difference"]
    assert curve[0] > 0
    assert curve[1] > 0
    assert curve[2:] == pytest.approx([0.0] * 4)
    assert memory["starts"]["8"]["horizon"] == 2
