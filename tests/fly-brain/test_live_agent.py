# pyright: reportUnknownMemberType=false
from typing import Any

import numpy as np
import pytest

from fly_brain.live import BrainAgent
from fly_brain.models import ConnectomeClipModel


def test_agent_stepping_frame_by_frame_matches_the_offline_model(clip_parts: Any) -> None:
    model = ConnectomeClipModel(clip_parts.brain, 2, action_head=clip_parts.head)
    parameters = model.initialize(4)
    batch = clip_parts.batch
    offline = model.run(parameters, batch.features[:1], batch.time_mask[:1])
    actions = model.predict_actions(parameters, batch.features[:1], batch.time_mask[:1])
    agent = BrainAgent(model, parameters)

    steps = [agent.step(batch.features[0, t]) for t in range(batch.time_steps)]

    np.testing.assert_allclose(
        [s.presence_probability for s in steps], offline.presence_probability[0], rtol=1e-5
    )
    np.testing.assert_allclose([s.direction for s in steps], offline.direction[0], atol=1e-5)
    np.testing.assert_allclose([s.actions for s in steps], actions[0], atol=1e-4)


def test_agent_reset_restores_the_initial_state(clip_parts: Any) -> None:
    model = ConnectomeClipModel(clip_parts.brain, 2, action_head=clip_parts.head)
    agent = BrainAgent(model, model.initialize(0))
    frame = clip_parts.batch.features[0, 0]

    first = agent.step(frame)
    agent.step(frame)
    agent.reset()

    np.testing.assert_allclose(agent.step(frame).actions, first.actions, atol=1e-6)
    with pytest.raises(ValueError, match="port values"):
        agent.step(np.zeros(3, dtype=np.float32))


def test_a_perception_only_brain_steps_live_as_it_runs_offline(clip_parts: Any) -> None:
    """Endgame E3 parity: a model with no action head (the connectome as perception) gives
    the same presence and direction frame by frame live as the training code's run."""
    model = ConnectomeClipModel(clip_parts.brain, 2)
    parameters = model.initialize(3)
    batch = clip_parts.batch
    offline = model.run(parameters, batch.features[:1], batch.time_mask[:1])
    agent = BrainAgent(model, parameters)

    steps = [agent.step(batch.features[0, t]) for t in range(batch.time_steps)]

    np.testing.assert_allclose(
        [s.presence_probability for s in steps], offline.presence_probability[0], rtol=1e-5
    )
    np.testing.assert_allclose([s.direction for s in steps], offline.direction[0], atol=1e-5)
    assert all(s.actions.shape == (0,) for s in steps)


def test_a_perception_only_run_gets_no_action_head_live() -> None:
    """Endgame E5/E6: the visual-only connectome (no action components) is driven live as
    perception, so its live session builds no action head, as its training did."""
    from types import SimpleNamespace
    from typing import cast

    from fly_brain.cli.build import optional_action_head
    from fly_brain.models.connectome import ConnectomeModelConfig

    config = cast(
        ConnectomeModelConfig, SimpleNamespace(action_components=(), action_cell_types=())
    )
    assert optional_action_head(cast(Any, None), {}, config, None) is None
