"""The stateful inference shell for live control (Slice 10).

``BrainAgent`` holds immutable trained parameters and the current explicit ``BrainState``. Each
``step`` runs one frame through ``frame_outputs``, the same function offline clip training and
evaluation use, so live and offline inference cannot drift apart.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.connectome import BrainParameters, BrainState
from fly_brain.models.connectome_clips import (
    ConnectomeClipModel,
    _effective_parameters,  # pyright: ignore[reportPrivateUsage]
    frame_outputs,
)


class AgentStep(NamedTuple):
    presence_probability: float
    direction: NDArray[np.float32]  # (3,) unit vector: forward, right, up
    actions: NDArray[np.float32]  # (action columns,) in teacher units
    # (18,) predicted ray nearness (ADR 0034), or None without a clearance readout
    clearance: NDArray[np.float32] | None = None


def _agent_frame(
    effective: BrainParameters,
    state: BrainState,
    values: jax.Array,
    *,
    model: ConnectomeClipModel,
) -> tuple[BrainState, jax.Array, jax.Array, jax.Array]:
    active = jnp.ones((1,), dtype=jnp.bool_)
    next_state, outputs = frame_outputs(effective, state, values, active, model=model)
    raw = outputs["readout"] @ effective.readout_weights + effective.readout_bias
    clearance = outputs["clearance"][0] if "clearance" in outputs else jnp.zeros((0,))
    return next_state, raw[0], outputs["actions"][0], clearance


@dataclass
class BrainAgent:
    """One fly brain, stepped one frame at a time."""

    model: ConnectomeClipModel
    parameters: BrainParameters
    _effective: BrainParameters = field(init=False, repr=False)
    _state: BrainState = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.model.action_head is None:
            raise ValueError("a live agent needs a model with an action head")
        self._effective = _effective_parameters(self.parameters, self.model)
        self._frame = jax.jit(partial(_agent_frame, model=self.model))
        self._scales = np.asarray(self.model.action_head.scales, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        """Start a new episode from the brain's resting state."""
        self._state = self.model.brain.initialize_state(1)

    def step(self, port_values: NDArray[np.float32]) -> AgentStep:
        values = np.asarray(port_values, dtype=np.float32)
        if values.shape != (self.model.brain.input_width,):
            raise ValueError(
                f"port values must have shape ({self.model.brain.input_width},), got {values.shape}"
            )
        self._state, raw, actions, clearance = self._frame(
            self._effective, self._state, jnp.asarray(values)[None]
        )
        raw_values = np.asarray(raw, dtype=np.float64)
        direction = raw_values[1:4]
        direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
        return AgentStep(
            float(1.0 / (1.0 + np.exp(-raw_values[0]))),
            direction.astype(np.float32),
            (np.asarray(actions, dtype=np.float32) * self._scales).astype(np.float32),
            None if self.model.clearance_head is None else np.asarray(clearance, dtype=np.float32),
        )


@dataclass
class ConstantAgent:
    """A control policy: the same command every tick, blind to the frame (for example the
    teacher's mean command, so a live score can be compared with walking straight on)."""

    actions: NDArray[np.float32]

    def reset(self) -> None:
        return None

    def step(self, port_values: NDArray[np.float32]) -> AgentStep:
        return AgentStep(
            0.0, np.zeros(3, dtype=np.float32), np.asarray(self.actions, dtype=np.float32)
        )
