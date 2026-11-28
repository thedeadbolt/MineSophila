"""The end-to-end policy (ADR 0038): a trained model's encoder and agent as a ``Policy``, so the
live loop has one path. Kept in ``live`` (and re-exported by ``navigation.policies``) because
the live loop builds it."""

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.live.agent import AgentStep
from fly_brain.live.dagger import DaggerRecorder
from fly_brain.live.inputs import EpisodeInputs
from fly_brain.live.reflex import AvoidanceReflex
from fly_brain.navigation.types import Observation


class Encoder(Protocol):
    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]: ...


class PartsEncoder(Encoder, Protocol):
    def encode_parts(
        self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]
    ) -> tuple[NDArray[np.float32], list[float]]: ...

    def compose(self, ports: NDArray[np.float32], motion: list[float]) -> NDArray[np.float32]: ...


class Agent(Protocol):
    def reset(self) -> None: ...

    def step(self, port_values: NDArray[np.float32]) -> AgentStep: ...


@dataclass
class EndToEndPolicy:
    """Encode the frame, step the agent, then optionally adjust by the avoidance reflex
    (ADR 0034), keep the inputs (``trace-live``) and record DAgger data. The returned step
    carries the final actions. ``last_encode_ms`` times the encoding for traces."""

    encoder: Encoder
    agent: Agent
    reflex: AvoidanceReflex | None = None
    inputs: EpisodeInputs | None = None
    recorder: DaggerRecorder | None = None
    last_encode_ms: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self.agent.reset()
        if self.reflex is not None:
            self.reflex.reset()

    def step(self, observation: Observation) -> AgentStep:
        started = time.perf_counter()
        if self.recorder is None:
            values = self.encoder.encode(observation.frame, observation.senses)
        else:
            parts = cast(PartsEncoder, self.encoder)
            ports, motion = parts.encode_parts(observation.frame, observation.senses)
            values = parts.compose(ports, motion)
            self.recorder.add(
                ports, motion, dict(observation.truth or {}), observation.teacher_label
            )
        self.last_encode_ms = 1000 * (time.perf_counter() - started)
        output = self.agent.step(values)
        actions = output.actions
        if self.reflex is not None:
            if output.clearance is None:
                raise ValueError("the avoidance reflex needs a model with a clearance readout")
            actions = self.reflex.apply(actions, output.clearance)
        if self.inputs is not None:
            self.inputs.add(values, output, actions)
        return output._replace(actions=actions)
