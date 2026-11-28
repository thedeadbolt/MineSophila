"""The interfaces of modular navigation (ADR 0038). Structural (``typing.Protocol``), so
existing classes fit without inheriting from anything."""

from collections.abc import Mapping
from typing import Any, Protocol

from fly_brain.live.agent import AgentStep
from fly_brain.navigation.types import Command, Observation, Percept


class Perception(Protocol):
    def reset(self) -> None: ...

    def perceive(self, observation: Observation) -> Percept: ...


class Controller(Protocol):
    def reset(self) -> None: ...

    def act(self, percept: Percept, senses: Mapping[str, Any]) -> Command: ...


class Policy(Protocol):
    """What the live loop drives. It returns an ``AgentStep`` so traces and videos keep
    working: actions in the teacher's columns (forward, turn rate, pitch rate)."""

    def reset(self) -> None: ...

    def step(self, observation: Observation) -> AgentStep: ...
