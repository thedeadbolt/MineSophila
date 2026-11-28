"""Policies the live loop drives (ADR 0038)."""

from dataclasses import dataclass, field

import numpy as np

from fly_brain.live.agent import AgentStep
from fly_brain.live.policy import EndToEndPolicy
from fly_brain.navigation.interfaces import Controller, Perception
from fly_brain.navigation.types import CLEARANCE_MAX_BLOCKS, Observation

__all__ = ["EndToEndPolicy", "ModularPolicy"]


@dataclass
class ModularPolicy:
    """Perception, then a controller (composite). The step it returns carries the percept
    for traces: presence, the honey's direction (forward, right, up) and the clearance as
    nearness, as the end-to-end agents report them."""

    perception: Perception
    controller: Controller
    last_behaviour: str = field(default="", init=False)

    def reset(self) -> None:
        self.perception.reset()
        self.controller.reset()
        self.last_behaviour = ""

    def step(self, observation: Observation) -> AgentStep:
        percept = self.perception.perceive(observation)
        command = self.controller.act(percept, observation.senses)
        self.last_behaviour = str(getattr(self.controller, "last_behaviour", ""))
        bearing = np.radians(percept.honey_bearing_deg)
        direction = np.array([np.cos(bearing), np.sin(bearing), 0.0], dtype=np.float32)
        nearness = 1.0 - np.clip(percept.clearance_blocks / CLEARANCE_MAX_BLOCKS, 0.0, 1.0)
        return AgentStep(
            float(percept.honey_seen),
            direction,
            np.array([command.forward, command.turn_rate, 0.0], dtype=np.float32),
            nearness.astype(np.float32),
        )
