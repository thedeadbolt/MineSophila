"""The rule navigator (ADR 0038): a subsumption stack (Brooks 1986). Behaviours are tried in
order and the first that answers wins: avoid walls and drops, approach the seen honey, go to
the last-seen bearing, explore. No learning: the learning is in perception."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fly_brain.navigation.types import (
    AHEAD_RAY,
    MAX_TURN_RATE,
    RAY_OFFSETS_DEG,
    Command,
    Percept,
)


def _turn_toward(bearing_deg: float, gain: float) -> float:
    return float(np.clip(gain * bearing_deg, -MAX_TURN_RATE, MAX_TURN_RATE))


@dataclass
class GoalMemory:
    """Where the honey was last seen, as a bearing kept current by the fly's own turning: a
    turn of r degrees to the right moves a fixed point r degrees to the left."""

    bearing_deg: float = 0.0
    ticks_since_seen: int = 10**9

    def reset(self) -> None:
        self.bearing_deg, self.ticks_since_seen = 0.0, 10**9

    def update(self, percept: Percept, yaw_rate: float, *, seen_above: float = 0.5) -> None:
        if percept.honey_seen >= seen_above:
            self.bearing_deg, self.ticks_since_seen = percept.honey_bearing_deg, 0
            return
        wrapped = (self.bearing_deg - yaw_rate + 180.0) % 360.0 - 180.0
        self.bearing_deg = float(wrapped)
        self.ticks_since_seen += 1


@dataclass
class RuleNavigator:
    """The controller. ``last_behaviour`` names the layer that answered, for the visualizer."""

    seen_above: float = 0.5
    turn_gain: float = 0.5
    face_within_deg: float = 25.0
    clear_blocks: float = 1.5
    memory_ticks: int = 60
    scan_ticks: int = 40  # 360 degrees at the turn limit
    walk_ticks: int = 40
    memory: GoalMemory = field(default_factory=GoalMemory)
    last_behaviour: str = field(default="", init=False)
    _explore_tick: int = field(default=0, init=False)
    _avoid_side: int = field(default=0, init=False)

    def reset(self) -> None:
        self.memory.reset()
        self.last_behaviour, self._explore_tick, self._avoid_side = "", 0, 0

    def act(self, percept: Percept, senses: Mapping[str, Any]) -> Command:
        yaw_rate = senses.get("yaw_rate", 0.0)
        self.memory.update(
            percept,
            float(yaw_rate) if isinstance(yaw_rate, int | float) else 0.0,
            seen_above=self.seen_above,
        )
        for name, behaviour in (
            ("avoid", self._avoid),
            ("approach", self._approach),
            ("last_seen", self._last_seen),
            ("explore", self._explore),
        ):
            command = behaviour(percept)
            if command is not None:
                self.last_behaviour = name
                if name != "explore":
                    self._explore_tick = 0
                return command.bounded()
        raise AssertionError("explore always answers")

    def _avoid(self, percept: Percept) -> Command | None:
        free = percept.free_blocks()
        if free[AHEAD_RAY] >= self.clear_blocks:
            self._avoid_side = 0
            return None
        seen = percept.honey_seen >= self.seen_above
        if (
            seen
            and percept.honey_distance is not None
            and percept.honey_distance <= free[AHEAD_RAY]
        ):
            return None  # the honey is nearer than the obstacle
        if self._avoid_side == 0:
            left, right = free[:AHEAD_RAY].max(), free[AHEAD_RAY + 1 :].max()
            self._avoid_side = 1 if right >= left else -1
        return Command(0.0, self._avoid_side * MAX_TURN_RATE)

    def _approach(self, percept: Percept) -> Command | None:
        if percept.honey_seen < self.seen_above:
            return None
        bearing = percept.honey_bearing_deg
        forward = 1.0 if abs(bearing) <= self.face_within_deg else 0.2
        return Command(forward, _turn_toward(bearing, self.turn_gain))

    def _last_seen(self, percept: Percept) -> Command | None:
        if self.memory.ticks_since_seen > self.memory_ticks:
            return None
        bearing = self.memory.bearing_deg
        forward = 1.0 if abs(bearing) <= self.face_within_deg else 0.0
        return Command(forward, _turn_toward(bearing, self.turn_gain))

    def _explore(self, percept: Percept) -> Command:
        tick = self._explore_tick % (self.scan_ticks + self.walk_ticks)
        self._explore_tick += 1
        if tick < self.scan_ticks:
            return Command(0.0, MAX_TURN_RATE)
        free = percept.free_blocks()
        best = float(RAY_OFFSETS_DEG[int(np.argmax(free))])
        return Command(1.0, _turn_toward(best, self.turn_gain))
