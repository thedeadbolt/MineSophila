"""The rule navigator (ADR 0038): a subsumption stack (Brooks 1986) of behaviour classes.

Each ``Behaviour`` looks at the ``Situation`` and proposes a command or passes; the navigator
tries them in order and the first that answers wins (a chain of responsibility). The default
order:

0. ``Unstick``: pressed against something without moving (a corner the rays miss): turn
   away and step off, then resume.
1. ``AvoidCollision``: a wall or drop just ahead stops the fly and turns it to the open side.
2. ``ApproachHoney``: the honey is in view and the way to it is open: turn first, then walk.
3. ``FollowWall``: the goal (seen or remembered) is behind a wall: follow the wall's edge until
   the way is clear (Bug2, Lumelsky and Stepanov 1987).
4. ``GoToGoal``: the goal is remembered and the way is clear: walk to where it should be.
5. ``Explore``: nothing known: scan in place, then walk into open space.

``GoalMemory`` keeps the honey's position relative to the fly by path integration, as insects
do. No learning here: the learning is in perception."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from fly_brain.navigation.types import (
    AHEAD_RAY,
    MAX_TURN_RATE,
    RAY_OFFSETS_DEG,
    RAYS,
    Command,
    Percept,
)

#: Distance assumed for a honey seen without a distance estimate.
UNKNOWN_DISTANCE_BLOCKS = 6.0
#: Turn rate per degree of bearing.
TURN_GAIN = 0.5
#: Within this bearing the fly walks; beyond it, it turns first.
FACE_WITHIN_DEG = 25.0
#: A ray shorter than this toward the goal counts as blocked (or the goal distance, if nearer).
BLOCKED_BLOCKS = 3.0
#: An obstacle within this of the goal's distance is the goal's own support (the column under
#: raised honey, whose face is half a block in front of the honey's centre), not a wall between.
SUPPORT_MARGIN_BLOCKS = 1.0


def _turn_toward(bearing_deg: float) -> float:
    return float(np.clip(TURN_GAIN * bearing_deg, -MAX_TURN_RATE, MAX_TURN_RATE))


def _sense(senses: Mapping[str, Any], name: str) -> float:
    value = senses.get(name, 0.0)
    return float(value) if isinstance(value, int | float) else 0.0


def _ray_toward(bearing_deg: float) -> int:
    return int(np.argmin(np.abs(RAY_OFFSETS_DEG - np.clip(bearing_deg, -80.0, 80.0))))


def _open_side(free: NDArray[np.float64], toward_deg: float = 0.0) -> int:
    """+1 (right) or -1 (left): the side with more room, or the goal's side when even."""
    left, right = float(free[:AHEAD_RAY].max()), float(free[AHEAD_RAY + 1 :].max())
    if abs(left - right) < 0.5:
        return 1 if toward_deg >= 0 else -1
    return 1 if right > left else -1


#: The rays reach 80 degrees either side; beyond that, the way to a goal cannot be judged.
RAY_REACH_DEG = 80.0


def _blocked(free: NDArray[np.float64], bearing_deg: float, distance: float) -> bool:
    """Whether something clearly in front of the goal blocks the way to it. A goal outside
    the rays (behind the fly) is never judged blocked: the fly turns toward it first."""
    if abs(bearing_deg) > RAY_REACH_DEG + 10.0:
        return False
    limit = min(BLOCKED_BLOCKS, distance - SUPPORT_MARGIN_BLOCKS)
    return bool(free[_ray_toward(bearing_deg)] < limit)


@dataclass(frozen=True)
class Situation:
    """What every behaviour sees: the percept, the free distance per ray (nearer of wall and
    drop) and the goal to head for (bearing in degrees, distance in blocks), seen or
    remembered, or None."""

    percept: Percept
    free: NDArray[np.float64]
    goal: tuple[float, float] | None
    senses: Mapping[str, Any] = field(default_factory=dict[str, Any])

    @property
    def honey_in_view(self) -> bool:
        return self.goal is not None and self.percept.honey_seen >= 0.5


class Behaviour(Protocol):
    name: str

    def reset(self) -> None: ...

    def propose(self, situation: Situation) -> Command | None: ...


@dataclass
class Unstick:
    """The bumper reflex: when the fly has been pressed against something without moving for
    ``stuck_ticks`` ticks (a corner the body catches on that the thin clearance rays miss), it
    turns toward the open side for ``turn_ticks`` and steps away for ``step_ticks``, then lets
    the other behaviours resume."""

    name: str = "unstick"
    stuck_ticks: int = 4
    turn_ticks: int = 6
    step_ticks: int = 5
    still_speed: float = 0.02
    _stuck: int = field(default=0, init=False)
    _escape: int = field(default=0, init=False)
    _side: int = field(default=0, init=False)

    def reset(self) -> None:
        self._stuck, self._escape, self._side = 0, 0, 0

    def propose(self, situation: Situation) -> Command | None:
        if self._escape > 0:
            self._escape -= 1
            if self._escape >= self.step_ticks:
                return Command(0.0, self._side * MAX_TURN_RATE)
            return Command(1.0, 0.0)
        bumped = _sense(situation.senses, "bumped") > 0
        moving = abs(_sense(situation.senses, "forward_speed")) > self.still_speed
        self._stuck = self._stuck + 1 if bumped and not moving else 0
        if self._stuck < self.stuck_ticks:
            return None
        self._stuck = 0
        goal = situation.goal
        # Away from the goal's side: the corner holding it back is on that side.
        self._side = -1 if goal is not None and goal[0] > 0 else 1
        if goal is None:
            self._side = _open_side(situation.free)
        self._escape = self.turn_ticks + self.step_ticks - 1
        return Command(0.0, self._side * MAX_TURN_RATE)


@dataclass
class AvoidCollision:
    """Stops the fly and turns it to the open side when it is about to hit a wall or fall off
    a drop (the arena's edge is a drop). It checks the way the fly is going: toward a visible
    honey within ``heading_check_blocks``, otherwise straight ahead. Walls stop it at
    ``wall_blocks``; drops only at ``drop_blocks``, so it can reach honey beside the edge."""

    name: str = "avoid"
    wall_blocks: float = 1.2
    drop_blocks: float = 0.5
    heading_check_blocks: float = 3.0
    _side: int = field(default=0, init=False)

    def reset(self) -> None:
        self._side = 0

    def propose(self, situation: Situation) -> Command | None:
        rays = np.asarray(situation.percept.clearance_blocks, dtype=np.float64)
        walls, drops = rays[:RAYS], rays[RAYS:]
        goal = situation.goal
        if (
            goal is not None
            and not situation.honey_in_view
            and drops[AHEAD_RAY] >= self.drop_blocks
        ):
            # A remembered goal: FollowWall takes the fly round the obstacle (it only steers
            # along open rays); turning away here fought GoToGoal turning back, forever.
            self._side = 0
            return None
        heading_to_goal = (
            situation.honey_in_view and goal is not None and goal[1] <= self.heading_check_blocks
        )
        ray = _ray_toward(goal[0]) if heading_to_goal and goal is not None else AHEAD_RAY
        wall_hit = walls[ray] < self.wall_blocks
        if wall_hit and goal is not None and situation.honey_in_view:
            wall_hit = goal[1] > walls[ray] + SUPPORT_MARGIN_BLOCKS  # not the honey or its support
        if not wall_hit and drops[ray] >= self.drop_blocks:
            self._side = 0
            return None
        if self._side == 0:
            self._side = _open_side(situation.free, goal[0] if goal else 0.0)
        return Command(0.0, self._side * MAX_TURN_RATE)


@dataclass
class ApproachHoney:
    name: str = "approach"

    def reset(self) -> None:
        return None

    def propose(self, situation: Situation) -> Command | None:
        if not situation.honey_in_view or situation.goal is None:
            return None
        bearing, distance = situation.goal
        if _blocked(situation.free, bearing, distance):
            return None
        forward = 1.0 if abs(bearing) <= FACE_WITHIN_DEG else 0.2
        return Command(forward, _turn_toward(bearing))


@dataclass
class FollowWall:
    """Bug2 (Lumelsky and Stepanov 1987): on meeting an obstacle between it and the goal, the
    fly follows the obstacle's edge on one side, and only lets go once the way to the goal is
    clear **and** it is ``progress_blocks`` closer than where it met the obstacle. Without that
    leave rule it lets go at a U's outer corner, heads back into the closed side and loops.
    While following it steers to the open ray nearest straight ahead on its side, which hugs
    the edge around corners. It gives up after ``max_ticks`` and tries the other side."""

    name: str = "follow_wall"
    progress_blocks: float = 0.5
    max_ticks: int = 150
    _side: int = field(default=0, init=False)
    _start_distance: float | None = field(default=None, init=False)
    _ticks: int = field(default=0, init=False)

    def reset(self) -> None:
        self._side, self._start_distance, self._ticks = 0, None, 0

    def propose(self, situation: Situation) -> Command | None:
        goal, free = situation.goal, situation.free
        if goal is None:
            self.reset()
            return None
        blocked = _blocked(free, goal[0], goal[1])
        if self._start_distance is None:
            if not blocked:
                return None
            self._start_distance, self._ticks = goal[1], 0
            self._side = _open_side(free, goal[0])
        elif not blocked and goal[1] < self._start_distance - self.progress_blocks:
            self.reset()  # Bug2's leave rule: clear and closer than where it met the wall
            return None
        self._ticks += 1
        if self._ticks > self.max_ticks:
            self._side, self._ticks, self._start_distance = -self._side, 0, goal[1]
        rays = range(AHEAD_RAY, AHEAD_RAY + 5) if self._side > 0 else range(AHEAD_RAY, -1, -1)
        for ray in rays:
            if free[ray] >= BLOCKED_BLOCKS:
                return Command(0.6, _turn_toward(float(RAY_OFFSETS_DEG[ray])))
        return Command(0.0, self._side * MAX_TURN_RATE)


@dataclass
class GoToGoal:
    name: str = "go_to_goal"

    def reset(self) -> None:
        return None

    def propose(self, situation: Situation) -> Command | None:
        if situation.goal is None:
            return None
        bearing = situation.goal[0]
        forward = 1.0 if abs(bearing) <= FACE_WITHIN_DEG else 0.0
        return Command(forward, _turn_toward(bearing))


@dataclass
class Explore:
    name: str = "explore"
    scan_ticks: int = 40  # 360 degrees at the turn limit
    walk_ticks: int = 40
    _tick: int = field(default=0, init=False)

    def reset(self) -> None:
        self._tick = 0

    def propose(self, situation: Situation) -> Command:
        tick = self._tick % (self.scan_ticks + self.walk_ticks)
        self._tick += 1
        if tick < self.scan_ticks:
            return Command(0.0, MAX_TURN_RATE)
        best = float(RAY_OFFSETS_DEG[int(np.argmax(situation.free))])
        return Command(1.0, _turn_toward(best))


@dataclass
class GoalMemory:
    """The honey's position in the fly's frame (``forward``, ``right``, in blocks), kept
    current by path integration from the sensed forward and strafe speeds and yaw rate. A turn
    of r degrees to the right rotates a fixed point r degrees to the left."""

    forward: float = 0.0
    right: float = 0.0
    has_goal: bool = False
    ticks_since_seen: int = 10**9
    reached_blocks: float = 0.7

    def reset(self) -> None:
        self.forward, self.right, self.has_goal, self.ticks_since_seen = 0.0, 0.0, False, 10**9

    @property
    def bearing_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.right, self.forward)))

    @property
    def distance(self) -> float:
        return float(np.hypot(self.forward, self.right))

    def update(
        self, percept: Percept, senses: Mapping[str, Any], *, seen_above: float = 0.5
    ) -> None:
        if percept.honey_seen >= seen_above:
            distance = percept.honey_distance or UNKNOWN_DISTANCE_BLOCKS
            angle = np.radians(percept.honey_bearing_deg)
            self.forward = float(distance * np.cos(angle))
            self.right = float(distance * np.sin(angle))
            self.has_goal, self.ticks_since_seen = True, 0
            return
        if not self.has_goal:
            return
        forward = self.forward - _sense(senses, "forward_speed")
        right = self.right - _sense(senses, "strafe_speed")
        turn = np.radians(_sense(senses, "yaw_rate"))
        cos, sin = float(np.cos(turn)), float(np.sin(turn))
        self.forward, self.right = cos * forward + sin * right, -sin * forward + cos * right
        self.ticks_since_seen += 1
        if self.distance <= self.reached_blocks:
            self.has_goal = False  # arrived where it was, and it is not here


def default_behaviours(scan_ticks: int = 40, walk_ticks: int = 40) -> list[Behaviour]:
    return [
        Unstick(),
        AvoidCollision(),
        ApproachHoney(),
        FollowWall(),
        GoToGoal(),
        Explore(scan_ticks=scan_ticks, walk_ticks=walk_ticks),
    ]


@dataclass
class RuleNavigator:
    """The controller: ``behaviours`` in order, the first answer wins. ``last_behaviour``
    names the one that answered, for traces and the visualizer."""

    behaviours: Sequence[Behaviour] | None = None
    memory_ticks: int = 300
    scan_ticks: int = 40
    walk_ticks: int = 40
    seen_above: float = 0.5
    memory: GoalMemory = field(default_factory=GoalMemory)
    last_behaviour: str = field(default="", init=False)

    def __post_init__(self) -> None:
        if self.behaviours is None:
            self.behaviours = default_behaviours(self.scan_ticks, self.walk_ticks)

    def reset(self) -> None:
        self.memory.reset()
        for behaviour in self._stack():
            behaviour.reset()
        self.last_behaviour = ""

    def _stack(self) -> Sequence[Behaviour]:
        assert self.behaviours is not None
        return self.behaviours

    def _goal(self, percept: Percept) -> tuple[float, float] | None:
        if percept.honey_seen >= self.seen_above:
            return percept.honey_bearing_deg, percept.honey_distance or UNKNOWN_DISTANCE_BLOCKS
        if self.memory.has_goal and self.memory.ticks_since_seen <= self.memory_ticks:
            return self.memory.bearing_deg, self.memory.distance
        return None

    def act(self, percept: Percept, senses: Mapping[str, Any]) -> Command:
        self.memory.update(percept, senses, seen_above=self.seen_above)
        situation = Situation(percept, percept.free_blocks(), self._goal(percept), senses)
        for behaviour in self._stack():
            command = behaviour.propose(situation)
            if command is not None:
                self.last_behaviour = behaviour.name
                return command.bounded()
        self.last_behaviour = "none"
        return Command(0.0, 0.0)
