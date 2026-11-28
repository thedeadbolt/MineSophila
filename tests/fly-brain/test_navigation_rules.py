"""ADR 0038: the rule navigator, a subsumption stack, on scripted percepts."""

import numpy as np
import pytest

from fly_brain.navigation.rules import GoalMemory, RuleNavigator
from fly_brain.navigation.types import RAY_OFFSETS_DEG, Percept

OPEN = np.full(18, 6.0, dtype=np.float32)


def percept(
    seen: float = 0.0,
    bearing: float = 0.0,
    distance: float | None = None,
    clearance: np.ndarray = OPEN,
) -> Percept:
    return Percept(seen, bearing, distance, np.asarray(clearance, dtype=np.float32))


def wall_ahead(blocks: float = 0.8) -> np.ndarray:
    clearance = OPEN.copy()
    clearance[3:6] = blocks  # the three rays around straight ahead
    return clearance


def test_it_turns_toward_a_seen_honey_and_walks_when_facing_it() -> None:
    navigator = RuleNavigator()

    right = navigator.act(percept(seen=1.0, bearing=40.0), {})
    assert right.turn_rate > 0
    assert right.forward < 0.5  # turn first when the honey is far to the side

    navigator.reset()
    ahead = navigator.act(percept(seen=1.0, bearing=2.0), {})
    assert ahead.forward == pytest.approx(1.0)
    assert abs(ahead.turn_rate) < 2.0
    assert navigator.last_behaviour == "approach"


def test_turns_never_exceed_the_motor_limit() -> None:
    command = RuleNavigator().act(percept(seen=1.0, bearing=-170.0), {})
    assert command.turn_rate == pytest.approx(-9.0)


def test_a_wall_ahead_turns_it_toward_the_open_side_even_with_the_honey_in_view() -> None:
    clearance = wall_ahead()
    clearance[:3] = 0.5  # left blocked too, right open
    navigator = RuleNavigator()

    command = navigator.act(percept(seen=1.0, bearing=0.0, distance=8.0, clearance=clearance), {})

    assert navigator.last_behaviour == "avoid"
    assert command.turn_rate > 0
    assert command.forward == pytest.approx(0.0)


def test_a_wall_beyond_the_honey_does_not_stop_the_approach() -> None:
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=0.0, distance=0.6, clearance=wall_ahead(0.8)), {})
    assert navigator.last_behaviour == "approach"


def test_a_drop_counts_as_blocked_like_a_wall() -> None:
    clearance = OPEN.copy()
    clearance[9 + 4] = 0.7  # a drop straight ahead
    navigator = RuleNavigator()
    navigator.act(percept(clearance=clearance), {})
    assert navigator.last_behaviour == "avoid"


def test_a_lost_honey_is_followed_by_its_remembered_bearing_corrected_for_turning() -> None:
    memory = GoalMemory()
    memory.update(percept(seen=1.0, bearing=30.0), yaw_rate=0.0)
    memory.update(percept(seen=0.0), yaw_rate=10.0)  # turned 10 degrees right
    assert memory.bearing_deg == pytest.approx(20.0)
    assert memory.ticks_since_seen == 1

    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=30.0), {"yaw_rate": 0.0})
    command = navigator.act(percept(seen=0.0), {"yaw_rate": 0.0})
    assert navigator.last_behaviour == "last_seen"
    assert command.turn_rate > 0


def test_memory_expires_and_it_explores_by_scanning_then_walking_into_open_space() -> None:
    navigator = RuleNavigator(memory_ticks=3, scan_ticks=4, walk_ticks=3)
    navigator.act(percept(seen=1.0, bearing=0.0), {})
    behaviours = [navigator.act(percept(), {}) and navigator.last_behaviour for _ in range(12)]
    assert behaviours[:3] == ["last_seen"] * 3
    explore = behaviours[3:]
    assert set(explore) == {"explore"}

    navigator = RuleNavigator(scan_ticks=4, walk_ticks=3)
    commands = [navigator.act(percept(), {}) for _ in range(7)]
    assert all(c.forward == 0.0 and c.turn_rate != 0.0 for c in commands[:4])  # scan in place
    assert all(c.forward > 0.0 for c in commands[4:])  # then walk


def test_ray_offsets_run_left_to_right() -> None:
    assert RAY_OFFSETS_DEG[0] < 0 < RAY_OFFSETS_DEG[-1]
    assert RAY_OFFSETS_DEG[4] == 0
