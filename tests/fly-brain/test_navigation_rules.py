"""ADR 0038: the rule navigator, a subsumption stack, on scripted percepts."""

import numpy as np
import pytest

from fly_brain.navigation.rules import GoalMemory, RuleNavigator, Situation
from fly_brain.navigation.types import RAY_OFFSETS_DEG, Command, Percept

OPEN = np.full(18, 6.0, dtype=np.float32)


def percept(
    seen: float = 0.0,
    bearing: float = 0.0,
    distance: float | None = None,
    clearance: np.ndarray = OPEN,
) -> Percept:
    return Percept(seen, bearing, distance, np.asarray(clearance, dtype=np.float32))


def blocked(rays: range | list[int], blocks: float = 0.8) -> np.ndarray:
    clearance = OPEN.copy()
    clearance[list(rays)] = blocks
    return clearance


def still(yaw: float = 0.0, forward: float = 0.0) -> dict[str, float]:
    return {"yaw_rate": yaw, "forward_speed": forward}


def test_it_turns_toward_a_seen_honey_first_and_walks_once_facing_it() -> None:
    navigator = RuleNavigator()

    right = navigator.act(percept(seen=1.0, bearing=40.0, distance=8.0), still())
    assert right.turn_rate > 0
    assert right.forward < 0.5

    navigator.reset()
    ahead = navigator.act(percept(seen=1.0, bearing=2.0, distance=8.0), still())
    assert ahead.forward == pytest.approx(1.0)
    assert abs(ahead.turn_rate) < 2.0
    assert navigator.last_behaviour == "approach"


def test_turns_never_exceed_the_motor_limit() -> None:
    command = RuleNavigator().act(percept(seen=1.0, bearing=-170.0, distance=5.0), still())
    assert command.turn_rate == pytest.approx(-9.0)


def test_an_imminent_collision_stops_it_and_turns_it_toward_the_open_side() -> None:
    clearance = blocked(range(0, 6), 0.5)  # left and ahead blocked, right open
    navigator = RuleNavigator()

    command = navigator.act(percept(clearance=clearance), still())

    assert navigator.last_behaviour == "avoid"
    assert command.turn_rate > 0
    assert command.forward == pytest.approx(0.0)


def test_a_wall_beyond_the_honey_does_not_stop_the_approach() -> None:
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, distance=0.6, clearance=blocked(range(3, 6), 0.8)), still())
    assert navigator.last_behaviour == "approach"


def test_a_drop_counts_as_blocked_like_a_wall() -> None:
    clearance = OPEN.copy()
    clearance[9 + 4] = 0.3  # right at a drop straight ahead
    navigator = RuleNavigator()
    navigator.act(percept(clearance=clearance), still())
    assert navigator.last_behaviour == "avoid"


def test_goal_memory_keeps_the_honey_by_path_integration() -> None:
    memory = GoalMemory()
    memory.update(percept(seen=1.0, bearing=0.0, distance=5.0), still())
    memory.update(percept(), still(forward=2.0))  # walked 2 blocks toward it
    assert memory.distance == pytest.approx(3.0)
    assert memory.bearing_deg == pytest.approx(0.0, abs=1e-9)

    memory.update(percept(), still(yaw=90.0))  # turned 90 degrees right
    assert memory.bearing_deg == pytest.approx(-90.0)
    assert memory.distance == pytest.approx(3.0)
    assert memory.ticks_since_seen == 2


def test_a_lost_honey_is_walked_to_from_memory() -> None:
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=30.0, distance=6.0), still())
    command = navigator.act(percept(), still())
    assert navigator.last_behaviour == "go_to_goal"
    assert command.turn_rate > 0


def test_a_wall_between_it_and_the_remembered_honey_is_followed_around() -> None:
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=0.0, distance=8.0), still())
    # Honey now hidden; a wall ahead (rays -20 to 20 degrees) 2.5 blocks away, open to the right.
    wall = blocked(range(3, 6), 2.5)
    command = navigator.act(percept(clearance=wall), still())

    assert navigator.last_behaviour == "follow_wall"
    assert command.turn_rate > 0  # around the wall on its open side
    assert command.forward > 0


def test_wall_following_ends_once_the_way_is_clear_and_the_fly_is_closer() -> None:
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=0.0, distance=8.0), still())
    navigator.act(percept(clearance=blocked(range(3, 6), 2.5)), still())
    assert navigator.last_behaviour == "follow_wall"

    navigator.act(percept(), still())  # clear, but no closer: Bug2 keeps following
    assert navigator.last_behaviour == "follow_wall"

    navigator.act(percept(), still(forward=1.0))  # clear and a block closer: let go
    assert navigator.last_behaviour == "go_to_goal"


def test_memory_expires_and_it_explores_by_scanning_then_walking_into_open_space() -> None:
    navigator = RuleNavigator(memory_ticks=3, scan_ticks=4, walk_ticks=3)
    navigator.act(percept(seen=1.0, bearing=0.0, distance=50.0), still())
    behaviours: list[str] = []
    for _ in range(10):
        navigator.act(percept(), still())
        behaviours.append(navigator.last_behaviour)
    assert behaviours[:3] == ["go_to_goal"] * 3
    assert set(behaviours[3:]) == {"explore"}

    navigator = RuleNavigator(scan_ticks=4, walk_ticks=3)
    commands = [navigator.act(percept(), still()) for _ in range(7)]
    assert all(c.forward == 0.0 and c.turn_rate != 0.0 for c in commands[:4])  # scan in place
    assert all(c.forward > 0.0 for c in commands[4:])  # then walk


def test_a_reached_goal_memory_is_forgotten() -> None:
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=0.0, distance=2.0), still())
    navigator.act(percept(), still(forward=2.0))  # walked onto where it was
    assert navigator.memory.has_goal is False


def test_ray_offsets_run_left_to_right() -> None:
    assert RAY_OFFSETS_DEG[0] < 0 < RAY_OFFSETS_DEG[-1]
    assert RAY_OFFSETS_DEG[4] == 0


def situation(p: Percept, goal: tuple[float, float] | None = None) -> Situation:
    return Situation(p, p.free_blocks(), goal)


def test_each_behaviour_answers_alone_or_passes() -> None:
    from fly_brain.navigation.rules import (
        ApproachHoney,
        AvoidCollision,
        Explore,
        FollowWall,
        GoToGoal,
    )

    clear = percept()
    assert AvoidCollision().propose(situation(clear)) is None
    assert (
        AvoidCollision().propose(situation(percept(clearance=blocked(range(3, 6), 0.5))))
        is not None
    )

    seen = percept(seen=1.0, bearing=10.0, distance=5.0)
    assert ApproachHoney().propose(situation(seen, (10.0, 5.0))) is not None
    assert ApproachHoney().propose(situation(clear, (10.0, 5.0))) is None  # not seen now

    walled = percept(clearance=blocked(range(3, 6), 2.5))
    assert FollowWall().propose(situation(walled, (0.0, 8.0))) is not None
    assert FollowWall().propose(situation(clear, (0.0, 8.0))) is None  # way clear
    assert FollowWall().propose(situation(walled)) is None  # no goal

    assert GoToGoal().propose(situation(clear, (30.0, 6.0))) is not None
    assert GoToGoal().propose(situation(clear)) is None

    assert Explore().propose(situation(clear)) is not None  # always answers


def test_the_navigator_takes_any_ordered_list_of_behaviours() -> None:
    from fly_brain.navigation.rules import Explore

    only_explore = RuleNavigator(behaviours=[Explore(scan_ticks=2, walk_ticks=2)])
    only_explore.act(percept(seen=1.0, bearing=0.0, distance=5.0), still())
    assert only_explore.last_behaviour == "explore"


def test_the_column_under_a_raised_honey_is_its_support_not_an_obstacle() -> None:
    # Raised honey 2 blocks away; the ray toward it hits its column 1.5 blocks away (the face
    # is half a block in front of the honey's centre). It must keep approaching, not circle.
    column = blocked([4], 1.5)
    navigator = RuleNavigator()

    command = navigator.act(percept(seen=1.0, bearing=0.0, distance=2.0, clearance=column), still())
    assert navigator.last_behaviour == "approach"
    assert command.forward > 0

    # Right at the column: still approaching, not avoiding.
    close = blocked([4], 0.6)
    navigator.act(percept(seen=1.0, bearing=0.0, distance=1.1, clearance=close), still())
    assert navigator.last_behaviour == "approach"


def test_a_wall_well_in_front_of_the_honey_is_still_an_obstacle() -> None:
    wall = blocked(range(3, 6), 2.0)  # 2 blocks ahead, honey 6 away behind it
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=0.0, distance=6.0, clearance=wall), still())
    assert navigator.last_behaviour == "follow_wall"


def test_a_honey_at_the_arena_edge_is_approached_past_the_edge_beside_it() -> None:
    # The honey is 1.8 blocks away, 20 degrees right; its block reads as a wall 1.3 away on
    # that ray. Straight ahead, the arena edge (a drop) is 0.9 away. Head for the honey.
    clearance = OPEN.copy()
    clearance[5] = 1.3  # the honey block, 20 degrees right
    clearance[9 + 4] = 0.9  # the arena edge straight ahead
    navigator = RuleNavigator()

    command = navigator.act(
        percept(seen=1.0, bearing=20.0, distance=1.8, clearance=clearance), still()
    )

    assert navigator.last_behaviour == "approach"
    assert command.turn_rate > 0


def test_a_drop_only_stops_the_fly_at_the_very_edge() -> None:
    near_drop = OPEN.copy()
    near_drop[9 + 4] = 0.9
    navigator = RuleNavigator()
    navigator.act(percept(clearance=near_drop), still())
    assert navigator.last_behaviour != "avoid"

    at_edge = OPEN.copy()
    at_edge[9 + 4] = 0.3
    navigator.act(percept(clearance=at_edge), still())
    assert navigator.last_behaviour == "avoid"


def test_collision_is_checked_on_the_way_to_a_visible_honey_not_straight_ahead() -> None:
    # A wall corner straight ahead (1.0), the honey 2.5 away 20 degrees right, its way clear.
    clearance = OPEN.copy()
    clearance[4] = 1.0
    navigator = RuleNavigator()

    command = navigator.act(
        percept(seen=1.0, bearing=20.0, distance=2.5, clearance=clearance), still()
    )

    assert navigator.last_behaviour == "approach"
    assert command.turn_rate > 0


def test_a_goal_behind_the_fly_is_turned_toward_before_any_wall_following() -> None:
    # The remembered honey is 130 degrees to the left, outside the rays (-80 to 80). A wall
    # runs along the left side. Turn toward the goal; do not wall-follow away from it.
    wall_left = blocked(range(0, 3), 1.5)
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=-130.0, distance=5.0), still())

    command = navigator.act(percept(clearance=wall_left), still())

    assert navigator.last_behaviour == "go_to_goal"
    assert command.turn_rate < 0


def test_a_fly_stuck_against_something_backs_off_and_then_resumes() -> None:
    # Pressed against a corner: bumped every tick, not moving, honey just past it.
    navigator = RuleNavigator()
    honey = percept(seen=1.0, bearing=-15.0, distance=1.9)
    stuck = {"yaw_rate": 0.0, "forward_speed": 0.0, "bumped": 1.0}
    behaviours: list[str] = []
    commands: list[Command] = []
    for _ in range(12):
        commands.append(navigator.act(honey, stuck))
        behaviours.append(navigator.last_behaviour)

    assert "unstick" in behaviours  # noticed within a few ticks
    first = behaviours.index("unstick")
    assert first <= 5
    assert any(abs(c.turn_rate) > 0 for c in commands[first:])  # turns away

    free = {"yaw_rate": 0.0, "forward_speed": 0.2, "bumped": 0.0}
    for _ in range(12):
        navigator.act(honey, free)
    assert navigator.last_behaviour == "approach"  # back to the honey


def test_a_moving_fly_is_never_unstuck() -> None:
    navigator = RuleNavigator()
    moving = {"yaw_rate": 0.0, "forward_speed": 0.2, "bumped": 1.0}  # brushing a wall
    for _ in range(10):
        navigator.act(percept(seen=1.0, bearing=0.0, distance=5.0), moving)
    assert navigator.last_behaviour == "approach"


def test_wall_following_only_lets_go_once_closer_than_where_it_started() -> None:
    # Bug2's leave rule, for a honey inside a U: at the U's outer corner the way toward the
    # honey looks clear, but the fly is no closer than when it met the wall; heading straight
    # back there would loop. It keeps following until it is closer.
    from fly_brain.navigation.rules import FollowWall

    follow = FollowWall()
    wall = blocked(range(3, 6), 2.0)
    assert follow.propose(situation(percept(clearance=wall), (0.0, 5.0))) is not None  # meets it

    corner = situation(percept(), (60.0, 5.5))  # way looks clear, but farther than at the start
    assert follow.propose(corner) is not None  # keeps following

    closer = situation(percept(), (30.0, 4.0))  # way clear and closer: let go
    assert follow.propose(closer) is None


def test_a_corner_between_the_fly_and_a_remembered_honey_is_followed_not_avoided() -> None:
    # Scene 1 of the Bug2 run: the honey hidden 1.8 blocks away behind a corner, 64 degrees
    # left; the corner is 0.25 blocks ahead and on the left; the right is open. Avoid used to
    # turn the fly away and go_to_goal back, forever. Follow the corner round instead.
    navigator = RuleNavigator()
    navigator.act(percept(seen=1.0, bearing=-64.0, distance=1.8), still())
    corner = blocked(range(0, 5), 0.25)

    navigator.act(percept(clearance=corner), still())

    assert navigator.last_behaviour == "follow_wall"
