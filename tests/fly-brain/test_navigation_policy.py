"""ADR 0038: the oracle perception and the modular policy."""

import numpy as np
import pytest

from fly_brain.navigation.perception import OraclePerception
from fly_brain.navigation.policies import ModularPolicy
from fly_brain.navigation.rules import RuleNavigator
from fly_brain.navigation.types import Observation


def truth(dx: float, dz: float, yaw: float = 0.0, pixels: float = 50.0) -> dict[str, object]:
    walls, drops = [6.0] * 9, [6.0] * 9
    walls[4] = 3.0
    return {
        "position": [0.0, 64.0, 0.0],
        "target_center": [dx, 64.5, dz],
        "yaw": yaw,
        "target": {"visible_pixels": pixels},
        "clearance": {"wall_blocks": walls, "drop_blocks": drops},
    }


def observe(**kwargs: float) -> Observation:
    return Observation(np.zeros((4, 4, 3), np.uint8), {"yaw_rate": 0.0}, truth(**kwargs))


def test_the_oracle_reads_bearing_distance_visibility_and_clearance_from_the_truth() -> None:
    oracle = OraclePerception()

    # Facing +z (yaw 0); honey 5 blocks ahead and 5 to the -x side: 45 degrees to the right.
    ahead_right = oracle.perceive(observe(dx=-5.0, dz=5.0))
    assert ahead_right.honey_bearing_deg == pytest.approx(45.0)
    assert ahead_right.honey_distance == pytest.approx(np.hypot(5.0, 5.0))
    assert ahead_right.honey_seen == 1.0
    assert ahead_right.clearance_blocks[4] == pytest.approx(3.0)

    hidden = oracle.perceive(observe(dx=0.0, dz=5.0, pixels=0.0))
    assert hidden.honey_seen == 0.0


def test_the_oracle_refuses_an_observation_without_truth() -> None:
    with pytest.raises(ValueError, match="truth"):
        OraclePerception().perceive(Observation(np.zeros((1, 1, 3), np.uint8), {}))


def test_a_modular_policy_wires_perception_to_the_controller_for_the_live_loop() -> None:
    navigator = RuleNavigator()
    policy = ModularPolicy(OraclePerception(), navigator)

    step = policy.step(observe(dx=-5.0, dz=5.0))

    assert step.actions.shape == (3,)  # forward, turn rate, pitch rate
    assert step.actions[1] > 0  # turns right, toward the honey
    assert step.actions[2] == 0.0  # the head is held level
    assert step.presence_probability == 1.0
    assert step.direction[1] > 0  # the honey to the right
    assert step.clearance is not None
    assert step.clearance.shape == (18,)
    assert policy.last_behaviour == "approach"


def test_smoothing_wraps_any_perception_and_bridges_a_one_frame_dropout() -> None:
    from fly_brain.navigation.perception import SmoothedPerception
    from fly_brain.navigation.types import Percept

    class Scripted:
        def __init__(self, percepts: list[Percept]) -> None:
            self.percepts, self.resets = list(percepts), 0

        def reset(self) -> None:
            self.resets += 1

        def perceive(self, observation: Observation) -> Percept:
            return self.percepts.pop(0)

    clear = np.full(18, 6.0, np.float32)
    seen = Percept(1.0, 20.0, 5.0, clear)
    jitter = Percept(1.0, 40.0, 5.0, clear)
    lost = Percept(0.0, -90.0, None, clear)
    inner = Scripted([seen, jitter, lost, lost, lost])
    smoothed = SmoothedPerception(inner, hold_ticks=2, bearing_keep=0.5)

    out = [smoothed.perceive(observe(dx=0.0, dz=1.0)) for _ in range(5)]

    assert out[1].honey_bearing_deg == pytest.approx(30.0, abs=0.5)  # jitter averaged
    assert out[2].honey_seen == 1.0  # one missed frame does not drop the honey
    assert out[3].honey_seen == 1.0  # nor two
    assert out[2].honey_bearing_deg == out[1].honey_bearing_deg  # held while unseen
    assert out[4].honey_seen == 0.0  # three misses: gone
    smoothed.reset()
    assert inner.resets == 1


def test_the_oracle_aims_at_the_visible_part_of_the_honey_not_its_block_centre() -> None:
    # The block centre lies straight ahead, but only its right edge shows past a wall corner:
    # the visible centroid is at pixel x = 0.6 W, longitude -155 + 310 * 0.6 = 31 degrees right.
    observed = truth(dx=0.0, dz=5.0)
    target: dict[str, object] = {"visible_pixels": 50.0, "visible_centroid_xy": [0.6 * 400, 50.0]}
    observed["target"] = target
    frame = np.zeros((200, 400, 3), np.uint8)

    seen = OraclePerception().perceive(Observation(frame, {}, observed))

    assert seen.honey_bearing_deg == pytest.approx(31.0)

    observed["target"] = {"visible_pixels": 0.0}  # hidden: the block centre, for memory
    hidden = OraclePerception().perceive(Observation(frame, {}, observed))
    assert hidden.honey_bearing_deg == pytest.approx(0.0)


def test_a_brain_readout_serves_as_a_perception() -> None:
    from fly_brain.live.agent import AgentStep
    from fly_brain.navigation.perception import ReadoutPerception

    class Encoder:
        def encode(self, rgb: np.ndarray, senses: object) -> np.ndarray:
            return np.ones(3, np.float32)

    class Brain:
        resets = 0

        def reset(self) -> None:
            Brain.resets += 1

        def step(self, port_values: np.ndarray) -> AgentStep:
            right30 = np.array([np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0], np.float32)
            return AgentStep(0.9, right30, np.zeros(3, np.float32))

    perception = ReadoutPerception(Encoder(), Brain())
    perception.reset()
    percept = perception.perceive(observe(dx=0.0, dz=1.0))

    assert Brain.resets == 1
    assert percept.honey_seen == pytest.approx(0.9)
    assert percept.honey_bearing_deg == pytest.approx(30.0, abs=1e-4)
    assert percept.honey_distance is None  # the readout has no distance
    assert np.all(percept.clearance_blocks == 6.0)  # nor walls: open, unless composed


def test_a_composite_takes_the_honey_from_one_perception_and_the_walls_from_another() -> None:
    from fly_brain.navigation.perception import CompositePerception
    from fly_brain.navigation.types import Percept

    class Fixed:
        def __init__(self, percept: Percept) -> None:
            self.percept, self.resets = percept, 0

        def reset(self) -> None:
            self.resets += 1

        def perceive(self, observation: Observation) -> Percept:
            return self.percept

    walls = np.arange(18, dtype=np.float32)
    honey = Fixed(Percept(0.8, -20.0, None, np.full(18, 6.0, np.float32)))
    space = Fixed(Percept(0.1, 50.0, 3.0, walls))
    composite = CompositePerception(honey, space)
    composite.reset()

    percept = composite.perceive(observe(dx=0.0, dz=1.0))

    assert (percept.honey_seen, percept.honey_bearing_deg, percept.honey_distance) == (
        0.8,
        -20.0,
        None,
    )
    np.testing.assert_array_equal(percept.clearance_blocks, walls)
    assert honey.resets == space.resets == 1


def test_the_factory_builds_a_composite_from_its_parts() -> None:
    from fly_brain.navigation.factory import default_factory
    from fly_brain.navigation.perception import CompositePerception

    policy = default_factory().build(
        {
            "policy": "modular",
            "perception": {
                "kind": "composite",
                "honey": {"kind": "oracle", "smooth": True},
                "space": {"kind": "oracle"},
            },
            "controller": {"kind": "rules"},
        }
    )
    assert isinstance(policy, ModularPolicy)
    assert isinstance(policy.perception, CompositePerception)


def test_a_readout_with_its_own_threshold_is_rescaled_to_the_navigators() -> None:
    from fly_brain.live.agent import AgentStep
    from fly_brain.navigation.perception import ReadoutPerception

    class Encoder:
        def encode(self, rgb: np.ndarray, senses: object) -> np.ndarray:
            return np.ones(3, np.float32)

    class Brain:
        def __init__(self, presence: float) -> None:
            self.presence = presence

        def reset(self) -> None:
            pass

        def step(self, port_values: np.ndarray) -> AgentStep:
            return AgentStep(
                self.presence, np.array([1.0, 0.0, 0.0], np.float32), np.zeros(0, np.float32)
            )

    def seen(presence: float) -> float:
        perception = ReadoutPerception(Encoder(), Brain(presence), threshold=0.33)
        return perception.perceive(observe(dx=0.0, dz=1.0)).honey_seen

    assert seen(0.33) == pytest.approx(0.5)
    assert seen(0.4) > 0.5
    assert seen(0.2) < 0.5
