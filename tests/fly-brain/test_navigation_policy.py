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
