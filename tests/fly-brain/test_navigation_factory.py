"""ADR 0038: policies are built from a config by registered builders."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from fly_brain.live.agent import AgentStep
from fly_brain.navigation.factory import PolicyFactory, default_factory
from fly_brain.navigation.perception import OraclePerception, SmoothedPerception
from fly_brain.navigation.policies import ModularPolicy
from fly_brain.navigation.rules import RuleNavigator
from fly_brain.navigation.types import Observation


def test_a_modular_config_builds_its_perception_and_controller() -> None:
    policy = default_factory().build(
        {
            "policy": "modular",
            "perception": {"kind": "oracle", "smooth": {"hold_ticks": 3}},
            "controller": {"kind": "rules", "memory_ticks": 120},
        }
    )

    assert isinstance(policy, ModularPolicy)
    assert isinstance(policy.perception, SmoothedPerception)
    assert isinstance(policy.perception.inner, OraclePerception)
    assert policy.perception.hold_ticks == 3
    assert isinstance(policy.controller, RuleNavigator)
    assert policy.controller.memory_ticks == 120


def test_unsmoothed_perception_is_built_bare() -> None:
    policy = default_factory().build(
        {"policy": "modular", "perception": {"kind": "oracle"}, "controller": {"kind": "rules"}}
    )
    assert isinstance(policy, ModularPolicy)
    assert isinstance(policy.perception, OraclePerception)


def test_new_parts_plug_in_by_registering_a_builder() -> None:
    class Still:
        def reset(self) -> None:
            return None

        def step(self, observation: Observation) -> AgentStep:
            zero = np.zeros(3, np.float32)
            return AgentStep(0.0, zero, zero)

    factory = default_factory()
    factory.register_policy("still", lambda config, context: Still())

    assert isinstance(factory.build({"policy": "still"}), Still)


def test_builders_get_the_context_the_caller_passes() -> None:
    seen: list[Mapping[str, Any]] = []

    def echo(config: Mapping[str, Any], context: Mapping[str, Any]) -> Any:
        seen.append(context)
        return object()

    factory = PolicyFactory()
    factory.register_policy("echo", echo)
    factory.build({"policy": "echo"}, context={"matrix_cache": "/m"})

    assert seen == [{"matrix_cache": "/m"}]


def test_unknown_kinds_are_refused_with_the_known_ones_named() -> None:
    factory = default_factory()
    with pytest.raises(ValueError, match=r"unknown policy .nope.*modular"):
        factory.build({"policy": "nope"})
    with pytest.raises(ValueError, match=r"unknown perception .x.*oracle"):
        factory.build(
            {"policy": "modular", "perception": {"kind": "x"}, "controller": {"kind": "rules"}}
        )


def test_every_shipped_policy_config_builds_or_names_a_run() -> None:
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[2] / "packages/fly-brain/configs/policies"
    configs = sorted(folder.glob("*.json"))
    assert configs
    for path in configs:
        config = json.loads(path.read_text())
        assert config.get("purpose"), path.name
        if config["policy"] == "end_to_end":
            assert config["run_dir"].startswith("/"), path.name
        elif _needs_run_live(config["perception"]):  # built by run-live, which has the eye
            assert "run_dir" in json.dumps(config["perception"]), path.name
        else:
            default_factory().build(config)


def _needs_run_live(perception: dict[str, object]) -> bool:
    """The cnn and connectome perceptions need the live eye, so only run-live builds them."""
    if perception.get("kind") in {"cnn", "connectome"}:
        return True
    return any(
        isinstance(part, dict) and _needs_run_live(part)  # pyright: ignore[reportUnknownArgumentType]
        for part in perception.values()
    )


def test_a_blind_perception_never_reports_honey_and_plugs_into_a_composite() -> None:
    """The floor control (endgame, 2026-11-30): no honey information at all, so the rule
    navigator only searches; walls and drops can still come from another perception."""
    from fly_brain.navigation.perception import BlindPerception, CompositePerception

    policy = default_factory().build(
        {
            "policy": "modular",
            "perception": {
                "kind": "composite",
                "honey": {"kind": "blind"},
                "space": {"kind": "blind"},
            },
            "controller": {"kind": "rules"},
        }
    )
    assert isinstance(policy, ModularPolicy)
    assert isinstance(policy.perception, CompositePerception)
    assert isinstance(policy.perception.honey, BlindPerception)
    frame = np.full((8, 8, 3), 200, np.uint8)
    percept = policy.perception.perceive(Observation(frame, {}, {"anything": 1}))
    assert percept.honey_seen == 0.0
    assert percept.honey_distance is None
    assert percept.clearance_blocks.shape == (18,)
