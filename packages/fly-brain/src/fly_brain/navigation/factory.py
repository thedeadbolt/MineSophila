"""Building policies from a config (ADR 0038): a registry of builders by kind, so a new
perception, controller or policy plugs in by registering one function, and an experiment is
a config file. Builders take the config section and a context (paths and settings the caller
has, such as the matrix cache) and return the part."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from fly_brain.navigation.interfaces import Controller, Perception, Policy
from fly_brain.navigation.perception import (
    BlindPerception,
    CompositePerception,
    OraclePerception,
    SmoothedPerception,
)
from fly_brain.navigation.policies import ModularPolicy
from fly_brain.navigation.rules import RuleNavigator

Config = Mapping[str, Any]
Builder = Callable[[Config, Config], Any]


def _settings(config: Config) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key not in {"kind", "smooth"}}


@dataclass
class PolicyFactory:
    """Registries of builders for policies, perceptions and controllers."""

    policies: dict[str, Builder] = field(default_factory=dict[str, Builder])
    perceptions: dict[str, Builder] = field(default_factory=dict[str, Builder])
    controllers: dict[str, Builder] = field(default_factory=dict[str, Builder])

    def register_policy(self, kind: str, builder: Builder) -> None:
        self.policies[kind] = builder

    def register_perception(self, kind: str, builder: Builder) -> None:
        self.perceptions[kind] = builder

    def register_controller(self, kind: str, builder: Builder) -> None:
        self.controllers[kind] = builder

    @staticmethod
    def _pick(registry: Mapping[str, Builder], what: str, kind: object) -> Builder:
        if not isinstance(kind, str) or kind not in registry:
            known = ", ".join(sorted(registry)) or "none"
            raise ValueError(f"unknown {what} {kind!r}; known: {known}")
        return registry[kind]

    def build(self, config: Config, context: Config | None = None) -> Policy:
        builder = self._pick(self.policies, "policy", config.get("policy"))
        return builder(config, context or {})

    def perception(self, config: Config, context: Config) -> Perception:
        built = self._pick(self.perceptions, "perception", config.get("kind"))(config, context)
        smooth = config.get("smooth")
        if smooth:
            options: dict[str, Any] = (
                dict(cast(Mapping[str, Any], smooth)) if isinstance(smooth, Mapping) else {}
            )
            return SmoothedPerception(built, **options)
        return built

    def controller(self, config: Config, context: Config) -> Controller:
        return self._pick(self.controllers, "controller", config.get("kind"))(config, context)


def default_factory() -> PolicyFactory:
    """The factory with the built-in parts: the modular policy, the oracle perception and the
    rule navigator. Callers register more (``run-live`` adds end-to-end models)."""
    factory = PolicyFactory()

    def modular(config: Config, context: Config) -> Policy:
        return ModularPolicy(
            factory.perception(config["perception"], context),
            factory.controller(config["controller"], context),
        )

    factory.register_policy("modular", modular)
    factory.register_perception(
        "oracle", lambda config, context: OraclePerception(**_settings(config))
    )
    factory.register_perception("blind", lambda config, context: BlindPerception())
    factory.register_controller("rules", lambda config, context: RuleNavigator(**_settings(config)))
    factory.register_perception(
        "composite",
        lambda config, context: CompositePerception(
            factory.perception(config["honey"], context),
            factory.perception(config["space"], context),
        ),
    )
    return factory
