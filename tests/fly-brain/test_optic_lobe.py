"""Approach issue 1: the optic-lobe columns that feed the visual projection neurons."""

import pytest

from fly_brain.connectome.visual import (
    OPTIC_LOBE_COMPONENT,
    optic_lobe_component_spec,
    optic_lobe_types,
)
from fly_brain.models import ConnectomeModelConfig


class FakeLoader:
    def __init__(self) -> None:
        self.asked: tuple[tuple[tuple[str, ...], ...], float] | None = None

    def superclass_types(self, superclass: str) -> set[str]:
        assert superclass == "visual_projection"
        return {"LC11", "LC4"}

    def input_share_types(
        self, target_groups: tuple[tuple[str, ...], ...], *, minimum_share: float
    ) -> tuple[str, ...]:
        self.asked = (target_groups, minimum_share)
        # Inputs to the VPNs: lobula columns, a medulla relay already simulated, and VPNs.
        return ("LC4", "T2", "T3", "Tm1", "TmY5a")


def test_the_optic_lobe_types_are_the_new_inputs_of_the_visual_projection_neurons() -> None:
    loader = FakeLoader()

    types = optic_lobe_types(loader, minimum_share=0.005)

    assert types == ("T2", "T3", "TmY5a")  # Tm1 is a medulla relay, LC4 a VPN
    assert loader.asked == ((("LC11", "LC4"),), 0.005)
    spec = optic_lobe_component_spec(types)
    assert spec.name == OPTIC_LOBE_COMPONENT


def test_the_share_is_a_setting() -> None:
    selected = ("photoreceptors", "visual_projection", OPTIC_LOBE_COMPONENT)
    assert ConnectomeModelConfig(components=selected).optic_lobe_input_share == 0.005
    with pytest.raises(ValueError, match="optic_lobe_input_share"):
        ConnectomeModelConfig(components=selected, optic_lobe_input_share=0.0)
