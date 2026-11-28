"""Reviewed first visual component selection for MaleCNS v1.0."""

from typing import Protocol

from fly_brain.connectome.central_complex import (
    central_complex_component_specs,
    fan_shaped_body_component_specs,
)
from fly_brain.connectome.components import (
    BiologicalStatus,
    ComponentResolver,
    ComponentRole,
    ComponentSpec,
)
from fly_brain.connectome.graph import ConnectomeGraph
from fly_brain.connectome.network import BrainNetwork, EdgePolicy
from fly_brain.connectome.selectors import AnnotationEquals, SynapticSources, SynapticTargets

PHOTORECEPTOR_TYPES = (
    "HBeyelet",
    "R1-R6",
    "R7R8_unclear",
    "R7_unclear",
    "R7d",
    "R7p",
    "R7y",
    "R8_unclear",
    "R8d",
    "R8p",
    "R8y",
)
LAMINA_RELAY_TYPES = ("L1", "L2", "L3", "L4", "L5")
MEDULLA_RELAY_TYPES = ("Mi1", "Mi4", "Mi9", "Tm1", "Tm2", "Tm3", "Tm4", "Tm6", "Tm9", "Tm20")
#: Endgame E1: R7's (UV) partners, which span several columns (MaleCNS v1.0 mean synapses per
#: R7: Dm8a 24, Dm8b 22, Dm9 16, Tm5a 6, Tm5b 5). With them R7 reaches the model.
R7_PATHWAY_COMPONENT = "r7_pathway"
R7_PATHWAY_TYPES = ("Dm8a", "Dm8b", "Dm9", "Tm5a", "Tm5b", "Tm5c")
VISUAL_KENYON_COMPONENT = "visual_kenyon"
#: Approach issue 1: the lobula and medulla columnar types feeding the VPNs.
OPTIC_LOBE_COMPONENT = "optic_lobe_columns"
VISUAL_KENYON_INPUT_COMPONENT = "visual_kenyon_inputs"


def first_visual_component_specs() -> tuple[ComponentSpec, ...]:
    return (
        ComponentSpec(
            "photoreceptors",
            AnnotationEquals("cell_types", PHOTORECEPTOR_TYPES),
            ComponentRole.SENSORY,
            "Anatomical compound-eye and eyelet sensory neurons.",
            BiologicalStatus.ANATOMICAL,
        ),
        ComponentSpec(
            "lamina_relays",
            AnnotationEquals("cell_types", LAMINA_RELAY_TYPES),
            ComponentRole.PROCESSING,
            "First-order L1-L5 lamina relay neurons.",
            BiologicalStatus.ANATOMICAL,
        ),
        ComponentSpec(
            "medulla_relays",
            AnnotationEquals("cell_types", MEDULLA_RELAY_TYPES),
            ComponentRole.PROCESSING,
            "Bounded medulla relay set for the first executable circuit.",
            BiologicalStatus.APPROXIMATION,
        ),
        ComponentSpec(
            R7_PATHWAY_COMPONENT,
            AnnotationEquals("cell_types", R7_PATHWAY_TYPES),
            ComponentRole.PROCESSING,
            "R7's medulla partners (Dm8, Dm9, Tm5): the UV and colour pathway.",
            BiologicalStatus.ANATOMICAL,
        ),
        ComponentSpec(
            "visual_projection",
            AnnotationEquals("classes", ("visual_projection",)),
            ComponentRole.OUTPUT,
            "Curated visual projection neurons available to a learned readout.",
            BiologicalStatus.ANATOMICAL,
        ),
    )


def visual_kenyon_component_spec(minimum_synapse_count: int = 5) -> ComponentSpec:
    """Select Kenyon cells directly downstream of visual-projection neurons."""

    return ComponentSpec(
        VISUAL_KENYON_COMPONENT,
        SynapticTargets(
            AnnotationEquals("classes", ("visual_projection",)),
            AnnotationEquals("classes", ("Kenyon_Cell",)),
            minimum_synapse_count,
        ),
        ComponentRole.MEMORY,
        "Kenyon cells receiving direct visual-projection input at the edge threshold.",
        BiologicalStatus.ANATOMICAL,
    )


def visual_kenyon_input_component_spec(minimum_synapse_count: int = 5) -> ComponentSpec:
    """Select visual-projection neurons directly supplying the visual Kenyon set."""

    return ComponentSpec(
        VISUAL_KENYON_INPUT_COMPONENT,
        SynapticSources(
            AnnotationEquals("classes", ("visual_projection",)),
            AnnotationEquals("classes", ("Kenyon_Cell",)),
            minimum_synapse_count,
        ),
        ComponentRole.PROCESSING,
        "Visual-projection neurons providing direct input to selected Kenyon cells.",
        BiologicalStatus.ANATOMICAL,
    )


def build_first_visual_network(
    graph: ConnectomeGraph,
    *,
    minimum_synapse_count: int = 5,
    component_names: tuple[str, ...] | None = None,
    extra_specs: tuple[ComponentSpec, ...] = (),
) -> BrainNetwork:
    """Assemble named components; ``extra_specs`` adds components resolved at load time."""
    resolver = ComponentResolver(graph)
    specs = (
        *extra_specs,
        *first_visual_component_specs(),
        visual_kenyon_input_component_spec(minimum_synapse_count),
        visual_kenyon_component_spec(minimum_synapse_count),
        *central_complex_component_specs(),
        *fan_shaped_body_component_specs(),
    )
    if component_names is None:
        specs = first_visual_component_specs()
    else:
        unknown = set(component_names) - {spec.name for spec in specs}
        if unknown:
            raise ValueError(f"unknown visual components: {sorted(unknown)}")
        specs = tuple(spec for spec in specs if spec.name in component_names)
    return BrainNetwork(
        graph,
        tuple(resolver.resolve(spec) for spec in specs),
        EdgePolicy(minimum_synapse_count=minimum_synapse_count),
    )


class _ShareLoader(Protocol):
    def superclass_types(self, superclass: str) -> set[str]: ...

    def input_share_types(
        self, target_groups: tuple[tuple[str, ...], ...], *, minimum_share: float
    ) -> tuple[str, ...]: ...


def optic_lobe_types(loader: _ShareLoader, *, minimum_share: float) -> tuple[str, ...]:
    """The cell types giving at least ``minimum_share`` of the visual projection neurons'
    pooled input that the model does not already simulate (approach issue 1).

    Without them the VPNs got 8% of their input from the simulated retinal pathway: the
    lobula and lobula-plate columns (T2, T3, T4, T5, Tm5Y, TmY, Y3, Li ...) that build
    object, motion and looming features were missing."""
    vpn = loader.superclass_types("visual_projection")
    found = loader.input_share_types((tuple(sorted(vpn)),), minimum_share=minimum_share)
    simulated = set(PHOTORECEPTOR_TYPES) | set(LAMINA_RELAY_TYPES) | set(MEDULLA_RELAY_TYPES)
    return tuple(sorted(t for t in found if t not in vpn and t not in simulated))


def optic_lobe_component_spec(types: tuple[str, ...]) -> ComponentSpec:
    return ComponentSpec(
        OPTIC_LOBE_COMPONENT,
        AnnotationEquals("cell_types", types),
        ComponentRole.PROCESSING,
        "Optic-lobe types giving at least optic_lobe_input_share of the visual projection "
        "neurons' input: the columns that build object, motion and looming features.",
        BiologicalStatus.ANATOMICAL,
    )
