"""Collision, descending-steering and touch pathways chosen from connectivity (ADR 0034).

The selections follow ADR 0032: named anchor types from the literature, and the types around
them that carry a minimum share of their connectivity in MaleCNS v1.0.

- **Collision relays:** types receiving at least 2% of LPLC1's, LPLC2's or LC4's output
  (LPLC1 drives collision-avoidance slowing; LPLC2 and LC4 detect looming).
- **Descending steering:** DNa02 and DNa01 (steering), MDN (backing up on touch), and DNp03 and
  DNp06 (LPLC1's descending targets).
- **Steering bridges:** types giving at least 1% of any descending type's input that also
  receive from the steering outputs, the collision neurons or their relays.
- **Touch:** ascending types giving at least 2% of MDN's input, the closest MaleCNS stand-in
  for the touch-lateral ascending neurons that relay body touch to MDN.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fly_brain.connectome.components import BiologicalStatus, ComponentRole, ComponentSpec
from fly_brain.connectome.male_cns import MaleCNSLoader
from fly_brain.connectome.selectors import AnnotationEquals

COLLISION_VPN_TYPES = ("LPLC1", "LPLC2", "LC4")
DESCENDING_STEERING_TYPES = ("DNa02", "DNa01", "MDN", "DNp03", "DNp06")
TOUCH_TARGET_TYPES = ("MDN",)
COLLISION_RELAY_SHARE = 0.02
STEERING_BRIDGE_SHARE = 0.01
TOUCH_ASCENDING_SHARE = 0.02

COLLISION_RELAY_COMPONENT = "collision_relays"
DESCENDING_STEERING_COMPONENT = "descending_steering"
STEERING_BRIDGE_COMPONENT = "steering_bridges"
TOUCH_COMPONENT = "touch_ascending"
PATHWAY_COMPONENTS = (
    COLLISION_RELAY_COMPONENT,
    DESCENDING_STEERING_COMPONENT,
    STEERING_BRIDGE_COMPONENT,
    TOUCH_COMPONENT,
)

_DESCRIPTIONS = {
    COLLISION_RELAY_COMPONENT: (
        "Types receiving at least 2% of LPLC1, LPLC2 and LC4 output: where collision and "
        "looming signals go next.",
        ComponentRole.PROCESSING,
        BiologicalStatus.ANATOMICAL,
    ),
    DESCENDING_STEERING_COMPONENT: (
        "DNa02 and DNa01 (steering), MDN (backing up) and DNp03 and DNp06 (collision): the "
        "descending neurons that move the body.",
        ComponentRole.OUTPUT,
        BiologicalStatus.ANATOMICAL,
    ),
    STEERING_BRIDGE_COMPONENT: (
        "Types giving at least 1% of the descending neurons' input that hear the steering "
        "outputs or the collision pathway.",
        ComponentRole.PROCESSING,
        BiologicalStatus.ANATOMICAL,
    ),
    TOUCH_COMPONENT: (
        "Ascending types giving at least 2% of MDN's input, standing in for the unnamed "
        "touch-lateral ascending neurons.",
        ComponentRole.SENSORY,
        BiologicalStatus.APPROXIMATION,
    ),
}


@dataclass(frozen=True)
class PathwaySelection:
    """Cell types per pathway component, and the named types the release lacks."""

    types: dict[str, tuple[str, ...]]
    skipped: dict[str, tuple[str, ...]]

    def all_types(self) -> tuple[str, ...]:
        return tuple(sorted({t for group in self.types.values() for t in group}))


def select_pathways(
    loader: MaleCNSLoader,
    components: tuple[str, ...],
    *,
    steering_output_types: tuple[str, ...],
) -> PathwaySelection:
    """Resolve the requested pathway components from the connectome.

    Named types missing from the release are skipped and reported; a requested component
    that ends up with no types raises a ``ValueError`` naming it.
    """
    wanted = [name for name in PATHWAY_COMPONENTS if name in components]
    types: dict[str, tuple[str, ...]] = {}
    skipped: dict[str, tuple[str, ...]] = {}
    if not wanted:
        return PathwaySelection(types, skipped)
    present = loader.present_types()
    vpns = tuple(t for t in COLLISION_VPN_TYPES if t in present)
    descending = tuple(t for t in DESCENDING_STEERING_TYPES if t in present)
    relays = tuple(
        sorted(
            {
                t
                for vpn in vpns
                for t in loader.output_share_types((vpn,), minimum_share=COLLISION_RELAY_SHARE)
            }
            - set(vpns)
        )
    )
    for name in wanted:
        if name == COLLISION_RELAY_COMPONENT:
            chosen = relays
            skipped[name] = tuple(t for t in COLLISION_VPN_TYPES if t not in present)
        elif name == DESCENDING_STEERING_COMPONENT:
            chosen = descending
            skipped[name] = tuple(t for t in DESCENDING_STEERING_TYPES if t not in present)
        elif name == STEERING_BRIDGE_COMPONENT:
            upstream = tuple(sorted(set(steering_output_types) | set(vpns) | set(relays)))
            heard: set[str] = (
                set(loader.output_share_types(upstream, minimum_share=0.0)) if upstream else set()
            )
            feeding: set[str] = set(
                loader.input_share_types(
                    tuple((t,) for t in descending), minimum_share=STEERING_BRIDGE_SHARE
                )
            )
            chosen = tuple(sorted((heard & feeding) - set(descending) - set(vpns)))
            skipped[name] = ()
        else:
            targets = tuple(t for t in TOUCH_TARGET_TYPES if t in present)
            ascending = loader.superclass_types("ascending_neuron")
            feeding: set[str] = (
                set(loader.input_share_types((targets,), minimum_share=TOUCH_ASCENDING_SHARE))
                if targets
                else set()
            )
            chosen = tuple(sorted(feeding & ascending))
            skipped[name] = tuple(t for t in TOUCH_TARGET_TYPES if t not in present)
        if not chosen:
            raise ValueError(f"pathway component {name!r} resolved to no cell types")
        types[name] = chosen
    return PathwaySelection(types, skipped)


def pathway_component_specs(selection: PathwaySelection) -> tuple[ComponentSpec, ...]:
    specs: list[ComponentSpec] = []
    for name, chosen in selection.types.items():
        description, role, status = _DESCRIPTIONS[name]
        specs.append(
            ComponentSpec(name, AnnotationEquals("cell_types", chosen), role, description, status)
        )
    return tuple(specs)


TOUCH_LEFT, TOUCH_FRONT, TOUCH_RIGHT = 14, 15, 16  # columns of the 17-wide motion context


def touch_port_values(
    context: NDArray[np.float32], *, sides: NDArray[np.str_], scale: float
) -> NDArray[np.float32]:
    """Touch port values (B, T, neurons) from a (B, T, C) motion context.

    Left touch drives left-side touch neurons, right touch right-side ones, and front touch
    both sides.
    """
    values = np.asarray(context, dtype=np.float32)
    if values.ndim != 3 or values.shape[2] <= TOUCH_RIGHT:
        raise ValueError(
            "this cache's motion context has no touch; rebuild it with prepare-port-clips"
        )
    left = np.asarray(sides) == "L"
    front = values[..., TOUCH_FRONT : TOUCH_FRONT + 1]
    side = np.where(
        left, values[..., TOUCH_LEFT : TOUCH_LEFT + 1], values[..., TOUCH_RIGHT : TOUCH_RIGHT + 1]
    )
    return (scale * np.maximum(side, front)).astype(np.float32)
