# pyright: reportUnknownMemberType=false
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
import pytest

from fly_brain.connectome import MaleCNSLoader
from fly_brain.connectome.pathways import (
    COLLISION_RELAY_COMPONENT,
    DESCENDING_STEERING_COMPONENT,
    STEERING_BRIDGE_COMPONENT,
    TOUCH_COMPONENT,
    select_pathways,
    touch_port_values,
)

# (bodyId, type, superclass, side)
NEURONS = [
    (1, "LPLC1", "visual_projection", "R"),
    (2, "relay", "cb_intrinsic", "R"),
    (3, "DNa02", "descending_neuron", "L"),
    (4, "DNa02", "descending_neuron", "R"),
    (5, "MDN", "descending_neuron", "L"),
    (6, "AN_touch", "ascending_neuron", "L"),
    (7, "AN_touch", "ascending_neuron", "R"),
    (8, "PFL3", "cb_intrinsic", "L"),
    (9, "bridge", "cb_intrinsic", "L"),
    (10, "lonely", "cb_intrinsic", "L"),
    (11, "AN_quiet", "ascending_neuron", "L"),
]
EDGES = [
    (1, 2, 90),  # LPLC1 sends 90% of its output to "relay"
    (1, 4, 10),
    (2, 3, 40),
    (8, 9, 20),
    (9, 3, 30),  # "bridge" hears PFL3 and gives DNa02 30 synapses
    (10, 4, 30),  # "lonely" feeds DNa02 but hears nothing upstream
    (6, 5, 40),
    (7, 5, 40),  # touch ascending neurons give MDN most of its input
    (11, 5, 1),  # below the synapse threshold
]


def write_release(root: Path, neurons: list[tuple[int, str, str, str]]) -> None:
    feather.write_feather(
        pa.table(
            {
                "bodyId": [n[0] for n in neurons],
                "type": [n[1] for n in neurons],
                "class": [None for _ in neurons],
                "superclass": [n[2] for n in neurons],
                "somaSide": [n[3] for n in neurons],
                "rootSide": [n[3] for n in neurons],
                "somaNeuromere": [None for _ in neurons],
                "instance": [f"{n[1]}_{n[3]}" for n in neurons],
            }
        ),
        root / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    )
    feather.write_feather(
        pa.table(
            {"body": [n[0] for n in neurons], "consensus_nt": ["acetylcholine"] * len(neurons)}
        ),
        root / "body-neurotransmitters-male-cns-v1.0.feather",
    )
    ids = {n[0] for n in neurons}
    edges = [edge for edge in EDGES if edge[0] in ids and edge[1] in ids]
    feather.write_feather(
        pa.table(
            {
                "body_pre": [e[0] for e in edges],
                "body_post": [e[1] for e in edges],
                "weight": [e[2] for e in edges],
            }
        ),
        root / "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
    )


def loader(root: Path) -> MaleCNSLoader:
    return MaleCNSLoader(root, minimum_synapse_count=5, verify_checksums=False)


ALL = (
    COLLISION_RELAY_COMPONENT,
    DESCENDING_STEERING_COMPONENT,
    STEERING_BRIDGE_COMPONENT,
    TOUCH_COMPONENT,
)


def test_downstream_selection_takes_types_over_the_share_and_not_the_sources(
    tmp_path: Path,
) -> None:
    write_release(tmp_path, NEURONS)

    selection = select_pathways(loader(tmp_path), ALL, steering_output_types=("PFL3",))

    # relay hears 90% of LPLC1, DNa02 10% (both over 2%); LPLC1 itself is not a relay.
    assert selection.types[COLLISION_RELAY_COMPONENT] == ("DNa02", "relay")


def test_bridges_need_input_from_upstream_and_a_share_of_the_targets(tmp_path: Path) -> None:
    write_release(tmp_path, NEURONS)

    selection = select_pathways(loader(tmp_path), ALL, steering_output_types=("PFL3",))

    # bridge hears PFL3 and feeds DNa02; relay hears LPLC1 and feeds DNa02; lonely hears
    # nothing upstream; touch types feed MDN but hear nothing upstream.
    assert selection.types[STEERING_BRIDGE_COMPONENT] == ("bridge", "relay")
    assert selection.types[TOUCH_COMPONENT] == ("AN_touch",)


def test_missing_named_types_are_skipped_and_reported(tmp_path: Path) -> None:
    write_release(tmp_path, [n for n in NEURONS if n[1] != "MDN"])

    selection = select_pathways(
        loader(tmp_path), (DESCENDING_STEERING_COMPONENT,), steering_output_types=()
    )

    assert selection.types[DESCENDING_STEERING_COMPONENT] == ("DNa02",)
    assert "MDN" in selection.skipped[DESCENDING_STEERING_COMPONENT]

    write_release(tmp_path, [n for n in NEURONS if not n[1].startswith(("DN", "MDN"))])
    with pytest.raises(ValueError, match=DESCENDING_STEERING_COMPONENT):
        select_pathways(
            loader(tmp_path), (DESCENDING_STEERING_COMPONENT,), steering_output_types=()
        )


def test_touch_goes_to_its_own_side() -> None:
    # context (B=1, T=3, C=17); touch columns 14..16 are left, front, right.
    context = np.zeros((1, 3, 17), dtype=np.float32)
    context[0, 0, 14] = 1.0  # left
    context[0, 1, 15] = 1.0  # front
    context[0, 2, 16] = 1.0  # right
    sides = np.array(["L", "R", "L"])

    values = touch_port_values(context, sides=sides, scale=2.0)

    assert values.shape == (1, 3, 3)
    assert values[0, 0].tolist() == [2.0, 0.0, 2.0]
    assert values[0, 1].tolist() == [2.0, 2.0, 2.0]
    assert values[0, 2].tolist() == [0.0, 2.0, 0.0]
