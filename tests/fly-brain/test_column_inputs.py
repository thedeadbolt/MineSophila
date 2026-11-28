"""Endgame E1 and E1b: every ommatidium drives its own connectome column.

The reconstruction has one medulla column per ommatidium (879 left, 892 right, against 863),
but only part of the photoreceptors.
- Columns are matched to ommatidia one to one.
- Real photoreceptors take the column most of their synapses go to, at most 6/1/1 per column.
- A matched column missing photoreceptors gets template ones: R7 and R8 of its ommatidium's
  subtype, wired to the column's own cells (and to the multi-column cells covering it) with
  the synapse counts measured on real photoreceptors of that subtype.
"""

from typing import Any

import numpy as np
import pytest

from fly_brain import Eye, SensorLayout
from fly_brain.connectome import (
    BiologicalStatus,
    ComponentResolver,
    ComponentRole,
    ComponentSpec,
    ConnectomeGraph,
    ConnectomeRelease,
    ExplicitIds,
    NeuronTable,
    SynapseTable,
    column_inputs,
)
from fly_brain.connectome.column_inputs import (
    TEMPLATE_ID_BASE,
    add_template_photoreceptors,
    assign_columns,
    covering_template,
    photoreceptor_template,
    template_type,
)
from fly_brain.connectome.retinotopy import (
    align_columns,
    build_column_input_map,
    column_positions,
    hex_symmetry,
    match_column_grid,
    match_one_to_one,
)

RELEASE = ConnectomeRelease("fixture", "1", "78" * 32, "fixture://columns", "CC0")


def graph_of(
    ids: list[int],
    types: list[str],
    edges: list[tuple[int, int, int]],
    *,
    sides: list[str] | None = None,
    input_totals: list[int] | None = None,
) -> ConnectomeGraph:
    photoreceptor = [t.startswith("R") for t in types]
    return ConnectomeGraph(
        RELEASE,
        NeuronTable(
            neuron_ids=np.asarray(ids),
            cell_types=np.asarray(types),
            classes=np.asarray(["visual" if p else "optic" for p in photoreceptor]),
            neuropils=np.full(len(ids), ""),
            neurotransmitters=np.asarray(
                ["histamine" if p else "acetylcholine" for p in photoreceptor]
            ),
            sides=np.asarray(sides or ["L"] * len(ids)),
            input_synapse_counts=None if input_totals is None else np.asarray(input_totals),
        ),
        SynapseTable(
            np.asarray([e[0] for e in edges], dtype=np.int64),
            np.asarray([e[1] for e in edges], dtype=np.int64),
            np.asarray([e[2] for e in edges], dtype=np.int64),
        ),
    )


def edges_of(graph: ConnectomeGraph) -> dict[tuple[int, int], int]:
    synapses = graph.synapses
    return {
        (int(s), int(t)): int(c)
        for s, t, c in zip(synapses.source_ids, synapses.target_ids, synapses.counts, strict=True)
    }


def types_of(graph: ConnectomeGraph) -> dict[int, str]:
    neurons = graph.neurons
    return dict(zip(neurons.neuron_ids.tolist(), neurons.cell_types.tolist(), strict=True))


# Matching ---------------------------------------------------------------------------------


def test_one_to_one_matching_gives_each_ommatidium_one_column() -> None:
    eye = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    # Five columns on the ommatidia, two more crowding ommatidium 0.
    placed = np.concatenate([eye, [[0.1, 0.0], [0.0, 0.1]]])
    matched = match_one_to_one(placed, eye)
    assert matched[:5].tolist() == [0, 1, 2, 3, 4]
    assert matched[5:].tolist() == [-1, -1]  # no ommatidium is used twice


def test_one_to_one_alignment_uses_every_ommatidium_once() -> None:
    hexes = np.array([(a, b) for a in range(12) for b in range(12)], dtype=np.float64)
    truth = hex_symmetry(2, False)
    rim = (column_positions(hexes) @ truth.T)[:, 1]
    top = rim > np.percentile(rim, 90)
    eye = column_positions(hexes) @ truth.T * 5.0
    # The reconstruction has a few more columns than the eye has ommatidia (as MaleCNS).
    extra = np.array([(12, b) for b in range(6)], dtype=np.float64)
    columns = np.concatenate([hexes, extra])
    column_rim = np.concatenate([top, np.zeros(len(extra), bool)])

    alignment = align_columns(
        {"R": columns}, {"R": column_rim}, {"R": eye}, {"R": top}, one_to_one=True
    )

    used = alignment.ommatidium["R"][alignment.ommatidium["R"] >= 0]
    assert sorted(used.tolist()) == list(range(len(eye)))  # each ommatidium exactly once
    assert int(np.sum(alignment.ommatidium["R"] < 0)) == len(extra)


# Column assignment (E1b) ------------------------------------------------------------------


def test_a_photoreceptor_takes_the_column_most_of_its_synapses_go_to() -> None:
    # Its single strongest partner is in column A (20), but column B gets 15 + 15 = 30.
    support = {1: {(0.0, 0.0): 20, (1.0, 0.0): 30}}
    columns, over = assign_columns(support, {1: "R1-R6"}, {1: "L"})
    assert columns == {1: (1.0, 0.0)}
    assert over == []


def test_a_column_keeps_at_most_the_flys_photoreceptors_per_channel() -> None:
    # Seven R1-R6 and two R7 claim one column: the six and the one with most synapses stay.
    support = {body: {(0.0, 0.0): 100 - body} for body in range(1, 10)}
    types = dict.fromkeys(range(1, 8), "R1-R6") | {8: "R7y", 9: "R7p"}
    columns, over = assign_columns(support, types, dict.fromkeys(range(1, 10), "L"))
    assert sorted(columns) == [1, 2, 3, 4, 5, 6, 8]
    assert over == [7, 9]


# Templates --------------------------------------------------------------------------------


def test_template_types_follow_the_ommatidium_subtype() -> None:
    assert template_type("R1_6", "pale") == "R1-R6"
    assert template_type("R7", "pale") == "R7p"
    assert template_type("R8", "yellow") == "R8y"
    assert template_type("R7", "dorsal_yellow") == "R7y"
    assert template_type("R8", "dra") == "R8d"


def column_graph(input_totals: bool = False) -> ConnectomeGraph:
    # Column (0, 0): real R1-R6 (1) and R7y (2); cells L1 (10), L2 (11), Mi1 (13).
    # Column (1, 0): no photoreceptors; cells L1 (12), L2 (14), Mi1 (15).
    # Column (2, 0): no photoreceptors, no ommatidium; cell L1 (16).
    return graph_of(
        [1, 2, 10, 11, 12, 13, 14, 15, 16],
        ["R1-R6", "R7y", "L1", "L2", "L1", "Mi1", "L2", "Mi1", "L1"],
        [(1, 10, 10), (1, 11, 6), (1, 12, 7), (2, 13, 8)],
        input_totals=[0, 0, 10, 6, 7, 8, 0, 0, 0] if input_totals else None,
    )


PHOTORECEPTOR_COLUMNS = {1: (0.0, 0.0), 2: (0.0, 0.0)}
CELL_COLUMNS = {
    10: (0.0, 0.0),
    11: (0.0, 0.0),
    13: (0.0, 0.0),
    12: (1.0, 0.0),
    14: (1.0, 0.0),
    15: (1.0, 0.0),
    16: (2.0, 0.0),
}
# Columns (0, 0) and (1, 0) are matched to a pale and a yellow ommatidium; (2, 0) to none.
MATCHED = {("L", (0.0, 0.0)): "pale", ("L", (1.0, 0.0)): "yellow"}


def test_the_template_is_measured_within_each_photoreceptors_own_column() -> None:
    template = photoreceptor_template(
        column_graph(), PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, minimum_count=5
    )
    # R1-R6 (1) -> L1 of another column (12, 7 synapses) is not a within-column partner.
    # One reconstructed cell per subtype is under the 20 a subtype template needs.
    assert template == {"R1_6": {"L1": 10, "L2": 6}, "R7": {"Mi1": 8}, "R8": {}}


def test_subtypes_with_enough_cells_get_their_own_template(monkeypatch: Any) -> None:
    monkeypatch.setattr(column_inputs, "MINIMUM_SUBTYPE_CELLS", 1)
    template = photoreceptor_template(
        column_graph(), PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, minimum_count=5
    )
    assert template["R7y"] == {"Mi1": 8}
    assert template["R1-R6"] == {"L1": 10, "L2": 6}


def test_matched_columns_get_template_photoreceptors_of_their_ommatidiums_subtype() -> None:
    graph = column_graph(input_totals=True)
    template = photoreceptor_template(graph, PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, minimum_count=5)

    result = add_template_photoreceptors(
        graph, MATCHED, PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, template
    )

    neurons = result.graph.neurons
    added = neurons.neuron_ids[neurons.neuron_ids >= TEMPLATE_ID_BASE].tolist()
    types = types_of(result.graph)
    in_first = [i for i in added if result.columns[i] == (0.0, 0.0)]
    in_second = [i for i in added if result.columns[i] == (1.0, 0.0)]
    # (0, 0) has 1 of 6 R1-R6 and its R7: 5 template R1-R6. R8's template has no partner.
    assert sorted(types[i] for i in in_first) == ["R1-R6"] * 5
    # (1, 0) has none, and a yellow ommatidium: 6 R1-R6 and an R7y.
    assert sorted(types[i] for i in in_second) == ["R1-R6"] * 6 + ["R7y"]
    # (2, 0) has no ommatidium: no template photoreceptor there.
    assert all(result.columns[i] != (2.0, 0.0) for i in added)
    edges = edges_of(result.graph)
    r1 = next(i for i in in_second if types[i] == "R1-R6")
    r7 = next(i for i in in_second if types[i] == "R7y")
    assert {t: c for (s, t), c in edges.items() if s == r1} == {12: 10, 14: 6}
    assert {t: c for (s, t), c in edges.items() if s == r7} == {15: 8}
    # Template neurons take the real photoreceptors' side, class and transmitter.
    index = neurons.neuron_ids.tolist().index(r1)
    assert neurons.sides[index] == "L"
    assert neurons.classes[index] == "visual"
    assert neurons.neurotransmitters[index] == "histamine"
    # Input totals count the template synapses.
    input_totals = neurons.input_synapse_counts
    assert input_totals is not None
    totals = dict(zip(neurons.neuron_ids.tolist(), input_totals.tolist(), strict=True))
    assert totals[14] == 6 * 6
    assert totals[12] == 7 + 6 * 10
    assert result.summary["L"] == {
        "columns": 2,
        "real": {"R1_6": 1, "R7": 1, "R8": 0},
        "template": {"R1_6": 11, "R7": 1, "R8": 0},
        "channel_fallback": ["R1-R6", "R7p", "R7y", "R8p", "R8y"],
    }


def test_a_subtype_template_is_used_over_its_channels() -> None:
    template = {"R1_6": {}, "R7": {"Mi1": 8}, "R8": {}, "R7y": {"Mi1": 12}}
    result = add_template_photoreceptors(
        column_graph(), MATCHED, PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, template
    )
    types = types_of(result.graph)
    r7 = next(i for i, t in types.items() if t == "R7y" and i >= TEMPLATE_ID_BASE)
    assert {t: c for (s, t), c in edges_of(result.graph).items() if s == r7} == {15: 12}


def test_template_ids_never_collide_with_body_ids() -> None:
    assert TEMPLATE_ID_BASE > 1_571_825_087  # the largest MaleCNS v1.0 body ID
    clashing = graph_of([TEMPLATE_ID_BASE + 1], ["L1"], [])
    with pytest.raises(ValueError, match="body IDs"):
        add_template_photoreceptors(clashing, {}, {}, {}, {"R1_6": {}, "R7": {}, "R8": {}})


def test_template_r7s_reach_the_multi_column_cell_covering_them() -> None:
    # Real R7s in columns (0, 0) and (4, 0) feed two Dm8 cells (20, 21), which span several
    # columns and so have no column of their own. Columns (1, 0) and (3, 0) have no R7.
    graph = graph_of(
        [1, 2, 10, 11, 12, 13, 20, 21],
        ["R7y", "R7p", "L3", "L3", "L3", "L3", "Dm8a", "Dm8a"],
        [(1, 20, 24), (2, 21, 20)],
    )
    photoreceptors = {1: (0.0, 0.0), 2: (4.0, 0.0)}
    cells = {10: (0.0, 0.0), 11: (1.0, 0.0), 12: (3.0, 0.0), 13: (4.0, 0.0)}
    counts, covering = covering_template(graph, photoreceptors, cells, minimum_count=5)
    assert counts == {"R1_6": {}, "R7": {"Dm8a": 22}, "R8": {}}  # mean of 24 and 20

    places = ((0.0, 0.0), (1.0, 0.0), (3.0, 0.0), (4.0, 0.0))
    result = add_template_photoreceptors(
        graph,
        {("L", column): "yellow" for column in places},
        photoreceptors,
        cells,
        {"R1_6": {}, "R7": {}, "R8": {}},
        covering=(counts, covering),
    )

    added = {
        result.columns[s]: t
        for (s, t), _ in edges_of(result.graph).items()
        if s >= TEMPLATE_ID_BASE
    }
    assert added == {(1.0, 0.0): 20, (3.0, 0.0): 21}  # each the nearest real R7's Dm8
    synapses = result.graph.synapses
    assert set(synapses.counts[synapses.source_ids >= TEMPLATE_ID_BASE].tolist()) == {22}


# The input map ----------------------------------------------------------------------------


def unit(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def test_the_column_map_drives_every_ommatidium_and_counts_subtype_agreement() -> None:
    # Two columns per eye, one R1-R6 and one R8 each (bodies 1-8), two ommatidia per eye.
    ids = list(range(1, 9))
    graph = graph_of(
        ids,
        ["R1-R6", "R8y", "R1-R6", "R8p"] * 2,
        [(1, 2, 5)],
        sides=["L"] * 4 + ["R"] * 4,
    )
    component = ComponentResolver(graph).resolve(
        ComponentSpec(
            "photoreceptors",
            ExplicitIds(tuple(ids)),
            ComponentRole.SENSORY,
            "Fixture photoreceptors",
            BiologicalStatus.ANATOMICAL,
        )
    )
    layout = SensorLayout(
        "fixture-layout",
        np.array([10, 11, 20, 21]),
        (Eye.LEFT, Eye.LEFT, Eye.RIGHT, Eye.RIGHT),
        unit(np.array([[1, 0.2, 0], [1, 0.4, 0], [1, -0.2, 0], [1, -0.4, 0]])),
        ("yellow", "yellow", "pale", "yellow"),
        ("R1_6", "R7", "R8"),
        "fixture",
        "geometry",
        "config",
    )
    columns = {1: (0.0, 0.0), 2: (0.0, 0.0), 3: (1.0, 0.0), 4: (1.0, 0.0)}
    columns |= {5: (0.0, 0.0), 6: (0.0, 0.0), 7: (1.0, 0.0), 8: (1.0, 0.0)}
    grid = {side: np.array([[0.0, 0.0], [1.0, 0.0]]) for side in ("L", "R")}

    match = match_column_grid(layout, grid, {"L": set(), "R": set()})
    mapping = build_column_input_map(layout, graph, component, columns, match)

    sources = dict(
        zip(
            mapping.target_neuron_ids[mapping.assignment_target_indices].tolist(),
            mapping.assignment_source_indices.tolist(),
            strict=True,
        )
    )
    assert sorted({source // 3 for source in sources.values()}) == [0, 1, 2, 3]  # all sites
    assert sources[1] // 3 == sources[2] // 3
    assert sources[1] // 3 != sources[3] // 3
    assert sources[1] % 3 == 0  # R1-R6 -> R1_6
    assert sources[2] % 3 == 2  # R8y -> R8
    assert {sources[b] // 3 for b in (1, 3)} == {0, 1}  # left columns on left ommatidia
    assert mapping.method == "eye-column-template-v1"
    assert mapping.details["drive"]["L"]["ommatidia_used"] == 2
    assert mapping.details["drive"]["R"]["columns_matched"] == 2
    # Left: R8y and R8p both sit on yellow ommatidia, so one agrees. Right: whichever
    # column lands where, the two are counted.
    agreement = mapping.details["subtype_agreement"]
    assert agreement["L"] == {"same": 1, "different": 1}
    assert agreement["R"]["same"] + agreement["R"]["different"] == 2
    assert set(match.subtypes(layout).values()) <= {"pale", "yellow"}
