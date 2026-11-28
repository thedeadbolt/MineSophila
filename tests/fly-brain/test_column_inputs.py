"""Endgame E1: every ommatidium drives its own connectome column.

The reconstruction has one medulla column per ommatidium (879 left, 892 right, against 863),
but only part of the photoreceptors. Columns are matched to ommatidia one to one, and a column
missing photoreceptors gets template ones: the real types, wired to the column's own cells
with the synapse counts measured on the reconstructed photoreceptors.
"""

import numpy as np
import pytest

from fly_brain.connectome import ConnectomeGraph, ConnectomeRelease, NeuronTable, SynapseTable
from fly_brain.connectome.column_inputs import (
    TEMPLATE_ID_BASE,
    add_template_photoreceptors,
    photoreceptor_template,
)
from fly_brain.connectome.retinotopy import (
    align_columns,
    column_positions,
    hex_symmetry,
    match_one_to_one,
)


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


def column_graph(input_totals: bool = False) -> ConnectomeGraph:
    # Column (0, 0): real R1-R6 (1) and R7 (2); cells L1 (10), L2 (11), Mi1 (13).
    # Column (1, 0): no photoreceptors; cells L1 (12), L2 (14), Mi1 (15).
    ids = np.array([1, 2, 10, 11, 12, 13, 14, 15])
    types = np.array(["R1-R6", "R7y", "L1", "L2", "L1", "Mi1", "L2", "Mi1"])
    return ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "78" * 32, "fixture://columns", "CC0"),
        NeuronTable(
            neuron_ids=ids,
            cell_types=types,
            classes=np.array(["visual"] * 2 + ["optic"] * 6),
            neuropils=np.full(8, ""),
            neurotransmitters=np.array(["histamine"] * 2 + ["acetylcholine"] * 6),
            sides=np.full(8, "L"),
            input_synapse_counts=np.array([0, 0, 10, 6, 7, 8, 0, 0]) if input_totals else None,
        ),
        SynapseTable(
            source_ids=np.array([1, 1, 1, 2]),
            target_ids=np.array([10, 11, 12, 13]),
            counts=np.array([10, 6, 7, 8]),
        ),
    )


PHOTORECEPTOR_COLUMNS = {1: (0.0, 0.0), 2: (0.0, 0.0)}
CELL_COLUMNS = {
    10: (0.0, 0.0),
    11: (0.0, 0.0),
    13: (0.0, 0.0),
    12: (1.0, 0.0),
    14: (1.0, 0.0),
    15: (1.0, 0.0),
}


def test_the_template_is_measured_within_each_photoreceptors_own_column() -> None:
    template = photoreceptor_template(
        column_graph(), PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, minimum_count=5
    )
    # R1-R6 (1) -> L1 of another column (12, 7 synapses) is not a within-column partner.
    assert template == {"R1_6": {"L1": 10, "L2": 6}, "R7": {"Mi1": 8}, "R8": {}}


def test_columns_missing_photoreceptors_get_template_ones_with_measured_synapses() -> None:
    graph = column_graph(input_totals=True)
    template = photoreceptor_template(graph, PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, minimum_count=5)
    grid = {"L": np.array([[0.0, 0.0], [1.0, 0.0]])}

    result = add_template_photoreceptors(graph, grid, PHOTORECEPTOR_COLUMNS, CELL_COLUMNS, template)

    neurons, synapses = result.graph.neurons, result.graph.synapses
    added = neurons.neuron_ids[neurons.neuron_ids >= TEMPLATE_ID_BASE]
    types = dict(zip(neurons.neuron_ids.tolist(), neurons.cell_types.tolist(), strict=True))
    columns = result.columns
    # Column (0, 0) has 1 of 6 R1-R6 and its R7: 5 template R1-R6. R8's template has no
    # partner in the graph, so none is added anywhere.
    # Column (1, 0) has none: 6 R1-R6 and 1 R7.
    assert len(added) == 12
    in_first = [i for i in added.tolist() if columns[i] == (0.0, 0.0)]
    in_second = [i for i in added.tolist() if columns[i] == (1.0, 0.0)]
    assert [types[i] for i in in_first] == ["R1-R6"] * 5
    assert sorted(types[i] for i in in_second) == ["R1-R6"] * 6 + ["R7_unclear"]
    # Each template photoreceptor contacts its own column's cells with the measured counts.
    edges = {
        (int(s), int(t)): int(c)
        for s, t, c in zip(synapses.source_ids, synapses.target_ids, synapses.counts, strict=True)
    }
    r1 = next(i for i in in_second if types[i] == "R1-R6")
    r7 = next(i for i in in_second if types[i] == "R7_unclear")
    assert {t: c for (s, t), c in edges.items() if s == r1} == {12: 10, 14: 6}
    assert {t: c for (s, t), c in edges.items() if s == r7} == {15: 8}
    # Template neurons take the real photoreceptors' side, class and transmitter.
    index = neurons.neuron_ids.tolist().index(r1)
    assert (neurons.sides[index], neurons.classes[index], neurons.neurotransmitters[index]) == (
        "L",
        "visual",
        "histamine",
    )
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
    }


def test_template_ids_never_collide_with_body_ids() -> None:
    assert TEMPLATE_ID_BASE > 1_571_825_087  # the largest MaleCNS v1.0 body ID
    bad = column_graph()
    clashing = ConnectomeGraph(
        bad.release,
        NeuronTable(
            neuron_ids=np.array([TEMPLATE_ID_BASE + 1]),
            cell_types=np.array(["L1"]),
            classes=np.array(["optic"]),
            neuropils=np.array([""]),
            neurotransmitters=np.array([""]),
            sides=np.array(["L"]),
        ),
        SynapseTable(np.array([], np.int64), np.array([], np.int64), np.array([], np.int64)),
    )
    with pytest.raises(ValueError, match="body IDs"):
        add_template_photoreceptors(
            clashing,
            {"L": np.zeros((0, 2))},
            {},
            {},
            {"R1_6": {}, "R7": {}, "R8": {}},
        )


def unit(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def test_the_column_map_drives_every_ommatidium_through_its_columns_photoreceptors() -> None:
    from fly_brain import Eye, SensorLayout
    from fly_brain.connectome import (
        BiologicalStatus,
        ComponentResolver,
        ComponentRole,
        ComponentSpec,
        ExplicitIds,
    )
    from fly_brain.connectome.retinotopy import build_column_input_map

    # Two columns per eye, one R1-R6 and one R8 each (bodies 1-8), two ommatidia per eye.
    ids = np.arange(1, 9)
    graph = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "78" * 32, "fixture://columns", "CC0"),
        NeuronTable(
            neuron_ids=ids,
            cell_types=np.array(["R1-R6", "R8y"] * 4),
            classes=np.full(8, "visual"),
            neuropils=np.full(8, ""),
            neurotransmitters=np.full(8, "histamine"),
            sides=np.array(["L"] * 4 + ["R"] * 4),
        ),
        SynapseTable(np.array([1]), np.array([2]), np.array([5])),
    )
    component = ComponentResolver(graph).resolve(
        ComponentSpec(
            "photoreceptors",
            ExplicitIds(tuple(ids.tolist())),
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
        ("pale", "yellow", "pale", "yellow"),
        ("R1_6", "R7", "R8"),
        "fixture",
        "geometry",
        "config",
    )
    columns = {1: (0.0, 0.0), 2: (0.0, 0.0), 3: (1.0, 0.0), 4: (1.0, 0.0)}
    columns |= {5: (0.0, 0.0), 6: (0.0, 0.0), 7: (1.0, 0.0), 8: (1.0, 0.0)}
    grid = {side: np.array([[0.0, 0.0], [1.0, 0.0]]) for side in ("L", "R")}

    mapping = build_column_input_map(layout, graph, component, columns, grid)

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


def test_template_r7s_reach_the_multi_column_cell_covering_them() -> None:
    from fly_brain.connectome.column_inputs import covering_template

    # Real R7s in columns (0, 0) and (4, 0) feed two Dm8 cells (20, 21), which span several
    # columns and so have no column of their own. Columns (1, 0) and (3, 0) have no R7.
    ids = np.array([1, 2, 10, 11, 12, 13, 20, 21])
    types = np.array(["R7y", "R7p", "L3", "L3", "L3", "L3", "Dm8a", "Dm8a"])
    graph = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "78" * 32, "fixture://r7", "CC0"),
        NeuronTable(
            neuron_ids=ids,
            cell_types=types,
            classes=np.array(["visual"] * 2 + ["optic"] * 6),
            neuropils=np.full(8, ""),
            neurotransmitters=np.array(["histamine"] * 2 + ["acetylcholine"] * 6),
            sides=np.full(8, "L"),
        ),
        SynapseTable(np.array([1, 2]), np.array([20, 21]), np.array([24, 20])),
    )
    photoreceptors = {1: (0.0, 0.0), 2: (4.0, 0.0)}
    cells = {10: (0.0, 0.0), 11: (1.0, 0.0), 12: (3.0, 0.0), 13: (4.0, 0.0)}
    counts, covering = covering_template(graph, photoreceptors, cells, minimum_count=5)
    assert counts == {"R1_6": {}, "R7": {"Dm8a": 22}, "R8": {}}  # mean of 24 and 20

    result = add_template_photoreceptors(
        graph,
        {"L": np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [4.0, 0.0]])},
        photoreceptors,
        cells,
        {"R1_6": {}, "R7": {}, "R8": {}},
        covering=(counts, covering),
    )

    synapses = result.graph.synapses
    added = {
        result.columns[int(s)]: int(t)
        for s, t in zip(synapses.source_ids, synapses.target_ids, strict=True)
        if s >= TEMPLATE_ID_BASE
    }
    assert added == {(1.0, 0.0): 20, (3.0, 0.0): 21}  # each the nearest real R7's Dm8
    assert set(synapses.counts[synapses.source_ids >= TEMPLATE_ID_BASE].tolist()) == {22}
