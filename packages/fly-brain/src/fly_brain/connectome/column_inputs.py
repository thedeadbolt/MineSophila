"""Template photoreceptors for the columns the reconstruction lacks them in (endgame E1).

MaleCNS v1.0 has the whole optic lobe column grid (879 columns left, 892 right; the eye has 863
ommatidia per side) but only part of the photoreceptors: the retina is outside the volume, and
3,377 R1-R6 are reconstructed against about 6 per column. A map through the photoreceptors
alone leaves 28% of the eye unused and the two eyes lopsided.

Every column is given a full photoreceptor set (6 R1-R6, 1 R7, 1 R8, as in the fly). The missing
ones are **template photoreceptors**:
- they have the real types: ``R1-R6``, and ``R7_unclear`` and ``R8_unclear``, since a missing
  R7's or R8's subtype is unknown;
- they synapse onto **their own column's cells**, one synapse count per target type: the mean
  count measured from the reconstructed photoreceptors of that channel to cells of that type in
  the same column (``photoreceptor_template``);
- they keep the real photoreceptors' class, transmitter and side.

So clamping, weight normalisation, transmitter signs and the cell-type-pair gains treat them as
the real ones. This follows Lappalainen et al. 2024, where every column receives its own
photoreceptor inputs with connectome-derived weights.

Biological status: approximation. The wiring is measured; the cells are inferred.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.connectome.graph import ConnectomeGraph
from fly_brain.connectome.retinotopy import column_positions, receptor_channel
from fly_brain.connectome.tables import NeuronTable, SynapseTable

#: Template neuron IDs start here, above every MaleCNS v1.0 body ID (the largest is 1.57e9).
TEMPLATE_ID_BASE = 10**12
CHANNELS = ("R1_6", "R7", "R8")
#: Photoreceptors per column in the fly: six outer (R1-R6) and one each of R7 and R8.
PER_COLUMN = {"R1_6": 6, "R7": 1, "R8": 1}
TEMPLATE_TYPES = {"R1_6": "R1-R6", "R7": "R7_unclear", "R8": "R8_unclear"}

Column = tuple[float, float]


def photoreceptor_template(
    graph: ConnectomeGraph,
    photoreceptor_columns: Mapping[int, Column],
    cell_columns: Mapping[int, Column],
    *,
    minimum_count: int,
) -> dict[str, dict[str, int]]:
    """Per channel, per target cell type: the mean synapse count from one reconstructed
    photoreceptor to the cells of that type in its own column (photoreceptors with no such
    partner count as zero), rounded; types under ``minimum_count`` are dropped, as the loader
    drops weaker edges."""
    neurons, synapses = graph.neurons, graph.synapses
    types = dict(zip(neurons.neuron_ids.tolist(), neurons.cell_types.tolist(), strict=True))
    sides = dict(zip(neurons.neuron_ids.tolist(), neurons.sides.tolist(), strict=True))
    photoreceptors = {
        body: channel
        for body in photoreceptor_columns
        if body in types and (channel := receptor_channel(str(types[body]))) is not None
    }
    totals: dict[str, dict[str, int]] = {channel: {} for channel in CHANNELS}
    for source, target, count in zip(
        synapses.source_ids.tolist(),
        synapses.target_ids.tolist(),
        synapses.counts.tolist(),
        strict=True,
    ):
        channel = photoreceptors.get(source)
        if channel is None or target not in cell_columns or target in photoreceptors:
            continue
        if cell_columns[target] != photoreceptor_columns[source]:
            continue
        if sides.get(target) != sides.get(source):
            continue
        name = str(types[target])
        totals[channel][name] = totals[channel].get(name, 0) + int(count)
    counts = {
        channel: sum(1 for c in photoreceptors.values() if c == channel) for channel in CHANNELS
    }
    template: dict[str, dict[str, int]] = {}
    for channel in CHANNELS:
        template[channel] = {
            name: mean
            for name, total in sorted(totals[channel].items())
            if counts[channel] and (mean := round(total / counts[channel])) >= minimum_count
        }
    return template


CoveringCells = dict[tuple[str, Column, str, str], int]


def covering_template(
    graph: ConnectomeGraph,
    photoreceptor_columns: Mapping[int, Column],
    cell_columns: Mapping[int, Column],
    *,
    minimum_count: int,
) -> tuple[dict[str, dict[str, int]], CoveringCells]:
    """Partners that span several columns (no column of their own: Dm8, Dm9, for R7).

    Returns, per channel and target type, the mean synapse count from one reconstructed
    photoreceptor to cells of that type (types under ``minimum_count`` dropped), and for each
    (side, column, channel, type) the cell a real photoreceptor there sends most synapses to:
    the cell covering that column."""
    neurons, synapses = graph.neurons, graph.synapses
    types = dict(zip(neurons.neuron_ids.tolist(), neurons.cell_types.tolist(), strict=True))
    sides = dict(zip(neurons.neuron_ids.tolist(), neurons.sides.tolist(), strict=True))
    photoreceptors = {
        body: channel
        for body in photoreceptor_columns
        if body in types and (channel := receptor_channel(str(types[body]))) is not None
    }
    totals: dict[str, dict[str, int]] = {channel: {} for channel in CHANNELS}
    strongest: dict[tuple[str, Column, str, str], tuple[int, int]] = {}
    for source, target, count in zip(
        synapses.source_ids.tolist(),
        synapses.target_ids.tolist(),
        synapses.counts.tolist(),
        strict=True,
    ):
        channel = photoreceptors.get(source)
        if channel is None or target in cell_columns or target in photoreceptors:
            continue
        if target not in types or sides.get(target) != sides.get(source):
            continue
        name = str(types[target])
        totals[channel][name] = totals[channel].get(name, 0) + int(count)
        key = (str(sides[source]), photoreceptor_columns[source], channel, name)
        if key not in strongest or int(count) > strongest[key][1]:
            strongest[key] = (int(target), int(count))
    counts = {c: sum(1 for v in photoreceptors.values() if v == c) for c in CHANNELS}
    means = {
        channel: {
            name: mean
            for name, total in sorted(totals[channel].items())
            if counts[channel] and (mean := round(total / counts[channel])) >= minimum_count
        }
        for channel in CHANNELS
    }
    covering = {key: cell for key, (cell, _) in strongest.items() if key[3] in means[key[2]]}
    return means, covering


@dataclass(frozen=True)
class TemplatedGraph:
    graph: ConnectomeGraph
    #: Every photoreceptor's column, real and template.
    columns: dict[int, Column]
    #: Per side: columns, and photoreceptors per channel, real and template.
    summary: dict[str, dict[str, Any]]


def add_template_photoreceptors(
    graph: ConnectomeGraph,
    grid: Mapping[str, NDArray[np.floating]],
    photoreceptor_columns: Mapping[int, Column],
    cell_columns: Mapping[int, Column],
    template: Mapping[str, Mapping[str, int]],
    *,
    covering: tuple[Mapping[str, Mapping[str, int]], CoveringCells] | None = None,
) -> TemplatedGraph:
    """Bring every column of ``grid`` (per side, (n, 2) axial hexes) to ``PER_COLUMN``
    photoreceptors per channel with template ones wired by ``template``, and, with
    ``covering`` (``covering_template``), to the multi-column cell that covers the nearest
    column with a real photoreceptor of that channel. A template photoreceptor with no
    partner at all is not added."""
    neurons, synapses = graph.neurons, graph.synapses
    if neurons.neuron_ids.size and int(neurons.neuron_ids.max()) >= TEMPLATE_ID_BASE:
        raise ValueError("template IDs would collide with the graph's body IDs")
    ids = neurons.neuron_ids.tolist()
    types = dict(zip(ids, neurons.cell_types.tolist(), strict=True))
    sides = dict(zip(ids, neurons.sides.tolist(), strict=True))
    index = {body: i for i, body in enumerate(ids)}
    real: dict[tuple[str, Column], dict[str, int]] = {}
    exemplar: dict[str, int] = {}
    for body, column in photoreceptor_columns.items():
        channel = receptor_channel(str(types[body])) if body in types else None
        if channel is None:
            continue
        key = (str(sides[body]), column)
        real.setdefault(key, dict.fromkeys(CHANNELS, 0))[channel] += 1
        exemplar.setdefault(channel, body)
    cells: dict[tuple[str, Column], dict[str, list[int]]] = {}
    for body, column in cell_columns.items():
        if body in types and receptor_channel(str(types[body])) is None:
            cells.setdefault((str(sides[body]), column), {}).setdefault(
                str(types[body]), []
            ).append(body)
    covering_counts: Mapping[str, Mapping[str, int]] = {}
    covering_cells: CoveringCells = {}
    if covering is not None:
        covering_counts, covering_cells = covering
    nearby: dict[tuple[str, str, str], tuple[NDArray[np.float64], list[int]]] = {}
    for (side, column, channel, name), cell in covering_cells.items():
        positions, found_cells = nearby.setdefault((side, channel, name), (np.zeros((0, 2)), []))
        nearby[(side, channel, name)] = (
            np.vstack([positions, column_positions(np.asarray([column]))]),
            [*found_cells, cell],
        )

    def covering_partners(side: str, column: Column, channel: str) -> list[tuple[int, int]]:
        found: list[tuple[int, int]] = []
        here = column_positions(np.asarray([column]))[0]
        for name, count in covering_counts.get(channel, {}).items():
            entry = nearby.get((side, channel, name))
            if entry is None:
                continue
            positions, found_cells = entry
            found.append((found_cells[int(np.argmin(((positions - here) ** 2).sum(-1)))], count))
        return found

    new_ids: list[int] = []
    new_types: list[str] = []
    new_sides: list[str] = []
    new_exemplars: list[int] = []
    sources: list[int] = []
    targets: list[int] = []
    counts: list[int] = []
    columns: dict[int, Column] = dict(photoreceptor_columns)
    summary: dict[str, dict[str, Any]] = {}
    next_id = TEMPLATE_ID_BASE
    for side in sorted(grid):
        added = dict.fromkeys(CHANNELS, 0)
        found = dict.fromkeys(CHANNELS, 0)
        hexes = np.asarray(grid[side], dtype=np.float64)
        for hex_row in hexes.tolist():
            column = (float(hex_row[0]), float(hex_row[1]))
            have = real.get((side, column), dict.fromkeys(CHANNELS, 0))
            local = cells.get((side, column), {})
            for channel in CHANNELS:
                found[channel] += have[channel]
                partners = [
                    (target, count)
                    for name, count in template.get(channel, {}).items()
                    for target in local.get(name, [])
                ] + covering_partners(side, column, channel)
                if not partners or channel not in exemplar:
                    continue
                for _ in range(max(0, PER_COLUMN[channel] - have[channel])):
                    body = next_id
                    next_id += 1
                    new_ids.append(body)
                    new_types.append(TEMPLATE_TYPES[channel])
                    new_sides.append(side)
                    new_exemplars.append(exemplar[channel])
                    columns[body] = column
                    for target, count in partners:
                        sources.append(body)
                        targets.append(target)
                        counts.append(count)
                    added[channel] += 1
        summary[side] = {"columns": len(hexes), "real": found, "template": added}
    exemplar_rows = np.asarray([index[body] for body in new_exemplars], dtype=np.int64)
    totals = neurons.input_synapse_counts
    if totals is not None:
        totals = np.asarray(totals, dtype=np.int64).copy()
        np.add.at(
            totals,
            np.asarray([index[t] for t in targets], dtype=np.int64),
            np.asarray(counts, dtype=np.int64),
        )
        totals = np.concatenate([totals, np.zeros(len(new_ids), dtype=np.int64)])
    grown = NeuronTable(
        neuron_ids=np.concatenate([neurons.neuron_ids, np.asarray(new_ids, dtype=np.int64)]),
        cell_types=np.concatenate([neurons.cell_types, np.asarray(new_types, dtype=str)]),
        classes=np.concatenate([neurons.classes, neurons.classes[exemplar_rows]]),
        neuropils=np.concatenate([neurons.neuropils, neurons.neuropils[exemplar_rows]]),
        neurotransmitters=np.concatenate(
            [neurons.neurotransmitters, neurons.neurotransmitters[exemplar_rows]]
        ),
        sides=np.concatenate([neurons.sides, np.asarray(new_sides, dtype=str)]),
        input_synapse_counts=totals,
    )
    wired = SynapseTable(
        source_ids=np.concatenate([synapses.source_ids, np.asarray(sources, dtype=np.int64)]),
        target_ids=np.concatenate([synapses.target_ids, np.asarray(targets, dtype=np.int64)]),
        counts=np.concatenate([synapses.counts, np.asarray(counts, dtype=np.int64)]),
        confidence=None
        if synapses.confidence is None
        else np.concatenate([synapses.confidence, np.ones(len(sources), dtype=np.float32)]),
    )
    return TemplatedGraph(replace(graph, neurons=grown, synapses=wired), columns, summary)
