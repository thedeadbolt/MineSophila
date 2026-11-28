"""Template photoreceptors for the columns the reconstruction lacks them in (endgame E1).

MaleCNS v1.0 has the whole optic lobe column grid (879 columns left, 892 right; the eye has 863
ommatidia per side) but only part of the photoreceptors: the retina is outside the volume, and
3,377 R1-R6 are reconstructed against about 6 per column. A map through the photoreceptors
alone leaves 28% of the eye unused and the two eyes lopsided.

Every column is given a full photoreceptor set (6 R1-R6, 1 R7, 1 R8, as in the fly). The missing
ones are **template photoreceptors**:
- they have the real types: ``R1-R6``; for R7 and R8 the subtype of the ommatidium their column
  is matched to (pale → ``R7p``/``R8p``, yellow and dorsal yellow → ``R7y``/``R8y``, dorsal
  rim → ``R7d``/``R8d``; endgame E1b);
- they synapse onto **their own column's cells**, one synapse count per target type: the mean
  count measured from the reconstructed photoreceptors of the same subtype to cells of that
  type in the same column (``photoreceptor_template``), or of the same channel when fewer than
  ``MINIMUM_SUBTYPE_CELLS`` of that subtype are reconstructed;
- they also synapse onto the multi-column cells (Dm8, Dm9, ...) covering the nearest column
  with a real photoreceptor of their channel (``covering_template``);
- only columns matched to an ommatidium get them: a column with no ommatidium gets none;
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
from fly_brain.connectome.retinotopy import TEMPLATE_ID_BASE as TEMPLATE_ID_BASE
from fly_brain.connectome.retinotopy import column_positions, receptor_channel
from fly_brain.connectome.tables import NeuronTable, SynapseTable

CHANNELS = ("R1_6", "R7", "R8")
#: Photoreceptors per column in the fly: six outer (R1-R6) and one each of R7 and R8.
PER_COLUMN = {"R1_6": 6, "R7": 1, "R8": 1}
#: Photoreceptor subtypes with their own template; others (R7_unclear, ...) count only toward
#: their channel's.
SUBTYPES = ("R1-R6", "R7p", "R7y", "R7d", "R8p", "R8y", "R8d")
#: A subtype with fewer reconstructed cells (with a column) uses its channel's template.
MINIMUM_SUBTYPE_CELLS = 20
#: fly-vision ommatidium subtype -> the R7/R8 subtype letter.
OMMATIDIUM_LETTER = {"pale": "p", "yellow": "y", "dorsal_yellow": "y", "dra": "d"}

Column = tuple[float, float]
SideColumn = tuple[str, Column]


def template_type(channel: str, ommatidium: str) -> str:
    """The cell type of a template photoreceptor in a column whose ommatidium has this
    fly-vision subtype."""
    if channel == "R1_6":
        return "R1-R6"
    return channel + OMMATIDIUM_LETTER[ommatidium]


def assign_columns(
    support: Mapping[int, Mapping[Column, int]],
    types: Mapping[int, str],
    sides: Mapping[int, str],
) -> tuple[dict[int, Column], list[int]]:
    """Each photoreceptor's column: the one receiving most of its synapses (``support``: per
    photoreceptor, synapses into each partner column), not its single strongest partner's.
    A column then keeps at most ``PER_COLUMN`` per channel, those with most synapses into it;
    the rest are returned as over capacity, with no column."""
    chosen: dict[int, Column] = {}
    for body, columns in support.items():
        channel = receptor_channel(str(types.get(body, "")))
        if channel is None or not columns:
            continue
        chosen[body] = max(sorted(columns), key=lambda column: columns[column])
    groups: dict[tuple[str, Column, str], list[int]] = {}
    for body, column in chosen.items():
        channel = receptor_channel(str(types[body]))
        assert channel is not None
        groups.setdefault((str(sides[body]), column, channel), []).append(body)
    over: list[int] = []
    for (_, column, channel), bodies in groups.items():
        ranked = sorted(bodies, key=lambda body: (-support[body][column], body))
        for body in ranked[PER_COLUMN[channel] :]:
            over.append(body)
            del chosen[body]
    return chosen, sorted(over)


def _template_keys(cell_type: str) -> tuple[str, ...]:
    """The template keys a reconstructed photoreceptor contributes to: its subtype (if one of
    ``SUBTYPES``) and its channel."""
    channel = receptor_channel(cell_type)
    if channel is None:
        return ()
    return (cell_type, channel) if cell_type in SUBTYPES else (channel,)


def _means(
    totals: Mapping[str, Mapping[str, int]], cells: Mapping[str, int], minimum_count: int
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for key, number in cells.items():
        if key in SUBTYPES and number < MINIMUM_SUBTYPE_CELLS:
            continue
        out[key] = {
            name: mean
            for name, total in sorted(totals.get(key, {}).items())
            if (mean := round(total / number)) >= minimum_count
        }
    for channel in CHANNELS:
        out.setdefault(channel, {})
    return out


def photoreceptor_template(
    graph: ConnectomeGraph,
    photoreceptor_columns: Mapping[int, Column],
    cell_columns: Mapping[int, Column],
    *,
    minimum_count: int,
) -> dict[str, dict[str, int]]:
    """Per subtype (``SUBTYPES``, with at least ``MINIMUM_SUBTYPE_CELLS`` reconstructed) and per
    channel, per target cell type: the mean synapse count from one reconstructed
    photoreceptor to the cells of that type in its own column (photoreceptors with no such
    partner count as zero), rounded; types under ``minimum_count`` are dropped, as the loader
    drops weaker edges."""
    neurons, synapses = graph.neurons, graph.synapses
    types = dict(zip(neurons.neuron_ids.tolist(), neurons.cell_types.tolist(), strict=True))
    sides = dict(zip(neurons.neuron_ids.tolist(), neurons.sides.tolist(), strict=True))
    keys = {
        body: found
        for body in photoreceptor_columns
        if body in types and (found := _template_keys(str(types[body])))
    }
    totals: dict[str, dict[str, int]] = {}
    for source, target, count in zip(
        synapses.source_ids.tolist(),
        synapses.target_ids.tolist(),
        synapses.counts.tolist(),
        strict=True,
    ):
        found = keys.get(source)
        if found is None or target not in cell_columns or target in keys:
            continue
        if cell_columns[target] != photoreceptor_columns[source]:
            continue
        if sides.get(target) != sides.get(source):
            continue
        name = str(types[target])
        for key in found:
            totals.setdefault(key, {})[name] = totals.get(key, {}).get(name, 0) + int(count)
    cells: dict[str, int] = {}
    for found in keys.values():
        for key in found:
            cells[key] = cells.get(key, 0) + 1
    return _means(totals, cells, minimum_count)


CoveringCells = dict[tuple[str, Column, str, str], int]


def covering_template(
    graph: ConnectomeGraph,
    photoreceptor_columns: Mapping[int, Column],
    cell_columns: Mapping[int, Column],
    *,
    minimum_count: int,
) -> tuple[dict[str, dict[str, int]], CoveringCells]:
    """Partners that span several columns (no column of their own: Dm8, Dm9, for R7).

    Returns, per subtype and channel (as ``photoreceptor_template``) and target type, the mean
    synapse count from one reconstructed photoreceptor to cells of that type (types under
    ``minimum_count`` dropped), and for each (side, column, channel, type) the cell a real
    photoreceptor of that channel there sends most synapses to: the cell covering it."""
    neurons, synapses = graph.neurons, graph.synapses
    types = dict(zip(neurons.neuron_ids.tolist(), neurons.cell_types.tolist(), strict=True))
    sides = dict(zip(neurons.neuron_ids.tolist(), neurons.sides.tolist(), strict=True))
    keys = {
        body: found
        for body in photoreceptor_columns
        if body in types and (found := _template_keys(str(types[body])))
    }
    totals: dict[str, dict[str, int]] = {}
    strongest: dict[tuple[str, Column, str, str], tuple[int, int]] = {}
    for source, target, count in zip(
        synapses.source_ids.tolist(),
        synapses.target_ids.tolist(),
        synapses.counts.tolist(),
        strict=True,
    ):
        found = keys.get(source)
        if found is None or target in cell_columns or target in keys:
            continue
        if target not in types or sides.get(target) != sides.get(source):
            continue
        name = str(types[target])
        for key in found:
            totals.setdefault(key, {})[name] = totals.get(key, {}).get(name, 0) + int(count)
        channel = found[-1]
        place = (str(sides[source]), photoreceptor_columns[source], channel, name)
        if place not in strongest or int(count) > strongest[place][1]:
            strongest[place] = (int(target), int(count))
    cells: dict[str, int] = {}
    for found in keys.values():
        for key in found:
            cells[key] = cells.get(key, 0) + 1
    means = _means(totals, cells, minimum_count)
    covering = {
        place: cell for place, (cell, _) in strongest.items() if place[3] in means[place[2]]
    }
    return means, covering


@dataclass(frozen=True)
class TemplatedGraph:
    graph: ConnectomeGraph
    #: Every photoreceptor's column, real and template.
    columns: dict[int, Column]
    #: Per side: matched columns, photoreceptors per channel (real, template), and the
    #: template types that fell back to their channel's wiring.
    summary: dict[str, dict[str, Any]]


def add_template_photoreceptors(
    graph: ConnectomeGraph,
    matched: Mapping[SideColumn, str],
    photoreceptor_columns: Mapping[int, Column],
    cell_columns: Mapping[int, Column],
    template: Mapping[str, Mapping[str, int]],
    *,
    covering: tuple[Mapping[str, Mapping[str, int]], CoveringCells] | None = None,
) -> TemplatedGraph:
    """Bring every matched column (``matched``: (side, column) -> its ommatidium's fly-vision
    subtype) to ``PER_COLUMN`` photoreceptors per channel with template ones: typed by
    ``template_type``, wired by ``template`` (their subtype's entry, else their channel's) and,
    with ``covering``, to the multi-column cell covering the nearest column with a real
    photoreceptor of their channel. A template photoreceptor with no partner is not added."""
    neurons, synapses = graph.neurons, graph.synapses
    if neurons.neuron_ids.size and int(neurons.neuron_ids.max()) >= TEMPLATE_ID_BASE:
        raise ValueError("template IDs would collide with the graph's body IDs")
    ids = neurons.neuron_ids.tolist()
    types = dict(zip(ids, neurons.cell_types.tolist(), strict=True))
    sides = dict(zip(ids, neurons.sides.tolist(), strict=True))
    index = {body: i for i, body in enumerate(ids)}
    real: dict[SideColumn, dict[str, int]] = {}
    exemplar: dict[str, int] = {}
    for body, column in photoreceptor_columns.items():
        channel = receptor_channel(str(types[body])) if body in types else None
        if channel is None:
            continue
        key = (str(sides[body]), column)
        real.setdefault(key, dict.fromkeys(CHANNELS, 0))[channel] += 1
        exemplar.setdefault(channel, body)
    cells: dict[SideColumn, dict[str, list[int]]] = {}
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

    def wiring(
        table: Mapping[str, Mapping[str, int]], kind: str, channel: str
    ) -> Mapping[str, int]:
        return table[kind] if kind in table else table.get(channel, {})

    def covering_partners(
        side: str, column: Column, channel: str, kind: str
    ) -> list[tuple[int, int]]:
        found: list[tuple[int, int]] = []
        here = column_positions(np.asarray([column]))[0]
        for name, count in wiring(covering_counts, kind, channel).items():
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
    for side in sorted({side for side, _ in matched}):
        added = dict.fromkeys(CHANNELS, 0)
        found = dict.fromkeys(CHANNELS, 0)
        fallback: set[str] = set()
        side_columns = sorted(column for s, column in matched if s == side)
        for column in side_columns:
            ommatidium = matched[(side, column)]
            have = real.get((side, column), dict.fromkeys(CHANNELS, 0))
            local = cells.get((side, column), {})
            for channel in CHANNELS:
                found[channel] += have[channel]
                kind = template_type(channel, ommatidium)
                if kind not in template:
                    fallback.add(kind)
                partners = [
                    (target, count)
                    for name, count in wiring(template, kind, channel).items()
                    for target in local.get(name, [])
                ] + covering_partners(side, column, channel, kind)
                if not partners or channel not in exemplar:
                    continue
                for _ in range(max(0, PER_COLUMN[channel] - have[channel])):
                    body = next_id
                    next_id += 1
                    new_ids.append(body)
                    new_types.append(kind)
                    new_sides.append(side)
                    new_exemplars.append(exemplar[channel])
                    columns[body] = column
                    for target, count in partners:
                        sources.append(body)
                        targets.append(target)
                        counts.append(count)
                    added[channel] += 1
        summary[side] = {
            "columns": len(side_columns),
            "real": found,
            "template": added,
            "channel_fallback": sorted(fallback),
        }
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
