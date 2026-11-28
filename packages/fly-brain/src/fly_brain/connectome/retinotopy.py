"""A retinotopic eye-to-photoreceptor map (fly-brain audit 4).

The flat MaleCNS tables give photoreceptors no retinal position, but their lamina and medulla
partners have medulla column coordinates (``assignedOlHex1/2``). Each photoreceptor takes the
column of its strongest postsynaptic partner that has one (R1-R6: the lamina cartridge that
pools its direction, under neural superposition; R7 and R8: their medulla column).

Columns are then placed on fly-vision's eye:
- **Hex geometry.** Measured from synapses between single-column cell types, the neighbours
  of column (a, b) are (a ± 1, b), (a, b ± 1) and (a ± 1, b ± 1) with equal signs: axial
  coordinates whose two axes are 120 degrees apart (``HEX_AXES``).
- **Orientation.** The grid is fitted to each eye's equal-area directions (azimuth
  times cos elevation, elevation) by centroid and spread, for each of the hex lattice's 12
  symmetries. The left eye's orientation is the right eye's, mirrored, because the eyes are
  mirror images. Orientations whose dorsal-rim columns (photoreceptors typed R7d/R8d) land more
  than ``rim_tolerance_deg`` from fly-vision's dorsal-rim ommatidia are rejected: this fixes
  dorsal and ventral, and front and back. Of the rest, the one whose outline fits the eye
  best wins.
- **Assignment.** Each column feeds from the nearest ommatidium.

Biological status: approximation. The orientation rests on fly-vision's dorsal-rim
placement, the outline fit and the mirror symmetry; a 60-degree alternative fits almost as
well on MaleCNS v1.0, and the manifest records every candidate's scores.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment  # pyright: ignore[reportMissingTypeStubs]
from scipy.spatial import cKDTree  # pyright: ignore[reportMissingTypeStubs]

from fly_brain.connectome.components import NetworkComponent
from fly_brain.connectome.graph import ConnectomeGraph
from fly_brain.connectome.ports import ReceptorInputMap
from fly_brain.contracts import Eye, SensorLayout

#: Rows: the hex1 and hex2 axes of the medulla column grid in a plane, one column apart.
HEX_AXES = np.array([[1.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0]])
_MIRROR = np.diag([-1.0, 1.0])


def column_positions(hexes: NDArray[np.floating]) -> NDArray[np.float64]:
    """Plane positions (n, 2), one column apart, of axial (hex1, hex2) coordinates."""
    return np.asarray(hexes, dtype=np.float64) @ HEX_AXES


def hex_symmetry(rotation: int, mirror: bool) -> NDArray[np.float64]:
    """Rotation by ``rotation`` times 60 degrees after an optional mirror (x → -x)."""
    angle = np.radians(60.0 * rotation)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return turn @ (_MIRROR if mirror else np.eye(2))


def eye_plane(directions: NDArray[np.floating]) -> NDArray[np.float64]:
    """Equal-area plane (azimuth times cos elevation, elevation) of (forward, right, up) vectors."""
    vectors = np.asarray(directions, dtype=np.float64)
    azimuth = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    elevation = np.degrees(np.arcsin(np.clip(vectors[:, 2], -1.0, 1.0)))
    return np.stack([azimuth * np.cos(np.radians(elevation)), elevation], axis=1)


@dataclass(frozen=True)
class Alignment:
    """Per side: the chosen symmetry, each column's ommatidium (index into that side's eye
    points), and the fit's scores."""

    symmetry: dict[str, tuple[int, bool]]
    ommatidium: dict[str, NDArray[np.int64]]
    scale_deg: dict[str, float]
    dorsal_rim_error_deg: dict[str, float]
    outline_error_deg: dict[str, float]
    candidates: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])


def _fit(
    columns: NDArray[np.float64], eye: NDArray[np.float64], transform: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    turned = columns @ transform.T
    centre = turned.mean(axis=0)
    spread = np.sqrt(((turned - centre) ** 2).sum(axis=1).mean())
    eye_spread = np.sqrt(((eye - eye.mean(axis=0)) ** 2).sum(axis=1).mean())
    scale = float(eye_spread / max(spread, 1e-12))
    return (turned - centre) * scale + eye.mean(axis=0), scale


def _score(
    placed: NDArray[np.float64],
    column_rim: NDArray[np.bool_],
    eye: NDArray[np.float64],
    eye_rim: NDArray[np.bool_],
) -> tuple[float, float]:
    eye_tree, placed_tree = cKDTree(eye), cKDTree(placed)
    outline = float(
        np.mean(eye_tree.query(placed)[0]) + np.mean(placed_tree.query(eye)[0])  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    )
    rim = (
        float(np.mean(cKDTree(eye[eye_rim]).query(placed[column_rim])[0]))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        if column_rim.any() and eye_rim.any()
        else float("inf")
    )
    return rim, outline


def match_one_to_one(placed: NDArray[np.floating], eye: NDArray[np.floating]) -> NDArray[np.int64]:
    """Each placed column's ommatidium (index into ``eye``), or -1: a minimum-total-distance
    matching in which no ommatidium serves two columns (endgame E1). With more columns than
    ommatidia every ommatidium is used once and the farthest columns are left without one."""
    columns = np.asarray(placed, dtype=np.float64)
    points = np.asarray(eye, dtype=np.float64)
    cost = ((columns[:, None, :] - points[None, :, :]) ** 2).sum(-1)
    rows, cols = linear_sum_assignment(cost)
    matched = np.full(len(columns), -1, dtype=np.int64)
    matched[rows] = cols
    return matched


def align_columns(
    columns: Mapping[str, NDArray[np.floating]],
    column_rim: Mapping[str, NDArray[np.bool_]],
    eye_points: Mapping[str, NDArray[np.floating]],
    eye_rim: Mapping[str, NDArray[np.bool_]],
    *,
    rim_tolerance_deg: float = 35.0,
    one_to_one: bool = False,
) -> Alignment:
    """Place each side's columns ((n, 2) axial hex coordinates) on its eye (equal-area
    points); ``*_rim`` mark dorsal-rim columns and ommatidia. Sides are ``"L"`` and ``"R"``;
    with both, the left orientation is the right one mirrored. ``one_to_one`` matches columns
    to ommatidia without reuse (``match_one_to_one``; unmatched columns get -1) instead of
    giving each column its nearest ommatidium."""
    sides = sorted(columns)
    positions = {side: column_positions(columns[side]) for side in sides}
    eyes = {side: np.asarray(eye_points[side], dtype=np.float64) for side in sides}
    candidates: list[dict[str, Any]] = []
    for rotation in range(6):
        for mirror in (False, True):
            base = hex_symmetry(rotation, mirror)
            entry: dict[str, Any] = {"rotation": rotation, "mirror": mirror, "sides": {}}
            for side in sides:
                transform = _MIRROR @ base if side == "L" and "R" in sides else base
                placed, scale = _fit(positions[side], eyes[side], transform)
                rim, outline = _score(placed, column_rim[side], eyes[side], eye_rim[side])
                entry["sides"][side] = {
                    "rim_error_deg": rim,
                    "outline_error_deg": outline,
                    "scale_deg": scale,
                }
            entry["rim_error_deg"] = max(s["rim_error_deg"] for s in entry["sides"].values())
            entry["outline_error_deg"] = sum(
                s["outline_error_deg"] for s in entry["sides"].values()
            )
            candidates.append(entry)
    passing = [c for c in candidates if c["rim_error_deg"] <= rim_tolerance_deg]
    chosen = (
        min(passing, key=lambda c: c["outline_error_deg"])
        if passing
        else min(candidates, key=lambda c: c["rim_error_deg"])
    )
    symmetry: dict[str, tuple[int, bool]] = {}
    ommatidium: dict[str, NDArray[np.int64]] = {}
    for side in sides:
        base = hex_symmetry(chosen["rotation"], chosen["mirror"])
        transform = _MIRROR @ base if side == "L" and "R" in sides else base
        placed, _ = _fit(positions[side], eyes[side], transform)
        if one_to_one:
            ommatidium[side] = match_one_to_one(placed, eyes[side])
        else:
            index = cKDTree(eyes[side]).query(placed)[1]  # pyright: ignore[reportUnknownMemberType]
            ommatidium[side] = np.asarray(index, dtype=np.int64)
        symmetry[side] = (
            (chosen["rotation"], chosen["mirror"])
            if side == "R" or "R" not in sides
            else ((-chosen["rotation"]) % 6, not chosen["mirror"])
        )
    return Alignment(
        symmetry,
        ommatidium,
        {side: float(chosen["sides"][side]["scale_deg"]) for side in sides},
        {side: float(chosen["sides"][side]["rim_error_deg"]) for side in sides},
        {side: float(chosen["sides"][side]["outline_error_deg"]) for side in sides},
        candidates,
    )


#: Photoreceptor types that mark the dorsal rim area.
DORSAL_RIM_TYPES = ("R7d", "R8d")


def build_retinotopic_input_map(
    layout: SensorLayout,
    graph: ConnectomeGraph,
    photoreceptors: NetworkComponent,
    columns: Mapping[int, tuple[float, float]],
    *,
    rim_tolerance_deg: float = 35.0,
) -> ReceptorInputMap:
    """Each photoreceptor gets its column's ommatidium, in its own channel (R1-R6, R7, R8):
    a map that keeps neighbours neighbours (audit 4). ``columns`` maps photoreceptor body IDs
    to their column's (hex1, hex2); photoreceptors without one get no input, and ommatidia
    without a column feed nothing. The manifest records the alignment and the drive per eye."""
    if photoreceptors.graph_sha256 != graph.graph_sha256:
        raise ValueError("photoreceptor component belongs to a different graph")
    channel_indexes = {name: index for index, name in enumerate(layout.channel_names)}
    if {"R1_6", "R7", "R8"} - channel_indexes.keys():
        raise ValueError("sensor layout is missing receptor channels")
    selected = np.isin(graph.neurons.neuron_ids, photoreceptors.neuron_ids)
    ids = graph.neurons.neuron_ids[selected]
    types = graph.neurons.cell_types[selected]
    sides = graph.neurons.sides[selected]
    eye_of = np.asarray([eye.value for eye in layout.eyes])
    eye_sides = {"L": Eye.LEFT.value, "R": Eye.RIGHT.value}
    rim_sites = np.asarray(layout.ommatidium_subtypes) == "dra"
    per_side: dict[str, NDArray[np.int64]] = {}
    hexes: dict[str, NDArray[np.float64]] = {}
    for side in ("L", "R"):
        chosen = (sides == side) & np.asarray([int(i) in columns for i in ids])
        per_side[side] = np.asarray(ids[chosen], dtype=np.int64)
        hexes[side] = np.asarray([columns[int(i)] for i in ids[chosen]], dtype=np.float64)
    unique: dict[str, NDArray[np.float64]] = {}
    inverse: dict[str, NDArray[np.int64]] = {}
    rims: dict[str, NDArray[np.bool_]] = {}
    for side in ("L", "R"):
        found, where = np.unique(hexes[side], axis=0, return_inverse=True)
        unique[side], inverse[side] = found, np.asarray(where, dtype=np.int64).ravel()
        is_rim = np.isin(types[np.isin(ids, per_side[side])], DORSAL_RIM_TYPES)
        rim_columns = np.zeros(len(unique[side]), dtype=np.bool_)
        rim_columns[inverse[side].ravel()[is_rim]] = True
        rims[side] = rim_columns
    site_indexes = {side: np.flatnonzero(eye_of == eye_sides[side]) for side in ("L", "R")}
    alignment = align_columns(
        unique,
        rims,
        {side: eye_plane(layout.directions[site_indexes[side]]) for side in ("L", "R")},
        {side: rim_sites[site_indexes[side]] for side in ("L", "R")},
        rim_tolerance_deg=rim_tolerance_deg,
    )
    channels = len(layout.channel_names)
    targets: list[int] = []
    sources: list[int] = []
    drive: dict[str, dict[str, int]] = {}
    type_of = dict(zip(ids.tolist(), types.tolist(), strict=True))
    for side in ("L", "R"):
        site = site_indexes[side][alignment.ommatidium[side][inverse[side].ravel()]]
        counts = {"R1_6": 0, "R7": 0, "R8": 0}
        for body, ommatidium in zip(per_side[side].tolist(), site.tolist(), strict=True):
            channel = _channel(str(type_of[body]))
            if channel is None:
                continue
            targets.append(int(body))
            sources.append(int(ommatidium) * channels + channel_indexes[channel])
            counts[channel] += 1
        drive[side] = {
            **counts,
            "ommatidia_used": int(np.unique(site).size),
            "ommatidia": int(site_indexes[side].size),
            "photoreceptors_without_column": int(np.count_nonzero(sides == side))
            - int(per_side[side].size),
        }
    target_ids = np.asarray(sorted(set(targets)), dtype=np.int64)
    return ReceptorInputMap(
        layout.layout_id,
        graph.graph_sha256,
        target_ids,
        np.searchsorted(target_ids, np.asarray(targets)).astype(np.int32),
        np.asarray(sources, dtype=np.int32),
        np.ones(len(targets), dtype=np.float32),
        layout.site_ids,
        layout.channel_names,
        layout.site_count * channels,
        method="eye-receptor-retinotopic-v1",
        unused_sources_allowed=True,
        details={
            "column_source": "strongest postsynaptic partner with assignedOlHex1/2",
            "symmetry": {side: list(value) for side, value in alignment.symmetry.items()},
            "scale_deg": alignment.scale_deg,
            "dorsal_rim_error_deg": alignment.dorsal_rim_error_deg,
            "outline_error_deg": alignment.outline_error_deg,
            "candidates": alignment.candidates,
            "drive": drive,
        },
    )


def build_column_input_map(
    layout: SensorLayout,
    graph: ConnectomeGraph,
    photoreceptors: NetworkComponent,
    columns: Mapping[int, tuple[float, float]],
    grid: Mapping[str, NDArray[np.floating]],
    *,
    rim_tolerance_deg: float = 35.0,
) -> ReceptorInputMap:
    """Endgame E1: the eye on the connectome's whole column grid. ``grid`` holds every
    column per side ((n, 2) axial hexes, from all columnar cells); it is aligned to the eye as
    ``build_retinotopic_input_map`` does, but matched one to one (``match_one_to_one``), so
    each ommatidium drives exactly one column. Each photoreceptor in ``columns`` (real and
    template, ``column_inputs``) gets its column's ommatidium in its channel."""
    if photoreceptors.graph_sha256 != graph.graph_sha256:
        raise ValueError("photoreceptor component belongs to a different graph")
    channel_indexes = {name: index for index, name in enumerate(layout.channel_names)}
    if {"R1_6", "R7", "R8"} - channel_indexes.keys():
        raise ValueError("sensor layout is missing receptor channels")
    selected = np.isin(graph.neurons.neuron_ids, photoreceptors.neuron_ids)
    ids = graph.neurons.neuron_ids[selected].tolist()
    types = dict(zip(ids, graph.neurons.cell_types[selected].tolist(), strict=True))
    sides = dict(zip(ids, graph.neurons.sides[selected].tolist(), strict=True))
    eye_of = np.asarray([eye.value for eye in layout.eyes])
    eye_sides = {"L": Eye.LEFT.value, "R": Eye.RIGHT.value}
    rim_sites = np.asarray(layout.ommatidium_subtypes) == "dra"
    sides_present = sorted(side for side in grid if side in eye_sides)
    hexes = {side: np.asarray(grid[side], dtype=np.float64) for side in sides_present}
    lookup = {
        side: {(float(a), float(b)): i for i, (a, b) in enumerate(hexes[side].tolist())}
        for side in sides_present
    }
    rims: dict[str, NDArray[np.bool_]] = {}
    for side in sides_present:
        rim = np.zeros(len(hexes[side]), dtype=np.bool_)
        for body in ids:
            if sides[body] == side and types[body] in DORSAL_RIM_TYPES and body in columns:
                where = lookup[side].get(columns[body])
                if where is not None:
                    rim[where] = True
        rims[side] = rim
    site_indexes = {side: np.flatnonzero(eye_of == eye_sides[side]) for side in sides_present}
    alignment = align_columns(
        hexes,
        rims,
        {side: eye_plane(layout.directions[site_indexes[side]]) for side in sides_present},
        {side: rim_sites[site_indexes[side]] for side in sides_present},
        rim_tolerance_deg=rim_tolerance_deg,
        one_to_one=True,
    )
    channels = len(layout.channel_names)
    targets: list[int] = []
    sources: list[int] = []
    drive: dict[str, dict[str, int]] = {}
    for side in sides_present:
        matched = alignment.ommatidium[side]
        counts = {"R1_6": 0, "R7": 0, "R8": 0}
        without = 0
        for body in ids:
            if sides[body] != side:
                continue
            channel = _channel(str(types[body]))
            where = lookup[side].get(columns[body]) if body in columns else None
            if channel is None:
                continue
            if where is None or matched[where] < 0:
                without += 1
                continue
            targets.append(int(body))
            sources.append(
                int(site_indexes[side][matched[where]]) * channels + channel_indexes[channel]
            )
            counts[channel] += 1
        driven = {int(i) for i in matched[matched >= 0].tolist()}
        drive[side] = {
            **counts,
            "ommatidia": int(site_indexes[side].size),
            "ommatidia_used": len(driven),
            "columns": len(hexes[side]),
            "columns_matched": int(np.count_nonzero(matched >= 0)),
            "photoreceptors_without_column": without,
        }
    target_ids = np.asarray(sorted(set(targets)), dtype=np.int64)
    return ReceptorInputMap(
        layout.layout_id,
        graph.graph_sha256,
        target_ids,
        np.searchsorted(target_ids, np.asarray(targets)).astype(np.int32),
        np.asarray(sources, dtype=np.int32),
        np.ones(len(targets), dtype=np.float32),
        layout.site_ids,
        layout.channel_names,
        layout.site_count * channels,
        method="eye-column-template-v1",
        unused_sources_allowed=True,
        details={
            "column_source": "every column of the columnar cells' assignedOlHex1/2",
            "assignment": "one to one (minimum total distance)",
            "symmetry": {side: list(value) for side, value in alignment.symmetry.items()},
            "scale_deg": alignment.scale_deg,
            "dorsal_rim_error_deg": alignment.dorsal_rim_error_deg,
            "outline_error_deg": alignment.outline_error_deg,
            "candidates": alignment.candidates,
            "drive": drive,
        },
    )


def receptor_channel(cell_type: str) -> str | None:
    """The eye channel a photoreceptor type reads: R1_6, R7 or R8 (None for others)."""
    return _channel(cell_type)


def _channel(cell_type: str) -> str | None:
    if cell_type == "R1-R6":
        return "R1_6"
    if cell_type.startswith("R7"):
        return "R7"
    if cell_type.startswith("R8"):
        return "R8"
    return None
