# pyright: reportArgumentType=false, reportCallIssue=false, reportMissingTypeArgument=false
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportUnknownParameterType=false
"""Pinned loader for the official MaleCNS v1.0 flat connectome."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
from numpy.typing import NDArray

from fly_brain.connectome.graph import ConnectomeGraph
from fly_brain.connectome.release import ConnectomeRelease
from fly_brain.connectome.tables import NeuronTable, SynapseTable

MALE_CNS_V1_RELEASE = ConnectomeRelease(
    source="male-cns",
    version="1.0-minconf-0.5",
    artifact_sha256="97649f72a1dfcd47d1fabac78f3c97314acd95987f2fe2ac88e8281c410a916f",
    source_uri="https://male-cns.janelia.org/download/",
    license_name="CC BY 4.0",
)

_FILES = {
    "annotations": (
        "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2",
    ),
    "neurotransmitters": (
        "body-neurotransmitters-male-cns-v1.0.feather",
        "95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621",
    ),
    "weights": (
        "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
        "e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1",
    ),
}


@dataclass(frozen=True)
class MaleCNSLoader:
    root: Path
    minimum_synapse_count: int = 50
    neuron_ids: tuple[int, ...] | None = None
    verify_checksums: bool = True
    input_totals: bool = False

    def __post_init__(self) -> None:
        if self.minimum_synapse_count < 1:
            raise ValueError("minimum_synapse_count must be positive")

    def input_share_types(
        self, target_groups: tuple[tuple[str, ...], ...], *, minimum_share: float
    ) -> tuple[str, ...]:
        """Cell types giving at least ``minimum_share`` of any target group's input.

        Shares are over edges at or above ``minimum_synapse_count``. Each group's total input is
        pooled over its cell types. Untyped neurons are not reported.
        """
        types = self._types()
        weights = self._strong_weights()
        found: set[str] = set()
        for group in target_groups:
            targets = [body for body, cell_type in types.items() if cell_type in group]
            edges = weights.filter(pc.is_in(weights["body_post"], value_set=pa.array(targets)))
            found |= _shares(
                edges["body_pre"].to_pylist(), edges["weight"].to_pylist(), types, minimum_share
            )
        return tuple(sorted(found))

    def output_share_types(
        self, source_types: tuple[str, ...], *, minimum_share: float
    ) -> tuple[str, ...]:
        """Cell types receiving at least ``minimum_share`` of ``source_types``' pooled output."""
        types = self._types()
        weights = self._strong_weights()
        sources = [body for body, cell_type in types.items() if cell_type in source_types]
        edges = weights.filter(pc.is_in(weights["body_pre"], value_set=pa.array(sources)))
        found = _shares(
            edges["body_post"].to_pylist(), edges["weight"].to_pylist(), types, minimum_share
        )
        return tuple(sorted(found))

    def cell_columns(self) -> tuple[dict[int, tuple[float, float]], dict[str, NDArray[np.float64]]]:
        """Endgame E1: every annotated cell's optic-lobe column (``assignedOlHex1/2``), and the
        whole column grid per side (L, R; side from ``somaSide``, else ``rootSide``): the
        distinct columns of all columnar cells, sorted."""
        annotations = feather.read_table(
            self.root / _FILES["annotations"][0],
            columns=["bodyId", "assignedOlHex1", "assignedOlHex2", "somaSide", "rootSide"],
            memory_map=True,
        )
        hexed = annotations.filter(pc.is_valid(annotations["assignedOlHex1"]))
        hexed = hexed.filter(pc.is_valid(hexed["assignedOlHex2"]))
        sides = _coalesce(_strings(hexed["somaSide"]), _strings(hexed["rootSide"]))
        columns: dict[int, tuple[float, float]] = {}
        grid: dict[str, set[tuple[float, float]]] = {"L": set(), "R": set()}
        for body, a, b, side in zip(
            hexed["bodyId"].to_pylist(),
            hexed["assignedOlHex1"].to_pylist(),
            hexed["assignedOlHex2"].to_pylist(),
            sides.tolist(),
            strict=True,
        ):
            column = (float(a), float(b))
            columns[int(body)] = column
            if side in grid:
                grid[side].add(column)
        return columns, {
            side: np.asarray(sorted(values), dtype=np.float64).reshape(-1, 2)
            for side, values in grid.items()
        }

    def photoreceptor_column_support(
        self, photoreceptor_ids: NDArray[np.int64]
    ) -> dict[int, dict[tuple[float, float], int]]:
        """Endgame E1b: per photoreceptor, its synapses into each partner column (partners
        with ``assignedOlHex1/2``, all synapses, no count floor), for
        ``column_inputs.assign_columns``."""
        annotations = feather.read_table(
            self.root / _FILES["annotations"][0],
            columns=["bodyId", "assignedOlHex1", "assignedOlHex2"],
            memory_map=True,
        )
        hexed = annotations.filter(pc.is_valid(annotations["assignedOlHex1"]))
        column = {
            int(body): (float(a), float(b))
            for body, a, b in zip(
                hexed["bodyId"].to_pylist(),
                hexed["assignedOlHex1"].to_pylist(),
                hexed["assignedOlHex2"].to_pylist(),
                strict=True,
            )
            if a is not None and b is not None
        }
        weights = feather.read_table(self.root / _FILES["weights"][0], memory_map=True)
        edges = weights.filter(
            pc.is_in(weights["body_pre"], value_set=pa.array(np.asarray(photoreceptor_ids)))
        )
        support: dict[int, dict[tuple[float, float], int]] = {}
        for pre, post, weight in zip(
            edges["body_pre"].to_pylist(),
            edges["body_post"].to_pylist(),
            edges["weight"].to_pylist(),
            strict=True,
        ):
            place = column.get(int(post))
            if place is None:
                continue
            into = support.setdefault(int(pre), {})
            into[place] = into.get(place, 0) + int(weight)
        return support

    def photoreceptor_columns(
        self, photoreceptor_ids: NDArray[np.int64]
    ) -> dict[int, tuple[float, float]]:
        """Each photoreceptor's medulla column (audit 4): the ``assignedOlHex1/2`` of its
        strongest postsynaptic partner that has them, over all synapses (no count floor).
        Photoreceptors without such a partner are left out."""
        annotations = feather.read_table(
            self.root / _FILES["annotations"][0],
            columns=["bodyId", "assignedOlHex1", "assignedOlHex2"],
            memory_map=True,
        )
        hexed = annotations.filter(pc.is_valid(annotations["assignedOlHex1"]))
        column = {
            int(body): (float(a), float(b))
            for body, a, b in zip(
                hexed["bodyId"].to_pylist(),
                hexed["assignedOlHex1"].to_pylist(),
                hexed["assignedOlHex2"].to_pylist(),
                strict=True,
            )
        }
        weights = feather.read_table(self.root / _FILES["weights"][0], memory_map=True)
        edges = weights.filter(
            pc.is_in(weights["body_pre"], value_set=pa.array(np.asarray(photoreceptor_ids)))
        )
        best: dict[int, tuple[int, int]] = {}
        for pre, post, weight in zip(
            edges["body_pre"].to_pylist(),
            edges["body_post"].to_pylist(),
            edges["weight"].to_pylist(),
            strict=True,
        ):
            if (
                weight is not None
                and int(post) in column
                and weight > best.get(int(pre), (0, 0))[1]
            ):
                best[int(pre)] = (int(post), int(weight))
        return {pre: column[post] for pre, (post, _) in best.items()}

    def annotation_cell_types(self) -> list[str]:
        """The cell type of every typed neuron, one entry per neuron."""
        return list(self._types().values())

    def present_types(self) -> set[str]:
        """Every annotated cell type in the release."""
        return set(self._types().values())

    def superclass_types(self, superclass: str) -> set[str]:
        """Cell types with at least one neuron of ``superclass``."""
        table = feather.read_table(
            self.root / _FILES["annotations"][0], columns=["type", "superclass"], memory_map=True
        )
        return {
            str(cell_type)
            for cell_type, value in zip(
                table["type"].to_pylist(), table["superclass"].to_pylist(), strict=True
            )
            if cell_type and value == superclass
        }

    def _types(self) -> dict[int, str]:
        table = feather.read_table(
            self.root / _FILES["annotations"][0], columns=["bodyId", "type"], memory_map=True
        )
        return {
            int(body): str(cell_type)
            for body, cell_type in zip(
                table["bodyId"].to_pylist(), table["type"].to_pylist(), strict=True
            )
            if cell_type
        }

    def _strong_weights(self) -> pa.Table:
        weights = feather.read_table(self.root / _FILES["weights"][0], memory_map=True)
        return weights.filter(pc.greater_equal(weights["weight"], self.minimum_synapse_count))

    def annotation_ids(
        self,
        *,
        cell_types: tuple[str, ...] = (),
        classes: tuple[str, ...] = (),
        superclasses: tuple[str, ...] = (),
    ) -> tuple[int, ...]:
        path = self.root / _FILES["annotations"][0]
        annotations = feather.read_table(
            path, columns=["bodyId", "type", "class", "superclass"], memory_map=True
        )
        mask = np.zeros(annotations.num_rows, dtype=np.bool_)
        if cell_types:
            mask |= np.isin(_strings(annotations["type"]), cell_types)
        if classes:
            mask |= np.isin(_strings(annotations["class"]), classes)
        if superclasses:
            mask |= np.isin(_strings(annotations["superclass"]), superclasses)
        if not mask.any():
            raise ValueError("MaleCNS annotation selection resolved to no neurons")
        return tuple(np.asarray(annotations["bodyId"], dtype=np.int64)[mask].tolist())

    def instances(self, neuron_ids: NDArray[np.int64]) -> dict[int, str]:
        """Instance names (for example ``EPG(PB08)_L3``) of the requested neurons."""
        annotations = feather.read_table(
            self.root / _FILES["annotations"][0], columns=["bodyId", "instance"], memory_map=True
        )
        annotations = annotations.filter(
            pc.is_in(annotations["bodyId"], value_set=pa.array(np.asarray(neuron_ids, np.int64)))
        )
        return dict(
            zip(
                np.asarray(annotations["bodyId"], dtype=np.int64).tolist(),
                _strings(annotations["instance"]).tolist(),
                strict=True,
            )
        )

    def load(self, release: ConnectomeRelease = MALE_CNS_V1_RELEASE) -> ConnectomeGraph:
        if release != MALE_CNS_V1_RELEASE:
            raise ValueError("MaleCNSLoader only supports the pinned MaleCNS v1.0 release")
        paths = {name: self.root / value[0] for name, value in _FILES.items()}
        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            if self.verify_checksums:
                _verify(path, _FILES[name][1])

        annotations = feather.read_table(
            paths["annotations"],
            columns=[
                "bodyId",
                "type",
                "class",
                "superclass",
                "somaSide",
                "rootSide",
                "somaNeuromere",
            ],
            memory_map=True,
        )
        selected = _selected_ids(annotations["bodyId"], self.neuron_ids)
        annotation_mask = pc.is_in(annotations["bodyId"], value_set=pa.array(selected))
        annotations = annotations.filter(annotation_mask)
        neurotransmitters = feather.read_table(
            paths["neurotransmitters"], columns=["body", "consensus_nt"], memory_map=True
        )
        neurotransmitters = neurotransmitters.filter(
            pc.is_in(neurotransmitters["body"], value_set=pa.array(selected))
        )
        nt_by_id = dict(
            zip(
                neurotransmitters["body"].to_pylist(),
                _strings(neurotransmitters["consensus_nt"]).tolist(),
                strict=True,
            )
        )
        ids = np.asarray(annotations["bodyId"], dtype=np.int64)
        soma_side = _strings(annotations["somaSide"])
        root_side = _strings(annotations["rootSide"])
        neurons = NeuronTable(
            neuron_ids=ids,
            cell_types=_strings(annotations["type"]),
            classes=_coalesce(_strings(annotations["class"]), _strings(annotations["superclass"])),
            neuropils=_strings(annotations["somaNeuromere"]),
            neurotransmitters=np.asarray([nt_by_id.get(int(value), "") for value in ids]),
            sides=_coalesce(soma_side, root_side),
        )

        weights = feather.read_table(paths["weights"], memory_map=True)
        known = pa.array(neurons.neuron_ids)
        strong = pc.greater_equal(weights["weight"], self.minimum_synapse_count)  # pyright: ignore[reportUnknownVariableType]
        if self.input_totals:
            incoming = weights.filter(
                pc.and_(strong, pc.is_in(weights["body_post"], value_set=known))
            )
            totals = np.zeros(neurons.rows, dtype=np.int64)
            np.add.at(
                totals,
                np.searchsorted(neurons.neuron_ids, np.asarray(incoming["body_post"])),
                np.asarray(incoming["weight"], dtype=np.int64),
            )
            neurons = replace(neurons, input_synapse_counts=totals)
        edge_mask = pc.and_(
            strong,
            pc.and_(
                pc.is_in(weights["body_pre"], value_set=known),
                pc.is_in(weights["body_post"], value_set=known),
            ),
        )
        weights = weights.filter(edge_mask)
        return ConnectomeGraph(
            release=release,
            neurons=neurons,
            synapses=SynapseTable(
                source_ids=np.asarray(weights["body_pre"], dtype=np.int64),
                target_ids=np.asarray(weights["body_post"], dtype=np.int64),
                counts=np.asarray(weights["weight"], dtype=np.int64),
            ),
        )


def _selected_ids(column: pa.ChunkedArray, requested: tuple[int, ...] | None) -> NDArray[np.int64]:
    available = np.asarray(column, dtype=np.int64)
    if requested is None:
        return available
    selected = np.unique(np.asarray(requested, dtype=np.int64))
    missing = selected[~np.isin(selected, available)]
    if missing.size:
        raise ValueError(f"MaleCNS neuron IDs lack curated annotations: {missing.tolist()}")
    return selected


def _strings(column: pa.ChunkedArray) -> NDArray[np.str_]:
    return np.asarray(pc.fill_null(column, "").to_pylist(), dtype=np.str_)


def _coalesce(primary: NDArray[np.str_], fallback: NDArray[np.str_]) -> NDArray[np.str_]:
    return np.where(primary != "", primary, fallback)


def _verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"MaleCNS artifact checksum mismatch: {path.name}")


def _shares(
    partners: list[int], counts: list[int], types: dict[int, str], minimum_share: float
) -> set[str]:
    totals: dict[str, int] = {}
    for partner, count in zip(partners, counts, strict=True):
        name = types.get(int(partner))
        if name:
            totals[name] = totals.get(name, 0) + int(count)
    pooled = sum(counts)
    return {name for name, count in totals.items() if pooled and count / pooled >= minimum_share}
