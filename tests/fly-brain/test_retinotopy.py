"""Audit 4: the eye wired to the photoreceptors by retinotopic column, not by body ID."""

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
)
from fly_brain.connectome.retinotopy import (
    HEX_AXES,
    align_columns,
    build_retinotopic_input_map,
    column_positions,
    hex_symmetry,
)


def hex_grid(rows: int, columns: int) -> np.ndarray:
    """Axial (hex1, hex2) coordinates of a patch of columns."""
    return np.array([(a, b) for a in range(columns) for b in range(rows)], dtype=np.float64)


def eye_from(
    hexes: np.ndarray, transform: np.ndarray, spacing: float, centre: np.ndarray
) -> np.ndarray:
    return column_positions(hexes) @ transform.T * spacing + centre


def test_hex_neighbours_are_one_column_apart() -> None:
    # MaleCNS medulla columns: (±1, 0), (0, ±1) and (1, 1), (-1, -1) are the neighbours.
    for offset in ((1, 0), (0, 1), (1, 1), (-1, -1)):
        assert np.linalg.norm(np.asarray(offset, float) @ HEX_AXES) == pytest.approx(1.0)
    assert np.linalg.norm(np.asarray((1, -1), float) @ HEX_AXES) == pytest.approx(np.sqrt(3))


def test_alignment_recovers_a_known_rotation_and_the_dorsal_rim() -> None:
    hexes = hex_grid(14, 10)
    truth = hex_symmetry(1, False)
    right_eye = eye_from(hexes, truth, 5.0, np.array([60.0, 0.0]))
    left_eye = right_eye * np.array([-1.0, 1.0])  # the left eye mirrors the right
    # The dorsal rim: the top row of columns, at the eye's top.
    rim = column_positions(hexes) @ truth.T
    rim_columns = rim[:, 1] > np.percentile(rim[:, 1], 92)

    alignment = align_columns(
        {"R": hexes, "L": hexes},
        {"R": rim_columns, "L": rim_columns},
        {"R": right_eye, "L": left_eye},
        {"R": rim_columns, "L": rim_columns},
    )

    assert alignment.symmetry["R"] == (1, False)
    for side in ("R", "L"):
        # Each column lands on the ommatidium it came from.
        np.testing.assert_array_equal(alignment.ommatidium[side], np.arange(len(hexes)))
    assert alignment.dorsal_rim_error_deg["R"] < 1.0


def test_neighbouring_columns_feed_neighbouring_ommatidia() -> None:
    hexes = hex_grid(12, 12)
    eye = eye_from(hexes, hex_symmetry(4, True), 5.0, np.zeros(2))
    rim = (column_positions(hexes) @ hex_symmetry(4, True).T)[:, 1]
    top = rim > np.percentile(rim, 90)
    alignment = align_columns({"R": hexes}, {"R": top}, {"R": eye}, {"R": top})

    index = alignment.ommatidium["R"]
    lookup = {tuple(h): i for i, h in enumerate(hexes.astype(int))}
    distances = [
        np.linalg.norm(eye[index[lookup[tuple(h)]]] - eye[index[lookup[(h[0] + 1, h[1])]]])
        for h in hexes.astype(int)
        if (h[0] + 1, h[1]) in lookup
    ]
    assert np.allclose(distances, 5.0)


def photoreceptor_graph() -> ConnectomeGraph:
    cell_types = np.tile(np.array(["R1-R6", "R1-R6", "R7d", "R7p", "R8d", "R8p"]), 2)
    return ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "78" * 32, "fixture://receptors", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 14),
            cell_types=np.concatenate([cell_types, ["output"]]),
            classes=np.concatenate([np.full(12, "sensory"), ["visual_projection"]]),
            neuropils=np.concatenate([np.full(12, "retina"), ["optic"]]),
            neurotransmitters=np.concatenate([np.full(12, "His"), ["ACh"]]),
            sides=np.concatenate([np.full(6, "L"), np.full(6, "R"), ["L"]]),
        ),
        SynapseTable(
            source_ids=np.arange(1, 13),
            target_ids=np.full(12, 13),
            counts=np.ones(12, dtype=np.int64),
        ),
    )


def layout() -> SensorLayout:
    return SensorLayout(
        "fixture-layout",
        np.array([10, 11, 20, 21]),
        (Eye.LEFT, Eye.LEFT, Eye.RIGHT, Eye.RIGHT),
        np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            dtype=np.float32,
        ),
        ("pale", "yellow", "pale", "yellow"),
        ("R1_6", "R7", "R8"),
        "fixture",
        "geometry",
        "config",
    )


def test_the_retinotopic_map_feeds_each_photoreceptor_its_columns_ommatidium() -> None:
    graph = photoreceptor_graph()
    component = ComponentResolver(graph).resolve(
        ComponentSpec(
            "photoreceptors",
            ExplicitIds(tuple(range(1, 13))),
            ComponentRole.SENSORY,
            "Fixture photoreceptors",
            BiologicalStatus.ANATOMICAL,
        )
    )
    # Per side: R1-R6 (two), R7d, R7p, R8d, R8p; neuron 2 has no column.
    columns = {body: (0.0, 0.0) if body % 2 else (1.0, 0.0) for body in range(1, 13) if body != 2}

    mapping = build_retinotopic_input_map(layout(), graph, component, columns)

    assert 2 not in mapping.target_neuron_ids.tolist()
    sources = dict(
        zip(
            mapping.target_neuron_ids[mapping.assignment_target_indices].tolist(),
            mapping.assignment_source_indices.tolist(),
            strict=True,
        )
    )
    # Channels follow the type: R1-R6 → 0, R7 → 1, R8 → 2 (sites have 3 channels each).
    assert sources[1] % 3 == 0
    assert sources[3] % 3 == 1
    assert sources[5] % 3 == 2
    # The same column feeds from the same ommatidium; left neurons from left sites.
    assert sources[1] // 3 == sources[3] // 3 == sources[5] // 3
    assert {sources[body] // 3 for body in (1, 3, 4, 5, 6)} <= {0, 1}
    drive = mapping.details["drive"]
    assert drive["L"]["photoreceptors_without_column"] == 1
    assert drive["R"]["R1_6"] == 2
    assert mapping.method == "eye-receptor-retinotopic-v1"


def test_every_ommatidium_has_a_mirror_image_in_the_other_eye() -> None:
    from fly_brain.cli.connectome_clips import mirrored_sites
    from fly_vision.lattice import default_lattice

    lattice = default_lattice()
    mirror = mirrored_sites()

    assert np.array_equal(mirror[mirror], np.arange(mirror.size))
    assert np.all(lattice.eye[mirror] != lattice.eye)
    np.testing.assert_allclose(
        lattice.direction_deg[mirror, 0], -lattice.direction_deg[:, 0], atol=1e-6
    )
