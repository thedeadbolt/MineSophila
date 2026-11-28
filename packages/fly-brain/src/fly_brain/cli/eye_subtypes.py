"""derive-eye-subtypes (endgame E1c): the eye's pale/yellow map from this fly's R7 and R8.

The column map of ADR 0039 is built against fly-vision's default lattice. For each ommatidium
matched to a column holding a reconstructed R7 or R8 of known subtype, that subtype is applied
(``connectome.eye_subtypes``). The map is written with its counts and provenance; the package
copy (``fly_brain/eye_maps/male-cns-v1-subtypes.json``) is what ``fly_brain.eye.fly_lattice`` uses.
"""

import argparse
import json

import numpy as np

from fly_brain.cli.common import git_revision
from fly_brain.cli.inputs import layout_of
from fly_brain.connectome.column_inputs import assign_columns
from fly_brain.connectome.eye_subtypes import Observed, apply_reconstructed_subtypes
from fly_brain.connectome.male_cns import MaleCNSLoader
from fly_brain.connectome.retinotopy import DORSAL_RIM_TYPES, match_column_grid
from fly_brain.connectome.visual import PHOTORECEPTOR_TYPES
from fly_vision.lattice import default_lattice, lattice_hash

FORMAT = "fly-brain-eye-subtypes-v1"


def derive_eye_subtypes_command(args: argparse.Namespace) -> int:
    lattice = default_lattice()
    layout = layout_of(lattice)
    loader = MaleCNSLoader(args.connectome_root, minimum_synapse_count=5)
    ids = loader.annotation_ids(cell_types=PHOTORECEPTOR_TYPES)
    graph = MaleCNSLoader(args.connectome_root, minimum_synapse_count=5, neuron_ids=ids).load()
    types = dict(
        zip(graph.neurons.neuron_ids.tolist(), graph.neurons.cell_types.tolist(), strict=True)
    )
    sides = dict(zip(graph.neurons.neuron_ids.tolist(), graph.neurons.sides.tolist(), strict=True))
    photoreceptors = np.asarray(graph.neurons.neuron_ids, dtype=np.int64)
    columns, over = assign_columns(
        loader.photoreceptor_column_support(photoreceptors), types, sides
    )
    _, grid = loader.cell_columns()
    rims: dict[str, set[tuple[float, float]]] = {"L": set(), "R": set()}
    for body, column in columns.items():
        if types[body] in DORSAL_RIM_TYPES and sides[body] in rims:
            rims[sides[body]].add(column)
    match = match_column_grid(layout, grid, rims)
    letters: dict[int, list[str | None]] = {}
    for body, column in columns.items():
        name = str(types[body])
        site = match.sites.get((str(sides[body]), column))
        if site is None or len(name) != 3 or name[:2] not in ("R7", "R8") or name[2] not in "pyd":
            continue
        slot = letters.setdefault(site, [None, None])
        slot[0 if name.startswith("R7") else 1] = name[2]
    observed: dict[int, Observed] = {site: (pair[0], pair[1]) for site, pair in letters.items()}
    default = [str(value) for value in lattice.subtype.tolist()]
    subtypes, counts = apply_reconstructed_subtypes(
        default, lattice.direction_deg[:, 1].tolist(), observed
    )

    def agreement(eye: list[str]) -> dict[str, int]:
        letter = {"pale": "p", "yellow": "y", "dorsal_yellow": "y", "dra": "d"}
        same = different = 0
        for site, (r7, r8) in observed.items():
            for found in (r7, r8):
                if found is not None:
                    same += letter[eye[site]] == found
                    different += letter[eye[site]] != found
        return {"same": same, "different": different}

    out = {
        "format": FORMAT,
        "lattice_version": lattice.version,
        "default_lattice_hash": lattice_hash(lattice),
        "site_count": len(subtypes),
        "subtypes": subtypes,
        "counts": {**counts, "photoreceptors_over_capacity": len(over)},
        "agreement_before": agreement(default),
        "agreement_after": agreement(subtypes),
        "provenance": {
            "connectome": "MaleCNS v1.0",
            "method": "column map of ADR 0039 (column_template), E1b assignment; endgame E1c",
            "git_revision": git_revision(),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("counts", "agreement_before", "agreement_after")}))
    return 0
