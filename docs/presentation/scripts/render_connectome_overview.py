#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "matplotlib==3.11.2"]
# ///
"""Overlay all selected circuit families in the registered MaleCNS brain frame.

Every selected cell with a curated soma position contributes a faint dot. Real
representative skeletons cover every named component; the figure does not imply
that every selected neuron's complete cable is drawn. Counts and IDs are recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.feather as feather
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "docs/presentation/deck/public/assets"
FAMILIES = [
    (
        "vision",
        "Eye + optic lobe",
        "#d3b7ff",
        [
            "photoreceptors",
            "lamina_relays",
            "medulla_relays",
            "r7_pathway",
            "optic_lobe_columns",
            "visual_projection",
        ],
    ),
    (
        "heading",
        "Anterior visual + compass",
        "#9ed4ec",
        ["anterior_visual_inputs", "tubercle_bulb", "ring_neurons", "compass"],
    ),
    ("goal", "Vector + goal memory", "#ffc44c", ["vector_inputs", "goal_circuit"]),
    (
        "steering",
        "Steering + bridges",
        "#b7dbae",
        ["steering", "steering_outputs", "steering_bridges"],
    ),
    ("collision", "Collision relays", "#edaa85", ["collision_relays"]),
    ("body", "Descending + touch", "#cbbdff", ["descending_steering", "touch_ascending"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--skeletons", required=True, type=Path)
    args = parser.parse_args()
    renderer = runpy.run_path(str(Path(__file__).with_name("render_connectome_pathways.py")))
    selection = json.loads((ASSETS / "connectome-selection.json").read_text())
    context = json.loads((ASSETS / "connectome-brain-context.json").read_text())
    evidence = json.loads((ASSETS / "connectome-pathways-provenance.json").read_text())
    annotations = {
        int(r["bodyId"]): r
        for r in feather.read_table(args.data / renderer["ANNOTATION"]).to_pylist()
    }
    components = selection["components"]
    assignment = {}
    for family, _, _, names in FAMILIES:
        for name in names:
            for body in components[name]["neuron_ids"]:
                assignment[body] = family
    # Looming VPN anchors belong visually to the collision route in the overview.
    for body in assignment:
        if annotations[body]["type"] in {"LPLC1", "LPLC2", "LC4"}:
            assignment[body] = "collision"
    selected = set(assignment)
    representative = {n["body_id"] for p in evidence["paths"] for n in p["neurons"]}
    representative |= {
        n["body_id"]
        for p in evidence["paths"]
        for pair in p.get("paired_paths", [])
        for n in pair["neurons"]
    }
    for component in components.values():
        # Add up to three distinct cell types from every named component.
        by_type = {}
        for body in component["neuron_ids"]:
            by_type.setdefault(annotations[body]["type"], body)
        representative.update(list(by_type.values())[:3])
    anchors = {
        "PEN_a(PEN1)",
        "PEN_b(PEN2)",
        "PEG",
        "Delta7",
        "FB5A",
        "Dm8a",
        "Dm9",
        "LPLC1",
        "LPLC2",
        "DNa01",
        "MDN",
        "DNp03",
    }
    for cell_type in anchors:
        candidates = sorted(i for i in selected if annotations[i]["type"] == cell_type)
        if candidates:
            representative.add(candidates[0])
    representative &= selected
    args.skeletons.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(
            pool.map(lambda i: renderer["skeleton_path"](i, args.skeletons), sorted(representative))
        )
    fig, ax = plt.subplots(figsize=(12, 6.4), dpi=220)
    fig.patch.set_alpha(0)
    left, right, bottom, top = context["extent"]
    ax.imshow(
        plt.imread(ASSETS / "connectome-brain-context.png"),
        extent=context["extent"],
        origin="upper",
        zorder=0,
    )
    records, counts = [], []
    for family, label, colour, names in FAMILIES:
        bodies = sorted(i for i in selected if assignment[i] == family)
        locations = [
            (i, annotations[i]["somaLocation"]) for i in bodies if annotations[i]["somaLocation"]
        ]
        if locations:
            points = np.array([p for _, p in locations])
            ax.scatter(
                points[:, 0], points[:, 2], s=0.45, color=colour, alpha=0.18, linewidths=0, zorder=1
            )
        drawn = sorted(representative & set(bodies))
        for body in drawn:
            path = renderer["skeleton_path"](body, args.skeletons)
            swc = np.loadtxt(path, comments="#")
            positions = {int(row[0]): row[[2, 4]] for row in swc}
            segments = np.array(
                [
                    [positions[int(row[0])], positions[int(row[6])]]
                    for row in swc
                    if int(row[6]) in positions
                ]
            )
            ax.add_collection(
                LineCollection(segments, colors=colour, linewidths=0.45, alpha=0.82, zorder=2)
            )
            records.append(
                {
                    "body_id": body,
                    "type": annotations[body]["type"],
                    "family": family,
                    "swc_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        counts.append(
            {
                "key": family,
                "label": label,
                "colour": colour,
                "neurons": len(bodies),
                "somata_with_coordinates": len(locations),
                "skeletons": len(drawn),
                "components": names,
            }
        )
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    renderer["orientation_labels"](ax, context["extent"])
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(ASSETS / "connectome-overview.png", transparent=True, dpi=220)
    plt.close(fig)
    metadata = {
        "scope": selection["scope"],
        "selected_reconstructed_neurons": len(selected),
        "component_count": len(components),
        "representative_skeletons": len(representative),
        "somata_with_coordinates": sum(g["somata_with_coordinates"] for g in counts),
        "families": counts,
        "coverage": (
            "Every selected cell with a curated soma contributes a dot; representative skeletons "
            "cover every component. Missing soma coordinates are not imputed. Brain crop."
        ),
        "overlap": (
            "Component overlaps assigned once, using the family order in the script; "
            "looming VPN anchors assigned to collision."
        ),
        "skeletons": records,
        "source": "https://male-cns.janelia.org/download/",
        "license": "CC BY 4.0",
    }
    (ASSETS / "connectome-overview.json").write_text(json.dumps(metadata, indent=2) + "\n")
    display_data = ASSETS.parents[1] / "figure-data"
    display_data.mkdir(exist_ok=True)
    (display_data / "connectome-overview.json").write_text(
        json.dumps({k: v for k, v in metadata.items() if k != "skeletons"}, indent=2) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in metadata.items() if k not in {"skeletons", "families"}}, indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
