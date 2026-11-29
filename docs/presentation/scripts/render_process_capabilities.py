#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "matplotlib==3.11.2"]
# ///
"""Registered real-cell layers and measured graph summaries for Process reveals.

Uses the saved circuit selection, official annotations, representative SWCs and
complete >=5-synapse Arrow prefix. Family sets retain overlap; summaries count
unique neuron IDs and retained directed edges, not additive family totals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.feather as feather
import pyarrow.ipc as ipc
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "docs/presentation/deck/public/assets"
DISPLAY = ROOT / "docs/presentation/deck/figure-data"
ANNOTATION = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
ANNOTATION_SHA = "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2"
LABELS = ["Vision", "Heading", "Goal memory", "Steering", "Collision", "Body signals"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--skeletons", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    args = parser.parse_args()
    annotations_path = args.data / ANNOTATION
    assert sha(annotations_path) == ANNOTATION_SHA
    annotations = {int(r["bodyId"]): r for r in feather.read_table(annotations_path).to_pylist()}
    selection = json.loads((ASSETS / "connectome-selection.json").read_text())
    overview = json.loads((ASSETS / "connectome-overview.json").read_text())
    context = json.loads((ASSETS / "connectome-brain-context.json").read_text())
    families = overview["families"]
    component_sets = {
        name: set(record["neuron_ids"]) for name, record in selection["components"].items()
    }
    family_sets = [set().union(*(component_sets[n] for n in f["components"])) for f in families]
    ids = np.array(sorted(set().union(*family_sets)), dtype=np.int64)
    membership = np.zeros(ids.size, dtype=np.uint8)
    for i, members in enumerate(family_sets):
        membership[np.searchsorted(ids, sorted(members))] |= 1 << i

    extent = context["extent"]

    def canvas():
        fig, ax = plt.subplots(figsize=(12, 6.4), dpi=180)
        fig.patch.set_alpha(0)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1)
        return fig, ax

    fig, ax = canvas()
    ax.imshow(plt.imread(ASSETS / "connectome-brain-context.png"), extent=extent, origin="upper")
    for fraction, label in [(0.07, "R"), (0.93, "L")]:
        ax.text(
            extent[0] + (extent[1] - extent[0]) * fraction,
            extent[3] + (extent[2] - extent[3]) * 0.1,
            label,
            color="#aeb8a3",
            fontsize=11,
            fontweight="bold",
            ha="center",
        )
    fig.savefig(ASSETS / "process-brain-context.png", transparent=True)
    plt.close(fig)
    representatives = {r["body_id"] for r in overview["skeletons"]}
    family_records = []
    component_records = {}
    skeleton_hashes = {}
    segment_cache = {}

    def render_members(members, colour, filename):
        fig, ax = canvas()
        locations = [
            annotations[i]["somaLocation"]
            for i in sorted(members)
            if annotations[i]["somaLocation"]
        ]
        if locations:
            points = np.asarray(locations)
            ax.scatter(points[:, 0], points[:, 2], s=0.45, color=colour, alpha=0.22, linewidths=0)
        drawn = sorted(representatives & members)
        for body in drawn:
            if body not in segment_cache:
                path = args.skeletons / f"{body}.swc"
                skeleton_hashes[str(body)] = sha(path)
                swc = np.loadtxt(path, comments="#")
                points = {int(row[0]): row[[2, 4]] for row in swc}
                segment_cache[body] = np.array(
                    [[points[int(r[0])], points[int(r[6])]] for r in swc if int(r[6]) in points]
                )
            ax.add_collection(
                LineCollection(segment_cache[body], colors=colour, linewidths=0.5, alpha=0.9)
            )
        fig.savefig(ASSETS / filename, transparent=True)
        plt.close(fig)
        return drawn

    for index, (family, members) in enumerate(zip(families, family_sets, strict=True)):
        print(f"Rendering {family['key']}", flush=True)
        filename = f"process-brain-{family['key']}.png"
        drawn = render_members(members, family["colour"], filename)
        family_records.append(
            {
                "key": family["key"],
                "label": LABELS[index],
                "colour": family["colour"],
                "components": family["components"],
                "neuron_count": len(members),
                "skeletons": len(drawn),
                "image": filename,
            }
        )
        for name in family["components"]:
            print(f"  component {name}", flush=True)
            component_members = component_sets[name]
            component_filename = f"process-component-{name}.png"
            component_drawn = render_members(
                component_members, family["colour"], component_filename
            )
            component_records[name] = {
                "family": family["key"],
                "colour": family["colour"],
                "neuron_count": len(component_members),
                "skeletons": len(component_drawn),
                "image": component_filename,
                "types": sorted(
                    {annotations[i]["type"] for i in component_members if annotations[i]["type"]}
                ),
            }

    # Count source/target membership-mask pairs once, then evaluate all 63 unions.
    schema = ipc.open_file(args.data / "schema.arrow").schema
    histogram = np.zeros((64, 64), dtype=np.int64)
    fingerprints = {}
    previous_min = float("inf")
    complete = False
    for i, path in enumerate(sorted(args.batches.glob("[0-9][0-9][0-9][0-9].arrow"))):
        assert path.stem == f"{i:04d}"
        batch = ipc.read_record_batch(ipc.read_message(path.read_bytes()), schema)
        weights = batch["weight"].to_numpy()
        assert weights[0] <= previous_min
        assert not np.any(np.diff(weights) > 0)
        previous_min = weights[-1]
        strong = weights >= 5
        masks = []
        for column in ["body_pre", "body_post"]:
            bodies = batch[column].to_numpy()[strong]
            indexes = np.minimum(np.searchsorted(ids, bodies), ids.size - 1)
            masks.append(np.where(ids[indexes] == bodies, membership[indexes], 0))
        source, target = masks
        pair = source.astype(np.int64) * 64 + target
        histogram += np.bincount(pair, minlength=4096).reshape(64, 64)
        fingerprints[path.name] = sha(path)
        if weights[-1] < 5:
            complete = True
            break
    assert complete, "Need the complete >=5-synapse connection prefix"
    combinations = {}
    for bits in range(1, 64):
        keep = (membership & bits) > 0
        component_names = [
            name for i, f in enumerate(families) if bits & (1 << i) for name in f["components"]
        ]
        masks = (np.arange(64) & bits) > 0
        combinations[str(bits)] = {
            "neurons": int(keep.sum()),
            "edges": int(histogram[np.ix_(masks, masks)].sum()),
            "components": len(component_names),
            "component_names": component_names,
            "overlap_memberships": sum(len(component_sets[n]) for n in component_names)
            - int(keep.sum()),
            "first_neuron_ids": ids[keep][:3].tolist(),
        }
    metadata = {
        "scope": selection["scope"],
        "context": "process-brain-context.png",
        "minimum_synapse_count": 5,
        "families": family_records,
        "component_details": component_records,
        "combinations": combinations,
        "annotation_sha256": ANNOTATION_SHA,
        "source_batch_hashes": fingerprints,
        "skeleton_hashes": skeleton_hashes,
        "selection_sha256": sha(ASSETS / "connectome-selection.json"),
        "source": "https://male-cns.janelia.org/download/",
        "license": "CC BY 4.0",
        "coverage": (
            "Reconstructed neuron selection; representative SWCs and available soma positions. "
            "Shared cells may appear in multiple layers but are counted once in unions. "
            "No template neurons or invented links drawn."
        ),
    }
    (DISPLAY / "process-capabilities.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(combinations["63"]), flush=True)


if __name__ == "__main__":
    main()
