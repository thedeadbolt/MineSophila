#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "matplotlib==3.11.2"]
# ///
"""Render real MaleCNS cells and their measured connections for the presentation.

Run in an environment with numpy, pyarrow and matplotlib. Source data stays outside
Git. --data contains the official annotations and numbered Arrow record batches
from the connection table (sorted by descending weight); --cache holds SWCs.
The output includes body IDs, source hashes and exact displayed edge weights.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.ipc as ipc
from matplotlib.collections import LineCollection

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "packages/fly-brain/src/fly_brain/connectome"
ASSETS = REPO / "docs/presentation/deck/public/assets"
ANNOTATION = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
ANNOTATION_SHA = "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2"
BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0"
COLOURS = ["#ffc44c", "#d3b7ff", "#9ed4ec", "#b7dbae", "#edaa85", "#cbbdff", "#e6d99e"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def constants(name):
    """Evaluate only literal/comprehension constants, not the source module imports."""
    values = {}
    for node in ast.parse((SOURCE / name).read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    with suppress(NameError, TypeError):
                        values[target.id] = eval(
                            compile(ast.Expression(node.value), name, "eval"),
                            {"tuple": tuple, "range": range, **values},
                        )
    return values


def strongest_chain(groups, pre, post, weights):
    """A complete real-neuron path maximizing the product of displayed edge counts."""
    score = {int(i): 0.0 for i in groups[0]}
    history = []
    for group in groups[1:]:
        mask = np.isin(pre, list(score)) & np.isin(post, group)
        best, parents = {}, {}
        for a, b, w in zip(pre[mask], post[mask], weights[mask], strict=True):
            a, b, w = int(a), int(b), int(w)
            if a == b:
                continue
            candidate = score[a] + math.log(w)
            if candidate > best.get(b, -math.inf):
                best[b], parents[b] = candidate, (a, w)
        if not best:
            raise ValueError(f"No measured path at stage {len(history) + 1}")
        score = best
        history.append(parents)
    end = max(score, key=score.get)
    nodes, edges = [end], []
    for parents in reversed(history):
        previous, w = parents[nodes[-1]]
        edges.append(w)
        nodes.append(previous)
    nodes.reverse()
    edges.reverse()
    if len(set(nodes)) != len(nodes):
        raise ValueError("Selected path repeats a neuron")
    return nodes, edges


def svg_text(x, y, text, size=23, fill="#f4f1e9", weight=500, anchor="middle"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>'
    )


def skeleton_path(body, cache):
    path = cache / f"{body}.swc"
    if not path.exists():
        url = f"{BASE}/segmentation/skeletons-malecns/skeletons-swc/{body}.swc"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "90", "-o", str(path), url], check=True
        )
    return path


def morphology(nodes, cache, out, colours=None):
    """Front projection of SWC cable in shared EM coordinates; no invented anatomy."""
    fig, ax = plt.subplots(figsize=(5.0, 2.8), dpi=200)
    fig.patch.set_alpha(0)
    context_path = ASSETS / "connectome-brain-context.json"
    context = json.loads(context_path.read_text()) if context_path.exists() else None
    if context:
        ax.imshow(
            plt.imread(ASSETS / "connectome-brain-context.png"),
            extent=context["extent"],
            origin="upper",
            zorder=0,
        )
    brain_segments = []
    for i, body in enumerate(nodes):
        swc = np.loadtxt(skeleton_path(body, cache), comments="#")
        positions = {int(r[0]): r[[2, 4]] for r in swc}  # EM x and z, in 8 nm units
        segments = np.array(
            [[positions[int(r[0])], positions[int(r[6])]] for r in swc if int(r[6]) in positions]
        )
        if len(segments):
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=colours[i] if colours else COLOURS[i],
                    linewidths=1.0,
                    alpha=0.95,
                    zorder=2,
                )
            )
            # Crop descending axons below the brain consistently. Keep natural EM coordinates.
            brain_segments.append(segments.reshape(-1, 2)[segments.reshape(-1, 2)[:, 1] < 45000])
    points = np.concatenate(brain_segments)
    low, high = points.min(axis=0), points.max(axis=0)
    pad = np.maximum((high - low) * 0.04, 1)
    if context:
        left, right, bottom, top = context["extent"]
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        orientation_labels(ax, context["extent"])
    else:
        ax.set_xlim(low[0] - pad[0], high[0] + pad[0])
        ax.set_ylim(high[1] + pad[1], low[1] - pad[1])
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, transparent=True, dpi=200)
    plt.close(fig)


def orientation_labels(ax, extent):
    """Frontal EM view: anatomical right is at low x (image left), checked against ME ROIs."""
    left, right, bottom, top = extent
    y = top + (bottom - top) * 0.10
    for x, label in [(left + (right - left) * 0.07, "R"), (right - (right - left) * 0.07, "L")]:
        ax.text(x, y, label, color="#aeb8a3", fontsize=11, fontweight="bold", ha="center", zorder=4)


def render_graph(key, title, stages, nodes, edges, annotations, modes=None):
    """The drawn graph is the same body-ID chain as the adjacent morphology."""
    width, height = 1500, 240
    xs = np.linspace(95, 1405, len(nodes))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>text{font-family:Arial,sans-serif}</style>",
        '<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" '
        'orient="auto"><path d="M0 0 L9 4.5 L0 9" fill="none" stroke="#929c89" '
        'stroke-width="1.4"/></marker></defs>',
    ]
    for i, (x, w) in enumerate(zip(xs[:-1], edges, strict=True)):
        next_x = xs[i + 1]
        parts.append(
            f'<path d="M{x + 25} 107 H{next_x - 31}" fill="none" stroke="#929c89" '
            f'stroke-width="{1.5 + math.log1p(w) / 3}" marker-end="url(#arrow)"/>'
        )
        parts.append(svg_text((x + next_x) / 2, 83, f"{w} synapses", 20, "#aeb6a4"))
    for i, (x, body, stage) in enumerate(zip(xs, nodes, stages, strict=True)):
        colour = COLOURS[i]
        parts.append(svg_text(x, 28, stage, 22, "#bac0b1"))
        parts.append(
            f'<circle cx="{x}" cy="107" r="18" fill="{colour}" fill-opacity=".16" '
            f'stroke="{colour}" stroke-width="2"/>'
        )
        parts.append(f'<circle cx="{x}" cy="107" r="5" fill="{colour}"/>')
        cell_type = annotations[body]["type"]
        # Keep the release type in the record; use the familiar short form on the slide.
        short = cell_type.replace("PEN_a(PEN1)", "PEN1").replace("PEN_b(PEN2)", "PEN2")
        side = (
            annotations[body].get("side")
            or annotations[body].get("somaSide")
            or annotations[body].get("rootSide")
        )
        if side in {"L", "R"}:
            short += "_" + side
        parts.append(svg_text(x, 156, short, 29 if len(short) < 13 else 23, colour, 700))
        parts.append(svg_text(x, 187, f"ID {body}", 20, "#929c89"))
        if modes:
            parts.append(svg_text(x, 219, modes[i].upper(), 17, "#b9c3b1"))
    parts.append("</svg>")
    path = ASSETS / f"connectome-{key}-path.svg"
    path.write_text("\n".join(parts))


def render_paired_graph(key, stages, pairs, annotations):
    """Two measured chains with identical cell-type sequences, never reflected geometry."""
    xs = np.linspace(105, 1400, len(stages))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="240" viewBox="0 0 1500 240">',
        "<style>text{font-family:Arial,sans-serif}</style>",
        '<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" '
        'refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7" fill="none" '
        'stroke="context-stroke" stroke-width="1.2"/></marker></defs>',
    ]
    for i, (x, stage) in enumerate(zip(xs, stages, strict=True)):
        parts.append(svg_text(x, 20, stage, 22, "#c2c8b8"))
        modes = pairs[0].get("modes", ["clamp → graded"] + ["graded"] * (len(stages) - 1))
        parts.append(svg_text(x, 42, modes[i].upper(), 15, "#929c89"))
    for lane, pair in enumerate(pairs):
        y = 89 + lane * 91
        parts.append(svg_text(20, y + 7, pair["side"], 25, "#d5dccb", 700))
        for i, w in enumerate(pair["counts"]):
            parts.append(
                f'<path d="M{xs[i] + 17} {y} H{xs[i + 1] - 22}" stroke="#929c89" '
                'stroke-width="2" fill="none" marker-end="url(#arrow)"/>'
            )
            parts.append(svg_text((xs[i] + xs[i + 1]) / 2, y - 13, f"{w} synapses", 18, "#aeb6a4"))
        for index, (x, body) in enumerate(zip(xs, pair["nodes"], strict=True)):
            colour = COLOURS[index]
            row = annotations[body]
            side = row.get("side") or row.get("somaSide") or row.get("rootSide")
            name = row["type"].replace("PEN_a(PEN1)", "PEN1").replace("PEN_b(PEN2)", "PEN2")
            if side in {"L", "R"}:
                name += "_" + side
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="10" fill="{colour}" fill-opacity=".3" '
                f'stroke="{colour}" stroke-width="1.8"/>'
            )
            parts.append(svg_text(x, y + 31, name, 24 if len(name) < 13 else 20, colour, 700))
            parts.append(svg_text(x, y + 53, f"ID {body}", 17, "#929c89"))
    parts.append("</svg>")
    (ASSETS / f"connectome-{key}-path.svg").write_text("\n".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--visual-side",
        choices=["L", "R", "both", "paired"],
        default="paired",
        help="Paired uses the same cell-type sequence on both sides; model always stays bilateral",
    )
    parser.add_argument(
        "--decision-pairing",
        choices=["paired", "single"],
        default="paired",
        help="Match opposite soma/root-side sequences while preserving crossings",
    )
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if sha(args.data / ANNOTATION) != ANNOTATION_SHA:
        raise ValueError("Annotation checksum differs from the repository's pinned release")
    rows = feather.read_table(args.data / ANNOTATION).to_pylist()
    annotations = {int(r["bodyId"]): r for r in rows}
    ids = np.array(sorted(annotations))
    types = np.array([annotations[i]["type"] or "" for i in ids])
    schema = ipc.open_file(args.schema).schema
    batches = []
    fingerprints = {}
    previous_min = math.inf
    reached_tail = False
    paths = sorted(args.batches.glob("[0-9][0-9][0-9][0-9].arrow"))
    for i, path in enumerate(paths):
        if path.stem != f"{i:04d}":
            raise ValueError("Connection prefix has a missing batch")
        b = ipc.read_record_batch(ipc.read_message(path.read_bytes()), schema)
        w = b["weight"].to_numpy()
        if w[0] > previous_min or np.any(np.diff(w) > 0):
            raise ValueError("Source ordering does not support prefix extraction")
        previous_min = w[-1]
        fingerprints[path.name] = sha(path)
        batches.append(pa.Table.from_batches([b]).filter(pc.greater_equal(b["weight"], 5)))
        if w[-1] < 5:
            reached_tail = True
            break
    if not reached_tail:
        raise ValueError("The download has not reached the end of the >=5-synapse prefix")
    edges = pa.concat_tables(batches)
    pre, post, weights = (edges[c].to_numpy() for c in ["body_pre", "body_post", "weight"])

    # The loader's type-share rules use all strong edges, including untyped input in denominators.
    def types_for(bodies):
        positions = np.searchsorted(ids, bodies)
        positions = np.minimum(positions, len(ids) - 1)
        return np.where(ids[positions] == bodies, types[positions], "")

    pre_types, post_types = types_for(pre), types_for(post)

    def members(names):
        return ids[np.isin(types, list(names))]

    def input_share(targets, fraction):
        mask = np.isin(post_types, list(targets))
        names, index = np.unique(pre_types[mask], return_inverse=True)
        sums = np.bincount(index, weights=weights[mask])
        return set(names[(sums >= sums.sum() * fraction) & (names != "")])

    def output_share(sources, fraction):
        mask = np.isin(pre_types, list(sources))
        names, index = np.unique(post_types[mask], return_inverse=True)
        sums = np.bincount(index, weights=weights[mask])
        return set(names[(sums >= sums.sum() * fraction) & (names != "")])

    visual, central, pathway = (
        constants(n) for n in ["visual.py", "central_complex.py", "pathways.py"]
    )
    vpn_types = {r["type"] for r in rows if r["superclass"] == "visual_projection" and r["type"]}
    columns = (
        input_share(vpn_types, 0.005)
        - vpn_types
        - set(visual["PHOTORECEPTOR_TYPES"])
        - set(visual["LAMINA_RELAY_TYPES"])
        - set(visual["MEDULLA_RELAY_TYPES"])
    )
    steering = output_share({"PFL3"}, 0.02)
    collision = set().union(
        *(output_share({t}, 0.02) for t in pathway["COLLISION_VPN_TYPES"])
    ) - set(pathway["COLLISION_VPN_TYPES"])
    descending = set(pathway["DESCENDING_STEERING_TYPES"])
    downstream = output_share(steering | collision | set(pathway["COLLISION_VPN_TYPES"]), 0)
    bridges = set().union(*(input_share({t}, 0.01) for t in descending)) & downstream
    bridges -= descending | set(pathway["COLLISION_VPN_TYPES"])
    goal = set().union(*(input_share(group, 0.01) for group in central["GOAL_CIRCUIT_TARGETS"])) | {
        t for group in central["GOAL_CIRCUIT_TARGETS"] for t in group
    }
    ascending = {r["type"] for r in rows if r["superclass"] == "ascending_neuron" and r["type"]}
    touch = input_share({"MDN"}, 0.02) & ascending
    component_types = {
        "photoreceptors": set(visual["PHOTORECEPTOR_TYPES"]),
        "lamina_relays": set(visual["LAMINA_RELAY_TYPES"]),
        "medulla_relays": set(visual["MEDULLA_RELAY_TYPES"]),
        "r7_pathway": set(visual["R7_PATHWAY_TYPES"]),
        "optic_lobe_columns": columns,
        "visual_projection": vpn_types,
        "anterior_visual_inputs": set(central["ANTERIOR_VISUAL_INPUT_TYPES"]),
        "tubercle_bulb": set(central["TUBERCLE_BULB_TYPES"]),
        "ring_neurons": set(central["RING_NEURON_TYPES"]),
        "compass": set(central["COMPASS_TYPES"]),
        "steering": set(central["STEERING_TYPES"]),
        "vector_inputs": set(central["VECTOR_INPUT_TYPES"]),
        "goal_circuit": goal,
        "steering_outputs": steering,
        "collision_relays": collision,
        "descending_steering": descending,
        "steering_bridges": bridges,
        "touch_ascending": touch,
    }
    config_root = REPO / "packages/fly-brain/configs"
    vision_config = json.loads((config_root / "connectome-perception-visual-v1.json").read_text())[
        "model"
    ]
    action_config = json.loads(
        (config_root / "connectome-clips-staged-vision-stage2-v1.json").read_text()
    )["model"]
    threshold_types = set(action_config["release_thresholds"])
    for component, mode in action_config["neuron_models"].items():
        if mode in {"threshold", "spiking"}:
            threshold_types |= component_types[component]
    census = {
        "scope": "Union of circuit selections in the perception and earlier staged-action configs",
        "components": {
            name: {
                "types": sorted(names),
                "neuron_ids": (
                    sorted(
                        int(r["bodyId"])
                        for r in rows
                        if (r["class"] or r["superclass"]) == "visual_projection"
                    )
                    if name == "visual_projection"
                    else members(names).tolist()
                ),
            }
            for name, names in component_types.items()
        },
        "vision_components": vision_config["components"],
        "action_components": action_config["components"],
        "action_threshold_types": sorted(threshold_types),
        "action_spiking_components": [
            name for name, kind in action_config["neuron_models"].items() if kind == "spiking"
        ],
        "templates": "Reconstructed neurons only; full-eye template neurons are not in this census",
    }
    (ASSETS / "connectome-selection.json").write_text(json.dumps(census, indent=2) + "\n")
    specs = [
        (
            "rh1",
            "Contrast / motion pathway",
            ["Receptor", "Lamina", "Medulla", "Optic circuit", "Visual output"],
            [{"R1-R6"}, {"L1", "L2"}, set(visual["MEDULLA_RELAY_TYPES"]), columns, vpn_types],
        ),
        (
            "r7",
            "R7 colour pathway",
            ["Receptor", "R7 partners", "Optic circuit", "Visual output"],
            [{"R7p", "R7y", "R7d"}, set(visual["R7_PATHWAY_TYPES"]), columns, vpn_types],
        ),
        (
            "r8",
            "R8 pathway",
            ["Receptor", "Medulla", "Optic circuit", "Visual output"],
            [{"R8p", "R8y", "R8d"}, {"Mi1", "Mi4", "Tm20"}, columns, vpn_types],
        ),
        (
            "heading",
            "Anterior visual pathway → compass",
            ["Visual input", "Tubercle → bulb", "Ring neuron", "Compass"],
            [
                set(central["ANTERIOR_VISUAL_INPUT_TYPES"]),
                set(central["TUBERCLE_BULB_TYPES"]),
                set(central["RING_NEURON_TYPES"]),
                {"EPG"},
            ],
        ),
        (
            "goal",
            "Goal pathway → steering",
            ["Vector input", "Fan-shaped body", "Goal", "Steering", "Output partner", "Descending"],
            [
                set(central["VECTOR_INPUT_TYPES"]),
                set(central["FAN_SHAPED_BODY_COLUMN_TYPES"]),
                set(central["GOAL_MEMORY_TYPES"]),
                {"PFL3"},
                steering,
                descending,
            ],
        ),
        (
            "collision",
            "Collision pathway → descending output",
            ["Looming", "Relay", "Descending"],
            [set(pathway["COLLISION_VPN_TYPES"]), collision, descending],
        ),
    ]
    record = {
        "release": "MaleCNS v1.0, minconf 0.5",
        "license": "CC BY 4.0",
        "source": "https://male-cns.janelia.org/download/",
        "annotation_sha256": ANNOTATION_SHA,
        "strong_edges_scanned": len(weights),
        "minimum_synapses": 5,
        "extraction": (
            "All >=5-synapse edges from descending-weight Arrow batches; "
            "first below-cutoff batch checked. Full 1.1 GB file checksum was not computed."
        ),
        "morphology": (
            "Frontal EM x-z projection in shared 8 nm coordinates. "
            "When neuropil context is present, all panels share its camera bounds; "
            "otherwise plot limits use skeleton vertices at z < 45000. "
            "Descending axons below the plotted brain extent are cropped."
        ),
        "anatomical_context": (
            "Official MaleCNS neuropil surfaces in the same x-z frame, "
            "all panels sharing the context's camera bounds; see connectome-brain-context.json."
            if (ASSETS / "connectome-brain-context.json").exists()
            else None
        ),
        "connection_batch_sha256": fingerprints,
        "selection": (
            "Maximum product of synapse counts along each named stage sequence. "
            "Illustrative examples, not a performance measure."
        ),
        "source_code_sha256": {
            n: sha(SOURCE / n) for n in ["visual.py", "central_complex.py", "pathways.py"]
        },
        "paths": [],
    }
    for key, title, stages, groups in specs:
        group_ids = [members(g) for g in groups]
        if key in {"rh1", "r7", "r8"} and args.visual_side != "both":
            selected_side = "R" if args.visual_side == "paired" else args.visual_side
            group_ids = [
                np.array(
                    [
                        i
                        for i in group
                        if (annotations[int(i)]["somaSide"] or annotations[int(i)]["rootSide"])
                        == selected_side
                    ],
                    dtype=np.int64,
                )
                for group in group_ids
            ]
        try:
            nodes, counts = strongest_chain(group_ids, pre, post, weights)
        except ValueError:
            if key != "goal":
                raise
            # Some selected steering outputs reach the descending neurons through a bridge.
            groups.insert(-1, bridges)
            stages.insert(-1, "Bridge")
            nodes, counts = strongest_chain([members(g) for g in groups], pre, post, weights)
        print(key, [(annotations[i]["type"], i) for i in nodes], counts, flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: skeleton_path(i, args.cache), nodes))
        morphology(nodes, args.cache, ASSETS / f"connectome-{key}-cells.png")
        modes = [
            "clamp → graded"
            if annotations[i]["type"] in visual["PHOTORECEPTOR_TYPES"]
            else "threshold"
            if key in {"heading", "goal", "collision"} and annotations[i]["type"] in threshold_types
            else "graded"
            for i in nodes
        ]
        render_graph(key, title, stages, nodes, counts, annotations, modes)
        paired_paths = []
        visual_pair = key in {"rh1", "r7", "r8"} and args.visual_side == "paired"
        decision_pair = (
            key in {"heading", "goal", "collision"} and args.decision_pairing == "paired"
        )
        if visual_pair or decision_pair:
            source_sides = [
                annotations[body]["somaSide"] or annotations[body]["rootSide"] for body in nodes
            ]
            if any(side not in {"L", "R"} for side in source_sides):
                raise ValueError(f"Cannot pair {key}: a cell lacks a bilateral side annotation")
            opposite = {"L": "R", "R": "L"}
            other_groups = [
                np.array(
                    [
                        i
                        for i in members({annotations[body]["type"]})
                        if (annotations[int(i)]["somaSide"] or annotations[int(i)]["rootSide"])
                        == opposite[side]
                    ],
                    dtype=np.int64,
                )
                for body, side in zip(nodes, source_sides, strict=True)
            ]
            other_nodes, other_counts = strongest_chain(other_groups, pre, post, weights)
            pairs = sorted(
                [
                    {"side": source_sides[0], "nodes": nodes, "counts": counts, "modes": modes},
                    {
                        "side": opposite[source_sides[0]],
                        "nodes": other_nodes,
                        "counts": other_counts,
                        "modes": modes,
                    },
                ],
                key=lambda p: p["side"] != "R",
            )
            all_nodes = [body for pair in pairs for body in pair["nodes"]]
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda i: skeleton_path(i, args.cache), all_nodes))
            morphology(
                all_nodes,
                args.cache,
                ASSETS / f"connectome-{key}-cells.png",
                [COLOURS[i] for pair in pairs for i in range(len(pair["nodes"]))],
            )
            render_paired_graph(key, stages, pairs, annotations)
            paired_paths = [
                {
                    "side": pair["side"],
                    "neuron_colours": COLOURS[: len(pair["nodes"])],
                    "neurons": [
                        {
                            "body_id": i,
                            "type": annotations[i]["type"],
                            "side": annotations[i]["somaSide"] or annotations[i]["rootSide"],
                            "instance": annotations[i]["instance"],
                            "swc_sha256": sha(skeleton_path(i, args.cache)),
                        }
                        for i in pair["nodes"]
                    ],
                    "connections": [
                        {"source": a, "target": b, "synapses": w}
                        for a, b, w in zip(
                            pair["nodes"][:-1], pair["nodes"][1:], pair["counts"], strict=True
                        )
                    ],
                }
                for pair in pairs
            ]
            print(f"{key} matched opposite: {other_nodes}, synapses {other_counts}", flush=True)
        path_record = {
            "key": key,
            "title": title,
            "stages": stages,
            "release_modes": modes,
            "visual_side_selection": args.visual_side if key in {"rh1", "r7", "r8"} else None,
            "decision_pairing": args.decision_pairing
            if key in {"heading", "goal", "collision"}
            else None,
            "paired_paths": paired_paths,
            "neurons": [
                {
                    "body_id": i,
                    "type": annotations[i]["type"],
                    "instance": annotations[i]["instance"],
                    "side": annotations[i]["somaSide"] or annotations[i]["rootSide"],
                    "swc_sha256": sha(skeleton_path(i, args.cache)),
                }
                for i in nodes
            ],
            "connections": [
                {"source": a, "target": b, "synapses": w}
                for a, b, w in zip(nodes[:-1], nodes[1:], counts, strict=True)
            ],
        }
        record["paths"].append(path_record)
        # Save incrementally so a later unavailable skeleton does not lose prior evidence.
        (ASSETS / "connectome-pathways-provenance.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
    print("Figures and evidence record written", flush=True)


if __name__ == "__main__":
    main()
