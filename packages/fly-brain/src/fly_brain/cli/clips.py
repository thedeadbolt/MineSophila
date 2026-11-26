"""Commands that build and combine clip caches."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from fly_brain.cli.build import build_connectome, load_any_connectome_model, load_connectome_config
from fly_brain.cli.common import balanced_threshold, file_sha256, git_revision, named_option
from fly_brain.cli.evaluation import still_targets
from fly_brain.cli.inputs import (
    connectome_frontend,
    input_map_sha256,
    sensor_layout,
)
from fly_brain.connectome import (
    BrainParameters,
)
from fly_brain.datasets import (
    CachedClipDataset,
    combine_clip_features,
    convert_honey_factory_clips,
)
from fly_brain.datasets.clips import (
    RAW_RECEPTOR_KIND,
    panorama_path,
    port_values_from_receptors,
    raw_receptor_features,
)
from fly_brain.datasets.eye_image import EyeGrid, eye_images
from fly_brain.experiments import load_checkpoint
from fly_brain.live.dagger import merge_clip_caches
from fly_brain.models import (
    ConnectomeActivityEncoder,
    ConnectomeClipActivityTransform,
    MLPLocalizationModel,
    train_mlp,
)
from fly_brain.tasks import evaluate_localization
from fly_vision.config import FlyVisionConfig
from fly_vision.eye import FlyEye
from fly_vision.lattice import default_lattice
from fly_vision.projection import honey_factory_panorama


def prepare_connectome_clips_command(args: argparse.Namespace) -> int:
    model_config, _ = load_connectome_config(args.config)
    layout = sensor_layout(args.layout_cache)
    graph, _, components, input_map, compiler = build_connectome(
        layout, args.connectome_root, model_config
    )
    unknown = set(args.activity_components) - set(components)
    if unknown:
        raise ValueError(f"unknown activity components: {sorted(unknown)}")
    parameter_values, checkpoint_manifest = load_checkpoint(args.connectome_checkpoint)
    checkpoint_connectome = checkpoint_manifest.get("connectome")
    if not isinstance(checkpoint_connectome, dict):
        raise ValueError("connectome checkpoint lacks its graph manifest")
    checkpoint_graph = cast(dict[str, Any], checkpoint_connectome).get("graph_sha256")
    if checkpoint_graph != graph.graph_sha256:
        raise ValueError("connectome checkpoint graph does not match the compiled graph")
    parameters = BrainParameters(**cast(Any, parameter_values))
    frontend, frontend_manifest = connectome_frontend(model_config, layout, input_map)
    selected = tuple(args.activity_components)
    neuron_ids = np.unique(np.concatenate([components[name].neuron_ids for name in selected]))
    feature_groups = {
        name: np.searchsorted(neuron_ids, components[name].neuron_ids).tolist() for name in selected
    }
    encoder = ConnectomeActivityEncoder(
        compiler.compile(),
        neuron_ids,
        args.transitions_per_frame,
        reset_each_frame=args.state_mode == "reset",
    )
    transform = ConnectomeClipActivityTransform(frontend, encoder, parameters)
    print(f"preparing connectome clips from {args.dataset} -> {args.out}", flush=True)

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} clips", flush=True)

    converted = convert_honey_factory_clips(
        args.dataset,
        args.out,
        matrix_cache=args.matrix_cache,
        frame_selection=args.frame_selection,
        sensory_transform=transform.transform,
        sensory_feature_manifest={
            "kind": (
                "framewise_connectome_activity"
                if encoder.reset_each_frame
                else "stateful_connectome_activity"
            ),
            "components": {name: int(components[name].neuron_ids.size) for name in selected},
            "groups": feature_groups,
            "neuron_ids": neuron_ids.tolist(),
            "width": encoder.output_width,
            "transitions_per_frame": encoder.transitions_per_frame,
            "state_mode": "reset" if encoder.reset_each_frame else "carry",
            "connectome_checkpoint_sha256": file_sha256(args.connectome_checkpoint),
            "graph_sha256": graph.graph_sha256,
            "frontend": frontend_manifest,
        },
        progress=progress,
    )
    print(f"  wrote {converted.clip_count} clips and {converted.frame_count} frames", flush=True)
    return 0


def combine_clip_features_command(args: argparse.Namespace) -> int:
    parts: list[tuple[str, CachedClipDataset]] = []
    for value in args.part:
        name, path = named_option(value, "--part")
        parts.append((name, CachedClipDataset.load(Path(path))))
    composites: dict[str, tuple[str, ...]] = {}
    for value in args.group:
        name, members = named_option(value, "--group")
        composites[name] = tuple(member for member in members.split(",") if member)
    combined = combine_clip_features(parts, composites)
    combined.metadata["sensory_features"]["source_paths"] = {
        name: str(Path(path).resolve())
        for name, path in (named_option(value, "--part") for value in args.part)
    }
    combined.save(args.out)
    groups = combined.metadata["sensory_features"]["groups"]
    print(
        f"wrote {combined.frame_count} frames x {combined.sensory_features.shape[1]} features "
        f"with groups {sorted(groups)} -> {args.out}",
        flush=True,
    )
    return 0


def probe_clip_features_command(args: argparse.Namespace) -> int:
    dataset = CachedClipDataset.load(args.cache)
    entries: list[dict[str, Any]] = []
    for group in args.groups:
        train = dataset.frame_batch("train", feature_group=group)
        validation = dataset.frame_batch("validation", feature_group=group)
        evaluation = dataset.frame_batch(args.evaluation_split, feature_group=group)
        model = MLPLocalizationModel(train.input_width, hidden_width=args.hidden_width)
        seeds: list[dict[str, Any]] = []
        for seed in args.seeds:
            started = time.perf_counter()
            result = train_mlp(
                model,
                train,
                steps=args.steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                seed=seed,
            )
            validation_prediction = model.predict_features(result.parameters, validation.features)
            threshold = balanced_threshold(
                validation_prediction.presence_probability, validation.presence > 0.5
            )
            metrics = evaluate_localization(
                model.predict_features(result.parameters, evaluation.features),
                still_targets(evaluation),
                presence_threshold=threshold,
            )
            seeds.append(
                {
                    "seed": seed,
                    "selected_presence_threshold": threshold,
                    "initial_loss": result.losses[0],
                    "final_loss": result.losses[-1],
                    "wall_seconds": time.perf_counter() - started,
                    args.evaluation_split: asdict(metrics),
                }
            )
        balanced = [entry[args.evaluation_split]["presence_balanced_accuracy"] for entry in seeds]
        bearing = [entry[args.evaluation_split]["mean_bearing_error_deg"] for entry in seeds]
        entries.append(
            {
                "group": group,
                "input_width": train.input_width,
                "train_frames": train.features.shape[0],
                "evaluation_frames": evaluation.features.shape[0],
                "mean_presence_balanced_accuracy": float(np.mean(balanced)),
                "std_presence_balanced_accuracy": float(np.std(balanced)),
                "mean_bearing_error_deg": float(np.mean(bearing)),
                "std_bearing_error_deg": float(np.std(bearing)),
                "seeds": seeds,
            }
        )
        print(
            f"{group}: width {train.input_width}, balanced "
            f"{100 * np.mean(balanced):.2f}%, bearing {np.mean(bearing):.2f} deg",
            flush=True,
        )
    report = {
        "format": "fly-brain-clip-feature-probe-v1",
        "git_revision": git_revision(),
        "dataset": dataset.metadata,
        "cache_sha256": file_sha256(args.cache),
        "decoder": {
            "kind": "framewise_mlp_localisation",
            "hidden_width": args.hidden_width,
            "hidden_layers": 2,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "threshold": "validation balanced accuracy",
        },
        "evaluation_split": args.evaluation_split,
        "groups": entries,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


def prepare_port_clips_command(args: argparse.Namespace) -> int:
    model_config = load_any_connectome_model(args.config)
    layout = sensor_layout(args.layout_cache)
    graph, _, _, input_map, _ = build_connectome(layout, args.connectome_root, model_config)
    frontend, frontend_manifest = connectome_frontend(model_config, layout, input_map)
    print(f"preparing port clips from {args.dataset} -> {args.out}", flush=True)

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} clips", flush=True)

    converted = convert_honey_factory_clips(
        args.dataset,
        args.out,
        matrix_cache=args.matrix_cache,
        frame_selection=args.frame_selection,
        sensory_transform=frontend.transform,
        sensory_feature_manifest={
            "kind": "connectome_port_values",
            "width": int(input_map.target_neuron_ids.size),
            "input_map_sha256": input_map_sha256(input_map),
            "photoreceptor_release": graph.release.release_id,
            "frontend": frontend_manifest,
        },
        progress=progress,
        allow_partial=args.partial,
    )
    print(f"  wrote {converted.clip_count} clips and {converted.frame_count} frames", flush=True)
    return 0


def derive_eye_image_command(args: argparse.Namespace) -> int:
    """Issue #50 run 9: a copy of a raw-receptor cache whose "panorama" is the fly-eye image
    (``datasets.eye_image``), so the unchanged CNN + GRU reads the fly's input. 64 x 128 cells
    of 2.5 degrees keep all 1,726 ommatidia and match the RGB panorama's 64 x 124 size, so the
    network keeps its depth and only the information in its input changes."""
    source = CachedClipDataset.load(args.receptor_cache)
    features = cast(dict[str, Any], source.metadata["sensory_features"])
    if features.get("kind") != RAW_RECEPTOR_KIND:
        raise ValueError("derive-eye-image needs a raw-receptor cache")
    layout = sensor_layout(None)
    if features.get("layout_id") != layout.layout_id:
        raise ValueError("the cache's receptor layout is not the default fly-vision layout")
    grid = EyeGrid.build(
        layout.directions,
        rows=args.rows,
        columns=args.columns,
        azimuth_range=(-160.0, 160.0),
        elevation_range=(-72.0, 88.0),
        reach_deg=1.2 * 320.0 / args.columns,
    )
    kept = int(np.unique(grid.site[grid.site >= 0]).size)
    out_path = panorama_path(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as stream:
        for start in range(0, source.frame_count, 4096):
            stream.write(eye_images(source.sensory_features[start : start + 4096], grid).tobytes())
    panorama = {
        "file": out_path.name,
        "shape": [source.frame_count, args.rows, args.columns, 3],
        "dtype": "uint8",
        "downscale": "fly-eye image: nearest ommatidium per 2.5-degree cell (issue #50)",
        "channels": ["R1_6", "R7", "R8"],
        "ommatidia_kept": kept,
        "cells_filled": float(np.mean(grid.site >= 0)),
        "source": str(args.receptor_cache),
    }
    replace(source, metadata={**source.metadata, "panorama": panorama}).save(args.out)
    print(f"wrote {source.frame_count} fly-eye images, {kept} of {grid.site.max() + 1} ommatidia")
    return 0


def derive_port_clips_command(args: argparse.Namespace) -> int:
    """A port-value cache for a receptor-input connectome config, computed from a raw-receptor
    cache (``prepare-receptor-clips``) instead of sampling the eye again."""
    model_config = load_any_connectome_model(args.config)
    if model_config.input_transform not in {"receptor", "receptor_contrast"}:
        raise ValueError("derive-port-clips serves receptor and receptor_contrast configs")
    layout = sensor_layout(args.layout_cache)
    graph, _, _, input_map, _ = build_connectome(layout, args.connectome_root, model_config)
    frontend, frontend_manifest = connectome_frontend(model_config, layout, input_map)
    eye = FlyEye(
        default_lattice(),
        honey_factory_panorama(args.width, args.height),
        FlyVisionConfig(),
        cache_dir=args.matrix_cache,
    )
    source = CachedClipDataset.load(args.receptor_cache)
    ports = port_values_from_receptors(
        source,
        frontend,
        np.asarray(eye.sm.valid, dtype=np.bool_),
        {
            "kind": "connectome_port_values",
            "width": int(input_map.target_neuron_ids.size),
            "input_map_sha256": input_map_sha256(input_map),
            "photoreceptor_release": graph.release.release_id,
            "frontend": frontend_manifest,
            "receptor_cache": str(args.receptor_cache),
        },
    )
    ports.save(args.out)
    print(f"wrote {ports.clip_count} clips and {ports.frame_count} frames", flush=True)
    return 0


def prepare_label_clips_command(args: argparse.Namespace) -> int:
    """Labels, senses and teacher commands of every clip, without vision (audit 10)."""
    converted = convert_honey_factory_clips(
        args.dataset,
        args.out,
        matrix_cache=args.out.parent,
        frame_selection=args.frame_selection,
        labels_only=True,
        allow_partial=args.partial,
    )
    print(f"wrote {converted.clip_count} clips and {converted.frame_count} frames", flush=True)
    return 0


def prepare_receptor_clips_command(args: argparse.Namespace) -> int:
    """A clip cache of raw receptor values (every site and channel) for the receptor GRU
    control, and, with ``--panorama-factor``, the downscaled panoramas for the CNN + GRU, on
    the same clips, rows and splits (audit 2). No frontend is involved."""
    layout = sensor_layout(None)
    print(f"preparing receptor clips from {args.dataset} -> {args.out}", flush=True)

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} clips", flush=True)

    factor = args.panorama_factor or None
    converted = convert_honey_factory_clips(
        args.dataset,
        args.out,
        matrix_cache=args.matrix_cache,
        frame_selection=args.frame_selection,
        sensory_transform=raw_receptor_features,
        sensory_feature_manifest={
            "kind": RAW_RECEPTOR_KIND,
            "layout_id": layout.layout_id,
            "sites": int(layout.site_ids.size),
            "channels": list(layout.channel_names),
            "width": int(layout.site_ids.size * len(layout.channel_names)),
            "order": "site-major: site 0 R1_6, R7, R8, site 1 ...; invalid sites are 0",
        },
        progress=progress,
        panorama_factor=factor,
        allow_partial=args.partial,
    )
    print(f"  wrote {converted.clip_count} clips and {converted.frame_count} frames", flush=True)
    return 0


def merge_clip_caches_command(args: argparse.Namespace) -> int:
    merged = merge_clip_caches([CachedClipDataset.load(path) for path in args.caches])
    merged.save(args.out)
    splits = {name: merged.splits.count(name) for name in sorted(set(merged.splits))}
    print(json.dumps({"out": str(args.out), "clips": len(merged.clip_ids), "splits": splits}))
    return 0
