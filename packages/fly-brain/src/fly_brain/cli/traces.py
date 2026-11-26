"""Recording brain traces from clips and live runs."""

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import TEACHER_ACTION_SCHEMA
from fly_brain.cli.build import (
    YAW_CONTEXT_INDEX,
    build_connectome,
    compass_heading_angles,
    connectome_clip_batch,
    load_connectome_clip_config,
    type_pair_names,
)
from fly_brain.cli.common import file_sha256, git_revision
from fly_brain.cli.inputs import cached_sensor_layout
from fly_brain.connectome import (
    BrainParameters,
    ConnectomeGraph,
    MaleCNSLoader,
    NetworkComponent,
)
from fly_brain.connectome.central_complex import (
    GOAL_MEMORY_TYPES,
    STEERING_OUTPUT_SHARE,
)
from fly_brain.connectome.compass import (
    output_angles,
)
from fly_brain.connectome.pathways import (
    PATHWAY_COMPONENTS,
    select_pathways,
)
from fly_brain.connectome.trace import (
    bump_phase_strength,
    component_flow,
    goal_phase_strength,
    primary_components,
    readout_decoding,
)
from fly_brain.datasets import (
    CachedClipDataset,
    CachedStillDataset,
)
from fly_brain.experiments import load_checkpoint
from fly_brain.live.inputs import trace_columns
from fly_brain.models import (
    ConnectomeClipModel,
    ConnectomeModelConfig,
)


def _brain_trace(
    model: ConnectomeClipModel,
    model_config: ConnectomeModelConfig,
    graph: ConnectomeGraph,
    components: dict[str, NetworkComponent],
    parameters: BrainParameters,
    port_values: NDArray[np.float32],
    mask: NDArray[np.bool_],
    connectome_root: Path,
) -> tuple[dict[str, NDArray[Any]], list[str]]:
    """One clip's (``port_values`` (1, T, W)) per-frame brain arrays for a
    fly-brain-clip-trace-v1 file, and the component names; shared by trace-clip and
    trace-live."""
    brain = model.brain
    length = int(mask.sum())
    every = np.arange(brain.neuron_ids.size)
    # The model's own probe gives the trained readout (state or release, as configured) and the
    # plastic weights; release uses the learned thresholds.
    probed = model.probe(parameters, port_values, mask, every)
    activity = probed.activity[0]
    readout = probed.readout[0]
    release = np.asarray(brain.release(jnp.asarray(activity), parameters))  # pyright: ignore[reportUnknownMemberType]
    presence_prob, azimuth, elevation = readout_decoding(readout)
    neurons = graph.neurons
    order = np.searchsorted(neurons.neuron_ids, brain.neuron_ids)
    types = neurons.cell_types[order]
    names, component_index = primary_components(
        brain.neuron_ids,
        {name: component.neuron_ids for name, component in components.items()},
        tuple(model_config.components),
    )
    maximum = brain.parameter_policy.maximum_edge_gain
    raw = np.asarray(parameters.edge_gain, dtype=np.float64)
    gains = maximum / (1.0 + np.exp(-raw)) if maximum is not None else raw
    effective = brain.anatomical_weights * gains[brain.edge_group_indexes]
    flow = component_flow(
        release,
        brain.source_indexes,
        brain.target_indexes,
        effective,
        component_index,
        len(names),
    )
    component_activity = np.zeros((length, len(names)), dtype=np.float32)
    component_release = np.zeros((length, len(names)), dtype=np.float32)
    for position in range(len(names)):
        selected = component_index == position
        if selected.any():
            component_activity[:, position] = activity[:, selected].mean(axis=1)
            component_release[:, position] = release[:, selected].mean(axis=1)
    angles = compass_heading_angles(brain, graph, connectome_root)
    outputs = output_angles(
        brain.source_indexes,
        brain.target_indexes,
        brain.anatomical_weights,
        angles,
        np.isfinite(angles),
    )
    bump_phase = np.full(length, np.nan)
    bump_strength = np.full(length, np.nan)
    goal: dict[str, NDArray[Any]] = {}
    if brain.plastic_edge_indexes is not None:
        plastic = np.asarray(brain.plastic_edge_indexes)
        fast = probed.fast[0]
        goal["plastic_weight"] = np.tanh(fast).astype(np.float16)
        goal["plastic_source_id"] = brain.neuron_ids[brain.source_indexes[plastic]]
        goal["plastic_target_id"] = brain.neuron_ids[brain.target_indexes[plastic]]
    if "compass" in model_config.components:
        epg = np.flatnonzero(types == "EPG")
        bump_phase, bump_strength = bump_phase_strength(activity[:, epg], angles[epg])
    fc2 = np.flatnonzero(np.isin(types, GOAL_MEMORY_TYPES))
    if fc2.size:
        goal_phase, goal_strength = goal_phase_strength(activity[:, fc2], angles[fc2])
        goal["goal_phase"] = goal_phase.astype(np.float32)
        goal["goal_strength"] = goal_strength.astype(np.float32)
    arrays: dict[str, NDArray[Any]] = {
        "activity": activity.astype(np.float16),
        "body_id": brain.neuron_ids,
        "cell_type": types.astype(str),
        "side": neurons.sides[order].astype(str),
        "pb_angle": angles.astype(np.float32),
        "output_angle": outputs.astype(np.float32),
        "stage": np.array([names[i] if i >= 0 else "" for i in component_index]),
        "readout": readout.astype(np.float32),
        "presence_prob": presence_prob.astype(np.float32),
        "bearing_azimuth_deg": azimuth.astype(np.float32),
        "bearing_elevation_deg": elevation.astype(np.float32),
        "bump_phase": bump_phase.astype(np.float32),
        "bump_strength": bump_strength.astype(np.float32),
        **goal,
        "component_activity": component_activity,
        "component_release": component_release,
        "component_flow": flow,
        "edge_gain_pairs": np.array(type_pair_names(brain, types)),
        "edge_gain": gains.astype(np.float32),
    }
    return arrays, list(names)


def trace_clip_command(args: argparse.Namespace) -> int:
    """Write a fly-brain-clip-trace-v1 npz for one clip (see the plan's trace-clip section)."""
    model_config, transitions, _ = load_connectome_clip_config(args.config)
    layout = cached_sensor_layout([CachedStillDataset.load(args.layout_cache)])
    graph, _, components, _, compiler = build_connectome(layout, args.connectome_root, model_config)
    brain = compiler.compile()
    model = ConnectomeClipModel(brain, transitions, readout_signal=model_config.readout_signal)
    values, _ = load_checkpoint(args.checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    dataset = CachedClipDataset.load(args.cache)
    if args.clip_id not in dataset.clip_ids:
        raise ValueError(f"clip {args.clip_id!r} is not in the cache")
    clip_index = dataset.clip_ids.index(args.clip_id)
    split = dataset.splits[clip_index]
    row = [i for i, name in enumerate(dataset.splits) if name == split].index(clip_index)
    batch = connectome_clip_batch(dataset, split, model_config, graph, components)
    context = dataset.batch(split, include_context=True)
    length = int(batch.time_mask[row].sum())
    port_values = batch.features[row : row + 1, :length]
    mask = batch.time_mask[row : row + 1, :length]
    arrays, names = _brain_trace(
        model,
        model_config,
        graph,
        components,
        parameters,
        port_values,
        mask,
        args.connectome_root,
    )
    length = int(mask.sum())
    start = int(dataset.offsets[clip_index])
    stop = start + length
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    header = {
        "format": "fly-brain-clip-trace-v1",
        "git_revision": git_revision(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "config": str(args.config),
        "model": {
            "transitions_per_frame": transitions,
            "compass_operating_point": model_config.compass_operating_point,
            "self_motion_scale": model_config.self_motion_scale,
            "readout_signal": model_config.readout_signal,
            "goal_bump_gain": model_config.goal_bump_gain,
        },
        "dataset": {"path": str(args.cache), "sha256": file_sha256(args.cache)},
        "clip": {
            "clip_id": args.clip_id,
            "scene_id": dataset.scene_ids[clip_index],
            "clip_type": dataset.clip_types[clip_index],
            "split": split,
            "cache_frame_offset": start,
            "frame_count": length,
        },
        "components": list(names),
        "readout_columns": ["presence_logit", "forward", "right", "up"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        header=np.array(json.dumps(header)),
        frames=np.arange(length, dtype=np.int64),
        yaw=context.features[row, :length, width + YAW_CONTEXT_INDEX],
        presence=dataset.presence[start:stop],
        direction=dataset.direction[start:stop],
        visible=dataset.visible[start:stop],
        teacher_actions=dataset.teacher_actions[start:stop],
        teacher_action_mask=dataset.teacher_action_mask[start:stop],
        **arrays,  # pyright: ignore[reportArgumentType]
    )
    print(
        json.dumps(
            {"out": str(args.out), "frames": length, "neurons": int(arrays["cell_type"].size)}
        )
    )
    return 0


def _trace_live_sources(
    args: argparse.Namespace, header: Mapping[str, Any]
) -> tuple[Path, Path, Path]:
    """The model run, layout cache and connectome root for trace-live: given on the command
    line, or as recorded in a live episode's inputs header."""
    episode = cast(Mapping[str, Any], header.get("episode") or {})
    found: list[Path] = []
    for name, given in (
        ("run_dir", None),
        ("layout_cache", args.layout_cache),
        ("connectome_root", args.connectome_root),
    ):
        value = given or episode.get(name)
        if not value:
            label = name.replace("_", " ")
            raise ValueError(f"no {label}: pass --{name.replace('_', '-')} (older live runs)")
        found.append(Path(value))
    return found[0], found[1], found[2]


def trace_live_command(args: argparse.Namespace) -> int:
    """Write OUT_DIR/traces/<episode>.trace.npz (fly-brain-clip-trace-v1, ``source`` "live") for
    each recorded episode: the run's brain replayed on the recorded port values, the episode's
    trace rows as ``live_*`` columns, and its video's path."""
    out_dir = cast(Path, args.out_dir)
    names = args.episodes or sorted(path.stem for path in (out_dir / "inputs").glob("*.npz"))
    if not names:
        raise ValueError(f"{out_dir} has no recorded inputs (run-live --inputs)")
    # The run's model and caches, from the first episode's inputs: a run still going has no
    # summary yet.
    first = np.load(out_dir / "inputs" / f"{names[0]}.npz")
    run_dir, layout_cache, connectome_root = _trace_live_sources(
        args, json.loads(str(first["header"]))
    )
    args.connectome_root = connectome_root
    model_config, transitions, _ = load_connectome_clip_config(run_dir / "config.json")
    layout = cached_sensor_layout([CachedStillDataset.load(layout_cache)])
    graph, _, components, _, compiler = build_connectome(layout, connectome_root, model_config)
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    checkpoint = run_dir / "checkpoint.npz"
    values, _ = load_checkpoint(checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    rows = {
        f"s{episode['seed']}-scene{episode['scene_index']}": episode
        for episode in map(json.loads, (out_dir / "episodes.jsonl").read_text().splitlines())
    }
    for name in names:
        recorded = np.load(out_dir / "inputs" / f"{name}.npz")
        episode = rows[name]
        port_values = recorded["port_values"][None].astype(np.float32)
        mask = np.ones(port_values.shape[:2], dtype=np.bool_)
        arrays, component_names = _brain_trace(
            model,
            model_config,
            graph,
            components,
            parameters,
            port_values,
            mask,
            args.connectome_root,
        )
        live_presence = recorded["presence_prob"]
        replay_error = float(np.max(np.abs(arrays["presence_prob"] - live_presence)))
        steps = port_values.shape[1]
        columns = trace_columns(episode["trace"][:steps])
        extra: dict[str, NDArray[Any]] = {
            "live_actions": recorded["actions"],
            "live_presence_prob": live_presence,
        }
        if "clearance" in recorded.files:
            extra["live_clearance"] = recorded["clearance"]
        if "live_yaw" in columns:
            columns["yaw"] = columns["live_yaw"]
        video = out_dir / "videos" / f"{name}.mp4"
        header = {
            "format": "fly-brain-clip-trace-v1",
            "source": "live",
            "git_revision": git_revision(),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": file_sha256(checkpoint),
            "config": str(run_dir / "config.json"),
            "model": {
                "transitions_per_frame": transitions,
                "readout_signal": model_config.readout_signal,
            },
            "dataset_id": f"live:{out_dir.name}",
            "clip_id": name,
            "episode": {key: value for key, value in episode.items() if key != "trace"},
            "video": f"videos/{name}.mp4" if video.is_file() else None,
            "replay_max_presence_error": replay_error,
            "action_columns": [
                TEACHER_ACTION_SCHEMA.names[column] for column in model_config.action_columns
            ],
            "components": component_names,
            "readout_columns": ["presence_logit", "forward", "right", "up"],
        }
        out = out_dir / "traces" / f"{name}.trace.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            header=np.array(json.dumps(header)),
            frames=np.arange(steps, dtype=np.int64),
            **arrays,  # pyright: ignore[reportArgumentType]
            **columns,  # pyright: ignore[reportArgumentType]
            **extra,  # pyright: ignore[reportArgumentType]
        )
        print(json.dumps({"out": str(out), "steps": steps, "replay_error": replay_error}))
    return 0


def trace_circuits_command(args: argparse.Namespace) -> int:
    """Every ADR 0034 pathway selection, with the neurons each adds."""
    loader = MaleCNSLoader(
        args.connectome_root,
        minimum_synapse_count=args.minimum_synapse_count,
        verify_checksums=False,
    )
    steering = loader.output_share_types(("PFL3",), minimum_share=STEERING_OUTPUT_SHARE)
    selection = select_pathways(loader, PATHWAY_COMPONENTS, steering_output_types=steering)
    counts = Counter(loader.annotation_cell_types())
    report: dict[str, Any] = {
        "connectome_root": str(args.connectome_root),
        "minimum_synapse_count": args.minimum_synapse_count,
        "steering_outputs": list(steering),
        "components": {
            name: {
                "cell_types": list(types),
                "neurons": int(sum(counts[t] for t in types)),
                "skipped": list(selection.skipped.get(name, ())),
            }
            for name, types in selection.types.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    neurons = {name: int(sum(counts[t] for t in types)) for name, types in selection.types.items()}
    print(json.dumps(neurons))
    return 0
