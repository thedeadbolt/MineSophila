"""Fits and probes of the compass and goal circuits."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.cli.build import (
    PEN_TYPES,
    YAW_CONTEXT_INDEX,
    build_connectome,
    compass_heading_angles,
    compass_layout,
    connectome_clip_batch,
    egocentric_projection,
    initial_parameters,
    load_connectome_clip_config,
)
from fly_brain.cli.common import file_sha256, git_revision
from fly_brain.cli.inputs import sensor_layout
from fly_brain.connectome import (
    BrainParameters,
    CompiledBrain,
    ConnectomeGraph,
    NetworkComponent,
)
from fly_brain.connectome.central_complex import (
    ANTERIOR_VISUAL_INPUT_TYPES,
    COMPASS_TYPES,
    FAN_SHAPED_BODY_COLUMN_TYPES,
    GOAL_MEMORY_TYPES,
    GOAL_TANGENTIAL_TYPES,
    RING_NEURON_TYPES,
    STEERING_TYPES,
    TUBERCLE_BULB_TYPES,
    VECTOR_INPUT_TYPES,
)
from fly_brain.connectome.compass import (
    CompassOperatingPoint,
    bump_metrics,
    compass_modes,
    ring_attractor_gains,
)
from fly_brain.connectome.goal import (
    GoalFit,
    GoalHoldConfig,
    GoalWriteConfig,
    GoalWriteFit,
    fit_goal_hold,
    fit_goal_write,
    probe_goal_heading,
)
from fly_brain.connectome.goal_probe import (
    error_by_time_since_occlusion,
    goal_hold_metrics,
    onset_frames,
    stored_pattern_phase,
)
from fly_brain.connectome.integrator import (
    CompassCircuit,
    IntegratorFitConfig,
    IntegratorStage,
    constant_turn_response,
    fit_compass_integrator,
)
from fly_brain.connectome.subcircuit import extract_subcircuit
from fly_brain.connectome.trace import (
    bump_phase_strength,
    goal_phase_strength,
    readout_decoding,
)
from fly_brain.datasets import (
    CachedClipDataset,
)
from fly_brain.datasets.clips import LABELS_ONLY_KIND
from fly_brain.experiments import load_checkpoint
from fly_brain.models import (
    ConnectomeClipModel,
    ConnectomeModelConfig,
)


def probe_compass_command(args: argparse.Namespace) -> int:
    """How the compass bump follows the summed yaw on clips. Without ``--checkpoint`` the
    config's fitted compass is used as it stands (audit 10). On a label-only cache the eyes
    see nothing: the compass integrates the recorded yaw in darkness."""
    model_config, transitions, _ = load_connectome_clip_config(args.config)
    layout = sensor_layout(args.layout_cache)
    graph, _, components, input_map, compiler = build_connectome(
        layout, args.connectome_root, model_config
    )
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    brain = model.brain
    if args.checkpoint is not None:
        values, _ = load_checkpoint(args.checkpoint)
        parameters = BrainParameters(**cast(Any, values))
    elif model_config.compass_operating_point == "fitted":
        parameters = initial_parameters(brain, graph, model_config, components)
    else:
        raise ValueError("give --checkpoint, or a config with a fitted compass")
    types, angles = compass_layout(brain, graph, args.connectome_root)
    dataset = CachedClipDataset.load(args.cache)
    darkness = dataset.metadata.get("sensory_features", {}).get("kind") == LABELS_ONLY_KIND
    if darkness:
        dataset = replace(
            dataset,
            sensory_features=np.zeros(
                (dataset.frame_count, int(input_map.target_neuron_ids.size)), np.float32
            ),
        )
    batch = connectome_clip_batch(dataset, args.split, model_config, graph, components)
    context = dataset.batch(args.split, include_context=True).features
    yaw = context[:, :, context.shape[2] - dataset.motion_context.shape[1] + YAW_CONTEXT_INDEX]
    stages = {
        "anterior_visual_inputs": ANTERIOR_VISUAL_INPUT_TYPES,
        "tubercle_bulb": TUBERCLE_BULB_TYPES,
        "ring_neurons": RING_NEURON_TYPES,
        **{cell_type: (cell_type,) for cell_type in COMPASS_TYPES},
        "steering": STEERING_TYPES,
    }
    groups = {name: np.flatnonzero(np.isin(types, members)) for name, members in stages.items()}
    watched = np.concatenate(list(groups.values()))
    # In chunks of clips: a test split of 400-tick clips does not fit the GPU at once.
    activity = np.concatenate(
        [
            model.activity(
                parameters, batch.features[i : i + 16], batch.time_mask[i : i + 16], watched
            )
            for i in range(0, batch.sequences, 16)
        ]
    )
    mask = batch.time_mask
    stage_activity: dict[str, object] = {}
    start = 0
    for name, indexes in groups.items():
        part = activity[:, :, start : start + indexes.size][mask]
        start += indexes.size
        stage_activity[name] = {
            "neurons": int(indexes.size),
            "mean_abs": float(np.abs(part).mean()) if part.size else None,
        }
    epg = np.flatnonzero(types[watched] == "EPG")
    epg_activity = activity[:, :, epg]
    epg_angles = angles[watched[epg]]
    occluded = dataset.interval_mask(args.split, "occluded") & mask
    gains = np.asarray(brain.effective_edge_gain(parameters), dtype=np.float64)
    modes = compass_modes(
        brain.source_indexes,
        brain.target_indexes,
        brain.anatomical_weights * gains[brain.edge_group_indexes],
        np.isin(types, COMPASS_TYPES),
        angles,
        count=6,
    )
    report = {
        "format": "fly-brain-compass-probe-v1",
        "git_revision": git_revision(),
        "checkpoint": None if args.checkpoint is None else str(args.checkpoint),
        "checkpoint_sha256": None if args.checkpoint is None else file_sha256(args.checkpoint),
        "config": str(args.config),
        "vision": "dark (label-only cache)" if darkness else "port values",
        "split": args.split,
        "stage_activity": stage_activity,
        "compass_modes": [asdict(mode) for mode in modes],
        "bump": bump_metrics(epg_activity, epg_angles, yaw, mask),
        "bump_occluded": bump_metrics(epg_activity, epg_angles, yaw, occluded),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"bump": report["bump"], "bump_occluded": report["bump_occluded"]}))
    return 0


def probe_goal_store_command(args: argparse.Namespace) -> int:
    """Levels 1-3 of 'is the goal stored?' on a trained goal-store checkpoint (ADR 0032)."""
    model_config, transitions, _ = load_connectome_clip_config(args.config)
    layout = sensor_layout(args.layout_cache)
    graph, _, components, _, compiler = build_connectome(layout, args.connectome_root, model_config)
    brain = compiler.compile()
    if brain.plastic_edge_indexes is None or brain.gate_source_indexes is None:
        raise ValueError("probe-goal-store needs a brain with plastic synapses")
    model = ConnectomeClipModel(brain, transitions, readout_signal=model_config.readout_signal)
    values, _ = load_checkpoint(args.checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    dataset = CachedClipDataset.load(args.cache)
    batch = connectome_clip_batch(dataset, args.split, model_config, graph, components)
    context = dataset.batch(args.split, include_context=True)
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    yaw = context.features[:, :, width + YAW_CONTEXT_INDEX]
    mask = batch.time_mask
    present = (context.presence > 0.5) & mask
    visible = dataset.interval_mask(args.split, "visible") & present
    direction = context.direction
    bearing = np.arctan2(direction[..., 1], direction[..., 0])
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    angles = compass_heading_angles(brain, graph, args.connectome_root)
    epg = np.flatnonzero(types == "EPG")
    fc2 = np.flatnonzero(np.isin(types, GOAL_MEMORY_TYPES))
    gate_sources = np.asarray(brain.gate_source_indexes)
    chosen = np.concatenate([epg, fc2, gate_sources])
    plastic = np.asarray(brain.plastic_edge_indexes)
    plastic_target = np.asarray(brain.target_indexes)[plastic]
    onsets = onset_frames(visible, present, mask)

    def run(params: BrainParameters, **interventions: Any) -> dict[str, NDArray[np.float64]]:
        parts: dict[str, list[NDArray[np.float64]]] = {
            k: [] for k in ("bump", "goal", "gate", "readout", "stored")
        }
        for start in range(0, mask.shape[0], 8):
            rows = slice(start, start + 8)
            extra = {k: v[rows] for k, v in interventions.items() if k != "permutation"}
            if "permutation" in interventions:
                extra["permutation"] = interventions["permutation"]
            result = model.probe(params, batch.features[rows], mask[rows], chosen, **extra)
            act = result.activity
            parts["bump"].append(
                np.stack([bump_phase_strength(a[:, : epg.size], angles[epg])[0] for a in act])
            )
            fc2_act = act[:, :, epg.size : epg.size + fc2.size]
            parts["goal"].append(
                np.stack([goal_phase_strength(a, angles[fc2])[0] for a in fc2_act])
            )
            # Gate sources are visual-projection neurons: graded, never thresholded.
            release = 0.5 * np.tanh(2.0 * act[:, :, epg.size + fc2.size :])
            gate_logit = release @ np.asarray(params.gate_weights)[:, 0] + float(
                params.gate_bias[0]
            )
            parts["gate"].append(0.5 * (1.0 + np.tanh(0.5 * gate_logit)))  # sigmoid
            parts["readout"].append(result.readout.astype(np.float64))
            parts["stored"].append(
                stored_pattern_phase(np.tanh(result.fast), plastic_target, angles)
            )
        out = {k: np.concatenate(v) for k, v in parts.items()}
        out["bump"] = np.radians(out["bump"])
        out["goal"] = np.radians(out["goal"])
        return out

    def bearing_error(readout: NDArray[np.float64]) -> NDArray[np.float64]:
        flat = readout.reshape(-1, 4)
        _, azimuth, elevation = readout_decoding(flat)
        a, e = np.radians(azimuth), np.radians(elevation)
        guess = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=1)
        cos = np.clip((guess * direction.reshape(-1, 3)).sum(1), -1.0, 1.0)
        return np.degrees(np.arccos(cos)).reshape(readout.shape[:2])

    base = run(parameters)
    step = np.zeros_like(base["bump"])
    step[:, 1:] = np.angle(np.exp(1j * np.diff(base["bump"], axis=1)))
    turning = mask & (np.abs(yaw) > 0.5)
    turning[:, 0] = False
    yaw_rad = np.radians(yaw[turning])
    gain = float(np.dot(yaw_rad, step[turning]) / max(np.dot(yaw_rad, yaw_rad), 1e-12))
    gain = gain if gain > 0.05 else 0.05
    error = bearing_error(base["readout"])
    hidden = present & ~visible

    def occluded(readout: NDArray[np.float64]) -> float:
        return float(bearing_error(readout)[hidden].mean())

    hold = goal_hold_metrics(base["goal"], base["bump"], bearing, visible, present, gain)
    gate_corr = float(np.corrcoef(base["gate"][mask], visible[mask].astype(float))[0, 1])
    stored_vs_goal = float(
        np.degrees(np.abs(np.angle(np.exp(1j * (base["stored"] - base["goal"])))))[hidden].mean()
    )
    knockouts: dict[str, object] = {}
    frozen = parameters._replace(plastic_log_rate=jnp.full_like(parameters.plastic_log_rate, -30.0))  # pyright: ignore[reportUnknownMemberType]
    knockouts["freeze_plasticity"] = occluded(run(frozen)["readout"])
    knockouts["erase_at_occlusion"] = occluded(run(parameters, erase_fast=onsets)["readout"])
    shut = parameters._replace(gate_bias=jnp.full_like(parameters.gate_bias, -1e3))  # pyright: ignore[reportUnknownMemberType]
    knockouts["gate_shut"] = occluded(run(shut)["readout"])
    permutation = _rotation_permutation(brain, angles, np.radians(args.rotation_deg) * gain)
    rotated = run(parameters, permute_fast=onsets, permutation=permutation)
    _, base_az, _ = readout_decoding(base["readout"].reshape(-1, 4))
    _, rot_az, _ = readout_decoding(rotated["readout"].reshape(-1, 4))
    shift = np.angle(np.exp(1j * np.radians(rot_az - base_az))).reshape(mask.shape)
    knockouts["rotate_store"] = {
        "requested_world_deg": args.rotation_deg,
        "mean_shift_deg": float(np.degrees(np.angle(np.exp(1j * shift[hidden]).mean()))),
        "occluded_error_deg": occluded(rotated["readout"]),
    }
    report = {
        "format": "fly-brain-goal-store-probe-v1",
        "git_revision": git_revision(),
        "checkpoint": None if args.checkpoint is None else str(args.checkpoint),
        "checkpoint_sha256": None if args.checkpoint is None else file_sha256(args.checkpoint),
        "config": str(args.config),
        "split": args.split,
        "bump_gain": gain,
        "behaviour": {
            "visible_error_deg": float(error[visible].mean()),
            "occluded_error_deg": float(error[hidden].mean()),
            "by_time_since_occlusion": error_by_time_since_occlusion(error, visible, present),
        },
        "mechanism": {
            **hold,
            "gate_visible_correlation": gate_corr,
            "gate_mean_visible": float(base["gate"][visible].mean()),
            "gate_mean_hidden": float(base["gate"][hidden].mean()),
            "stored_pattern_vs_goal_deg": stored_vs_goal,
        },
        "knockouts_occluded_error_deg": knockouts,
        "components": {name: int(c.neuron_ids.size) for name, c in components.items()},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("behaviour", "mechanism", "knockouts_occluded_error_deg")}
        )
    )
    return 0


def _rotation_permutation(
    brain: CompiledBrain, angles: NDArray[np.float64], rotation: float
) -> NDArray[np.int64]:
    """Plastic-edge reordering that rotates each tangential's stored pattern by ``rotation``.

    New edge (s -> t) takes the weight of edge (s -> t*), where t* is s's plastic target whose
    heading is nearest to angle(t) - rotation. Edges without angled targets keep their weight.
    """
    plastic = np.asarray(brain.plastic_edge_indexes)
    sources = np.asarray(brain.source_indexes)[plastic]
    targets = np.asarray(brain.target_indexes)[plastic]
    order = np.arange(plastic.size)
    for source in np.unique(sources):
        own = np.flatnonzero((sources == source) & np.isfinite(angles[targets]))
        if own.size < 2:
            continue
        theta = angles[targets[own]]
        for position, edge in enumerate(own):
            wanted = theta[position] - rotation
            nearest = int(np.argmin(np.abs(np.angle(np.exp(1j * (theta - wanted))))))
            order[edge] = own[nearest]
    return order


GOAL_HOLD_TYPES = (*GOAL_MEMORY_TYPES, *GOAL_TANGENTIAL_TYPES, *FAN_SHAPED_BODY_COLUMN_TYPES)


def _load_goal_fit_config(path: Path) -> tuple[GoalHoldConfig, float | None]:
    raw: Any = json.loads(path.read_text())
    values = dict(cast(dict[str, Any], raw)) if isinstance(raw, dict) else {}
    if values.get("format") != "fly-brain-goal-memory-fit-v1" or "hold" not in values:
        raise ValueError("unsupported goal memory fit config")
    try:
        hold = GoalHoldConfig(**cast(dict[str, Any], values["hold"]))
    except TypeError as error:
        raise ValueError(f"invalid goal memory setting: {error}") from error
    harmonic = values.get("initial_harmonic_eigenvalue")
    return hold, None if harmonic is None else float(harmonic)


def fit_goal_memory_command(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    model_config, _, _ = load_connectome_clip_config(args.config)
    if "goal_memory" not in model_config.components:
        raise ValueError("fit-goal-memory needs a config with the goal_memory component")
    hold_config, harmonic = _load_goal_fit_config(args.fit_config)
    layout = sensor_layout(args.layout_cache)
    graph, _, components, _, compiler = build_connectome(layout, args.connectome_root, model_config)
    brain = compiler.compile()
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    angles = compass_heading_angles(brain, graph, args.connectome_root)
    maximum = brain.parameter_policy.maximum_edge_gain
    if maximum is None:
        raise ValueError("fit-goal-memory needs bounded edge gains")
    start = maximum / (1.0 + np.exp(-np.asarray(brain.initialize_parameters(0).edge_gain)))
    initial = start.astype(np.float64)
    ring_report: dict[str, object] | None = None
    if harmonic is not None:
        ring = ring_attractor_gains(
            brain.source_indexes,
            brain.target_indexes,
            brain.anatomical_weights,
            brain.edge_group_indexes,
            initial,
            np.isin(types, GOAL_HOLD_TYPES),
            angles,
            maximum_gain=maximum,
            point=CompassOperatingPoint(harmonic_eigenvalue=harmonic),
        )
        initial = ring.gains
        ring_report = {
            "harmonic_eigenvalue": ring.harmonic_eigenvalue,
            "other_eigenvalue": ring.other_eigenvalue,
        }
    circuit = extract_subcircuit(brain, types, GOAL_HOLD_TYPES)
    circuit_angles = angles[circuit.neuron_index]
    hold = fit_goal_hold(circuit, circuit_angles, initial[circuit.global_groups], hold_config)
    print(json.dumps({"hold_error_deg": hold.hold_error_deg}), flush=True)
    compass_fit = cast(dict[str, Any], json.loads(args.compass_fit.read_text())["model_overrides"])
    pfl3 = _probe_pfl3(brain, types, angles, initial, compass_fit, hold, args.fit_config)
    print(json.dumps({"pfl3": pfl3}), flush=True)
    write = _fit_goal_write_stage(
        args, model_config, graph, components, brain, types, angles, initial, compass_fit, hold
    )
    print(json.dumps({"write_error_deg": write.write_error_deg}), flush=True)
    output = {
        "format": "fly-brain-goal-memory-v1",
        "git_revision": git_revision(),
        "config": str(args.config),
        "compass_fit": str(args.compass_fit),
        "fit_config": json.loads(args.fit_config.read_text()),
        "initial_ring": ring_report,
        "model_overrides": {
            "goal_operating_point": "fitted",
            "goal_gains": {
                pair: value
                for pair, value in write.gains.items()
                if pair not in compass_fit["compass_gains"]
            },
            "goal_type_bias": {
                name: value
                for name, value in write.type_bias.items()
                if name not in compass_fit["compass_type_bias"]
            },
            "release_thresholds": {
                **compass_fit["release_thresholds"],
                **dict.fromkeys(VECTOR_INPUT_TYPES, write.vector_threshold),
            },
        },
        "write": {
            "write_error_deg": write.write_error_deg,
            "egocentric_scale": write.egocentric_scale,
            "vector_threshold": write.vector_threshold,
            "history": list(write.history),
        },
        "hold": {"hold_error_deg": hold.hold_error_deg, "history": list(hold.history)},
        "pfl3": pfl3,
        "runtime_seconds": time.perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    return 0


def _bump_gain(compass_fit_path: Path) -> float:
    """Degrees of bump rotation per degree of yaw: slope of the constant-turn response."""
    response = cast(dict[str, Any], json.loads(compass_fit_path.read_text())["constant_turn"])
    velocity = cast(dict[str, float], response["velocity_deg_per_frame"])
    rates = np.array([float(rate) for rate in velocity if abs(float(rate)) <= 4.0])
    speeds = np.array([velocity[str(rate)] for rate in rates])
    return float(np.dot(rates, speeds) / np.dot(rates, rates))


def _fit_goal_write_stage(
    args: argparse.Namespace,
    model_config: ConnectomeModelConfig,
    graph: ConnectomeGraph,
    components: dict[str, NetworkComponent],
    brain: CompiledBrain,
    types: NDArray[np.str_],
    angles: NDArray[np.float64],
    start_gains: NDArray[np.float64],
    compass_fit: dict[str, Any],
    hold: GoalFit,
) -> GoalWriteFit:
    """Stage 3 (ADR 0030): fit the PFN -> hDelta -> FC2 write path on recorded clips."""
    settings = cast(dict[str, Any] | None, json.loads(args.fit_config.read_text()).get("write"))
    if settings is None:
        raise ValueError("the goal memory fit config needs a write stage")
    config = GoalWriteConfig(bump_gain=_bump_gain(args.compass_fit), **settings)
    projection = egocentric_projection(
        graph,
        components,
        args.connectome_root,
        replace(model_config, egocentric_input="pfn_vector"),
    )
    if projection is None:
        raise ValueError("the write stage needs PFN offsets")
    member_types = (*COMPASS_TYPES, *GOAL_HOLD_TYPES, *VECTOR_INPUT_TYPES)
    circuit = extract_subcircuit(brain, types, member_types, (*PEN_TYPES, *VECTOR_INPUT_TYPES))
    ids = brain.neuron_ids[circuit.neuron_index]
    offset_by_id = dict(
        zip(projection.target_ids.tolist(), projection.target_offsets.tolist(), strict=True)
    )
    offsets = np.array([offset_by_id.get(int(i), 0.0) for i in ids])
    vector_targets = np.isin(ids, projection.target_ids)
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, ids)]
    pen = np.isin(circuit.cell_types, PEN_TYPES)
    yaw_drive = np.where(pen, np.where(sides == "L", 1.0, -1.0), 0.0) * float(
        compass_fit["self_motion_scale"]
    )
    named = {**cast(dict[str, float], compass_fit["compass_gains"]), **hold.gains}
    initial = np.array(
        [
            named.get(pair, float(start_gains[group]))
            for pair, group in zip(circuit.group_pairs, circuit.global_groups, strict=True)
        ]
    )
    frozen = np.array([pair in compass_fit["compass_gains"] for pair in circuit.group_pairs])
    biases = {**cast(dict[str, float], compass_fit["compass_type_bias"]), **hold.type_bias}
    base_bias = np.array([biases.get(str(name), 0.0) for name in circuit.cell_types])
    thresholds = cast(dict[str, float], compass_fit["release_thresholds"])
    base_threshold = np.array([thresholds.get(str(name), 0.0) for name in circuit.cell_types])
    dataset = CachedClipDataset.load(args.yaw_cache)
    context = dataset.batch("train", include_context=True)
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    direction = context.direction
    present = context.presence > 0.5
    clips: dict[str, NDArray[Any]] = {
        "yaw": context.features[:, :, width + YAW_CONTEXT_INDEX],
        "bearing": np.where(present, np.arctan2(direction[..., 1], direction[..., 0]), 0.0),
        "visible": dataset.interval_mask("train", "visible") & present & context.time_mask,
        "mask": context.time_mask,
    }
    fit = fit_goal_write(
        circuit,
        angles[circuit.neuron_index],
        offsets=offsets,
        vector_targets=vector_targets,
        heading=circuit.cell_types == "EPG",
        goal=np.isin(circuit.cell_types, GOAL_MEMORY_TYPES),
        yaw_drive=yaw_drive,
        initial_gains=initial,
        frozen=frozen,
        base_bias=base_bias,
        base_threshold=base_threshold,
        clips=clips,
        config=config,
    )
    learned = {
        name: base + fit.type_bias.get(name, 0.0)
        for name, base in {**hold.type_bias, **dict.fromkeys(VECTOR_INPUT_TYPES, 0.0)}.items()
    }
    return replace(fit, type_bias={**fit.type_bias, **learned})


def _probe_pfl3(
    brain: CompiledBrain,
    types: NDArray[np.str_],
    angles: NDArray[np.float64],
    start_gains: NDArray[np.float64],
    compass_fit: dict[str, Any],
    hold: GoalFit,
    fit_config_path: Path,
) -> dict[str, float]:
    """Stage 2 (ADR 0030): decode goal - heading from PFL3 with fitted compass and goal."""
    settings = cast(dict[str, Any], json.loads(fit_config_path.read_text()).get("pfl3", {}))
    pfl3_threshold = float(settings.get("threshold", 0.2))
    member_types = (*COMPASS_TYPES, *GOAL_HOLD_TYPES, "PFL3")
    circuit = extract_subcircuit(brain, types, member_types, (*PEN_TYPES, "PFL3"))
    named = {**cast(dict[str, float], compass_fit["compass_gains"]), **hold.gains}
    maximum = circuit.maximum_gain
    effective = np.array(
        [
            named.get(pair, float(start_gains[group]))
            for pair, group in zip(circuit.group_pairs, circuit.global_groups, strict=True)
        ]
    )
    raw = np.log(effective / (maximum - effective))
    biases = {**cast(dict[str, float], compass_fit["compass_type_bias"]), **hold.type_bias}
    bias = np.array([biases.get(str(name), 0.0) for name in circuit.cell_types])
    thresholds = {
        **cast(dict[str, float], compass_fit["release_thresholds"]),
        "PFL3": pfl3_threshold,
    }
    threshold = np.array([thresholds.get(str(name), 0.0) for name in circuit.cell_types])
    result = probe_goal_heading(
        circuit,
        angles[circuit.neuron_index],
        raw,
        bias,
        threshold,
        heading=circuit.cell_types == "EPG",
        goal=np.isin(circuit.cell_types, GOAL_MEMORY_TYPES),
        readout=circuit.cell_types == "PFL3",
        transitions=int(compass_fit["transitions_per_frame"]),
        trials=int(settings.get("trials", 128)),
    )
    return {**result, "pfl3_threshold": pfl3_threshold}


def _load_integrator_fit_config(path: Path) -> tuple[IntegratorFitConfig, float]:
    raw: Any = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("unsupported compass integrator fit config")
    values = dict(cast(dict[str, Any], raw))
    if values.get("format") != "fly-brain-compass-integrator-fit-v1":
        raise ValueError("unsupported compass integrator fit config")
    values.pop("format")
    harmonic = float(values.pop("initial_harmonic_eigenvalue", 1.5))
    stages = tuple(IntegratorStage(**stage) for stage in values.pop("stages"))
    try:
        return IntegratorFitConfig(stages=stages, **values), harmonic
    except TypeError as error:
        raise ValueError(f"invalid compass integrator setting: {error}") from error


def _compass_circuit(
    brain: CompiledBrain, graph: ConnectomeGraph, connectome_root: Path
) -> tuple[CompassCircuit, NDArray[np.int64], NDArray[np.bool_], NDArray[np.str_]]:
    """The compass sub-circuit of a compiled brain, its global group ids, members and types."""
    types, angles = compass_layout(brain, graph, connectome_root)
    members = np.isin(types, COMPASS_TYPES)
    part = extract_subcircuit(brain, types, COMPASS_TYPES, PEN_TYPES)
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, brain.neuron_ids)]
    circuit = CompassCircuit(
        cell_types=part.cell_types,
        angles=angles[part.neuron_index],
        sides=sides[part.neuron_index],
        source=part.source,
        target=part.target,
        weight=part.weight,
        group=part.group,
        group_pairs=part.group_pairs,
        compass_types=COMPASS_TYPES,
        leak=part.leak,
        maximum_gain=part.maximum_gain,
    )
    return circuit, part.global_groups, members, types


def fit_compass_integrator_command(args: argparse.Namespace) -> int:
    """Fit the compass as an angular integrator on recorded yaw (ADR 0028). Without
    ``--initial-checkpoint`` the fit starts from fresh gains, so no earlier (archived) run is
    needed (audit 10); ``--maximum-edge-gain`` raises the gain cap to test whether the fit
    still wants stronger synapses."""
    started = time.perf_counter()
    model_config, _, _ = load_connectome_clip_config(args.config)
    if args.maximum_edge_gain is not None:
        model_config = replace(model_config, maximum_edge_gain=args.maximum_edge_gain)
    fit_config, harmonic = _load_integrator_fit_config(args.fit_config)
    layout = sensor_layout(args.layout_cache)
    graph, _, _, _, compiler = build_connectome(layout, args.connectome_root, model_config)
    brain = compiler.compile()
    circuit, groups, members, _ = _compass_circuit(brain, graph, args.connectome_root)
    values = (
        load_checkpoint(args.initial_checkpoint)[0]
        if args.initial_checkpoint is not None
        else {"edge_gain": np.asarray(brain.initialize_parameters(0).edge_gain)}
    )
    maximum = circuit.maximum_gain
    start = np.minimum(
        np.asarray(
            brain.effective_edge_gain(
                brain.initialize_parameters(0)._replace(edge_gain=np.asarray(values["edge_gain"]))
            ),
            dtype=np.float64,
        ),
        0.95 * maximum,
    )
    _, angles = compass_layout(brain, graph, args.connectome_root)
    ring = ring_attractor_gains(
        brain.source_indexes,
        brain.target_indexes,
        brain.anatomical_weights,
        brain.edge_group_indexes,
        start,
        members,
        angles,
        maximum_gain=maximum,
        point=CompassOperatingPoint(harmonic_eigenvalue=harmonic),
    )
    dataset = CachedClipDataset.load(args.yaw_cache)
    context = dataset.batch("train", include_context=True)
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    yaw = [
        context.features[row, : int(context.time_mask[row].sum()), width + YAW_CONTEXT_INDEX]
        for row in range(context.features.shape[0])
    ]
    fit = fit_compass_integrator(
        circuit,
        ring.gains[groups],
        yaw,
        fit_config,
        progress=lambda record: print(json.dumps(record), flush=True),
    )
    response = constant_turn_response(circuit, fit, fit_config)
    output = {
        "format": "fly-brain-compass-integrator-v1",
        "git_revision": git_revision(),
        "initial_checkpoint": (
            None
            if args.initial_checkpoint is None
            else {
                "path": str(args.initial_checkpoint),
                "sha256": file_sha256(args.initial_checkpoint),
            }
        ),
        "maximum_edge_gain": maximum,
        "gains_at_cap": int(np.sum(np.asarray(list(fit.gains.values())) > 0.975 * maximum)),
        "yaw_cache": str(args.yaw_cache),
        "yaw_cache_source": dataset.metadata.get("source_dataset_id"),
        "fit_config": json.loads(args.fit_config.read_text()),
        "initial_ring": {
            "harmonic_eigenvalue": ring.harmonic_eigenvalue,
            "other_eigenvalue": ring.other_eigenvalue,
        },
        "model_overrides": {
            "compass_operating_point": "fitted",
            "compass_gains": fit.gains,
            "compass_type_bias": fit.type_bias,
            "release_thresholds": fit.release_thresholds,
            "release_threshold_sharpness": fit_config.release_sharpness,
            "self_motion_scale": fit.self_motion_scale,
            "transitions_per_frame": fit_config.transitions_per_frame,
        },
        "constant_turn": response,
        "history": list(fit.history),
        "runtime_seconds": time.perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"constant_turn": response}))
    return 0
