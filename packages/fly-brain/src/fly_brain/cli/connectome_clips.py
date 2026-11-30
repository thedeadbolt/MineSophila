"""Training and knocking out connectome models on clip caches."""

import argparse
import json
import resource
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import TOUCH_CONTEXT_NAMES
from fly_brain.cli.actions import ActionConfig, gain_over, scored, senses_only_baseline
from fly_brain.cli.build import (
    PEN_TYPES,
    SELF_MOTION_PORT,
    TOUCH_PORT,
    apply_calibration,
    build_connectome,
    build_goal_auxiliary,
    clip_action_head,
    clip_clearance_head,
    connectome_clip_batch,
    fitted_compass,
    fitted_goal,
    initial_parameters,
    load_connectome_clip_config,
    ring_compass_operating_point,
    self_motion_neurons,
    stage_of_type,
    touch_neurons,
    transfer_checkpoint,
)
from fly_brain.cli.common import (
    COMPARED_ACTION_COLUMNS,
    file_sha256,
    git_revision,
)
from fly_brain.cli.evaluation import (
    evaluate_temporal,
    select_temporal_threshold,
    split_scenes,
    temporal_diagnostics,
)
from fly_brain.cli.inputs import check_cache_frontend, input_map_sha256, sensor_layout
from fly_brain.connectome import (
    BrainParameters,
    BrainState,
    ConnectomeGraph,
    NetworkComponent,
    ReceptorInputMap,
)
from fly_brain.connectome.calibration import (
    calibration_factors,
    cap_total_scale,
    centring_shifts,
    limit_saturation,
    load_neuron_shift,
    save_neuron_shift,
    scale_type_inputs,
    shift_type_bias,
    stabilise_gains,
    type_moments,
)
from fly_brain.connectome.central_complex import (
    GOAL_MEMORY_TYPES,
)
from fly_brain.contracts import Eye
from fly_brain.datasets import (
    CachedClipDataset,
)
from fly_brain.experiments import load_checkpoint, save_checkpoint
from fly_brain.experiments.runs import finish_run, list_runs, start_run
from fly_brain.eye import fly_lattice
from fly_brain.models import (
    ConnectomeClipModel,
    ConnectomeModelConfig,
    TemporalBatch,
    TemporalPrediction,
    train_connectome_clips,
)
from fly_brain.models.connectome_clips import (
    ClearanceTargets,
    ConnectomeClipTrainingConfig,
    LocalisationTargets,
    clearance_metrics,
    freeze_mask,
    load_partial,
    parameter_split,
    saturation_summary,
    save_partial,
    without_egocentric,
)
from fly_brain.models.temporal import RecurrentTrainingConfig
from fly_brain.tasks.action_eval import summarize_seeds
from fly_brain.tasks.breakdown import by_distance, scene_intervals
from fly_brain.tasks.memory import state_memory
from fly_brain.tasks.perception_score import in_view, score_perception
from fly_brain.tasks.stage_signal import PrincipalProjection, decodability_interval


def train_connectome_clips_command(args: argparse.Namespace) -> int:
    """Train, optionally inside a run folder that records everything needed to reproduce it."""
    if args.run_dir is None:
        if args.report is None or args.checkpoint is None:
            raise ValueError("give --report and --checkpoint, or --run-dir")
        return _train_connectome_clips_into(args)
    args.report = args.report or args.run_dir / "report.json"
    args.checkpoint = args.checkpoint or args.run_dir / "checkpoint.npz"
    inputs = {
        "cache": args.cache,
        **({"layout_cache": args.layout_cache} if args.layout_cache else {}),
        **({"initial_checkpoint": args.initial_checkpoint} if args.initial_checkpoint else {}),
    }
    manifest = start_run(args.run_dir, sys.argv, args.config, inputs)
    code = 1
    try:
        code = _train_connectome_clips_into(args)
    finally:
        finish_run(args.run_dir, manifest, exit_code=code)
    return code


def list_runs_command(args: argparse.Namespace) -> int:
    rows = list_runs(args.root)
    columns = ("name", "started", "git", "occluded_deg", "visible_deg", "presence", "devices")
    print("\t".join(columns))
    for row in rows:
        print(
            "\t".join(
                f"{row[c]:.3f}" if isinstance(row.get(c), float) else str(row.get(c, ""))
                for c in columns
            )
        )
    return 0


def _clearance_targets(dataset: CachedClipDataset, split: str) -> ClearanceTargets:
    nearness, mask = dataset.clearance_targets(split)
    if not mask.any():
        raise ValueError(
            "this cache has no clearance labels; rebuild it from clips recorded with them"
        )
    return ClearanceTargets(nearness, mask)


def _clip_clearance_report(
    model: ConnectomeClipModel,
    parameters: BrainParameters,
    dataset: CachedClipDataset,
    test: TemporalBatch,
    config: ConnectomeModelConfig,
) -> dict[str, object] | None:
    """Clearance readout scores on test, where the cache has clearance labels."""
    head = model.clearance_head
    if head is None:
        return None
    nearness, mask = dataset.clearance_targets("test")
    predicted = model.predict_clearance(parameters, test.features, test.time_mask)
    return {
        "components": list(config.clearance_components),
        "neurons": int(np.asarray(head.indexes).size),
        "weight": head.weight,
        **clearance_metrics(predicted, nearness, mask & test.time_mask),
    }


def _clip_action_report(
    model: ConnectomeClipModel,
    parameters: BrainParameters,
    dataset: CachedClipDataset,
    test: TemporalBatch,
    config: ConnectomeModelConfig,
    split: str = "test",
    bootstrap: int = 1000,
) -> dict[str, object] | None:
    """Teacher-imitation scores from the shared evaluator (audit 9), on the same frames as
    every other model."""
    head = model.action_head
    if head is None:
        return None
    # Forward and turn always; pitch when the model drives it (a level-head model does not:
    # vision-to-steering issue 5).
    columns = tuple(column for column in COMPARED_ACTION_COLUMNS if column in head.columns)
    if not {0, 2} <= set(columns):
        raise ValueError("the shared evaluator needs the forward and turn-rate columns")
    predicted = model.predict_actions(parameters, test.features, test.time_mask)
    full = np.zeros((*predicted.shape[:2], 6), np.float32)
    full[..., list(head.columns)] = predicted
    return {
        "components": list(config.action_components),
        "neurons": int(np.asarray(head.indexes).size),
        "scales": list(head.scales),
        "trained_on_hidden_frames": config.action_include_hidden,
        **scored(dataset, split, full, bootstrap=bootstrap, columns=columns),
    }


def _localisation(
    dataset: CachedClipDataset, config: ConnectomeClipTrainingConfig
) -> LocalisationTargets:
    """The configured localisation targets of the train split (audit 7)."""
    targets = dataset.localisation_targets("train", config.localisation_targets)
    return LocalisationTargets(targets.presence, targets.mask)


def connectome_body_senses(config: ConnectomeModelConfig) -> tuple[str, ...]:
    """The motion-context columns the connectome reads: yaw rate through the PEN port and
    touch through the touch port, when configured."""
    columns: tuple[str, ...] = ()
    if config.self_motion_input == "pen_yaw":
        columns += ("yaw_rate",)
    if config.touch_input == "ascending":
        columns += TOUCH_CONTEXT_NAMES
    return columns


def senses_only_config(
    config: ConnectomeModelConfig, training: ConnectomeClipTrainingConfig
) -> ActionConfig:
    """The connectome's senses-only GRU baseline, trained like the connectome (review fix):
    the same body senses, frames (hidden frames, beliefs, clip-type shares), truncation,
    seed, and as many clip draws."""
    batch = 8
    return ActionConfig(
        hidden_width=64,
        action_scales=(1.0, 1.0, 9.0, 6.0, 1.0, 1.0),
        training=RecurrentTrainingConfig(
            steps=max(1, -(-training.steps * training.batch_size // batch)),
            batch_size=batch,
            truncation_steps=training.truncation_steps,
            seed=training.seed,
        ),
        context_columns=connectome_body_senses(config),
        include_sensory=False,
        include_hidden=config.action_include_hidden,
        action_beliefs=config.action_beliefs,
        clip_type_shares=dict(config.action_clip_type_shares),
        exclude_planned=config.action_exclude_planned,
    )


def training_target_batch(
    batch: TemporalBatch, presence: NDArray[np.float32], mask: NDArray[np.bool_]
) -> TemporalBatch:
    """``batch`` with the localisation targets it was trained on, for scoring only (review
    fix): run the model on ``batch`` itself, which keeps every frame."""
    return TemporalBatch(batch.features, batch.time_mask & mask, presence, batch.direction)


def _senses_only(
    dataset: CachedClipDataset,
    config: ConnectomeModelConfig,
    training: ConnectomeClipTrainingConfig,
    test_actions: dict[str, object] | None,
) -> dict[str, object]:
    """Audit 6: a GRU on the connectome's own body senses with no vision, and the connectome's
    gain over it."""
    if test_actions is None or not connectome_body_senses(config):
        return {"senses_only_baseline": None}
    baseline = senses_only_baseline(dataset, senses_only_config(config, training))
    return {
        "senses_only_baseline": {
            **baseline,
            # The GRU has no stand-still weighting or final-linger guess.
            "not_matched": [
                name
                for name, value in (
                    ("action_still_weight", config.action_still_weight),
                    ("action_mask_final_linger", config.action_mask_final_linger or None),
                )
                if value is not None
            ],
        },
        "gain_over_senses_only": gain_over(
            cast(dict[str, Any], test_actions), cast(dict[str, Any], baseline["test_actions"])
        ),
    }


def _train_connectome_clips_into(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    model_config, transitions, training_config = load_connectome_clip_config(args.config)
    if args.seed is not None:  # audit 9: several seeds per arm
        training_config = replace(training_config, seed=args.seed)
    layout = sensor_layout(args.layout_cache)
    graph, network, components, input_map, compiler = build_connectome(
        layout, args.connectome_root, model_config
    )
    dataset = CachedClipDataset.load(args.cache)
    if model_config.action_components:
        dataset.require_observation_alignment()
    raw_manifest = dataset.metadata.get("sensory_features")
    manifest = cast(dict[str, Any], raw_manifest) if isinstance(raw_manifest, dict) else {}
    if manifest.get("kind") != "connectome_port_values":
        raise ValueError("connectome clip training needs a port-value clip cache")
    if manifest.get("input_map_sha256") != input_map_sha256(input_map):
        raise ValueError("port-value cache was built with a different receptor input map")
    check_cache_frontend(model_config, manifest)
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    if model_config.goal_auxiliary_weight > 0:
        model = replace(
            model,
            goal_auxiliary=build_goal_auxiliary(
                model.brain, graph, args.connectome_root, model_config
            ),
        )
    if model_config.action_components:
        model = replace(
            model, action_head=clip_action_head(model.brain, components, model_config, graph)
        )
    model = replace(
        model, clearance_head=clip_clearance_head(model.brain, components, model_config)
    )
    initial: BrainParameters | None = None
    initial_manifest: dict[str, object] | None = None
    if args.initial_checkpoint is not None:
        values, checkpoint_manifest = load_checkpoint(args.initial_checkpoint)
        checkpoint_connectome = checkpoint_manifest.get("connectome")
        graph_sha = (
            cast(dict[str, Any], checkpoint_connectome).get("graph_sha256")
            if isinstance(checkpoint_connectome, dict)
            else None
        )
        loaded = BrainParameters(**cast(Any, values))
        fresh = model.initialize(training_config.seed)
        transfer: dict[str, object] | None = None
        if graph_sha != graph.graph_sha256:
            if args.initial_checkpoint_config is None:
                raise ValueError(
                    "initial checkpoint graph does not match the compiled graph; pass "
                    "--initial-checkpoint-config to transfer gains by cell-type pair"
                )
            loaded, transfer = transfer_checkpoint(
                loaded, args.initial_checkpoint_config, layout, args.connectome_root, model, graph
            )
        elif loaded.edge_gain.shape != fresh.edge_gain.shape:
            raise ValueError("initial checkpoint gains do not match the parameter policy")
        # Keep the circuit; the readout is re-learned because the readout neurons may differ.
        # Keep the circuit (gains, biases and, when shapes match, the per-type resting
        # potentials, time constants and release thresholds); readouts are re-learned.
        carried = ["edge_gain", "neuron_bias"]
        initial = fresh._replace(edge_gain=loaded.edge_gain, neuron_bias=loaded.neuron_bias)
        for name in ("type_bias", "type_time_constant", "release_threshold"):
            if np.asarray(getattr(loaded, name)).shape == np.asarray(getattr(fresh, name)).shape:
                initial = initial._replace(**{name: getattr(loaded, name)})
                carried.append(name)
        initial_manifest = {
            "path": str(args.initial_checkpoint),
            "sha256": file_sha256(args.initial_checkpoint),
            "reused": carried,
            "transfer": transfer,
        }
    if (
        model_config.type_input_scale
        or model_config.type_pair_scale
        or model_config.type_resting_shift
        or model_config.neuron_resting_shift_file
    ) and args.initial_checkpoint is None:
        # ADR 0037: start from the calibrated gains and resting potentials.
        initial = apply_calibration(
            model.initialize(training_config.seed), model.brain, graph, components, model_config
        )
    operating_point: dict[str, object] | None = None
    if model_config.compass_operating_point == "fitted":
        initial, operating_point = fitted_compass(
            initial if initial is not None else model.initialize(training_config.seed),
            model.brain,
            graph,
            model_config,
        )
    goal_point: dict[str, object] | None = None
    if model_config.goal_operating_point == "fitted":
        initial, goal_point = fitted_goal(
            initial if initial is not None else model.initialize(training_config.seed),
            model.brain,
            graph,
            model_config,
        )
    if model_config.compass_operating_point == "ring_attractor":
        initial, operating_point = ring_compass_operating_point(
            initial if initial is not None else model.initialize(training_config.seed),
            model.brain,
            graph,
            args.connectome_root,
            model_config,
        )
    train = connectome_clip_batch(dataset, "train", model_config, graph, components)
    validation = connectome_clip_batch(dataset, "validation", model_config, graph, components)
    test = connectome_clip_batch(dataset, "test", model_config, graph, components)
    readout_statistics: dict[str, object] = {"mode": model_config.readout_normalization}
    if model_config.readout_normalization == "initial":
        rows = np.random.default_rng(training_config.seed).permutation(train.sequences)[:32]
        model = model.with_readout_normalization(
            initial if initial is not None else model.initialize(training_config.seed),
            train.features[np.sort(rows)],
            train.time_mask[np.sort(rows)],
        )
        assert model.readout_scale is not None
        readout_statistics.update(
            {
                "clips": int(rows.size),
                "scale_min": float(np.min(model.readout_scale)),
                "scale_median": float(np.median(model.readout_scale)),
                "scale_max": float(np.max(model.readout_scale)),
            }
        )
    print(
        f"training connectome on {train.sequences} clips: {model.brain.neuron_ids.size} neurons, "
        f"{transitions} transitions per frame",
        flush=True,
    )
    clip_started = time.perf_counter()

    def progress(step: int, loss: float) -> None:
        elapsed = time.perf_counter() - clip_started
        remaining = elapsed / step * (training_config.steps - step)
        print(
            f"  step {step}/{training_config.steps} loss {loss:.4f} "
            f"({elapsed / step:.1f} s/step, about {remaining / 60:.0f} min left)",
            flush=True,
        )

    train_actions = (
        None
        if model.action_head is None
        else dataset.action_targets(
            "train",
            include_hidden=model_config.action_include_hidden,
            still_weight=model_config.action_still_weight,
            mask_final_linger=model_config.action_mask_final_linger,
            beliefs=model_config.action_beliefs,
            clip_type_shares=model_config.action_clip_type_shares or None,
            exclude_planned=model_config.action_exclude_planned,
        )
    )
    train_clearance = (
        _clearance_targets(dataset, "train")
        if model.clearance_head is not None and model.clearance_head.weight > 0
        else None
    )
    # Resume a crashed run from its last partial checkpoint (written every progress step).
    partial_path = args.checkpoint.with_name("checkpoint-partial.npz")
    first_step = 1
    resumed = load_partial(partial_path)
    if resumed is not None:
        first_step = resumed[0] + 1
        initial = resumed[1]
        print(f"resuming from step {resumed[0]} ({partial_path})", flush=True)
    frozen = None
    if model_config.frozen_components:
        # Staged vision (vision-to-steering issue 4): keep a pretrained stage fixed.
        frozen_neurons = np.zeros(model.brain.neuron_ids.size, dtype=np.bool_)
        for name in model_config.frozen_components:
            frozen_neurons[np.searchsorted(model.brain.neuron_ids, components[name].neuron_ids)] = (
                True
            )
        start = initial if initial is not None else model.initialize(training_config.seed)
        initial = start
        frozen = freeze_mask(model.brain, start, frozen_neurons)
        print(
            f"freezing {int(frozen_neurons.sum())} neurons: {list(model_config.frozen_components)}"
        )
    monitor_log: list[dict[str, object]] = []
    result = train_connectome_clips(
        model,
        train,
        training_config,
        initial,
        progress=progress,
        actions=train_actions,
        clearance=train_clearance,
        localisation=_localisation(dataset, training_config),
        frozen=frozen,
        monitor=_and_save_partial(
            _saturation_monitor(model, train, components, monitor_log), partial_path
        ),
        first_step=min(first_step, training_config.steps),
    )
    parameters = model.fold_readout_normalization(result.parameters)
    model = model.without_normalization()
    # Keep the trained weights even if the evaluation below fails (it ran a 2-hour Check B
    # run out of GPU memory once); the full report overwrites this checkpoint at the end.
    save_checkpoint(
        args.checkpoint,
        parameters._asdict(),
        {"status": "trained; evaluation pending", "git_revision": git_revision()},
    )
    # Release the padded training arrays before evaluating: on level 3 (250k frames) holding
    # them beside the padded validation and test sets thrashed swap until systemd-oomd killed
    # the run (endgame P2, 2026-11-30).
    train_clips, train_frames = train.sequences, int(np.count_nonzero(train.time_mask))
    del train, train_actions, train_clearance
    validation_prediction = model.run(parameters, validation.features, validation.time_mask)
    threshold = select_temporal_threshold(validation_prediction, validation)
    test_prediction = model.run(parameters, test.features, test.time_mask)
    visible = dataset.interval_mask("test", "visible") & test.time_mask
    occluded = dataset.interval_mask("test", "occluded") & test.time_mask & (test.presence > 0.5)
    test_clip_types = sorted(
        {
            value
            for value, split in zip(dataset.clip_types, dataset.splits, strict=True)
            if split == "test"
        }
    )
    description = network.describe()
    test_actions = _clip_action_report(model, parameters, dataset, test, model_config)
    trained_targets = dataset.localisation_targets("test", training_config.localisation_targets)
    report: dict[str, object] = {
        "format": "fly-brain-connectome-clip-report-v1",
        "git_revision": git_revision(),
        # Audit 3: what reached the photoreceptors, stated in every report.
        "input_kind": cast(dict[str, Any], manifest["frontend"])["kind"],
        "dataset": dataset.metadata,
        # Audit 5: parameters inside the connectome and in the learned maps outside it.
        "parameter_split": parameter_split(
            parameters, train_neuron_bias=model.brain.parameter_policy.train_neuron_bias
        ),
        # Audit 4: how ommatidia reach the photoreceptors, and each eye's drive.
        "receptor_map": {
            "method": input_map.method,
            **{k: v for k, v in input_map.details.items() if k != "candidates"},
        },
        "connectome": {
            "release_id": graph.release.release_id,
            "graph_sha256": graph.graph_sha256,
            "components": dict(description.component_sizes),
            **network.component_summary(),
        },
        "model": {
            **asdict(model_config),
            "transitions_per_frame": transitions,
            "compilation": asdict(compiler.plan()),
            "readout_statistics": readout_statistics,
            "initial_checkpoint": initial_manifest,
            "compass_operating_point": operating_point,
            "goal_operating_point": goal_point,
            "self_motion": (
                None
                if model_config.self_motion_input == "none"
                else {
                    "port": SELF_MOTION_PORT,
                    "cell_types": list(PEN_TYPES),
                    "neurons": int(self_motion_neurons(graph).size),
                    "context_feature": "yaw_rate",
                    "scale": model_config.self_motion_scale,
                    "sign": "+1 left, -1 right",
                    "biological_status": "approximation",
                }
            ),
            "touch": (
                None
                if model_config.touch_input == "none"
                else {
                    "port": TOUCH_PORT,
                    "neurons": int(touch_neurons(components).size),
                    "context_features": list(TOUCH_CONTEXT_NAMES),
                    "scale": model_config.touch_scale,
                    "sides": "left touch to L neurons, right to R, front to both",
                    "biological_status": "approximation",
                }
            ),
        },
        "training": {
            **asdict(training_config),
            "clips": train_clips,
            "frames": train_frames,
            "clip_draws": training_config.steps * training_config.batch_size,
            # Audit 8: the labelled frame share of each clip type, and the loss shares used.
            "frame_share_by_clip_type": dataset.clip_type_frame_shares(
                "train", model_config.action_beliefs
            ),
            # Approach issue 4: ticks the teacher planned over its map.
            "planned_share": dataset.planned_share("train"),
            "action_exclude_planned": model_config.action_exclude_planned,
            "action_clip_type_shares": model_config.action_clip_type_shares or None,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "loss_curve": [
                float(np.mean(result.losses[start : start + 50]))
                for start in range(0, len(result.losses), 50)
            ],
            "selected_presence_threshold": threshold,
        },
        "validation": evaluate_temporal(validation_prediction, validation, threshold),
        # Presence and bearing are scored against the truth; with teacher-belief training
        # they are also scored against what the model was trained to report (review fix).
        "localisation_scored_against": "truth",
        "localisation_training_targets": training_config.localisation_targets,
        "test_against_training_targets": evaluate_temporal(
            test_prediction,
            training_target_batch(test, trained_targets.presence, trained_targets.mask),
            threshold,
        ),
        # Endgame E1d: the standard perception metrics, comparable across every model.
        "test_standard": standard_clip_score(dataset, "test", test_prediction, test, threshold),
        "test": evaluate_temporal(test_prediction, test, threshold),
        "test_visible": evaluate_temporal(test_prediction, test, threshold, visible),
        "test_occluded": evaluate_temporal(test_prediction, test, threshold, occluded),
        # Audit 7: by what the teacher knew when it chose the frame's command.
        "test_by_belief": {
            name.removeprefix("belief_"): evaluate_temporal(test_prediction, test, threshold, mask)
            for name, mask in dataset.knowledge_masks("test").items()
            if name.startswith("belief_")
        },
        "test_by_clip_type": {
            clip_type: evaluate_temporal(
                test_prediction, test, threshold, dataset.clip_type_mask("test", clip_type)
            )
            for clip_type in test_clip_types
        },
        # Dataset bias 6 and 12: by the honey's distance, and intervals over scenes.
        "test_by_distance": by_distance(
            test_prediction,
            test,
            threshold,
            lambda low, high: dataset.distance_band_mask("test", low, high),
            visible,
        ),
        "test_scene_intervals": scene_intervals(
            test_prediction, test, threshold, split_scenes(dataset, "test")
        ),
        "temporal_diagnostics": temporal_diagnostics(test_prediction, test, visible),
        # Vision-to-steering issue 6: per-stage level and saturation during training.
        "saturation_monitor": monitor_log,
        "test_actions": test_actions,
        "test_clearance": _clip_clearance_report(model, parameters, dataset, test, model_config),
        "runtime": {
            "backend": jax.default_backend(),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }
    report.update(_senses_only(dataset, model_config, training_config, test_actions))
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        f"test balanced {report['test']}\nvisible {report['test_visible']}\n"
        f"occluded {report['test_occluded']}",
        flush=True,
    )
    return 0


_DEFAULT_KNOCKOUTS: dict[str, tuple[str, ...]] = {
    "PFL3": ("PFL3",),
    "PFL": ("PFL1", "PFL2", "PFL3"),
    "FC2": GOAL_MEMORY_TYPES,
    "EPG": ("EPG",),
    "DNa02": ("DNa02",),
}


def _knockout_groups(values: list[str] | None) -> dict[str, tuple[str, ...]]:
    if not values:
        return dict(_DEFAULT_KNOCKOUTS)
    groups: dict[str, tuple[str, ...]] = {}
    for value in values:
        name, separator, types = value.partition("=")
        cell_types = tuple(item.strip() for item in types.split(",") if item.strip())
        if not separator or not name.strip() or not cell_types:
            raise ValueError(f"--knockout must look like NAME=TYPE[,TYPE...], got {value!r}")
        groups[name.strip()] = cell_types
    return groups


@dataclass(frozen=True)
class _TrainedRun:
    config: ConnectomeModelConfig
    graph: ConnectomeGraph
    components: dict[str, NetworkComponent]
    model: ConnectomeClipModel
    parameters: BrainParameters
    report: dict[str, Any]
    dataset: CachedClipDataset
    input_map: ReceptorInputMap | None = None


def _trained_run(args: argparse.Namespace) -> _TrainedRun:
    """A trained run folder's model and parameters, with its port cache checked against it."""
    model_config, transitions, _ = load_connectome_clip_config(args.run_dir / "config.json")
    layout = sensor_layout(args.layout_cache)
    graph, _, components, input_map, compiler = build_connectome(
        layout, args.connectome_root, model_config
    )
    brain = compiler.compile()
    model = ConnectomeClipModel(brain, transitions, readout_signal=model_config.readout_signal)
    if model_config.action_components:
        model = replace(model, action_head=clip_action_head(brain, components, model_config, graph))
    model = replace(model, clearance_head=clip_clearance_head(brain, components, model_config))
    values, _ = load_checkpoint(args.run_dir / "checkpoint.npz")
    trained = cast(dict[str, Any], json.loads((args.run_dir / "report.json").read_text()))
    dataset = CachedClipDataset.load(args.cache)
    if model_config.action_components:
        dataset.require_observation_alignment()
    check_cache_frontend(model_config, cast(dict[str, Any], dataset.metadata["sensory_features"]))
    return _TrainedRun(
        model_config,
        graph,
        components,
        model,
        BrainParameters(**cast(Any, values)),
        trained,
        dataset,
        input_map,
    )


def mirrored_sites() -> NDArray[np.int64]:
    """For each ommatidium, its mirror image in the other eye: the other eye's ommatidium at
    (-azimuth, elevation). fly-vision builds the left eye as the right one mirrored."""
    lattice = fly_lattice()
    mirror = np.zeros(lattice.eye.size, dtype=np.int64)
    for eye, other in (("L", "R"), ("R", "L")):
        here, there = np.flatnonzero(lattice.eye == eye), np.flatnonzero(lattice.eye == other)
        flipped = lattice.direction_deg[here] * np.array([-1.0, 1.0])
        distance = np.linalg.norm(
            flipped[:, None, :] - lattice.direction_deg[there][None, :, :], axis=2
        )
        mirror[here] = there[np.argmin(distance, axis=1)]
    return mirror


def probe_turn_bias_command(args: argparse.Namespace) -> int:
    """Audit 4: a trained brain's turn for left-right symmetric stimuli (each left ommatidium
    sees what its mirror-image right ommatidium sees), where an unbiased brain turns 0. Uneven
    input to the two eyes (MaleCNS v1.0 has half as many left R1-R6) can bias it."""
    run = _trained_run(args)
    head = run.model.action_head
    if head is None or 2 not in head.columns:
        raise ValueError("the turn-bias probe needs a run with a turn-rate action column")
    layout = sensor_layout(args.layout_cache)
    _, _, _, input_map, _ = build_connectome(layout, args.connectome_root, run.config)
    mirror = mirrored_sites()
    rng = np.random.default_rng(args.seed)
    right = np.asarray([eye == Eye.RIGHT for eye in layout.eyes], dtype=np.bool_)
    turns: list[float] = []
    for _ in range(args.stimuli):
        values = rng.uniform(0.0, 1.0, (layout.site_count, len(layout.channel_names)))
        values[~right] = values[mirror[~right]]
        ports = input_map.transform(values.astype(np.float32)[None])[0]
        width = run.model.brain.input_width - ports.size
        frame = np.concatenate([ports, np.zeros(width, np.float32)])
        features = np.tile(frame, (1, args.frames, 1)).astype(np.float32)
        actions = run.model.predict_actions(
            run.parameters, features, np.ones((1, args.frames), np.bool_)
        )
        turns.append(float(actions[0, -args.frames // 2 :, head.columns.index(2)].mean()))
    report = {
        "format": "fly-brain-turn-bias-report-v1",
        "git_revision": git_revision(),
        "run_dir": str(args.run_dir),
        "receptor_map": {
            "method": input_map.method,
            **{k: v for k, v in input_map.details.items() if k == "drive"},
        },
        "stimuli": args.stimuli,
        "frames": args.frames,
        "turn_rate_deg_per_tick": {
            "mean": float(np.mean(turns)),
            "std": float(np.std(turns)),
            "per_stimulus": turns,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"mean_turn_rate_deg_per_tick": float(np.mean(turns))}))
    return 0


def _and_save_partial(
    monitor: Callable[[int, BrainParameters], None], path: Path
) -> Callable[[int, BrainParameters], None]:
    """``monitor``, then a partial checkpoint (``save_partial``) at the same step."""

    def both(step: int, parameters: BrainParameters) -> None:
        monitor(step, parameters)
        save_partial(path, step, parameters)

    return both


def _saturation_monitor(
    model: ConnectomeClipModel,
    batch: TemporalBatch,
    components: Mapping[str, NetworkComponent],
    log: list[dict[str, object]],
    *,
    clips: int = 2,
    frames: int = 64,
) -> Callable[[int, BrainParameters], None]:
    """Vision-to-steering issue 6: at every progress step, the per-stage mean |state| and
    saturated share on ``clips`` fixed training clips (``frames`` frames each), printed and
    appended to ``log``. A stage more than half saturated is flagged: run 1's PFNs went from
    0.08 to 8.1 and were found only after the 2.5-hour run."""
    brain = model.brain
    stages = {
        name: np.searchsorted(brain.neuron_ids, component.neuron_ids)
        for name, component in components.items()
    }
    every = np.arange(brain.neuron_ids.size)
    width = min(frames, batch.time_mask.shape[1])
    rows = np.arange(min(clips, batch.sequences))

    def monitor(step: int, parameters: BrainParameters) -> None:
        mask = batch.time_mask[rows, :width]
        activity = model.activity(parameters, batch.features[rows, :width], mask, every)
        summary = saturation_summary(np.asarray(activity)[mask], stages)
        log.append({"step": step, "stages": summary})
        flagged = [name for name, values in summary.items() if values["saturated"] > 0.5]
        line = "  ".join(
            f"{name} {values['mean_abs']:.2f}/{values['saturated']:.0%}"
            for name, values in summary.items()
        )
        print(f"  monitor step {step} (mean |state| / saturated): {line}", flush=True)
        if flagged:
            print(f"  WARNING: more than half saturated at step {step}: {flagged}", flush=True)

    return monitor


def calibrate_dynamics_command(args: argparse.Namespace) -> int:
    """ADR 0037: per-type starting points on real port values, before training, set like
    layer-sequential unit-variance initialisation (and batch normalisation at the start):
    - the centre: each type's resting potential moves its mean state to its release
      threshold (gated types) or to rest (graded types);
    - the spread: each type's input scale brings the frame-to-frame standard deviation of its
      state, the part that can carry a signal, to ``--target``.
    Types fed only by the clamped photoreceptor ports, and types whose inputs the compass fit
    sets, are left as they are."""
    model_config, transitions, _ = load_connectome_clip_config(args.config)
    layout = sensor_layout(args.layout_cache)
    graph, _, components, _, compiler = build_connectome(layout, args.connectome_root, model_config)
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    brain = model.brain
    if not model_config.type_parameters:
        raise ValueError("calibrate-dynamics needs type_parameters (a resting potential per type)")
    types = graph.neurons.cell_types[np.searchsorted(graph.neurons.neuron_ids, brain.neuron_ids)]
    clamped = np.zeros(brain.neuron_ids.size, dtype=np.bool_)
    for targets in brain.port_target_indexes:
        clamped[np.asarray(targets)] = True
    fitted = {key.split(">")[1] for key in model_config.compass_gains}
    adjustable = sorted({str(t) for t in np.unique(types[~clamped])} - fitted - {""})
    parameters = initial_parameters(brain, graph, model_config, components)
    scales = dict(model_config.type_input_scale)
    shifts = dict(model_config.type_resting_shift)
    neuron_shift = np.zeros(brain.neuron_ids.size)
    pair_scales = dict(model_config.type_pair_scale)
    stages_of = stage_of_type(graph, components)
    dataset = CachedClipDataset.load(args.cache)
    check_cache_frontend(model_config, cast(dict[str, Any], dataset.metadata["sensory_features"]))
    batch = connectome_clip_batch(dataset, args.split, model_config, graph, components)
    rows = np.sort(np.random.default_rng(0).permutation(batch.sequences)[: args.clips])
    every = np.arange(brain.neuron_ids.size)
    index_of = {name: np.flatnonzero(types == name) for name in adjustable}
    stage_index = {
        name: np.searchsorted(brain.neuron_ids, c.neuron_ids) for name, c in components.items()
    }
    target = float(args.target)
    history: list[dict[str, Any]] = []
    for step in range(args.passes + 1):
        # The centre each type is moved to: its mean release threshold, or rest.
        gate = (
            np.zeros(brain.neuron_ids.size, dtype=np.bool_)
            if brain.release_gate is None
            else np.asarray(brain.release_gate)
        )
        thresholds = (
            np.zeros(brain.neuron_ids.size)
            if brain.release_threshold is None
            else np.asarray(brain._threshold(parameters), dtype=np.float64)  # pyright: ignore[reportPrivateUsage]
        )
        state_sum = np.zeros(brain.neuron_ids.size)
        state_squares = np.zeros(brain.neuron_ids.size)
        release_sum = np.zeros(brain.neuron_ids.size)
        silent = np.zeros(brain.neuron_ids.size)
        saturated = np.zeros(brain.neuron_ids.size)
        frames = 0
        for start in range(0, rows.size, 4):
            chosen = rows[start : start + 4]
            activity = model.activity(
                parameters, batch.features[chosen], batch.time_mask[chosen], every
            )
            mask = batch.time_mask[chosen]
            state = jnp.asarray(activity)  # pyright: ignore[reportUnknownMemberType]
            released = np.asarray(brain.release(state, parameters), dtype=np.float64)[mask]
            # Release's slope: flat where a neuron is below threshold or saturated.
            slope = (
                np.asarray(brain.release(state + 1e-3, parameters), dtype=np.float64)[mask]
                - np.asarray(brain.release(state - 1e-3, parameters), dtype=np.float64)[mask]
            ) / 2e-3
            values = np.asarray(activity, dtype=np.float64)[mask]
            state_sum += values.sum(axis=0)
            state_squares += (values**2).sum(axis=0)
            release_sum += np.abs(released).sum(axis=0)
            flat = slope < 0.2
            silent += (flat & (np.abs(released) <= 0.05)).sum(axis=0)
            saturated += (flat & (np.abs(released) > 0.05)).sum(axis=0)
            frames += int(mask.sum())
        moments = type_moments(state_sum, state_squares, frames, index_of)
        stage_moments = type_moments(state_sum, state_squares, frames, stage_index)
        release_level = release_sum / max(frames, 1)
        spreads = np.array([moment[1] for moment in moments.values()], dtype=np.float64)
        history.append(
            {
                "pass": step,
                "type_state_std_median": float(np.median(spreads)),
                "types_below_tenth_of_target": int(np.sum(spreads < 0.1 * target)),
                "stages": {
                    name: {
                        "release_mean_abs": float(release_level[index].mean()),
                        "state_mean": stage_moments[name][0],
                        "state_std": stage_moments[name][1],
                        "flat_below_fraction": float(silent[index].mean() / max(frames, 1)),
                        "flat_saturated_fraction": float(saturated[index].mean() / max(frames, 1)),
                    }
                    for name, index in stage_index.items()
                },
            }
        )
        print(
            json.dumps(
                {
                    "pass": step,
                    "std": {k: round(v["state_std"], 4) for k, v in history[-1]["stages"].items()},
                }
            )
        )
        if step == args.passes:
            break
        # Damped steps: recurrent circuits (ring, goal) overshoot under full corrections,
        # so the exponent, the bounds and the centring shrink with every pass.
        shrink = 1.0 + step
        high = 1.0 + 3.0 / shrink
        factors = calibration_factors(
            {name: moment[1] for name, moment in moments.items()},
            target=target,
            exponent=args.exponent / shrink**0.5,
            bounds=(1.0 / high, high),
            floor=1e-3,
        )
        type_saturated = {
            name: float(saturated[index].mean() / max(frames, 1))
            for name, index in index_of.items()
        }
        factors = limit_saturation(factors, type_saturated, maximum=args.max_saturated)
        factors = cap_total_scale(factors, scales, maximum=args.max_scale)
        neuron_centre = np.where(gate, thresholds, 0.0)
        centring, remainder = centring_shifts(
            state_sum / max(frames, 1), neuron_centre, index_of, damping=0.5 / shrink**0.5
        )
        parameters = scale_type_inputs(parameters, brain, types, factors, stages_of)
        parameters = shift_type_bias(parameters, brain, types, centring)
        parameters = parameters._replace(
            neuron_bias=parameters.neuron_bias + jnp.asarray(remainder, dtype=jnp.float32)  # pyright: ignore[reportUnknownMemberType]
        )
        neuron_shift += remainder
        for name, factor in factors.items():
            scales[name] = scales.get(name, 1.0) * factor
        for name, shift in centring.items():
            shifts[name] = shifts.get(name, 0.0) + shift
    report = {
        "format": "fly-brain-dynamics-calibration-v2",
        "git_revision": git_revision(),
        "config": str(args.config),
        "cache": str(args.cache),
        "target_state_std": target,
        "max_saturated": args.max_saturated,
        "max_scale": args.max_scale,
        "passes": args.passes,
        "excluded_fitted_types": sorted(fitted),
        "type_input_scale": dict(sorted(scales.items())),
        "type_resting_shift": dict(sorted(shifts.items())),
        "max_radius": args.max_radius,
        "history": history,
    }
    # Last, once the activity is set: keep the linearised network stable for training.
    parameters, factors_by_pair, stability = _stabilise(
        model, parameters, batch, rows, types, fitted, args.max_radius
    )
    for key, factor in factors_by_pair.items():
        pair_scales[key] = pair_scales.get(key, 1.0) * factor
    report["stability"] = stability
    report["type_pair_scale"] = dict(sorted(pair_scales.items()))
    rest_path = args.out.with_suffix(".neuron-rest.npz")
    if model_config.neuron_resting_shift_file is not None:
        # Calibrating from a calibrated config: keep the earlier per-neuron shifts.
        earlier = load_neuron_shift(
            Path(model_config.neuron_resting_shift_file),
            brain,
            parameters._replace(neuron_bias=jnp.zeros(brain.neuron_ids.size)),  # pyright: ignore[reportUnknownMemberType]
        )
        neuron_shift += np.asarray(earlier.neuron_bias, dtype=np.float64)
    save_neuron_shift(rest_path, brain.neuron_ids, neuron_shift)
    report["neuron_resting_shift_file"] = str(rest_path)
    report["neuron_resting_shift_abs_mean"] = float(np.abs(neuron_shift).mean())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.write_config is not None:
        values_json = cast(dict[str, Any], json.loads(args.config.read_text()))
        values_json["model"]["type_input_scale"] = dict(sorted(scales.items()))
        values_json["model"]["type_resting_shift"] = dict(sorted(shifts.items()))
        values_json["model"]["type_pair_scale"] = dict(sorted(pair_scales.items()))
        values_json["model"]["neuron_resting_shift_file"] = str(rest_path.resolve())
        values_json.setdefault("provenance", {})["calibration"] = str(args.out)
        args.write_config.write_text(json.dumps(values_json, indent=2) + "\n")
    return 0


def _stabilise(
    model: ConnectomeClipModel,
    parameters: BrainParameters,
    batch: TemporalBatch,
    rows: NDArray[np.integer],
    types: NDArray[np.str_],
    fitted: set[str],
    max_radius: float,
    *,
    clips: int = 8,
    frames: tuple[int, ...] = (32, 64, 128),
) -> tuple[BrainParameters, dict[str, float], dict[str, Any]]:
    """Keep the linearised network stable (ADR 0037) at the operating states of a few real
    clips, at several ``frames``: ``stabilise_gains`` lowers the gains that drive the leading
    eigenvalue of one transition's Jacobian to ``max_radius`` at all of them (the radius
    depends strongly on the state: 0.27 on one clip, 1.14 on another). Returns the parameters, the
    resulting factor per ``SOURCE>TARGET`` pair, and the log."""
    brain = model.brain
    if brain.parameter_policy.gain_parameterization != "log":
        raise ValueError("stabilisation records pair factors for log gains only")
    every = np.arange(brain.neuron_ids.size)
    points: list[tuple[BrainState, jax.Array]] = []
    for row in rows[:clips]:
        length = int(batch.time_mask[row].sum())
        values = batch.features[row : row + 1, :length]
        states = model.activity(parameters, values, batch.time_mask[row : row + 1, :length], every)
        for frame in sorted({min(f, length) for f in frames}):
            state = brain.initialize_state(1)._replace(
                activity=jnp.asarray(states[:, frame - 1])  # pyright: ignore[reportUnknownMemberType]
            )
            points.append((state, jnp.asarray(values[:, frame - 1])))  # pyright: ignore[reportUnknownMemberType]
    groups = np.asarray(brain.edge_group_indexes)
    first = np.full(int(groups.max()) + 1, -1)
    first[groups[::-1]] = np.arange(groups.size)[::-1]
    source = types[np.asarray(brain.source_indexes)[first]]
    target = types[np.asarray(brain.target_indexes)[first]]
    frozen = np.isin(target, list(fitted))
    stable, log = stabilise_gains(brain, parameters, points, frozen, target=max_radius)
    change = np.asarray(stable.edge_gain, np.float64) - np.asarray(parameters.edge_gain, np.float64)
    factors = {f"{source[g]}>{target[g]}": float(np.exp(change[g])) for g in np.flatnonzero(change)}
    return (
        stable,
        factors,
        {"rounds": log, "final_radius": log[-1]["radius"], "pairs": len(factors)},
    )


def probe_stage_signal_command(args: argparse.Namespace) -> int:
    """Approach issue 7: how much of the honey's signal reaches each component, comparing
    frames with the honey visible and without. Without ``--run-dir`` the config's model is
    used untrained, with its fitted compass."""
    model_config, transitions, _ = load_connectome_clip_config(args.config)
    layout = sensor_layout(args.layout_cache)
    graph, _, components, _, compiler = build_connectome(layout, args.connectome_root, model_config)
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    if args.run_dir is not None:
        values, _ = load_checkpoint(args.run_dir / "checkpoint.npz")
        parameters = BrainParameters(**cast(Any, values))
    else:
        parameters = initial_parameters(model.brain, graph, model_config, components)
        parameters = model.with_action_parameters(parameters, 0)
    dataset = CachedClipDataset.load(args.cache)
    check_cache_frontend(model_config, cast(dict[str, Any], dataset.metadata["sensory_features"]))
    batch = connectome_clip_batch(dataset, args.split, model_config, graph, components)
    visible = dataset.interval_mask(args.split, "visible")
    rows = np.random.default_rng(0).permutation(batch.sequences)[: args.clips]
    stages = {
        name: np.searchsorted(model.brain.neuron_ids, component.neuron_ids)
        for name, component in components.items()
    }
    watched = np.unique(np.concatenate(list(stages.values())))
    local = {name: np.searchsorted(watched, indexes) for name, indexes in stages.items()}
    # Vision-to-steering issue 7: each stage's top principal components (fitted on the first
    # chunk of clips, the same count for every stage), not a fixed random projection.
    projections: dict[str, PrincipalProjection] = {}
    features: dict[str, list[NDArray[np.float64]]] = {name: [] for name in local}
    labels: list[NDArray[np.bool_]] = []
    sides: list[NDArray[np.bool_]] = []
    clip_rows: list[NDArray[np.int64]] = []
    totals = {name: [0.0, 0] for name in local}
    fit_clips = max(8, args.clips // 4)
    chunks = [np.sort(rows[start : start + 4]) for start in range(0, rows.size, 4)]
    pending: list[NDArray[np.float64]] = []
    for number, chosen in enumerate(chunks):
        activity = model.activity(
            parameters, batch.features[chosen], batch.time_mask[chosen], watched
        )
        mask = batch.time_mask[chosen]
        frames = np.asarray(activity, dtype=np.float64)[mask]
        labels.append(visible[chosen][mask])
        sides.append(batch.direction[chosen][mask][:, 1] > 0)  # honey to the right
        clip_rows.append(np.broadcast_to(chosen[:, None], mask.shape)[mask])
        for name, indexes in local.items():
            part = frames[:, indexes]
            totals[name][0] += float(np.abs(part).sum())
            totals[name][1] += part.size
        if not projections:
            pending.append(frames)
            if (number + 1) * 4 < fit_clips and number + 1 < len(chunks):
                continue
            fitted = np.concatenate(pending)
            projections = {
                name: PrincipalProjection.fit(fitted[:, indexes], components=args.components)
                for name, indexes in local.items()
            }
            for held in pending:
                for name, indexes in local.items():
                    features[name].append(projections[name].apply(held[:, indexes]))
            pending = []
            continue
        for name, indexes in local.items():
            features[name].append(projections[name].apply(frames[:, indexes]))
    truth = np.concatenate(labels)
    right = np.concatenate(sides)
    clips = np.concatenate(clip_rows)
    stage_report: dict[str, dict[str, Any]] = {}
    for name in local:
        values = np.concatenate(features[name])
        presence = decodability_interval(values, truth, clips, bootstrap=args.bootstrap)
        # On visible frames: is the honey left or right? The scene cannot tell, so this is
        # honey-specific (stages fed yaw, the compass and after, also see the turn).
        side = decodability_interval(
            values[truth], right[truth], clips[truth], bootstrap=args.bootstrap
        )
        stage_report[name] = {
            "neurons": int(local[name].size),
            "components": int(projections[name].basis.shape[1]),
            "mean_abs": totals[name][0] / max(totals[name][1], 1),
            "presence_auc": presence[0],
            "presence_auc_interval": [presence[1], presence[2]],
            "side_auc": side[0],
            "side_auc_interval": [side[1], side[2]],
        }
    report = {
        "format": "fly-brain-stage-signal-v3",
        "git_revision": git_revision(),
        "config": str(args.config),
        "run_dir": None if args.run_dir is None else str(args.run_dir),
        "split": args.split,
        "clips": int(rows.size),
        "frames": int(truth.size),
        "visible_fraction": float(truth.mean()),
        "projection": f"top {args.components} principal components per stage, fitted on "
        f"{min(fit_clips, rows.size)} clips",
        "stages": stage_report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    stage_rows = cast(dict[str, dict[str, Any]], report["stages"])
    for name, row in stage_rows.items():
        print(
            f"{name:24s} {row['neurons']:6d} neurons  mean |a| {row['mean_abs']:.4f}  "
            f"presence {row['presence_auc']:.3f} [{row['presence_auc_interval'][0]:.2f}, "
            f"{row['presence_auc_interval'][1]:.2f}]  side {row['side_auc']:.3f} "
            f"[{row['side_auc_interval'][0]:.2f}, {row['side_auc_interval'][1]:.2f}]"
        )
    return 0


def summarize_seeds_command(args: argparse.Namespace) -> int:
    """Audit 9: an arm's test imitation scores over its seeds (at least three), with spread."""
    reports = [
        cast(dict[str, Any], json.loads((run / "report.json").read_text())) for run in args.runs
    ]
    summary = {
        "format": "fly-brain-seed-summary-v1",
        "runs": [str(run) for run in args.runs],
        "seeds": [report.get("training", {}).get("seed") for report in reports],
        "metrics": summarize_seeds(reports),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    metrics = cast(dict[str, dict[str, float]], summary["metrics"])
    for key in ("all.mean_absolute_error.turn_rate", "all.turn_direction_agreement"):
        if key in metrics:
            print(f"{key}: {metrics[key]['mean']:.4f} ± {metrics[key]['std']:.4f}")
    return 0


def probe_state_memory_command(args: argparse.Namespace) -> int:
    """Audit 8: how long a trained brain's state carries history (``tasks.memory``), to choose
    the truncation length. Gradient-free: each clip is run whole and from each start at rest."""
    run = _trained_run(args)
    batch = connectome_clip_batch(run.dataset, args.split, run.config, run.graph, run.components)

    def outputs(features: NDArray[np.float32], mask: NDArray[np.bool_]) -> NDArray[np.float32]:
        prediction = run.model.run(run.parameters, features, mask)
        parts = [prediction.presence_probability[..., None], prediction.direction]
        if run.model.action_head is not None:
            parts.append(run.model.predict_actions(run.parameters, features, mask))
        return np.concatenate(parts, axis=2)

    report = {
        "format": "fly-brain-state-memory-report-v1",
        "git_revision": git_revision(),
        "run_dir": str(args.run_dir),
        "cache": str(args.cache),
        "split": args.split,
        "outputs": "presence, direction (3), actions in teacher units",
        "training_truncation_steps": run.report["training"].get("truncation_steps"),
        **state_memory(
            outputs, batch.features, batch.time_mask, starts=tuple(args.starts), lags=args.lags
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    starts = cast(dict[str, dict[str, Any]], report["starts"])
    print(json.dumps({start: value["horizon"] for start, value in starts.items()}))
    return 0


def standard_clip_score(
    dataset: CachedClipDataset,
    split: str,
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    threshold: float,
) -> dict[str, Any]:
    """The standard perception metrics (endgame E1d, ``tasks.perception_score``) of a clip
    model's presence and direction readout on ``split``: at 0.5, and at the model's selected
    threshold beside it. Frames are lined up through the padding by frame index."""
    index = np.asarray(dataset.padded_frame_index(split))
    mask = np.asarray(batch.time_mask, np.bool_) & (index >= 0)
    frames = index[mask]
    offsets = np.asarray(dataset.offsets, dtype=np.int64)
    scenes = np.asarray(dataset.scene_ids)[np.searchsorted(offsets, frames, side="right") - 1]
    inputs = (
        np.asarray(prediction.presence_probability)[mask],
        np.asarray(prediction.direction)[mask],
        np.asarray(dataset.direction, np.float64)[frames],
        in_view(
            np.asarray(dataset.visible, np.bool_)[frames],
            np.asarray(dataset.visible_degrees, np.float64)[frames],
        ),
        np.asarray(dataset.distance, np.float64)[frames],
    )
    return {
        "at_0.5": score_perception(*inputs, threshold=0.5, scene_ids=scenes),
        "at_selected_threshold": score_perception(*inputs, threshold=threshold, scene_ids=scenes),
        "selected_threshold": float(threshold),
    }


def knockout_actions_command(args: argparse.Namespace) -> int:
    """Evaluation-time knockouts: silence cell types in a trained model, score the damage."""
    run = _trained_run(args)
    model_config, graph, components = run.config, run.graph, run.components
    model, parameters, trained, dataset = run.model, run.parameters, run.report, run.dataset
    brain = model.brain
    threshold = float(trained["training"]["selected_presence_threshold"])
    test = connectome_clip_batch(dataset, "test", model_config, graph, components)
    visible = dataset.interval_mask("test", "visible") & test.time_mask
    occluded = dataset.interval_mask("test", "occluded") & test.time_mask & (test.presence > 0.5)
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]

    def score(
        candidate: ConnectomeClipModel, weights: BrainParameters = parameters
    ) -> dict[str, object]:
        prediction = candidate.run(weights, test.features, test.time_mask)
        return {
            "test": evaluate_temporal(prediction, test, threshold),
            "test_visible": evaluate_temporal(prediction, test, threshold, visible),
            "test_occluded": evaluate_temporal(prediction, test, threshold, occluded),
            "test_actions": _clip_action_report(candidate, weights, dataset, test, model_config),
            "test_clearance": _clip_clearance_report(
                candidate, weights, dataset, test, model_config
            ),
        }

    results: dict[str, object] = {"intact": score(model)}
    if np.size(parameters.egocentric_weights):
        # Audit 5: the learned egocentric projection, outside the connectome, knocked out.
        print("egocentric_projection: zeroing the learned PFN vector readout", flush=True)
        results["egocentric_projection"] = score(model, without_egocentric(parameters))
    silenced: dict[str, object] = {}
    for name, cell_types in _knockout_groups(args.knockout).items():
        indexes = np.flatnonzero(np.isin(types, cell_types))
        silenced[name] = {"cell_types": list(cell_types), "neurons": int(indexes.size)}
        if indexes.size == 0:
            print(f"{name}: no compiled neurons of {cell_types}; skipped", flush=True)
            continue
        print(f"{name}: silencing {indexes.size} neurons", flush=True)
        results[name] = score(replace(model, brain=brain.with_silenced(indexes)))
    report = {
        "format": "fly-brain-knockout-report-v1",
        "git_revision": git_revision(),
        "run_dir": str(args.run_dir),
        "checkpoint_sha256": file_sha256(args.run_dir / "checkpoint.npz"),
        "presence_threshold": threshold,
        "knockouts": silenced,
        "results": results,
    }
    out = args.report or args.run_dir / "knockouts.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(_knockout_summary(results), indent=2), flush=True)
    return 0


def _knockout_summary(results: dict[str, object]) -> dict[str, dict[str, float | None]]:
    summary: dict[str, dict[str, float | None]] = {}
    for name, raw in results.items():
        result = cast(dict[str, Any], raw)
        occluded = cast(dict[str, Any], result["test_occluded"] or {})
        visible = cast(dict[str, Any], result["test_visible"] or {})
        row: dict[str, float | None] = {
            "occluded_deg": occluded.get("mean_bearing_error_deg"),
            "visible_deg": visible.get("mean_bearing_error_deg"),
        }
        actions = cast(dict[str, Any] | None, result["test_actions"])
        if actions is not None:
            for part in ("visible", "hidden"):
                scores = cast(dict[str, Any], actions.get(part) or {})
                errors = cast(dict[str, Any], scores.get("mean_absolute_error") or {})
                row[f"{part}_turn_agreement"] = scores.get("turn_direction_agreement")
                row[f"{part}_turn_mae"] = errors.get("turn_rate")
        summary[name] = row
    return summary
