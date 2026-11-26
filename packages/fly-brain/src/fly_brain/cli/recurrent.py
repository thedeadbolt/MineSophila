"""Recurrent (GRU) localisation and action commands."""

import argparse
import json
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import CONTEXT_NAMES
from fly_brain.cli.common import ACTION_NAMES, COMPARED_ACTION_COLUMNS, git_revision
from fly_brain.cli.evaluation import (
    evaluate_actions,
    evaluate_temporal,
    select_temporal_threshold,
    static_temporal_prediction,
    temporal_diagnostics,
)
from fly_brain.datasets import (
    CachedClipDataset,
)
from fly_brain.datasets.clips import load_panorama
from fly_brain.experiments import save_checkpoint
from fly_brain.experiments.runs import finish_run, start_run
from fly_brain.models import (
    ActionPrediction,
    ActionTemporalBatch,
    RecurrentActionModel,
    RecurrentLocalizationModel,
    RecurrentTrainingConfig,
    train_recurrent,
    train_recurrent_actions,
)
from fly_brain.models.cnn_gru import (
    CnnGruActionModel,
    CnnGruConfig,
    PanoramaActionBatch,
    cnn_gru_parameters_to_numpy,
    train_cnn_gru_actions,
)
from fly_brain.models.connectome_clips import (
    action_metrics,
)
from fly_brain.models.temporal import predict_actions


def train_recurrent_command(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    include_context, feature_group, hidden_width, training_config = _load_recurrent_config(
        args.config
    )
    dataset = CachedClipDataset.load(args.cache)
    train = dataset.batch("train", include_context=include_context, feature_group=feature_group)
    validation = dataset.batch(
        "validation", include_context=include_context, feature_group=feature_group
    )
    test = dataset.batch("test", include_context=include_context, feature_group=feature_group)
    model = RecurrentLocalizationModel(train.input_width, hidden_width)
    result = train_recurrent(model, train, training_config)
    validation_prediction, _ = model.run(
        result.parameters, validation.features, validation.time_mask
    )
    threshold = select_temporal_threshold(validation_prediction, validation)
    test_prediction, _ = model.run(result.parameters, test.features, test.time_mask)
    visible = dataset.interval_mask("test", "visible") & test.time_mask
    occluded = dataset.interval_mask("test", "occluded") & test.time_mask & (test.presence > 0.5)
    test_clip_types = sorted(
        {
            value
            for value, split in zip(dataset.clip_types, dataset.splits, strict=True)
            if split == "test"
        }
    )
    static_report: dict[str, object] | None = None
    if feature_group is None:
        static_validation = static_temporal_prediction(validation)
        static_threshold = select_temporal_threshold(static_validation, validation)
        static_test = static_temporal_prediction(test)
        static_report = {
            "validation": evaluate_temporal(static_validation, validation, static_threshold),
            "test": evaluate_temporal(static_test, test, static_threshold),
            "test_visible": evaluate_temporal(static_test, test, static_threshold, visible),
            "test_occluded": evaluate_temporal(static_test, test, static_threshold, occluded),
            "test_by_clip_type": {
                clip_type: evaluate_temporal(
                    static_test,
                    test,
                    static_threshold,
                    dataset.clip_type_mask("test", clip_type),
                )
                for clip_type in test_clip_types
            },
            "temporal_diagnostics": temporal_diagnostics(static_test, test, visible),
            "selected_presence_threshold": static_threshold,
        }
    report: dict[str, object] = {
        "format": "fly-brain-recurrent-report-v1",
        "git_revision": git_revision(),
        "dataset": dataset.metadata,
        "model": {
            "kind": "gru_localisation",
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "include_context": include_context,
            "feature_group": feature_group,
            "parameter_count": sum(int(value.size) for value in result.parameters),
        },
        "training": {
            **asdict(training_config),
            "clips": train.sequences,
            "frames": int(np.count_nonzero(train.time_mask)),
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "selected_presence_threshold": threshold,
        },
        "validation": evaluate_temporal(validation_prediction, validation, threshold),
        "test": evaluate_temporal(test_prediction, test, threshold),
        "test_visible": evaluate_temporal(test_prediction, test, threshold, visible),
        "test_occluded": evaluate_temporal(test_prediction, test, threshold, occluded),
        "test_by_clip_type": {
            clip_type: evaluate_temporal(
                test_prediction,
                test,
                threshold,
                dataset.clip_type_mask("test", clip_type),
            )
            for clip_type in test_clip_types
        },
        "temporal_diagnostics": temporal_diagnostics(test_prediction, test, visible),
        "static_frontend": static_report,
        "runtime": {
            "backend": jax.default_backend(),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _load_recurrent_config(
    path: Path,
) -> tuple[bool, str | None, int, RecurrentTrainingConfig]:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("recurrent experiment config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-recurrent-experiment-v1":
        raise ValueError("unsupported recurrent experiment config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("recurrent experiment config requires model and training objects")
    model_config = cast(dict[str, Any], model_values)
    try:
        include_context = bool(model_config["include_context"])
        raw_feature_group = model_config.get("feature_group")
        feature_group = None if raw_feature_group is None else str(raw_feature_group)
        hidden_width = int(model_config["hidden_width"])
        training = RecurrentTrainingConfig(**cast(dict[str, Any], training_values))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid recurrent experiment setting: {error}") from error
    if hidden_width < 1:
        raise ValueError("recurrent hidden_width must be positive")
    return include_context, feature_group, hidden_width, training


def _run_paths(args: argparse.Namespace, inputs: dict[str, Path]) -> dict[str, Any] | None:
    """With ``--run-dir``: report and checkpoint go there, with the config and a manifest."""
    if args.run_dir is None:
        if args.report is None or args.checkpoint is None:
            raise ValueError("give --report and --checkpoint, or --run-dir")
        return None
    args.report = args.report or args.run_dir / "report.json"
    args.checkpoint = args.checkpoint or args.run_dir / "checkpoint.npz"
    return start_run(args.run_dir, sys.argv, args.config, inputs)


def _finish(
    args: argparse.Namespace, manifest: dict[str, Any] | None, report: dict[str, Any]
) -> int:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("model", "test") if k in report}, indent=2))
    if manifest is not None:
        finish_run(args.run_dir, manifest, exit_code=0)
    return 0


def train_recurrent_actions_command(args: argparse.Namespace) -> int:
    """The GRU action model on any clip cache: on a raw-receptor cache, the receptor GRU
    control (audit 2). Clips are gathered a few at a time, so wide caches fit in memory."""
    started = time.perf_counter()
    config = _load_action_config(args.config)
    include_context, hidden_width, action_scales = (
        config.include_context,
        config.hidden_width,
        config.action_scales,
    )
    training_config, include_hidden = config.training, config.include_hidden
    dataset = CachedClipDataset.load(args.cache)
    dataset.require_observation_alignment()
    if is_shortcut_input(dataset) and not config.shortcut_arm:
        raise ValueError(
            f"this cache's inputs ({input_kind(dataset)}) are a frozen frontend's outputs, "
            'the shortcut the reset removed; set "shortcut_arm": true to train it as that arm'
        )
    manifest = _run_paths(args, {"cache": args.cache})
    columns = context_columns(dataset, include_context)
    train, validation, test = (
        dataset.action_source(
            split,
            context_columns=columns,
            include_hidden=include_hidden,
            pad_to=training_config.truncation_steps,
        )
        for split in ("train", "validation", "test")
    )
    model = RecurrentActionModel(train.input_width, action_scales, hidden_width)
    result = train_recurrent_actions(model, train, training_config)
    validation_prediction, validation_targets = predict_actions(
        model, result.parameters, validation
    )
    test_prediction, test_targets = predict_actions(model, result.parameters, test)
    report: dict[str, object] = {
        "format": "fly-brain-recurrent-action-report-v1",
        "git_revision": git_revision(),
        "dataset": dataset.metadata,
        "model": {
            "kind": "gru_teacher_action_imitation",
            "input_kind": input_kind(dataset),
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "action_scales": action_scales,
            "include_context": include_context,
            "context_columns": [CONTEXT_NAMES[c] for c in columns],
            "shortcut_arm": config.shortcut_arm,
            "parameter_count": sum(int(value.size) for value in result.parameters),
        },
        "training": {
            **asdict(training_config),
            "clips": train.sequences,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": evaluate_actions(validation_prediction, validation_targets),
        "test": evaluate_actions(test_prediction, test_targets),
        "test_actions": _recurrent_action_report(
            dataset, test_targets, test_prediction, include_hidden
        ),
        "runtime": {
            "backend": jax.default_backend(),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    return _finish(args, manifest, report)


def train_cnn_gru_actions_command(args: argparse.Namespace) -> int:
    """The CNN + GRU ceiling (audit 2) on a clip cache built with ``--panorama-factor``."""
    started = time.perf_counter()
    values = cast(dict[str, Any], json.loads(args.config.read_text()))
    if values.get("format") != CNN_GRU_FORMAT:
        raise ValueError("unsupported CNN + GRU action config format")
    model_values = cast(dict[str, Any], values["model"])
    try:
        cnn_config = CnnGruConfig(
            tuple(int(w) for w in model_values.get("widths", (16, 32, 64, 64))),
            int(model_values.get("feature_width", 64)),
            int(model_values.get("hidden_width", 64)),
        )
        action_scales = tuple(float(v) for v in model_values["action_scales"])
        include_context = bool(model_values["include_context"])
        include_hidden = bool(model_values.get("include_hidden", False))
        training_config = RecurrentTrainingConfig(**cast(dict[str, Any], values["training"]))
    except (KeyError, TypeError) as error:
        raise ValueError(f"invalid CNN + GRU setting: {error}") from error
    manifest = _run_paths(args, {"cache": args.cache})
    dataset = CachedClipDataset.load(args.cache)
    dataset.require_observation_alignment()
    frames = load_panorama(args.cache, dataset)
    columns = context_columns(dataset, include_context)

    def batch(split: str) -> PanoramaActionBatch:
        source = dataset.action_source(
            split,
            context_columns=columns or (0,),
            include_sensory=False,
            include_hidden=include_hidden,
            pad_to=training_config.truncation_steps,
        )
        index = source.frame_rows()
        sequence, action, actions = source.targets(index)
        context = source.features(index) if columns else np.zeros((*index.shape, 0), np.float32)
        return PanoramaActionBatch(frames, index, context, sequence, action, actions)

    train, validation, test = batch("train"), batch("validation"), batch("test")
    model = CnnGruActionModel(train.image_shape, len(columns), action_scales, cnn_config)
    result = train_cnn_gru_actions(model, train, training_config)

    def predict(data: PanoramaActionBatch) -> tuple[ActionPrediction, ActionTemporalBatch]:
        parts = [
            model.run(
                result.parameters,
                data.images(np.arange(i, min(i + 16, data.sequences))),
                data.context[i : i + 16],
                data.sequence_mask[i : i + 16],
            ).values
            for i in range(0, data.sequences, 16)
        ]
        targets = ActionTemporalBatch(
            np.zeros((data.sequences, data.sequence_mask.shape[1], 1), np.float32),
            data.sequence_mask,
            data.action_mask,
            data.actions,
        )
        return ActionPrediction(np.concatenate(parts), data.sequence_mask), targets

    validation_prediction, validation_targets = predict(validation)
    test_prediction, test_targets = predict(test)
    panorama = cast(dict[str, Any], dataset.metadata["panorama"])
    report: dict[str, object] = {
        "format": "fly-brain-cnn-gru-action-report-v1",
        "git_revision": git_revision(),
        "dataset": dataset.metadata,
        "model": {
            "kind": "cnn_gru_teacher_action_imitation",
            "input_kind": "panorama_rgb",
            "panorama": panorama,
            **asdict(cnn_config),
            "action_scales": action_scales,
            "include_context": include_context,
            "context_columns": [CONTEXT_NAMES[c] for c in columns],
            "parameter_count": int(sum(np.size(v) for v in jax.tree.leaves(result.parameters))),
        },
        "training": {
            **asdict(training_config),
            "clips": train.sequences,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": evaluate_actions(validation_prediction, validation_targets),
        "test": evaluate_actions(test_prediction, test_targets),
        "test_actions": _recurrent_action_report(
            dataset, test_targets, test_prediction, include_hidden
        ),
        "runtime": {
            "backend": jax.default_backend(),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, cnn_gru_parameters_to_numpy(result.parameters), report
    )
    return _finish(args, manifest, report)


CNN_GRU_FORMAT = "fly-brain-cnn-gru-action-experiment-v1"


def context_columns(dataset: CachedClipDataset, include_context: bool) -> tuple[int, ...]:
    """The motion-context columns an action model reads: all of them or none."""
    return tuple(range(dataset.motion_context.shape[1])) if include_context else ()


def input_kind(dataset: CachedClipDataset) -> str:
    """The cache's sensory feature kind, for every report (audit 3); port caches add the
    frontend they were built through."""
    manifest = dataset.metadata.get("sensory_features")
    if isinstance(manifest, list):
        return "frozen_spatial_coverage_outputs"
    if not isinstance(manifest, dict):
        return "unknown"
    values = cast(dict[str, Any], manifest)
    kind = str(values.get("kind", "unknown"))
    frontend = values.get("frontend")
    if isinstance(frontend, dict):
        kind += f"/{cast(dict[str, Any], frontend).get('kind')}"
    return kind


def is_shortcut_input(dataset: CachedClipDataset) -> bool:
    """Whether a cache's inputs went through the frozen spatial-coverage frontend."""
    return "frozen_spatial_coverage" in input_kind(dataset)


def _recurrent_action_report(
    dataset: CachedClipDataset,
    test: ActionTemporalBatch,
    prediction: ActionPrediction,
    include_hidden: bool,
) -> dict[str, object]:
    """The same imitation scores as the connectome action head, for comparison."""
    visible = dataset.action_visible("test", include_hidden=include_hidden)
    predicted = prediction.values[..., list(COMPARED_ACTION_COLUMNS)]
    names = tuple(ACTION_NAMES[column] for column in COMPARED_ACTION_COLUMNS)
    labelled = test.action_mask & test.sequence_mask

    def score(mask: NDArray[np.bool_]) -> dict[str, object]:
        return action_metrics(
            predicted, test.actions, mask, columns=COMPARED_ACTION_COLUMNS, names=names
        )

    return {
        "trained_on_hidden_frames": include_hidden,
        "all": score(labelled),
        "visible": score(labelled & visible),
        "hidden": score(labelled & ~visible),
    }


@dataclass(frozen=True)
class ActionConfig:
    include_context: bool
    hidden_width: int
    action_scales: tuple[float, ...]
    training: RecurrentTrainingConfig
    include_hidden: bool = False
    # Audit 3: frontend outputs hand a model the answer; they train only as a named arm.
    shortcut_arm: bool = False


def _load_action_config(path: Path) -> ActionConfig:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("recurrent action config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-recurrent-action-experiment-v1":
        raise ValueError("unsupported recurrent action config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("recurrent action config requires model and training objects")
    model_config = cast(dict[str, Any], model_values)
    try:
        config = ActionConfig(
            include_context=bool(model_config["include_context"]),
            hidden_width=int(model_config["hidden_width"]),
            action_scales=tuple(float(value) for value in model_config["action_scales"]),
            training=RecurrentTrainingConfig(**cast(dict[str, Any], training_values)),
            include_hidden=bool(model_config.get("include_hidden", False)),
            shortcut_arm=bool(model_config.get("shortcut_arm", False)),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid recurrent action setting: {error}") from error
    if config.hidden_width < 1 or len(config.action_scales) != 6:
        raise ValueError("action model requires positive hidden width and six action scales")
    return config
