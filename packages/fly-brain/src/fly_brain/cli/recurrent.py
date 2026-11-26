"""Recurrent (GRU) localisation and action commands."""

import argparse
import json
import resource
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
from numpy.typing import NDArray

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
from fly_brain.experiments import save_checkpoint
from fly_brain.models import (
    ActionPrediction,
    ActionTemporalBatch,
    RecurrentActionModel,
    RecurrentLocalizationModel,
    RecurrentTrainingConfig,
    train_recurrent,
    train_recurrent_actions,
)
from fly_brain.models.connectome_clips import (
    action_metrics,
)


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


def train_recurrent_actions_command(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    include_context, hidden_width, action_scales, training_config, include_hidden = (
        _load_action_config(args.config)
    )
    dataset = CachedClipDataset.load(args.cache)
    dataset.require_observation_alignment()
    train, validation, test = (
        dataset.action_batch(split, include_context=include_context, include_hidden=include_hidden)
        for split in ("train", "validation", "test")
    )
    model = RecurrentActionModel(train.input_width, action_scales, hidden_width)
    result = train_recurrent_actions(model, train, training_config)
    validation_prediction, _ = model.run(
        result.parameters, validation.features, validation.sequence_mask
    )
    test_prediction, _ = model.run(result.parameters, test.features, test.sequence_mask)
    report: dict[str, object] = {
        "format": "fly-brain-recurrent-action-report-v1",
        "git_revision": git_revision(),
        "dataset": dataset.metadata,
        "model": {
            "kind": "gru_teacher_action_imitation",
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "action_scales": action_scales,
            "include_context": include_context,
            "parameter_count": sum(int(value.size) for value in result.parameters),
        },
        "training": {
            **asdict(training_config),
            "clips": train.sequences,
            "supervised_frames": int(np.count_nonzero(train.action_mask)),
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": evaluate_actions(validation_prediction, validation),
        "test": evaluate_actions(test_prediction, test),
        "test_actions": _recurrent_action_report(dataset, test, test_prediction, include_hidden),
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


def _load_action_config(
    path: Path,
) -> tuple[bool, int, tuple[float, ...], RecurrentTrainingConfig, bool]:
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
        include_context = bool(model_config["include_context"])
        hidden_width = int(model_config["hidden_width"])
        action_scales = tuple(float(value) for value in model_config["action_scales"])
        include_hidden = bool(model_config.get("include_hidden", False))
        training = RecurrentTrainingConfig(**cast(dict[str, Any], training_values))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid recurrent action setting: {error}") from error
    if hidden_width < 1 or len(action_scales) != 6:
        raise ValueError("action model requires positive hidden width and six action scales")
    return include_context, hidden_width, action_scales, training, include_hidden
