"""Action (teacher imitation) controls: the receptor GRU, the senses-only GRU and the CNN + GRU.

Every action model reads the body senses its config names (``context_columns``), by default
the ones the connectome receives: yaw rate (its PEN self-motion port) and touch (audit 6). The
previous command (``last_*``) is the teacher's own output, so a model may read it only as a
named ``copycat_arm``. Every report carries a GRU trained on the same body senses with no
vision, and the vision model's gain over it.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import CONTEXT_NAMES
from fly_brain.cli.common import COMPARED_ACTION_COLUMNS, git_revision
from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import load_panorama
from fly_brain.datasets.eye_image import EYE_IMAGE_CHANNELS
from fly_brain.experiments import save_checkpoint
from fly_brain.experiments.runs import finish_run, start_run
from fly_brain.models import (
    RecurrentActionModel,
    RecurrentTrainingConfig,
    train_recurrent_actions,
)
from fly_brain.models.cnn_gru import (
    CnnGruActionModel,
    CnnGruConfig,
    PanoramaActionBatch,
    cnn_gru_parameters_to_numpy,
    train_cnn_gru_actions,
)
from fly_brain.models.temporal import predict_actions
from fly_brain.tasks.action_eval import evaluate_clip_actions

GRU_FORMAT = "fly-brain-recurrent-action-experiment-v1"
#: Model settings beyond ``ActionConfig``'s, by config format.
_EXTRA_KEYS = {
    "fly-brain-cnn-gru-action-experiment-v1": ("widths", "feature_width"),
}
CNN_GRU_FORMAT = "fly-brain-cnn-gru-action-experiment-v1"
#: What the connectome receives besides vision: yaw rate (PEN port) and touch (touch port).
DEFAULT_CONTEXT_COLUMNS = ("yaw_rate", "touch_left", "touch_front", "touch_right")


@dataclass(frozen=True)
class ActionConfig:
    hidden_width: int
    action_scales: tuple[float, ...]
    training: RecurrentTrainingConfig
    context_columns: tuple[str, ...] = DEFAULT_CONTEXT_COLUMNS
    include_sensory: bool = True  # false: the senses-only control
    # Train on frames where the honey is hidden too, as the connectome does (audit 9).
    include_hidden: bool = True
    # Audit 6: the previous command lets a model copy the teacher; only as a named arm.
    copycat_arm: bool = False
    # ADR 0035 arm: train only on frames chosen with these teacher beliefs (empty: all).
    action_beliefs: tuple[str, ...] = ()
    # Audit 8: the action loss share of each clip type; empty: frames count equally.
    clip_type_shares: dict[str, float] = field(default_factory=dict[str, float])
    # Approach issue 4 arm: leave the teacher's planned (A*) ticks out of training.
    exclude_planned: bool = False
    extra: dict[str, Any] = field(default_factory=dict[str, Any])

    @property
    def column_indexes(self) -> tuple[int, ...]:
        return tuple(CONTEXT_NAMES.index(name) for name in self.context_columns)


def _with_seed(config: ActionConfig, seed: int | None) -> ActionConfig:
    """``--seed`` overrides the config's training seed (audit 9: several seeds per arm)."""
    if seed is None:
        return config
    return replace(config, training=replace(config.training, seed=seed))


def load_action_config(path: Path, expected_format: str = GRU_FORMAT) -> ActionConfig:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("action config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != expected_format:
        raise ValueError(f"unsupported action config format {values.get('format')!r}")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("action config requires model and training objects")
    model = dict(cast(dict[str, Any], model_values))
    if "include_context" in model:
        raise ValueError(
            "include_context gave every motion-context column, the last command too; name "
            "the body senses in context_columns instead (audit 6)"
        )
    try:
        columns = tuple(str(c) for c in model.pop("context_columns", DEFAULT_CONTEXT_COLUMNS))
        config = ActionConfig(
            hidden_width=int(model.pop("hidden_width")),
            action_scales=tuple(float(value) for value in model.pop("action_scales")),
            training=RecurrentTrainingConfig(**cast(dict[str, Any], training_values)),
            context_columns=columns,
            include_sensory=bool(model.pop("include_sensory", True)),
            include_hidden=bool(model.pop("include_hidden", True)),
            copycat_arm=bool(model.pop("copycat_arm", False)),
            action_beliefs=tuple(str(b) for b in model.pop("action_beliefs", ())),
            exclude_planned=bool(model.pop("exclude_planned", False)),
            clip_type_shares={
                str(k): float(v) for k, v in dict(model.pop("clip_type_shares", {})).items()
            },
            extra=model,
        )
        unknown_keys = set(model) - set(_EXTRA_KEYS.get(expected_format, ()))
        if unknown_keys:
            raise ValueError(f"unknown action model settings {sorted(unknown_keys)}")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid action setting: {error}") from error
    unknown = [name for name in columns if name not in CONTEXT_NAMES]
    if unknown:
        raise ValueError(f"unknown context columns {unknown}; choose from {list(CONTEXT_NAMES)}")
    copied = [name for name in columns if name.startswith("last_")]
    if copied and not config.copycat_arm:
        raise ValueError(
            f"context columns {copied} are the teacher's previous command; set "
            '"copycat_arm": true to train that arm on purpose'
        )
    if not config.include_sensory and not columns:
        raise ValueError("a senses-only model needs context columns")
    if config.hidden_width < 1 or len(config.action_scales) != 6:
        raise ValueError("action model requires positive hidden width and six action scales")
    return config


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


def _check_columns(dataset: CachedClipDataset, columns: tuple[int, ...]) -> None:
    width = dataset.motion_context.shape[1]
    if any(column >= width for column in columns):
        raise ValueError(
            f"this cache's motion context has {width} columns; rebuild it to read "
            f"{[CONTEXT_NAMES[c] for c in columns if c >= width]}"
        )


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


def panorama_input_kind(panorama: Mapping[str, Any]) -> str:
    """What a CNN + GRU's image cache holds: the RGB panorama, or the fly-eye image
    (``derive-eye-image``, its channels the three receptor types)."""
    if list(panorama.get("channels", [])) == list(EYE_IMAGE_CHANNELS):
        return "fly_eye_image"
    return "panorama_rgb"


def scored(
    dataset: CachedClipDataset,
    split: str,
    predicted: NDArray[np.floating],
    *,
    bootstrap: int,
    columns: tuple[int, ...] = COMPARED_ACTION_COLUMNS,
) -> dict[str, Any]:
    """The shared evaluator (audit 9) on predictions (B, T, 6) laid out like ``batch(split)``,
    scoring ``columns`` (forward, turn and pitch; forward and turn for a level-head model)."""
    names = {0: "forward", 2: "turn_rate", 3: "pitch_rate"}
    return evaluate_clip_actions(
        np.asarray(predicted)[..., list(columns)],
        dataset.action_evaluation(split),
        bootstrap=bootstrap,
        columns=columns,
        names=tuple(names[column] for column in columns),
    )


def _budget(config: RecurrentTrainingConfig, clips: int) -> dict[str, object]:
    """Training budget in clip draws (audit 9: models are compared at matched budgets)."""
    return {
        **asdict(config),
        "clips": clips,
        "clip_draws": config.steps * config.batch_size,
    }


def _gru(
    dataset: CachedClipDataset, config: ActionConfig, *, include_sensory: bool
) -> tuple[dict[str, object], Any, RecurrentActionModel]:
    """Train a GRU on the config's inputs; its model block, test scores and parameters."""
    columns = config.column_indexes
    train = dataset.action_source(
        "train",
        context_columns=columns,
        include_sensory=include_sensory,
        include_hidden=config.include_hidden,
        pad_to=config.training.truncation_steps,
        beliefs=config.action_beliefs,
        clip_type_shares=config.clip_type_shares,
        exclude_planned=config.exclude_planned,
    )
    model = RecurrentActionModel(train.input_width, config.action_scales, config.hidden_width)
    result = train_recurrent_actions(model, train, config.training)

    def predicted(split: str) -> NDArray[np.float32]:
        every = dataset.action_source(
            split, context_columns=columns, include_sensory=include_sensory, every_clip=True
        )
        return predict_actions(model, result.parameters, every)[0].values

    block: dict[str, object] = {
        "model": {
            "kind": "gru_teacher_action_imitation",
            "input_kind": input_kind(dataset) if include_sensory else "body_senses_only",
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "action_scales": config.action_scales,
            "context_columns": list(config.context_columns),
            "copycat_arm": config.copycat_arm,
            "parameter_count": sum(int(value.size) for value in result.parameters),
        },
        "training": {
            **_budget(config.training, train.sequences),
            "include_hidden": config.include_hidden,
            "frame_share_by_clip_type": dataset.clip_type_frame_shares(
                "train", config.action_beliefs
            ),
            "planned_share": dataset.planned_share("train"),
            "clip_type_shares": config.clip_type_shares or None,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation_actions": scored(dataset, "validation", predicted("validation"), bootstrap=0),
        "test_actions": scored(dataset, "test", predicted("test"), bootstrap=1000),
    }
    return block, result.parameters, model


def senses_only_baseline(dataset: CachedClipDataset, config: ActionConfig) -> dict[str, object]:
    """A GRU on the same body senses, same frames and budget, with no vision (audit 6)."""
    block, _, _ = _gru(dataset, config, include_sensory=False)
    return block


def gain_over(model: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, object]:
    """How much better than the senses-only baseline a model imitates, on all test frames:
    lower error (positive is better) and higher turn agreement."""
    ours = cast(dict[str, Any], model["all"])
    theirs = cast(dict[str, Any], baseline["all"])
    errors = cast(dict[str, float], ours.get("mean_absolute_error", {}))
    base = cast(dict[str, float], theirs.get("mean_absolute_error", {}))
    gain: dict[str, object] = {
        "mean_absolute_error": {name: base[name] - errors[name] for name in errors if name in base}
    }
    for key in ("turn_direction_agreement", "turn_direction_agreement_on_sign_changes"):
        if ours.get(key) is not None and theirs.get(key) is not None:
            gain[key] = float(ours[key]) - float(theirs[key])
    return gain


def _with_baseline(
    dataset: CachedClipDataset, config: ActionConfig, report: dict[str, Any]
) -> dict[str, Any]:
    if not config.include_sensory or not config.context_columns:
        report["senses_only_baseline"] = None
        return report
    baseline = senses_only_baseline(dataset, config)
    report["senses_only_baseline"] = baseline
    report["gain_over_senses_only"] = gain_over(
        cast(dict[str, Any], report["test_actions"]),
        cast(dict[str, Any], baseline["test_actions"]),
    )
    return report


def _runtime(started: float) -> dict[str, object]:
    return {
        "backend": jax.default_backend(),
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


def _dataset(args: argparse.Namespace, config: ActionConfig) -> CachedClipDataset:
    dataset = CachedClipDataset.load(args.cache)
    dataset.require_observation_alignment()
    _check_columns(dataset, config.column_indexes)
    if config.include_sensory and is_shortcut_input(dataset):
        raise ValueError(
            f"this cache's inputs ({input_kind(dataset)}) are a frozen frontend's outputs, "
            "the shortcut the 2026-11-25 reset removed"
        )
    return dataset


def train_recurrent_actions_command(args: argparse.Namespace) -> int:
    """The GRU action model on any clip cache: on a raw-receptor cache, the receptor GRU
    control (audit 2); with ``include_sensory: false``, the senses-only control. Clips are
    gathered a few at a time, so wide caches fit in memory."""
    started = time.perf_counter()
    config = _with_seed(load_action_config(args.config), args.seed)
    dataset = _dataset(args, config)
    manifest = _run_paths(args, {"cache": args.cache})
    block, parameters, _ = _gru(dataset, config, include_sensory=config.include_sensory)
    report: dict[str, Any] = {
        "format": "fly-brain-recurrent-action-report-v1",
        "git_revision": git_revision(),
        "dataset": dataset.metadata,
        **block,
    }
    report = _with_baseline(dataset, config, report)
    report["runtime"] = _runtime(started)
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, parameters._asdict(), report
    )
    return _finish(args, manifest, report)


def train_cnn_gru_actions_command(args: argparse.Namespace) -> int:
    """The CNN + GRU ceiling (audit 2) on a clip cache built with ``--panorama-factor``."""
    started = time.perf_counter()
    config = _with_seed(load_action_config(args.config, CNN_GRU_FORMAT), args.seed)
    try:
        cnn_config = CnnGruConfig(
            tuple(int(w) for w in config.extra.get("widths", (16, 32, 64, 64))),
            int(config.extra.get("feature_width", 64)),
            config.hidden_width,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid CNN + GRU setting: {error}") from error
    dataset = _dataset(args, config)
    manifest = _run_paths(args, {"cache": args.cache})
    frames = load_panorama(args.cache, dataset)
    columns = config.column_indexes
    training = config.training

    def batch(split: str, *, train: bool) -> PanoramaActionBatch:
        source = dataset.action_source(
            split,
            context_columns=columns or (0,),
            include_sensory=False,
            include_hidden=config.include_hidden,
            pad_to=training.truncation_steps,
            beliefs=config.action_beliefs if train else (),
            clip_type_shares=config.clip_type_shares if train else None,
            every_clip=not train,
            exclude_planned=config.exclude_planned and train,
        )
        index = source.frame_rows()
        sequence, action, actions = source.targets(index)
        context = source.features(index) if columns else np.zeros((*index.shape, 0), np.float32)
        weights = source.frame_weights
        return PanoramaActionBatch(
            frames,
            index,
            context,
            sequence,
            action,
            actions,
            None if weights is None else source.frame_values(weights, index),
        )

    train = batch("train", train=True)
    model = CnnGruActionModel(train.image_shape, len(columns), config.action_scales, cnn_config)
    result = train_cnn_gru_actions(model, train, training)

    def predicted(split: str) -> NDArray[np.float32]:
        data = batch(split, train=False)
        return np.concatenate(
            [
                model.run(
                    result.parameters,
                    data.images(np.arange(i, min(i + 16, data.sequences))),
                    data.context[i : i + 16],
                    data.sequence_mask[i : i + 16],
                ).values
                for i in range(0, data.sequences, 16)
            ]
        )

    report: dict[str, Any] = {
        "format": "fly-brain-cnn-gru-action-report-v1",
        "git_revision": git_revision(),
        "dataset": dataset.metadata,
        "model": {
            "kind": "cnn_gru_teacher_action_imitation",
            "input_kind": panorama_input_kind(cast(dict[str, Any], dataset.metadata["panorama"])),
            "panorama": dataset.metadata["panorama"],
            **asdict(cnn_config),
            "action_scales": config.action_scales,
            "context_columns": list(config.context_columns),
            "copycat_arm": config.copycat_arm,
            "parameter_count": int(sum(np.size(v) for v in jax.tree.leaves(result.parameters))),
        },
        "training": {
            **_budget(training, train.sequences),
            "include_hidden": config.include_hidden,
            "frame_share_by_clip_type": dataset.clip_type_frame_shares(
                "train", config.action_beliefs
            ),
            "planned_share": dataset.planned_share("train"),
            "clip_type_shares": config.clip_type_shares or None,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation_actions": scored(dataset, "validation", predicted("validation"), bootstrap=0),
        "test_actions": scored(dataset, "test", predicted("test"), bootstrap=1000),
    }
    report = _with_baseline(dataset, config, report)
    report["runtime"] = _runtime(started)
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, cnn_gru_parameters_to_numpy(result.parameters), report
    )
    return _finish(args, manifest, report)
