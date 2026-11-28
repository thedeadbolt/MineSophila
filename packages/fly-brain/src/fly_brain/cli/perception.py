"""train-perception (navigation A, step 6): the perception CNN on a fly-eye image cache."""

import argparse
import json
import sys
import time
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.cli.common import git_revision
from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import load_panorama
from fly_brain.experiments import save_checkpoint
from fly_brain.experiments.runs import finish_run, start_run
from fly_brain.models.perception_cnn import (
    PerceptionBatch,
    PerceptionCnn,
    PerceptionCnnConfig,
    PerceptionOutputs,
    perception_metrics,
    perception_parameters_to_numpy,
    train_perception_cnn,
)
from fly_brain.tasks.perception_score import in_view, score_perception

PERCEPTION_FORMAT = "fly-brain-perception-cnn-v1"


def seen_labels(
    visible: NDArray[np.bool_], degrees: NDArray[np.floating], *, min_degrees: float
) -> NDArray[np.bool_]:
    """Honey counts as seen when visible and spanning ``min_degrees`` or more: the teacher's
    sighting rule (2.5 degrees). With 0, any visible pixel counts, including honey far below
    what the eye resolves."""
    return np.asarray(visible, np.bool_) & (np.asarray(degrees) >= min_degrees)


def perception_batch(
    dataset: CachedClipDataset, frames: Any, split: str, *, min_degrees: float = 0.0
) -> PerceptionBatch:
    """Every frame of the split's clips, with its true labels."""
    offsets: NDArray[np.int64] = np.asarray(dataset.offsets, dtype=np.int64)
    clips = [i for i, name in enumerate(dataset.splits) if name == split]
    if not clips:
        raise ValueError(f"no {split} clips")
    pieces: list[NDArray[np.int64]] = [
        np.arange(int(offsets[i]), int(offsets[i + 1]), dtype=np.int64) for i in clips
    ]
    rows = np.concatenate(pieces)
    return PerceptionBatch(
        frames,
        seen_labels(
            np.asarray(dataset.visible, np.bool_),
            np.asarray(dataset.visible_degrees),
            min_degrees=min_degrees,
        )[rows],
        np.asarray(dataset.direction, np.float32)[rows],
        np.asarray(dataset.distance, np.float32)[rows],
        np.asarray(dataset.clearance, np.float32)[rows],
        np.asarray(dataset.clearance_mask, np.bool_)[rows],
        rows.astype(np.int64),
    )


def standard_score(
    dataset: CachedClipDataset, batch: PerceptionBatch, outputs: PerceptionOutputs
) -> dict[str, Any]:
    """The standard perception metrics (endgame E1d) of ``outputs`` on ``batch``'s frames."""
    rows = np.asarray(batch.rows, dtype=np.int64)
    visible = np.asarray(dataset.visible, np.bool_)[rows]
    degrees = np.asarray(dataset.visible_degrees, np.float64)[rows]
    offsets = np.asarray(dataset.offsets, dtype=np.int64)
    clip = np.searchsorted(offsets, rows, side="right") - 1
    scenes = np.asarray(dataset.scene_ids)[clip]
    return score_perception(
        outputs.seen_probability,
        outputs.direction,
        np.asarray(dataset.direction, np.float64)[rows],
        in_view(visible, degrees),
        np.asarray(dataset.distance, np.float64)[rows],
        scene_ids=scenes,
    )


def train_perception_command(args: argparse.Namespace) -> int:
    config = cast(dict[str, Any], json.loads(args.config.read_text()))
    if config.get("format") != PERCEPTION_FORMAT:
        raise ValueError(f"{args.config} is not a {PERCEPTION_FORMAT} config")
    manifest = start_run(args.run_dir, sys.argv, args.config, {"cache": args.cache})
    code = 1
    try:
        started = time.perf_counter()
        dataset = CachedClipDataset.load(args.cache)
        frames = load_panorama(args.cache, dataset)
        model_config = cast(dict[str, Any], config["model"])
        training = cast(dict[str, Any], config["training"])
        seed = int(args.seed if args.seed is not None else training["seed"])
        model = PerceptionCnn(
            (int(frames.shape[1]), int(frames.shape[2])),
            PerceptionCnnConfig(
                tuple(int(w) for w in model_config["widths"]),
                int(model_config["feature_width"]),
                str(model_config.get("direction", "3d")),
            ),
        )
        min_degrees = float(training.get("seen_min_degrees", 0.0))
        train = perception_batch(dataset, frames, "train", min_degrees=min_degrees)
        parameters, losses = train_perception_cnn(
            model,
            train,
            steps=int(training["steps"]),
            batch_size=int(training["batch_size"]),
            learning_rate=float(training["learning_rate"]),
            seed=seed,
        )
        scores: dict[str, dict[str, Any]] = {}
        for split in ("validation", "test"):
            batch = perception_batch(dataset, frames, split, min_degrees=min_degrees)
            outputs = model.predict(parameters, batch.image_array())
            scores[split] = {
                # Endgame E1d: the standard metrics (tasks.perception_score), on the standard
                # in-view rule, whatever the training label was.
                "standard": standard_score(dataset, batch, outputs),
                # The pre-E1d metrics, kept for comparison with earlier runs: mean azimuth
                # error on frames with the training label, seen balanced accuracy.
                "legacy": perception_metrics(outputs, batch),
            }
        report: dict[str, Any] = {
            "format": "fly-brain-perception-report-v1",
            "git_revision": git_revision(),
            "dataset": dataset.metadata,
            "model": {
                "kind": "perception_cnn",
                "image_shape": list(model.image_shape),
                "widths": list(model.config.widths),
                "direction": model.config.direction,
                "feature_width": model.config.feature_width,
                "panorama": dataset.metadata.get("panorama"),
            },
            "training": {
                **training,
                "seed": seed,
                "train_frames": train.frames,
                "initial_loss": losses[0],
                "final_loss": float(np.mean(losses[-50:])),
            },
            **scores,
            "runtime": {"wall_seconds": time.perf_counter() - started},
        }
        save_checkpoint(
            args.run_dir / "checkpoint.npz", perception_parameters_to_numpy(parameters), report
        )
        (args.run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(scores["test"]["legacy"], indent=2))
        code = 0
    finally:
        finish_run(args.run_dir, manifest, exit_code=code)
    return code
