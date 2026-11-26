"""Train and evaluate the non-fly honey heatmap (``models.heatmap``) on a frame cache.

A run folder gets ``config.json``, ``report.json``, ``checkpoint.npz`` and ``log.txt``. The
report has validation and test metrics (``tasks.heatmap_eval``) and a colour-only baseline:
each pixel scored by its RGB distance to the honey's mean training colour. The baseline says
how much of a level is "find the honey-coloured pixels"; a learned model should beat it where
look-alikes, light or distance make colour alone fail.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.datasets.frames import FrameCache
from fly_brain.experiments.checkpoints import save_checkpoint
from fly_brain.models.heatmap import (
    HeatmapConfig,
    HeatmapModel,
    decode_heatmap,
    parameters_to_numpy,
    train_heatmap,
)
from fly_brain.tasks.heatmap_eval import best_threshold, evaluate_frames

REPORT_FORMAT = "fly-brain-heatmap-report-v1"
LogitsOf = Callable[[NDArray[np.uint8]], NDArray[np.float32]]


def load_config(path: Path) -> HeatmapConfig:
    values: dict[str, Any] = json.loads(path.read_text())
    known = {f.name for f in fields(HeatmapConfig)}
    unknown = set(values) - known - {"format"}
    if unknown:
        raise ValueError(f"unknown heatmap config members: {sorted(unknown)}")
    values.pop("format", None)
    if "widths" in values:
        values["widths"] = tuple(values["widths"])
    return HeatmapConfig(**values)


def _subset(labels: dict[str, NDArray[Any]], rows: NDArray[np.int64]) -> dict[str, NDArray[Any]]:
    return {key: value[rows] for key, value in labels.items()}


def colour_logits(
    images: NDArray[np.uint8], colour: NDArray[np.float64], scale: float
) -> NDArray[np.float32]:
    """Per-pixel logits falling with RGB distance from ``colour`` (0-255 units)."""
    distance = np.linalg.norm(images.astype(np.float32) - colour.astype(np.float32), axis=-1)
    return (4.0 - distance / scale).astype(np.float32)


def _colour(colour: NDArray[np.float64], scale: float) -> LogitsOf:
    def logits(batch: NDArray[np.uint8]) -> NDArray[np.float32]:
        return colour_logits(batch, colour, scale)

    return logits


def _honey_colour(cache: FrameCache, rows: NDArray[np.int64]) -> NDArray[np.float64]:
    total = np.zeros(3)
    weight = 0.0
    for start in range(0, len(rows), 256):
        chunk = np.sort(rows[start : start + 256])
        masks = cache.masks[chunk].astype(np.float64) / 255.0
        full = masks >= 0.99
        total += (cache.images[chunk].astype(np.float64) * full[..., None]).sum((0, 1, 2))
        weight += full.sum()
    return total / max(weight, 1.0)


def _predict(
    logits_of: LogitsOf, images: NDArray[np.uint8], rows: NDArray[np.int64], batch: int = 128
) -> tuple[NDArray[np.float64], ...]:
    parts = [
        decode_heatmap(logits_of(images[np.sort(rows[i : i + batch])]))
        for i in range(0, len(rows), batch)
    ]
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))


def run(
    cache_dir: Path, config: HeatmapConfig, run_dir: Path, *, bootstrap: int = 1000
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "log.txt").open("a")

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    cache = FrameCache.load(cache_dir)
    meta = cache.metadata
    factor, width, height = meta["spec"]["factor"], meta["source_width"], meta["source_height"]
    rows = {split: np.sort(cache.rows(split)) for split in ("train", "validation", "test")}
    log(
        f"cache {cache_dir}: {meta['frames']} frames; "
        + ", ".join(f"{k} {len(v)}" for k, v in rows.items())
    )
    visible = np.asarray(cache.labels["visible"], bool)
    started = time.time()

    # Colour-only baseline, tuned on validation.
    colour = _honey_colour(cache, rows["train"])
    baseline: dict[str, Any] = {"colour_rgb": colour.tolist()}
    best_scale, best_score = 8.0, -1.0
    for scale in (4.0, 8.0, 16.0, 32.0):
        presence, _, _ = _predict(_colour(colour, scale), cache.images, rows["validation"])
        truth = visible[rows["validation"]]
        threshold = best_threshold(presence, truth)
        score = (
            evaluate_frames(
                presence,
                np.zeros_like(presence),
                np.zeros_like(presence),
                _subset(cache.labels, rows["validation"]),
                threshold=threshold,
                factor=factor,
                width=width,
                height=height,
                bootstrap=0,
            )["all"]["presence_balanced_accuracy"]
            or 0.0
        )
        if score > best_score:
            best_scale, best_score = scale, score
    presence, x, y = _predict(_colour(colour, best_scale), cache.images, rows["validation"])
    threshold = best_threshold(presence, visible[rows["validation"]])
    presence, x, y = _predict(_colour(colour, best_scale), cache.images, rows["test"])
    baseline.update(
        scale=best_scale,
        test=evaluate_frames(
            presence,
            x,
            y,
            _subset(cache.labels, rows["test"]),
            threshold=threshold,
            factor=factor,
            width=width,
            height=height,
            bootstrap=bootstrap,
        ),
    )
    log(
        "colour baseline: test balanced accuracy "
        f"{baseline['test']['all']['presence_balanced_accuracy']:.3f}, "
        f"median direction error {baseline['test']['all']['direction_error_deg']['median']}"
    )

    model = HeatmapModel(config)
    result = train_heatmap(
        model, cache.images, cache.masks, visible, rows["train"], rows["validation"], log=log
    )

    def logits_of(batch: NDArray[np.uint8]) -> NDArray[np.float32]:
        return model.logits(result.parameters, batch)

    presence, x, y = _predict(logits_of, cache.images, rows["validation"])
    threshold = best_threshold(presence, visible[rows["validation"]])
    validation = evaluate_frames(
        presence,
        x,
        y,
        _subset(cache.labels, rows["validation"]),
        threshold=threshold,
        factor=factor,
        width=width,
        height=height,
        bootstrap=bootstrap,
    )
    presence, x, y = _predict(logits_of, cache.images, rows["test"])
    test = evaluate_frames(
        presence,
        x,
        y,
        _subset(cache.labels, rows["test"]),
        threshold=threshold,
        factor=factor,
        width=width,
        height=height,
        bootstrap=bootstrap,
    )
    np.savez_compressed(
        run_dir / "test_predictions.npz", rows=rows["test"], presence=presence, x=x, y=y
    )
    report = {
        "format": REPORT_FORMAT,
        "cache": str(cache_dir),
        "cache_metadata": meta,
        "config": asdict(config),
        "training": {
            "steps": config.steps,
            "best_step": result.best_step,
            "validation_curve": [list(item) for item in result.validation],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "seconds": time.time() - started,
        },
        "threshold": threshold,
        "validation": validation,
        "test": test,
        "colour_baseline": baseline,
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        run_dir / "checkpoint.npz",
        parameters_to_numpy(result.parameters),
        {"format": REPORT_FORMAT, "config": asdict(config)},
    )
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    t = test["all"]
    log(
        f"test: balanced accuracy {t['presence_balanced_accuracy']:.3f}, recall {t['recall']}, "
        f"false alarms {t['false_alarm_rate']}, "
        f"direction median {t['direction_error_deg']['median']}"
    )
    log_file.close()
    return report
