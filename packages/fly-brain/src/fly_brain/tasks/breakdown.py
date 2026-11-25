"""Localisation results by the honey's distance, and uncertainty counted over scenes.

- **By distance (dataset bias 6).** The eye's ommatidia are about 5.4° apart. A one-block honey
  subtends 19° at 3 blocks, 9.5° at 6, 5.7° at 10 and 3.6° at 16, so beyond about 10 blocks it
  covers less than one ommatidium. Averages over all distances hide whether vision fails at
  range, so results are also given per band (``DISTANCE_BANDS``).
- **Over scenes (dataset bias 12).** A scene gives several viewpoints or clips. They share a
  split, so nothing leaks, but they are correlated, so intervals computed over frames are too
  narrow. ``scene_intervals`` bootstraps whole scenes.
"""

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.contracts import BrainTargets
from fly_brain.models import TemporalBatch, TemporalPrediction
from fly_brain.tasks.localization import HoneyLocalizationPrediction, evaluate_localization

#: Distance bands in blocks: (label, (low inclusive, high exclusive)).
DISTANCE_BANDS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("0-6", (0.0, 6.0)),
    ("6-10", (6.0, 10.0)),
    ("10-16", (10.0, 16.0)),
    ("16+", (16.0, float("inf"))),
)
#: The metrics ``scene_intervals`` bounds.
INTERVAL_METRICS = ("presence_balanced_accuracy", "mean_bearing_error_deg")


def evaluate(
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    threshold: float,
    mask: NDArray[np.bool_] | None = None,
) -> dict[str, Any] | None:
    """Localisation metrics over the batch's frames selected by ``mask``; None when none are."""
    selected = batch.time_mask if mask is None else batch.time_mask & mask
    if not selected.any():
        return None
    flat = HoneyLocalizationPrediction(
        prediction.presence_probability.reshape(-1), prediction.direction.reshape(-1, 3)
    )
    targets = BrainTargets(
        time_mask=selected.reshape(-1),
        honey_present=(batch.presence > 0.5).reshape(-1),
        honey_direction=batch.direction.reshape(-1, 3),
    )
    return asdict(evaluate_localization(flat, targets, presence_threshold=threshold))


def by_distance(
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    threshold: float,
    band_mask: Callable[[float, float], NDArray[np.bool_]],
    visible: NDArray[np.bool_],
) -> dict[str, dict[str, Any] | None]:
    """Per band: metrics on all of its frames and on those with the honey visible, and the
    frame count; None for a band with no frames."""
    result: dict[str, dict[str, Any] | None] = {}
    for label, (low, high) in DISTANCE_BANDS:
        band = band_mask(low, high) & batch.time_mask
        if not band.any():
            result[label] = None
            continue
        result[label] = {
            "frames": int(np.count_nonzero(band)),
            "all": evaluate(prediction, batch, threshold, band),
            "visible": evaluate(prediction, batch, threshold, band & visible),
        }
    return result


def scene_intervals(
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    threshold: float,
    row_scenes: Sequence[str],
    *,
    mask: NDArray[np.bool_] | None = None,
    samples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """Percentile intervals at ``level`` for ``INTERVAL_METRICS``, resampling scenes (each
    batch row's scene is ``row_scenes[row]``) with replacement, and the scene and frame counts."""
    if len(row_scenes) != batch.time_mask.shape[0]:
        raise ValueError("row_scenes must name every batch row's scene")
    selected = batch.time_mask if mask is None else batch.time_mask & mask
    scenes = sorted(set(row_scenes))
    rows_of = {
        scene: [row for row, name in enumerate(row_scenes) if name == scene] for scene in scenes
    }
    random = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {name: [] for name in INTERVAL_METRICS}
    for _ in range(samples):
        picked = random.choice(len(scenes), size=len(scenes), replace=True)
        rows = [row for index in picked for row in rows_of[scenes[index]]]
        metrics = evaluate(
            TemporalPrediction(
                prediction.presence_probability[rows],
                prediction.direction[rows],
                prediction.time_mask[rows],
            ),
            TemporalBatch(
                batch.features[rows],
                batch.time_mask[rows],
                batch.presence[rows],
                batch.direction[rows],
            ),
            threshold,
            selected[rows],
        )
        for name in INTERVAL_METRICS:
            value = None if metrics is None else metrics.get(name)
            if value is not None:
                draws[name].append(float(value))
    tail = (1.0 - level) / 2.0 * 100.0
    return {
        "scenes": len(scenes),
        "frames": int(np.count_nonzero(selected)),
        "level": level,
        **{
            name: (
                [float(np.percentile(values, tail)), float(np.percentile(values, 100.0 - tail))]
                if values
                else None
            )
            for name, values in draws.items()
        },
    }
