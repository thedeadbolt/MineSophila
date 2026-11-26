"""Frame-level evaluation of a honey heatmap: presence and direction, by distance, by size,
with intervals over scenes.

- **Presence:** "visible" means any honey pixel in the frame. Balanced accuracy, recall on
  visible frames and the false-alarm rate on the rest.
- **Direction:** the great-circle angle between the predicted centre and the visible
  honey's centroid, on visible frames the model called present.
- **Size bands:** the honey's visible part, as the side of a square with its solid angle
  (``visible_degrees``). The teacher sees honey from 2.5 degrees on, and the fly's
  ommatidia are about 5.4 degrees apart, so these bands say what any eye could resolve.
- **Distance bands:** as ``tasks.breakdown.DISTANCE_BANDS``.
- **Intervals:** frames from one scene are correlated, so 95% intervals resample scenes.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.datasets.frames import angular_error_deg, panorama_angles
from fly_brain.tasks.breakdown import DISTANCE_BANDS

#: (label, (low inclusive, high exclusive)) in degrees of visible size.
SIZE_BANDS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("<1", (0.0, 1.0)),
    ("1-2.5", (1.0, 2.5)),
    ("2.5-5", (2.5, 5.0)),
    ("5+", (5.0, float("inf"))),
)


def visible_degrees(
    pixels: NDArray[np.float64], elevation_deg: NDArray[np.float64], width: int, height: int
) -> NDArray[np.float64]:
    """The side, in degrees, of a square with the solid angle of ``pixels`` panorama pixels."""
    pixel_area = (310.0 / width) * (160.0 / height) * np.cos(np.radians(elevation_deg))
    return np.sqrt(np.asarray(pixels, np.float64) * pixel_area)


def _balanced(predicted: NDArray[np.bool_], truth: NDArray[np.bool_]) -> float | None:
    if truth.all() or not truth.any():
        return None
    return float(0.5 * (predicted[truth].mean() + (~predicted[~truth]).mean()))


def best_threshold(
    presence: NDArray[np.float64], truth: NDArray[np.bool_], steps: int = 181
) -> float:
    """The presence threshold with the highest balanced accuracy."""
    candidates = np.linspace(0.05, 0.95, steps)
    scores = [_balanced(presence >= t, truth) or 0.0 for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def _summary(errors: NDArray[np.float64]) -> dict[str, float | None]:
    if errors.size == 0:
        return {"median": None, "mean": None, "p90": None}
    return {
        "median": float(np.median(errors)),
        "mean": float(errors.mean()),
        "p90": float(np.percentile(errors, 90)),
    }


def _metrics(
    called: NDArray[np.bool_],
    truth: NDArray[np.bool_],
    errors: NDArray[np.float64],
    select: NDArray[np.bool_],
) -> dict[str, Any]:
    visible = truth & select
    absent = ~truth & select
    detected = visible & called
    return {
        "frames": int(select.sum()),
        "visible_frames": int(visible.sum()),
        "presence_balanced_accuracy": _balanced(called[select], truth[select])
        if select.any()
        else None,
        "recall": float(called[visible].mean()) if visible.any() else None,
        "false_alarm_rate": float(called[absent].mean()) if absent.any() else None,
        "direction_error_deg": _summary(errors[detected]),
    }


def evaluate_frames(
    presence: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    labels: dict[str, NDArray[Any]],
    *,
    threshold: float,
    factor: int,
    width: int,
    height: int,
    bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Metrics for predictions at ``1 / factor`` resolution against ``labels``, frame-cache rows."""
    truth = np.asarray(labels["visible"], bool)
    called = np.asarray(presence) >= threshold
    lon, el = panorama_angles(np.asarray(x) * factor, np.asarray(y) * factor, width, height)
    true_lon = np.asarray(labels["centroid_lon"], np.float64)
    true_el = np.asarray(labels["centroid_el"], np.float64)
    errors = np.where(
        truth, angular_error_deg(lon, el, np.nan_to_num(true_lon), np.nan_to_num(true_el)), np.nan
    )
    size = np.where(
        truth,
        visible_degrees(
            np.asarray(labels["visible_pixels"], np.float64), np.nan_to_num(true_el), width, height
        ),
        0.0,
    )
    distance = np.asarray(labels["distance"], np.float64)
    everything = np.ones_like(truth)
    by_distance = {}
    for label, (low, high) in DISTANCE_BANDS:
        band = (distance >= low) & (distance < high)
        by_distance[label] = _metrics(called, truth, errors, band)
    by_size = {}
    for label, (low, high) in SIZE_BANDS:
        # Absent frames belong to no size band; each band scores its visible frames.
        band = truth & (size >= low) & (size < high)
        by_size[label] = _metrics(called, truth, errors, band)
    teacher_visible = truth & (size >= 2.5)
    report: dict[str, Any] = {
        "threshold": threshold,
        "all": _metrics(called, truth, errors, everything),
        "teacher_visible": _metrics(called, truth, errors, teacher_visible | ~truth),
        "by_distance": by_distance,
        "by_size": by_size,
    }
    scenes = np.asarray(labels["scene_id"])
    names, index = np.unique(scenes, return_inverse=True)
    rows_of = [np.flatnonzero(index == i) for i in range(len(names))]
    random = np.random.default_rng(seed)
    accuracy: list[float] = []
    median: list[float] = []
    select = teacher_visible | ~truth
    for _ in range(bootstrap):
        picked = random.integers(0, len(names), len(names))
        rows = np.concatenate([rows_of[int(i)] for i in picked])
        value = _balanced(called[rows][select[rows]], truth[rows][select[rows]])
        if value is not None:
            accuracy.append(value)
        detected = (teacher_visible & called)[rows]
        if detected.any():
            median.append(float(np.median(errors[rows][detected])))
    report["intervals"] = {
        "scenes": len(names),
        "subset": "teacher_visible",
        "presence_balanced_accuracy": [
            float(np.percentile(accuracy, 2.5)),
            float(np.percentile(accuracy, 97.5)),
        ]
        if accuracy
        else None,
        "median_direction_error_deg": [
            float(np.percentile(median, 2.5)),
            float(np.percentile(median, 97.5)),
        ]
        if median
        else None,
    }
    return report
