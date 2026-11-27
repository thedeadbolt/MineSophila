"""One action (teacher imitation) evaluator for every model (audit 9).

The connectome, the receptor GRU, the senses-only GRU and the CNN + GRU are all scored here,
on the same frames: every clip of the split (no-honey clips included), every teacher-labelled
frame except the ones after the honey was reached (dataset bias 10), and the same command
columns. Scores are split by visibility (the teacher's rule), by the teacher's belief, by clip
type and by the honey's distance, and the error and turn agreement get 95% intervals that
resample whole scenes (dataset bias 12). ``summarize_seeds`` gives the spread over seeds; no
comparison is reported from fewer than three.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.models.connectome_clips import action_metrics
from fly_brain.tasks.breakdown import DISTANCE_BANDS

EVALUATOR = "fly-brain-action-evaluation-v1"
COLUMNS = (0, 2, 3)
NAMES = ("forward", "turn_rate", "pitch_rate")
_BELIEFS = {"none": 0, "memory": 1, "seen": 2}


@dataclass(frozen=True)
class ActionEvaluation:
    """A split's clips laid out (B, T) as ``CachedClipDataset.batch(split)``."""

    actions: NDArray[np.float32]  # (B, T, 6) teacher commands
    mask: NDArray[np.bool_]  # (B, T) scored frames
    visible: NDArray[np.bool_]  # (B, T)
    belief: NDArray[np.int8]  # (B, T), -1 unknown
    planned: NDArray[np.bool_]  # (B, T), the teacher's command was planned over its map
    distance: NDArray[np.float32]  # (B, T), NaN unknown
    clip_types: tuple[str, ...]  # (B,)
    scene_ids: tuple[str, ...]  # (B,)


def fit_steps(values: NDArray[Any], steps: int) -> NDArray[Any]:
    """Cut or zero-pad (B, T, ...) predictions to ``steps`` frames."""
    if values.shape[1] >= steps:
        return values[:, :steps]
    width = [(0, 0), (0, steps - values.shape[1])] + [(0, 0)] * (values.ndim - 2)
    return np.pad(values, width)


def _score_columns(
    predicted: NDArray[np.floating],
    layout: ActionEvaluation,
    mask: NDArray[np.bool_],
    columns: tuple[int, ...] = COLUMNS,
    names: tuple[str, ...] = NAMES,
) -> dict[str, Any] | None:
    chosen = layout.mask & mask
    if not chosen.any():
        return None
    return action_metrics(predicted, layout.actions, chosen, columns=columns, names=names)


def evaluate_clip_actions(
    predicted: NDArray[np.floating],
    layout: ActionEvaluation,
    *,
    bootstrap: int = 1000,
    seed: int = 0,
    columns: tuple[int, ...] = COLUMNS,
    names: tuple[str, ...] = NAMES,
) -> dict[str, Any]:
    """Scores of ``predicted`` (B, T, len(columns)) in teacher units: forward, turn rate and
    pitch rate by default; a model that holds its head level drives forward and turn only
    (vision-to-steering issue 5). Turn agreement needs the turn column."""
    if len(columns) != len(names) or "turn_rate" not in names:
        raise ValueError("columns and names must match and include turn_rate")
    values = fit_steps(np.asarray(predicted, dtype=np.float64), layout.mask.shape[1])
    if values.shape[:2] != layout.mask.shape or values.shape[2] != len(columns):
        raise ValueError(f"predictions must have shape {(*layout.mask.shape, len(columns))}")
    everything = np.ones_like(layout.mask)
    types = np.asarray(layout.clip_types)

    def _score(
        predicted: NDArray[np.floating], layout: ActionEvaluation, mask: NDArray[np.bool_]
    ) -> dict[str, Any] | None:
        return _score_columns(predicted, layout, mask, columns, names)

    report: dict[str, Any] = {
        "evaluator": EVALUATOR,
        "columns": list(names),
        "all": _score(values, layout, everything),
        "visible": _score(values, layout, layout.visible),
        "hidden": _score(values, layout, ~layout.visible),
        # Approach issue 4: ticks the teacher planned over its map, a student cannot copy.
        "planned": _score(values, layout, layout.planned),
        "not_planned": _score(values, layout, ~layout.planned),
        "by_belief": {
            name: _score(values, layout, layout.belief == code) for name, code in _BELIEFS.items()
        },
        "by_clip_type": {
            name: _score(values, layout, (types == name)[:, None])
            for name in sorted(set(layout.clip_types))
        },
    }
    with np.errstate(invalid="ignore"):
        report["by_distance"] = {
            label: _score(values, layout, (layout.distance >= low) & (layout.distance < high))
            for label, (low, high) in DISTANCE_BANDS
        }
    report["scene_intervals"] = _scene_intervals(values, layout, bootstrap, seed, columns, names)
    return report


def _scene_intervals(
    values: NDArray[np.float64],
    layout: ActionEvaluation,
    bootstrap: int,
    seed: int,
    columns: tuple[int, ...] = COLUMNS,
    names: tuple[str, ...] = NAMES,
) -> dict[str, Any]:
    scenes, index = np.unique(np.asarray(layout.scene_ids, dtype=np.str_), return_inverse=True)
    rows_of: list[NDArray[np.int64]] = [np.flatnonzero(index == i) for i in range(scenes.size)]
    truth = layout.actions[..., list(columns)]
    random = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {f"{name}_mean_absolute_error": [] for name in names}
    samples["turn_direction_agreement"] = []
    turn = names.index("turn_rate")
    for _ in range(bootstrap):
        picked = random.integers(0, scenes.size, scenes.size).tolist()
        rows: NDArray[np.int64] = np.concatenate([rows_of[int(i)] for i in picked])
        mask = layout.mask[rows]
        if not mask.any():
            continue
        error = np.abs(values[rows] - truth[rows])[mask]
        for column, name in enumerate(names):
            samples[f"{name}_mean_absolute_error"].append(float(error[:, column].mean()))
        turning = np.abs(truth[rows][mask][:, turn]) > 1.0
        if turning.any():
            guess: NDArray[np.float64] = values[rows][mask][turning, turn]
            real: NDArray[np.float64] = np.asarray(truth[rows][mask][turning, turn], np.float64)
            agreement = np.sign(guess) == np.sign(real)
            samples["turn_direction_agreement"].append(float(agreement.mean()))
    return {
        "scenes": int(scenes.size),
        "bootstrap": bootstrap,
        **{
            name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
            for name, v in samples.items()
        },
    }


def _leaves(value: object, prefix: str = "") -> dict[str, float]:
    if isinstance(value, bool):
        return {}
    if isinstance(value, int | float):
        return {prefix: float(value)}
    if isinstance(value, Mapping):
        found: dict[str, float] = {}
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            found.update(_leaves(item, f"{prefix}.{key}" if prefix else str(key)))  # pyright: ignore[reportUnknownArgumentType]
        return found
    return {}


def summarize_seeds(reports: Sequence[Mapping[str, Any]], minimum: int = 3) -> dict[str, Any]:
    """Mean, standard deviation and range over seeds of every number in ``test_actions``."""
    if len(reports) < minimum:
        raise ValueError(f"a comparison needs at least three seeds ({minimum}); got {len(reports)}")
    seeds = [report.get("training", {}).get("seed") for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"the runs repeat a seed: {seeds}")
    values = [_leaves(report["test_actions"]) for report in reports]
    common: set[str] = set(values[0])
    for found in values[1:]:
        common &= set(found)
    keys = sorted(common)
    summary: dict[str, Any] = {}
    for key in keys:
        numbers = np.array([v[key] for v in values])
        summary[key] = {
            "seeds": len(numbers),
            "mean": float(numbers.mean()),
            "std": float(numbers.std(ddof=1)),
            "min": float(numbers.min()),
            "max": float(numbers.max()),
        }
    return summary
