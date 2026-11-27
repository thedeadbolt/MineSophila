"""How much of the honey's signal reaches each stage of a connectome model (approach issue 7).

Each stage's per-neuron activity is compared between frames with the honey visible and frames
without it. ``relative_signal`` is the mean absolute difference of the per-neuron means over
the stage's overall mean activity. A stage near zero carries nothing about the honey: with
weak rate neurons, a signal that is clear at the photoreceptors can fade over the eight or so
synapses to the steering outputs.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class StageSignal:
    """Per-neuron sums of |activity| on visible and absent frames, added chunk by chunk."""

    neurons: int
    _on: NDArray[np.float64] = field(init=False)
    _off: NDArray[np.float64] = field(init=False)
    _counts: list[int] = field(default_factory=lambda: [0, 0])

    def __post_init__(self) -> None:
        self._on = np.zeros(self.neurons)
        self._off = np.zeros(self.neurons)

    def add(
        self, activity: NDArray[np.floating], visible: NDArray[np.bool_], mask: NDArray[np.bool_]
    ) -> None:
        values = np.abs(np.asarray(activity, dtype=np.float64))
        seen, absent = visible & mask, ~visible & mask
        self._on += values[seen].sum(axis=0)
        self._off += values[absent].sum(axis=0)
        self._counts[0] += int(seen.sum())
        self._counts[1] += int(absent.sum())

    def report(self, stages: Mapping[str, NDArray[np.integer]]) -> dict[str, dict[str, Any]]:
        seen, absent = self._counts
        result: dict[str, dict[str, Any]] = {}
        for name, indexes in stages.items():
            if seen == 0 or absent == 0 or len(indexes) == 0:
                result[name] = {"neurons": len(indexes), "relative_signal": None}
                continue
            on, off = self._on[indexes] / seen, self._off[indexes] / absent
            overall = (self._on[indexes].sum() + self._off[indexes].sum()) / (
                (seen + absent) * len(indexes)
            )
            result[name] = {
                "neurons": len(indexes),
                "visible_mean_abs": float(on.mean()),
                "absent_mean_abs": float(off.mean()),
                "relative_signal": float(np.abs(on - off).mean() / max(overall, 1e-12)),
            }
        return result


def stage_signal(
    activity: NDArray[np.floating],
    stages: Mapping[str, NDArray[np.integer]],
    visible: NDArray[np.bool_],
    mask: NDArray[np.bool_],
) -> dict[str, dict[str, Any]]:
    """``activity`` (B, T, N) of the neurons ``stages`` index; ``visible`` and ``mask`` (B, T)."""
    accumulator = StageSignal(activity.shape[-1])
    accumulator.add(activity, visible, mask)
    return accumulator.report(stages)


def _auc(scores: NDArray[np.float64], labels: NDArray[np.bool_]) -> float:
    order = np.argsort(scores)
    ranks = np.empty(scores.size)
    ranks[order] = np.arange(1, scores.size + 1)
    positive = labels.sum()
    negative = labels.size - positive
    if positive == 0 or negative == 0:
        return float("nan")
    return float((ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative))


def _held_out_scores(
    features: NDArray[np.floating],
    labels: NDArray[np.bool_],
    clips: NDArray[np.integer],
    alpha: float,
) -> NDArray[np.float64]:
    values = np.asarray(features, dtype=np.float64)
    names = np.unique(clips)
    half = np.isin(clips, names[::2])
    target = labels.astype(np.float64) - labels.mean()
    scores = np.zeros(labels.size)
    for train in (half, ~half):
        x = values[train]
        mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
        x = (x - mean) / scale
        weights = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ target[train])
        scores[~train] = ((values[~train] - mean) / scale) @ weights
    return scores


def decodability(
    features: NDArray[np.floating],
    labels: NDArray[np.bool_],
    clips: NDArray[np.integer],
    *,
    alpha: float = 1.0,
) -> float:
    """Held-out AUC of a ridge readout of ``labels`` from ``features`` (frames, F), fitted on
    half the clips and scored on the other half, both ways (frames of a clip stay together)."""
    return _auc(_held_out_scores(features, labels, clips, alpha), labels)


def decodability_interval(
    features: NDArray[np.floating],
    labels: NDArray[np.bool_],
    clips: NDArray[np.integer],
    *,
    alpha: float = 1.0,
    bootstrap: int = 500,
    seed: int = 0,
) -> tuple[float, float, float]:
    """``decodability`` with a 95% interval from resampling whole clips (frames of a clip are
    correlated, so frames are not independent samples)."""
    scores = _held_out_scores(features, labels, clips, alpha)
    point = _auc(scores, labels)
    names, index = np.unique(clips, return_inverse=True)
    rows: list[NDArray[np.int64]] = [np.flatnonzero(index == i) for i in range(names.size)]
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(bootstrap):
        picked = rng.integers(0, names.size, names.size).tolist()
        chosen: NDArray[np.int64] = np.concatenate([rows[int(i)] for i in picked])
        value = _auc(scores[chosen], labels[chosen])
        if np.isfinite(value):
            draws.append(value)
    if not draws:
        return point, float("nan"), float("nan")
    low, high = np.percentile(draws, [2.5, 97.5])
    return point, float(low), float(high)


@dataclass(frozen=True)
class PrincipalProjection:
    """The top principal components of a stage's activity (vision-to-steering issue 7). A
    fixed random projection to 256 dimensions diluted large stages (30,129 optic-lobe neurons)
    far more than small ones (36 steering outputs); the strongest directions do not. Averaging
    each cell type would not do either: it removes which columns are active, the honey's side."""

    mean: NDArray[np.float64]
    basis: NDArray[np.float64]  # (neurons, components)

    @classmethod
    def fit(cls, activity: NDArray[np.floating], *, components: int = 128) -> "PrincipalProjection":
        values = np.asarray(activity, dtype=np.float64)
        mean = values.mean(axis=0)
        _, _, vt = np.linalg.svd(values - mean, full_matrices=False)
        keep = min(components, values.shape[1], vt.shape[0])
        return cls(mean, vt[:keep].T)

    def apply(self, activity: NDArray[np.floating]) -> NDArray[np.float64]:
        return (np.asarray(activity, dtype=np.float64) - self.mean) @ self.basis
