"""How long a model's state carries its history (audit 8), without gradients.

For each clip and each start frame ``k``, the model is run on the whole clip and again from
frame ``k`` starting at rest. The difference of their outputs, ``lag`` frames after ``k``,
relative to the outputs' mean size, says how much frames before ``k`` still matter. The
horizon is the first lag from which it stays below ``threshold``. Truncated backpropagation
over windows shorter than the horizon cannot teach what the state keeps.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

Run = Callable[[NDArray[np.float32], NDArray[np.bool_]], NDArray[np.floating]]


def state_memory(
    run: Run,
    features: NDArray[np.float32],
    mask: NDArray[np.bool_],
    *,
    starts: Sequence[int],
    lags: int,
    threshold: float = 0.05,
) -> dict[str, Any]:
    """``run(features (B, T, F), mask (B, T)) -> outputs (B, T, ...)``; clips shorter than
    ``k + lags`` are left out of start ``k``."""
    full = np.asarray(run(features, mask), dtype=np.float64)
    report: dict[str, Any] = {"threshold": threshold, "lags": lags, "starts": {}}
    lengths = mask.sum(axis=1)
    for start in starts:
        rows = np.flatnonzero(lengths >= start + lags)
        if rows.size == 0:
            report["starts"][str(start)] = {
                "clips": 0,
                "relative_difference": None,
                "horizon": None,
            }
            continue
        window = slice(start, start + lags)
        reset = np.asarray(run(features[rows, start:], mask[rows, start:]), dtype=np.float64)
        reference = full[rows, window]
        difference = np.abs(reference - reset[:, :lags]).reshape(rows.size, lags, -1)
        scale = max(float(np.mean(np.abs(reference))), 1e-12)
        curve = (difference.mean(axis=(0, 2)) / scale).tolist()
        below = np.asarray(curve) < threshold
        horizon = next((lag for lag in range(lags) if below[lag:].all()), None)
        report["starts"][str(start)] = {
            "clips": int(rows.size),
            "relative_difference": curve,
            "horizon": horizon,
        }
    return report
