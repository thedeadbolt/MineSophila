"""Is the goal stored? Metrics for the fan-shaped-body goal store (ADR 0032).

Angles are radians; reported errors are degrees. ``bump`` is the EPG heading-bump phase and
``goal`` the FC2 goal phase, both in bump units, where the bump turns ``k`` degrees per degree of
yaw. ``bearing`` is the egocentric honey bearing (positive right). A correct store writes
``goal = bump + k * bearing`` while honey is visible and holds it through occlusion, so that
``(goal - bump) / k`` recovers the hidden bearing.
"""

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray


def _wrap(angle: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.angle(np.exp(1j * np.asarray(angle, dtype=np.float64)))


def _since_sighting(
    visible: NDArray[np.bool_], mask: NDArray[np.bool_]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Frames since the last visible frame (0 while visible, -1 before any), and that frame."""
    since = np.full(visible.shape, -1, dtype=np.int64)
    last = np.full(visible.shape, -1, dtype=np.int64)
    for row in range(visible.shape[0]):
        seen: int | None = None
        for t in range(visible.shape[1]):
            if not mask[row, t]:
                continue
            if visible[row, t]:
                seen = t
            if seen is not None:
                since[row, t] = t - seen
                last[row, t] = seen
    return since, last


def onset_frames(
    visible: NDArray[np.bool_], presence: NDArray[np.bool_], mask: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """The first hidden frame after a visible one, while honey is present."""
    onset = np.zeros(visible.shape, dtype=np.bool_)
    onset[:, 1:] = visible[:, :-1] & ~visible[:, 1:] & presence[:, 1:] & mask[:, 1:]
    return onset


def error_by_time_since_occlusion(
    error: NDArray[np.floating],
    visible: NDArray[np.bool_],
    mask: NDArray[np.bool_],
    *,
    edges: Sequence[int] = (1, 5, 10, 20, 40, 80, 200),
) -> list[dict[str, float]]:
    """Mean error over hidden frames, binned by frames since the last sighting."""
    since, _ = _since_sighting(visible, mask)
    rows: list[dict[str, float]] = []
    for start, stop in pairwise(edges):
        chosen = mask & ~visible & (since >= start) & (since < stop)
        if chosen.any():
            rows.append(
                {
                    "from_frame": start,
                    "to_frame": stop,
                    "mean_error_deg": float(np.asarray(error)[chosen].mean()),
                    "frames": int(chosen.sum()),
                }
            )
    return rows


def goal_hold_metrics(
    goal: NDArray[np.floating],
    bump: NDArray[np.floating],
    bearing: NDArray[np.floating],
    visible: NDArray[np.bool_],
    mask: NDArray[np.bool_],
    bump_gain: float,
) -> dict[str, float]:
    """Write error (visible), hold drift and hold-decoded bearing error (hidden), world degrees."""
    goal, bump, bearing = (np.asarray(a, dtype=np.float64) for a in (goal, bump, bearing))
    seen = mask & visible
    since, last = _since_sighting(visible, mask)
    hidden = mask & ~visible & (since > 0)
    held = np.take_along_axis(goal, np.maximum(last, 0), axis=1)
    write = np.abs(_wrap(goal - bump - bump_gain * bearing)) / bump_gain
    drift = np.abs(_wrap(goal - held)) / bump_gain
    decoded = _wrap(goal - bump) / bump_gain
    decoded_error = np.abs(_wrap(decoded - bearing))

    def mean(values: NDArray[np.float64], chosen: NDArray[np.bool_]) -> float:
        return float(np.degrees(values[chosen]).mean()) if chosen.any() else float("nan")

    return {
        "write_error_deg": mean(write, seen),
        "hold_drift_deg": mean(drift, hidden),
        "hold_decoded_error_deg": mean(decoded_error, hidden),
        "visible_frames": float(seen.sum()),
        "hidden_frames": float(hidden.sum()),
    }


def stored_pattern_phase(
    weight: NDArray[np.floating], target: NDArray[np.integer], angles: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Phase of the plastic weights' profile over their target neurons, per (B, T).

    ``weight`` is (B, T, plastic edges), ``target`` the target neuron of each edge (an index into
    ``angles``). Targets without an angle are ignored.
    """
    angles = np.asarray(angles, dtype=np.float64)
    use = np.isfinite(angles[target])
    phase = np.exp(1j * np.where(use, angles[target], 0.0)) * use
    vector = np.asarray(weight, dtype=np.float64) @ phase
    return np.angle(vector)
