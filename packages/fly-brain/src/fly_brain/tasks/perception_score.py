"""The standard perception metrics (endgame E1d, ADR 0040): one definition for every model.

Every perception model (the fly-eye CNN, the connectome readout, any other) and every report
(``train-perception``, the connectome clip reports, ``diagnose-perception``, the endgame
gates) scores perception with ``score_perception``. Before this, each benchmark had its own
statistic, angle and frame set, and the numbers were not comparable.

**Honey in view:** visible and at least ``IN_VIEW_MIN_DEGREES`` (2.5°, the teacher's sighting
rule), for every model.

**Detection,** at ``threshold`` on the model's seen probability:
- ``detection_rate`` = seen given in view;
- ``false_alarm_rate`` = seen given not in view;
- ``balanced_accuracy`` = their mean (detection rate and 1 minus false-alarm rate).

Each rate has a 95% Wilson interval (over frames); with ``scene_ids`` the detection rate also
gets a 95% interval bootstrapped over scenes (``detection_rate_scene_interval``), since frames
within a scene are correlated.

**Direction,** on **every in-view frame, detected or not**, so every model is scored on the
same frames (scoring only detected frames favours a model that misses hard targets).
Directions are 3D unit vectors in the fly's frame (forward, right, up):
- ``azimuth_error_deg``: the horizontal angle, wrapped to [0, 180]: what the navigator turns
  by;
- ``elevation_error_deg``: the vertical angle;
- ``angular_error_deg``: the 3D angle between the two vectors.

Each is reported as ``_mean``, ``_median`` and ``_p90``, in degrees. With ``scene_ids``, the
medians get 95% intervals bootstrapped over scenes (frames within a scene are correlated).

**Also reported, not the headline:** the confusion counts behind the rates
(``true_positives`` and so on), and ``azimuth_error_deg_median_detected``, the median yaw error
on the model's correctly detected frames only, with ``detected_direction_frames``. Its frame
set differs per model, so it is read next to the detection rate.

**By distance:** the same metrics per band (``tasks.breakdown.DISTANCE_BANDS``).
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.tasks.breakdown import DISTANCE_BANDS

IN_VIEW_MIN_DEGREES = 2.5
ERRORS = ("azimuth_error_deg", "elevation_error_deg", "angular_error_deg")
BOOTSTRAP_RESAMPLES = 1000


def unit_direction(
    azimuth_deg: NDArray[np.floating], elevation_deg: NDArray[np.floating]
) -> NDArray[np.float64]:
    """(forward, right, up) unit vectors; positive azimuth is to the right, positive elevation
    up."""
    azimuth = np.radians(np.asarray(azimuth_deg, np.float64))
    elevation = np.radians(np.asarray(elevation_deg, np.float64))
    return np.stack(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ],
        axis=-1,
    )


def angles_deg(
    vectors: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Azimuth and elevation, in degrees, of (forward, right, up) vectors."""
    v = np.asarray(vectors, np.float64)
    azimuth = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    elevation = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return azimuth, elevation


def in_view(visible: NDArray[np.bool_], visible_degrees: NDArray[np.floating]) -> NDArray[np.bool_]:
    """Honey in view: visible and at least ``IN_VIEW_MIN_DEGREES``."""
    return np.asarray(visible, np.bool_) & (
        np.asarray(visible_degrees, np.float64) >= IN_VIEW_MIN_DEGREES
    )


def _wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float] | None:
    if trials == 0:
        return None
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return float(centre - half), float(centre + half)


def _errors(
    predicted: NDArray[np.float64], truth: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    p = predicted / np.maximum(np.linalg.norm(predicted, axis=-1, keepdims=True), 1e-12)
    t = truth / np.maximum(np.linalg.norm(truth, axis=-1, keepdims=True), 1e-12)
    p_az, p_el = angles_deg(p)
    t_az, t_el = angles_deg(t)
    return {
        "azimuth_error_deg": np.abs((p_az - t_az + 180.0) % 360.0 - 180.0),
        "elevation_error_deg": np.abs(p_el - t_el),
        "angular_error_deg": np.degrees(np.arccos(np.clip((p * t).sum(-1), -1.0, 1.0))),
    }


def _error_summary(
    name: str,
    values: NDArray[np.float64] | None,
    scenes: NDArray[Any] | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if values is None or values.size == 0:
        return {f"{name}_{stat}": None for stat in ("mean", "median", "p90", "median_interval")}
    interval: tuple[float, float] | None = None
    if scenes is not None and np.unique(scenes).size > 1:
        names = np.unique(scenes)
        groups: list[NDArray[np.float64]] = [values[scenes == s] for s in names]
        picks: list[list[int]] = rng.integers(
            0, len(groups), (BOOTSTRAP_RESAMPLES, len(groups))
        ).tolist()
        medians = np.asarray(
            [float(np.median(np.concatenate([groups[i] for i in pick]))) for pick in picks],
            dtype=np.float64,
        )
        interval = (float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5)))
    return {
        f"{name}_mean": float(values.mean()),
        f"{name}_median": float(np.median(values)),
        f"{name}_p90": float(np.percentile(values, 90)),
        f"{name}_median_interval": interval,
    }


def _scene_rate_interval(
    seen: NDArray[np.bool_],
    view: NDArray[np.bool_],
    scene_ids: NDArray[Any] | None,
    rng: np.random.Generator,
) -> tuple[float, float] | None:
    """The detection rate's 95% interval bootstrapped over scenes (endgame E2's precision)."""
    if scene_ids is None or not view.any():
        return None
    names = np.unique(scene_ids[view])
    if names.size < 2:
        return None
    hits = np.asarray([int((seen & view & (scene_ids == s)).sum()) for s in names], np.float64)
    totals = np.asarray([int((view & (scene_ids == s)).sum()) for s in names], np.float64)
    picks = rng.integers(0, names.size, (BOOTSTRAP_RESAMPLES, names.size))
    rates = hits[picks].sum(axis=1) / np.maximum(totals[picks].sum(axis=1), 1.0)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def _summary(
    seen: NDArray[np.bool_],
    view: NDArray[np.bool_],
    errors: dict[str, NDArray[np.float64]] | None,
    scene_ids: NDArray[Any] | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    shown, absent = int(view.sum()), int((~view).sum())
    detected, alarms = int((seen & view).sum()), int((seen & ~view).sum())
    detection = detected / shown if shown else None
    false_alarm = alarms / absent if absent else None
    out: dict[str, Any] = {
        "frames": int(view.size),
        "in_view_frames": shown,
        "not_in_view_frames": absent,
        "true_positives": detected,
        "false_negatives": shown - detected,
        "false_positives": alarms,
        "true_negatives": absent - alarms,
        "detection_rate": detection,
        "detection_rate_interval": _wilson(detected, shown),
        "detection_rate_scene_interval": _scene_rate_interval(seen, view, scene_ids, rng),
        "false_alarm_rate": false_alarm,
        "false_alarm_rate_interval": _wilson(alarms, absent),
        "balanced_accuracy": None
        if detection is None or false_alarm is None
        else (detection + 1.0 - false_alarm) / 2.0,
    }
    hit = seen & view
    out["detected_direction_frames"] = int(hit.sum()) if errors is not None else 0
    out["azimuth_error_deg_median_detected"] = (
        float(np.median(errors["azimuth_error_deg"][hit]))
        if errors is not None and hit.any()
        else None
    )
    for name in ERRORS:
        out.update(
            _error_summary(
                name,
                None if errors is None else errors[name][view],
                None if scene_ids is None else np.asarray(scene_ids)[view],
                rng,
            )
        )
    return out


def score_perception(
    seen_probability: NDArray[np.floating],
    predicted_direction: NDArray[np.floating] | None,
    true_direction: NDArray[np.floating],
    honey_in_view: NDArray[np.bool_],
    distance: NDArray[np.floating],
    *,
    threshold: float = 0.5,
    scene_ids: Sequence[Any] | NDArray[Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """The standard perception metrics (module docstring). ``predicted_direction`` None scores
    detection only (a model without a direction readout)."""
    seen = np.asarray(seen_probability, np.float64) >= threshold
    view = np.asarray(honey_in_view, np.bool_)
    errors = (
        None
        if predicted_direction is None
        else _errors(
            np.asarray(predicted_direction, np.float64), np.asarray(true_direction, np.float64)
        )
    )
    scenes = None if scene_ids is None else np.asarray(scene_ids)
    rng = np.random.default_rng(seed)
    out = {"threshold": float(threshold), **_summary(seen, view, errors, scenes, rng)}
    far = np.asarray(distance, np.float64)
    bands: dict[str, Any] = {}
    for label, (low, high) in DISTANCE_BANDS:
        with np.errstate(invalid="ignore"):
            band = (far >= low) & (far < high)
        if not band.any():
            continue
        bands[label] = _summary(
            seen[band],
            view[band],
            None if errors is None else {k: v[band] for k, v in errors.items()},
            None if scenes is None else scenes[band],
            rng,
        )
    out["by_distance"] = bands
    return out
