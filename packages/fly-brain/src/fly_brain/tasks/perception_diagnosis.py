"""Why the fly does not see the honey: perception diagnostics, live and offline.

Every tick (live) or frame (offline) is a record with the truth (is the honey in view, how
large, how far) and what perception reported (seen, bearing). Detection rate (seen given
visible), false-alarm rate (seen given not visible) and bearing error are then broken down by:
- the honey's **distance** (``tasks.breakdown.DISTANCE_BANDS``) and **apparent size**: the
  eye's ommatidia are about 5° apart, so a honey under a few degrees is below its acuity;
- the **floor**: scenes draw their floor from eight blocks (dataset bias 11), and neither the
  scene record nor the live run names it, so the floor is measured from the fly-eye image
  itself (``image_context``) and grouped (``FloorGroups``), the same way for training frames
  and live frames;
- the **light** (sky level) and the honey's height.

``worst_moments`` picks the frames to look at: the largest honey perception missed and its
most confident false alarms.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fly_brain.tasks.breakdown import DISTANCE_BANDS
from fly_brain.tasks.perception_score import IN_VIEW_MIN_DEGREES, score_perception

#: PANORAMA_310: 310 degrees over 2480 pixels; equal-area at the horizon.
DEG_PER_PIXEL = 310.0 / 2480.0
#: The teacher's sighting rule: a honey of 2.5 degrees or more counts as in view.
SEEN_MIN_DEGREES = IN_VIEW_MIN_DEGREES
#: Fly-eye image rows (of 64) that see the floor near the fly, and the sky.
FLOOR_ROWS = slice(54, 62)
SKY_ROWS = slice(2, 10)
#: Apparent-size bands in degrees: (label, (low inclusive, high exclusive)).
SIZE_BANDS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("<2.5°", (0.0, 2.5)),
    ("2.5-5°", (2.5, 5.0)),
    ("5-10°", (5.0, 10.0)),
    ("10°+", (10.0, float("inf"))),
)


def size_deg_from_pixels(pixels: NDArray[np.floating]) -> NDArray[np.float64]:
    """The honey's apparent size, the side of a square of its visible solid angle, from its
    visible pixels on the full-resolution panorama (exact at the horizon; the dataset's
    ``visible_degrees`` uses each pixel's own solid angle)."""
    return np.sqrt(np.maximum(np.asarray(pixels, np.float64), 0.0)) * DEG_PER_PIXEL


def _band(value: float, bands: Sequence[tuple[str, tuple[float, float]]]) -> str:
    for label, (low, high) in bands:
        if low <= value < high:
            return label
    raise ValueError(f"{value} is in no band")


def distance_band(distance: float) -> str:
    return _band(distance, DISTANCE_BANDS)


def size_band(size_deg: float) -> str:
    return "not visible" if size_deg <= 0.0 else _band(size_deg, SIZE_BANDS)


def image_context(
    images: NDArray[np.uint8],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per fly-eye image (N, 64, W, 3): the median receptor values of the floor near the fly
    and of the sky, over the cells inside the eye's field (cells outside it are zero)."""

    def median(rows: slice) -> NDArray[np.float64]:
        part = np.asarray(images[:, rows], np.float64).reshape(len(images), -1, 3)
        inside = part.sum(-1) > 0
        out = np.zeros((len(images), 3))
        for i in range(len(images)):
            if inside[i].any():
                out[i] = np.median(part[i][inside[i]], axis=0)
        return out

    return median(FLOOR_ROWS), median(SKY_ROWS)


@dataclass(frozen=True)
class FloorGroups:
    """Floor colours (in receptor values) grouped by k-means; group 0 is the darkest."""

    centres: NDArray[np.float64]

    @classmethod
    def fit(cls, colours: NDArray[np.floating], k: int = 8, seed: int = 0) -> "FloorGroups":
        points = np.asarray(colours, np.float64)
        rng = np.random.default_rng(seed)
        # k-means++ seeding, then Lloyd iterations.
        centres = [points[rng.integers(len(points))]]
        for _ in range(1, k):
            d2 = np.min(((points[:, None] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            centres.append(points[rng.choice(len(points), p=d2 / d2.sum())])
        c = np.array(centres)
        for _ in range(100):
            labels = np.argmin(((points[:, None] - c[None]) ** 2).sum(-1), axis=1)
            moved = np.array(
                [points[labels == j].mean(0) if np.any(labels == j) else c[j] for j in range(k)]
            )
            if np.allclose(moved, c):
                break
            c = moved
        return cls(c[np.argsort(c.sum(-1))])

    def assign(self, colours: NDArray[np.floating]) -> NDArray[np.int64]:
        points = np.asarray(colours, np.float64)
        return np.argmin(((points[:, None] - self.centres[None]) ** 2).sum(-1), axis=1)

    def brightness(self, group: int) -> float:
        return float(self.centres[group].mean())

    def label(self, group: int) -> str:
        r, g, b = (round(float(v)) for v in self.centres[group])
        return f"F{group} ({r},{g},{b})"


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval of a rate; (0, 1) with no trials."""
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return float(centre - half), float(centre + half)


@dataclass(frozen=True)
class Row:
    """One group's standard perception metrics (``tasks.perception_score``, endgame E1d):
    detection and false alarms, and direction errors on every in-view frame, detected or
    not."""

    group: str
    visible: int
    detected: int
    detection_rate: float | None
    detection_interval: tuple[float, float]
    absent: int
    false_alarms: int
    false_alarm_rate: float | None
    azimuth_error_median: float | None
    elevation_error_median: float | None
    angular_error_median: float | None


def breakdown(
    groups: Sequence[str] | NDArray[np.str_],
    seen_probability: NDArray[np.floating],
    predicted_direction: NDArray[np.floating] | None,
    true_direction: NDArray[np.floating],
    visible: NDArray[np.bool_],
) -> list[Row]:
    """The standard metrics per group, in order of first appearance. ``visible`` is the
    standard in-view rule (``perception_score.in_view``); ``predicted_direction`` None scores
    detection only."""
    keys = np.asarray(groups).astype(str)
    seen = np.asarray(seen_probability, np.float64)
    view = np.asarray(visible, np.bool_)
    truth = np.asarray(true_direction, np.float64)
    rows: list[Row] = []
    for key in dict.fromkeys(keys.tolist()):
        mask = keys == key
        score = score_perception(
            seen[mask],
            None if predicted_direction is None else np.asarray(predicted_direction)[mask],
            truth[mask],
            view[mask],
            np.full(int(mask.sum()), np.nan),
        )
        shown, absent = int(score["in_view_frames"]), int(score["not_in_view_frames"])
        detected = round((score["detection_rate"] or 0.0) * shown)
        alarms = round((score["false_alarm_rate"] or 0.0) * absent)
        rows.append(
            Row(
                key,
                shown,
                detected,
                score["detection_rate"],
                wilson(detected, shown),
                absent,
                alarms,
                score["false_alarm_rate"],
                score["azimuth_error_deg_median"],
                score["elevation_error_deg_median"],
                score["angular_error_deg_median"],
            )
        )
    return rows


def worst_moments(
    size_deg: NDArray[np.floating], seen_probability: NDArray[np.floating], k: int = 3
) -> tuple[list[int], list[int]]:
    """The ``k`` largest honey in view (at least ``SEEN_MIN_DEGREES``) that perception missed,
    and its ``k`` most confident sightings with no honey in view, as indexes."""
    size = np.asarray(size_deg, np.float64)
    seen = np.asarray(seen_probability, np.float64)
    missed = np.flatnonzero((size >= SEEN_MIN_DEGREES) & (seen < 0.5))
    false = np.flatnonzero((size <= 0.0) & (seen >= 0.5))
    return (
        sorted(missed[np.argsort(-size[missed], kind="stable")][:k].tolist()),
        sorted(false[np.argsort(-seen[false], kind="stable")][:k].tolist()),
    )


def markdown_table(rows: Sequence[Row], title: str) -> str:
    """The standard metrics as a table; direction errors are medians over every in-view
    tick, detected or not."""

    def pct(value: float | None) -> str:
        return "—" if value is None else f"{100 * value:.0f}%"

    def deg(value: float | None) -> str:
        return "—" if value is None else f"{value:.0f}°"

    lines = [
        f"| {title} | In view (ticks) | Detected | 95% interval | Not in view (ticks) "
        "| False alarms | Azimuth error | Elevation error | 3D error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        low, high = row.detection_interval
        interval = f"{100 * low:.0f}-{100 * high:.0f}%" if row.visible else "—"
        lines.append(
            f"| {row.group} | {row.visible} | {pct(row.detection_rate)} | {interval} "
            f"| {row.absent} | {pct(row.false_alarm_rate)} | {deg(row.azimuth_error_median)} "
            f"| {deg(row.elevation_error_median)} | {deg(row.angular_error_median)} |"
        )
    return "\n".join(lines)
