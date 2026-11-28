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

#: PANORAMA_310: 310 degrees over 2480 pixels; equal-area at the horizon.
DEG_PER_PIXEL = 310.0 / 2480.0
#: The teacher's sighting rule: a honey of 2.5 degrees or more counts as in view.
SEEN_MIN_DEGREES = 2.5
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
    group: str
    visible: int
    detected: int
    detection_rate: float | None
    detection_interval: tuple[float, float]
    absent: int
    false_alarms: int
    false_alarm_rate: float | None
    bearing_error_median: float | None


def breakdown(
    groups: Sequence[str] | NDArray[np.str_],
    seen: NDArray[np.bool_],
    visible: NDArray[np.bool_],
    bearing_error: NDArray[np.floating],
) -> list[Row]:
    """Detection rate (seen | visible), false-alarm rate (seen | not visible) and the median
    bearing error of detected honey, per group, in order of first appearance."""
    keys = np.asarray(groups).astype(str)
    seen, visible = np.asarray(seen, np.bool_), np.asarray(visible, np.bool_)
    error = np.asarray(bearing_error, np.float64)
    rows: list[Row] = []
    for key in dict.fromkeys(keys.tolist()):
        mask = keys == key
        shown, absent = mask & visible, mask & ~visible
        detected, alarms = int((shown & seen).sum()), int((absent & seen).sum())
        errors = error[shown & seen]
        errors = errors[np.isfinite(errors)]
        rows.append(
            Row(
                key,
                int(shown.sum()),
                detected,
                detected / int(shown.sum()) if shown.any() else None,
                wilson(detected, int(shown.sum())),
                int(absent.sum()),
                alarms,
                alarms / int(absent.sum()) if absent.any() else None,
                float(np.median(errors)) if errors.size else None,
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
    def pct(value: float | None) -> str:
        return "—" if value is None else f"{100 * value:.0f}%"

    lines = [
        f"| {title} | Honey in view (ticks) | Detected | 95% interval | No honey (ticks) "
        "| False alarms | Bearing error (median) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        low, high = row.detection_interval
        interval = f"{100 * low:.0f}-{100 * high:.0f}%" if row.visible else "—"
        error = "—" if row.bearing_error_median is None else f"{row.bearing_error_median:.0f}°"
        lines.append(
            f"| {row.group} | {row.visible} | {pct(row.detection_rate)} | {interval} "
            f"| {row.absent} | {pct(row.false_alarm_rate)} | {error} |"
        )
    return "\n".join(lines)
