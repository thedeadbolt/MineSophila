"""When the fly has reached the honey (#52).

The old rule, the teacher's ``TrackBehaviour.reached``, counted the feet within 1.5 blocks of
the honey block's centre horizontally. That ignores height and walls: standing at the foot of a
raised honey's column, or beside a wall with the honey behind it, counted.

Here the fly has reached the honey when its **eye** (1.62 blocks above the feet) is within
``reach_blocks`` of the nearest point of the honey block, in 3D, **and** the honey is in view
(visible pixels above zero), so a wall between them does not count."""

from collections.abc import Sequence

import numpy as np

EYE_HEIGHT_BLOCKS = 1.62
REACH_BLOCKS = 1.5


def eye_distance(feet: Sequence[float], honey_centre: Sequence[float]) -> float:
    """Distance from the eye to the nearest point of the unit honey block, in blocks."""
    eye = np.array([feet[0], feet[1] + EYE_HEIGHT_BLOCKS, feet[2]], dtype=np.float64)
    centre = np.asarray(honey_centre, dtype=np.float64)
    nearest = np.clip(eye, centre - 0.5, centre + 0.5)
    return float(np.linalg.norm(eye - nearest))


def reached(
    feet: Sequence[float],
    honey_centre: Sequence[float],
    *,
    visible_pixels: float,
    reach_blocks: float = REACH_BLOCKS,
) -> bool:
    return visible_pixels > 0 and eye_distance(feet, honey_centre) <= reach_blocks


def honey_bearing(
    feet: Sequence[float], yaw_deg: float, honey_centre: Sequence[float]
) -> tuple[float, float, float]:
    """Where the honey's centre lies from the fly, exactly as the mod labels clip frames
    (``ClipLabels.bearing``): degrees right of its facing, degrees above the horizon from the
    eye, and blocks from the eye. Minecraft's facing at yaw 0 is +z, and its right is -x."""
    dx = float(honey_centre[0]) - float(feet[0])
    dy = float(honey_centre[1]) - (float(feet[1]) + EYE_HEIGHT_BLOCKS)
    dz = float(honey_centre[2]) - float(feet[2])
    yaw = np.radians(yaw_deg)
    forward = -np.sin(yaw) * dx + np.cos(yaw) * dz
    right = -np.cos(yaw) * dx - np.sin(yaw) * dz
    horizontal = float(np.hypot(dx, dz))
    return (
        float(np.degrees(np.arctan2(right, forward))),
        float(np.degrees(np.arctan2(dy, horizontal))),
        float(np.hypot(horizontal, dy)),
    )
