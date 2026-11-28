"""The data passed between the parts of a modular policy (ADR 0038)."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Clearance ray directions in degrees, positive to the right: 9 wall rays, then the same 9
#: for drops (ADR 0034).
RAY_OFFSETS_DEG = np.array([-80, -60, -40, -20, 0, 20, 40, 60, 80], dtype=np.float64)
RAYS = RAY_OFFSETS_DEG.size
AHEAD_RAY = 4
CLEARANCE_MAX_BLOCKS = 6.0
#: Motor limits the commands keep to (the teacher's units).
MAX_TURN_RATE = 9.0
MAX_FORWARD = 1.0


@dataclass(frozen=True)
class Observation:
    """One tick as the game sends it: the panorama frame, the body senses and, on a privileged
    connection, the truth and the teacher's label (used only by the oracle, DAgger recording
    and scoring, never by a model)."""

    frame: NDArray[np.uint8]
    senses: Mapping[str, Any]
    truth: Mapping[str, Any] | None = None
    teacher_label: Any = None


@dataclass(frozen=True)
class Percept:
    """What perception reports. ``honey_seen`` is a probability; ``honey_bearing_deg`` is the
    azimuth, positive to the right, and ``honey_elevation_deg`` the elevation, positive up
    (None when the perception has no elevation; endgame E1d); ``clearance_blocks`` holds 9 wall
    then 9 drop distances."""

    honey_seen: float
    honey_bearing_deg: float
    honey_distance: float | None
    clearance_blocks: NDArray[np.float32]
    honey_elevation_deg: float | None = None

    def free_blocks(self) -> NDArray[np.float64]:
        """Per ray, the nearer of wall and drop."""
        values = np.asarray(self.clearance_blocks, dtype=np.float64)
        return np.minimum(values[:RAYS], values[RAYS:])


@dataclass(frozen=True)
class Command:
    """Forward speed (0 to 1) and turn rate (degrees per tick, positive right)."""

    forward: float
    turn_rate: float

    def bounded(self) -> "Command":
        return Command(
            float(np.clip(self.forward, 0.0, MAX_FORWARD)),
            float(np.clip(self.turn_rate, -MAX_TURN_RATE, MAX_TURN_RATE)),
        )
