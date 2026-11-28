"""Perceptions for modular navigation (ADR 0038)."""

from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from fly_brain.navigation.types import CLEARANCE_MAX_BLOCKS, RAYS, Observation, Percept


@dataclass
class OraclePerception:
    """The privileged truth as a percept: what perfect sight would report. It measures a
    controller apart from any learned perception; it is never a model of the fly.

    ``visible_pixels`` is the teacher's visibility measure (pixels of unoccluded honey);
    ``min_pixels`` approximates its sighting rule."""

    min_pixels: float = 4.0

    def reset(self) -> None:
        return None

    def perceive(self, observation: Observation) -> Percept:
        truth = observation.truth
        if truth is None:
            raise ValueError("the oracle perception needs a privileged connection's truth")
        values: dict[str, Any] = dict(truth)
        feet = cast(list[float], values["position"])
        honey = cast(list[float], values["target_center"])
        dx, dz = honey[0] - feet[0], honey[2] - feet[2]
        heading = np.degrees(np.arctan2(-dx, dz))
        bearing = float((heading - float(values["yaw"]) + 180.0) % 360.0 - 180.0)
        target = cast(dict[str, Any], values.get("target") or {})
        pixels = target.get("visible_pixels")
        seen = 1.0 if isinstance(pixels, int | float) and pixels >= self.min_pixels else 0.0
        clearance = np.full(2 * RAYS, CLEARANCE_MAX_BLOCKS, dtype=np.float32)
        rays = cast(dict[str, Any], values.get("clearance") or {})
        walls, drops = rays.get("wall_blocks"), rays.get("drop_blocks")
        if isinstance(walls, list) and isinstance(drops, list):
            rays_list = [*cast(list[float], walls), *cast(list[float], drops)]
            clearance = np.asarray(rays_list, dtype=np.float32)
        return Percept(seen, bearing, float(np.hypot(dx, dz)), clearance)
