"""Perceptions for modular navigation (ADR 0038)."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.live.policy import Agent, Encoder
from fly_brain.models.perception_cnn import PerceptionCnn, PerceptionParameters
from fly_brain.navigation.interfaces import Perception
from fly_brain.navigation.types import CLEARANCE_MAX_BLOCKS, RAYS, Observation, Percept

#: The capture's longitude at the left image edge and its span (equirectangular-310x160-v1).
PANORAMA_LEFT_DEG = -155.0
PANORAMA_SPAN_DEG = 310.0


@dataclass
class BlindPerception:
    """The floor control: no honey information at all (never seen, no bearing, no distance)
    and clear space, so a controller behind it only searches. In a composite it supplies the
    honey while another perception supplies the walls and drops."""

    def reset(self) -> None:
        return None

    def perceive(self, observation: Observation) -> Percept:
        del observation
        return Percept(0.0, 0.0, None, np.full(2 * RAYS, CLEARANCE_MAX_BLOCKS, dtype=np.float32))


@dataclass
class OraclePerception:
    """The privileged truth as a percept: what perfect sight would report. It measures a
    controller apart from any learned perception; it is never a model of the fly. A visible
    honey's bearing is that of its visible part (pixel centroid), where the teacher aims; a
    hidden one's is its block centre.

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
        centroid = target.get("visible_centroid_xy")
        width = observation.frame.shape[1] if observation.frame.ndim == 3 else 0
        if seen and isinstance(centroid, list) and width > 0:
            # Aim at the visible part, as the teacher does (TrackBehaviour.aimPoint): its
            # centroid's longitude in the panorama, positive right (equirectangular-310x160-v1).
            x = float(cast(list[float], centroid)[0])
            bearing = PANORAMA_LEFT_DEG + PANORAMA_SPAN_DEG * x / width
        clearance = np.full(2 * RAYS, CLEARANCE_MAX_BLOCKS, dtype=np.float32)
        rays = cast(dict[str, Any], values.get("clearance") or {})
        walls, drops = rays.get("wall_blocks"), rays.get("drop_blocks")
        if isinstance(walls, list) and isinstance(drops, list):
            rays_list = [*cast(list[float], walls), *cast(list[float], drops)]
            clearance = np.asarray(rays_list, dtype=np.float32)
        return Percept(seen, bearing, float(np.hypot(dx, dz)), clearance)


@dataclass
class SmoothedPerception:
    """A decorator around any perception, for the stutter seen live:
    - **hold:** a sighting is kept for ``hold_ticks`` missed frames, so one dropped frame
      does not drop the honey;
    - **bearing averaging:** while seen, the bearing is an exponential moving average
      (``bearing_keep`` of the last value, on unit vectors, so it wraps at 180 degrees),
      which removes frame-to-frame jitter.
    The clearance passes through unchanged."""

    inner: Perception
    hold_ticks: int = 2
    bearing_keep: float = 0.5
    seen_above: float = 0.5
    _last: Percept | None = field(default=None, init=False)
    _misses: int = field(default=0, init=False)

    def reset(self) -> None:
        self.inner.reset()
        self._last, self._misses = None, 0

    def perceive(self, observation: Observation) -> Percept:
        raw = self.inner.perceive(observation)
        if raw.honey_seen >= self.seen_above:
            bearing = raw.honey_bearing_deg
            if self._last is not None and self._misses <= self.hold_ticks:
                old, new = np.radians(self._last.honey_bearing_deg), np.radians(bearing)
                k = self.bearing_keep
                x = k * np.cos(old) + (1 - k) * np.cos(new)
                y = k * np.sin(old) + (1 - k) * np.sin(new)
                bearing = float(np.degrees(np.arctan2(y, x)))
            self._last = Percept(raw.honey_seen, bearing, raw.honey_distance, raw.clearance_blocks)
            self._misses = 0
            return self._last
        self._misses += 1
        if self._last is not None and self._misses <= self.hold_ticks:
            held = self._last
            return Percept(
                held.honey_seen, held.honey_bearing_deg, held.honey_distance, raw.clearance_blocks
            )
        return raw


@dataclass
class CnnPerception:
    """The learned perception (navigation A, step 6): ``to_image`` turns a frame into the
    fly-eye image the network was trained on, and the network reports the percept. Per frame:
    memory is the navigator's (path integration)."""

    model: PerceptionCnn
    parameters: PerceptionParameters
    to_image: Callable[[NDArray[np.uint8]], NDArray[np.uint8]]

    def reset(self) -> None:
        return None

    def perceive(self, observation: Observation) -> Percept:
        image = np.asarray(self.to_image(observation.frame), dtype=np.uint8)[None]
        out = self.model.predict(self.parameters, image)
        return Percept(
            float(out.seen_probability[0]),
            float(out.bearing_deg[0]),
            float(out.distance_blocks[0]),
            np.asarray(out.clearance_blocks[0], dtype=np.float32),
            float(out.elevation_deg[0]),
        )


@dataclass
class ReadoutPerception:
    """An adapter: any end-to-end brain's honey readout as a perception. The brain (an
    ``Agent``: the connectome's ``BrainAgent``, for one) steps on its encoded frame; its
    presence probability and honey direction (forward, right, up) become the percept, and its
    actions are ignored. The readout has no distance, and no walls unless the brain has a
    clearance readout; compose it with another perception for those."""

    encoder: Encoder
    agent: Agent
    #: The run's selected presence threshold (endgame E3). Its logit is subtracted, so this
    #: threshold maps to 0.5, the navigator's.
    threshold: float = 0.5

    def reset(self) -> None:
        self.agent.reset()

    def perceive(self, observation: Observation) -> Percept:
        step = self.agent.step(self.encoder.encode(observation.frame, observation.senses))
        direction = np.asarray(step.direction, dtype=np.float64)
        bearing = float(np.degrees(np.arctan2(direction[1], direction[0])))
        clearance = (
            np.full(2 * RAYS, CLEARANCE_MAX_BLOCKS, dtype=np.float32)
            if step.clearance is None
            else ((1.0 - np.clip(step.clearance, 0.0, 1.0)) * CLEARANCE_MAX_BLOCKS).astype(
                np.float32
            )
        )
        presence = float(np.clip(step.presence_probability, 1e-6, 1 - 1e-6))
        shift = float(np.log(self.threshold / (1.0 - self.threshold)))
        seen = float(1.0 / (1.0 + np.exp(-(np.log(presence / (1.0 - presence)) - shift))))
        elevation = float(
            np.degrees(np.arctan2(direction[2], np.hypot(direction[0], direction[1])))
        )
        return Percept(seen, bearing, None, clearance, elevation)


@dataclass
class CompositePerception:
    """A composite: the honey (seen, bearing, distance) from ``honey``, the free space
    (clearance) from ``space``. For example the connectome's visual system for the honey, and
    the fly-eye CNN for walls and drops."""

    honey: Perception
    space: Perception

    def reset(self) -> None:
        self.honey.reset()
        self.space.reset()

    def perceive(self, observation: Observation) -> Percept:
        target = self.honey.perceive(observation)
        room = self.space.perceive(observation)
        return Percept(
            target.honey_seen,
            target.honey_bearing_deg,
            target.honey_distance,
            room.clearance_blocks,
        )
