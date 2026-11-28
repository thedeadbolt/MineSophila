"""Live frames to brain port values, the same way the offline clip caches are built.

``convert_honey_factory_clips`` samples each RGB panorama with ``FlyEye.sample_arrays``, passes
the receptors through the frozen frontend transform, and training appends the PEN self-motion
ports (yaw rate * scale * side). ``FrameEncoder`` does the same for one live frame. Its eye
mask is always empty, because a student never receives the honey's mask.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import _context_row  # pyright: ignore[reportPrivateUsage]
from fly_brain.connectome.pathways import touch_port_values
from fly_brain.datasets.clips import downscale_panorama
from fly_brain.datasets.eye_image import EyeGrid, eye_images
from fly_brain.models import SpatialBatch

YAW_CONTEXT_INDEX = 3  # yaw_rate in EGOCENTRIC_MOTION_SCHEMA
# Protocol v1: absent command fields are 0 or false.
_COMMAND_DEFAULTS = {
    "forward": 0.0,
    "strafe": 0.0,
    "turn_rate": 0.0,
    "pitch_rate": 0.0,
    "jump": False,
    "delay_ticks": 0,
}


def motion_context(senses: Mapping[str, Any]) -> list[float]:
    """The egocentric motion-context row for live senses, as recorded clips give it."""
    record = dict(senses)
    command = record.get("last_command")
    record["last_command"] = {**_COMMAND_DEFAULTS, **(command if isinstance(command, dict) else {})}
    return _context_row(record)


class Eye(Protocol):
    def sample_arrays(
        self, panorama: Any, mask: Any
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...


@dataclass
class FrameEncoder:
    eye: Eye
    transform: Callable[[SpatialBatch], NDArray[np.float32]]
    valid: NDArray[np.bool_]
    directions: NDArray[np.floating]
    self_motion_signs: NDArray[np.float32] | None = None
    self_motion_scale: float = 0.0
    touch_sides: NDArray[np.str_] | None = None
    touch_scale: float = 1.0
    _mask: NDArray[np.float64] | None = field(default=None, init=False, repr=False)

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        """Port values (input_width,) for one RGB panorama (H, W, 3) and the body's senses."""
        return self.compose(*self.encode_parts(rgb, senses))

    def compose(self, ports: NDArray[np.float32], motion: list[float]) -> NDArray[np.float32]:
        """The brain's input from the parts: frontend ports, then the PEN self-motion ports,
        then the touch ports, in the order the clip batch builds them."""
        parts = [np.asarray(ports, dtype=np.float32)]
        if self.self_motion_signs is not None:
            yaw = motion[YAW_CONTEXT_INDEX]
            parts.append(yaw * self.self_motion_scale * np.asarray(self.self_motion_signs))
        if self.touch_sides is not None:
            context = np.asarray(motion, dtype=np.float32)[None, None]
            parts.append(
                touch_port_values(context, sides=self.touch_sides, scale=self.touch_scale)[0, 0]
            )
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts).astype(np.float32)

    def encode_parts(
        self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]
    ) -> tuple[NDArray[np.float32], list[float]]:
        """The frontend port values and the motion-context row, as a clip cache stores them."""
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"rgb must have shape (H, W, 3), got {image.shape}")
        if self._mask is None or self._mask.shape != image.shape[:2]:
            self._mask = np.zeros(image.shape[:2], dtype=np.float64)
        receptors, _ = self.eye.sample_arrays(image, self._mask)
        sites = receptors.shape[0]
        batch = SpatialBatch(
            receptors[None],
            self.valid,
            np.zeros((1, sites), dtype=np.float32),
            np.asarray(self.directions, dtype=np.float32),
        )
        ports = np.asarray(self.transform(batch), dtype=np.float32)[0]
        return ports, motion_context(senses)


def _context(senses: Mapping[str, Any], columns: tuple[int, ...]) -> NDArray[np.float32]:
    if not columns:
        return np.zeros(0, dtype=np.float32)  # no sense columns: no senses needed
    return np.asarray(motion_context(senses), dtype=np.float32)[list(columns)]


@dataclass
class ReceptorEncoder:
    """Raw receptor values of every site (invalid ones 0), then the chosen motion-context
    columns: the row a raw-receptor clip cache holds for the receptor GRU (audit 2)."""

    eye: Eye
    valid: NDArray[np.bool_]
    context_columns: tuple[int, ...]
    _mask: NDArray[np.float64] | None = field(default=None, init=False, repr=False)

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        image = np.asarray(rgb)
        if self._mask is None or self._mask.shape != image.shape[:2]:
            self._mask = np.zeros(image.shape[:2], dtype=np.float64)
        receptors, _ = self.eye.sample_arrays(image, self._mask)
        flat = np.where(self.valid[:, None], receptors, 0.0).ravel()
        return np.concatenate([flat, _context(senses, self.context_columns)]).astype(np.float32)


@dataclass
class PanoramaEncoder:
    """The panorama area-downscaled by ``factor`` (as the clip cache's panoramas), flattened,
    then the chosen motion-context columns: the CNN + GRU's input (audit 2)."""

    factor: int
    context_columns: tuple[int, ...]

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        small = downscale_panorama(np.asarray(rgb), self.factor).ravel()
        return np.concatenate(
            [small.astype(np.float32), _context(senses, self.context_columns)]
        ).astype(np.float32)


@dataclass
class EyeImageEncoder:
    """The fly-eye image (``datasets.eye_image``) flattened, then the chosen motion-context
    columns: the CNN + GRU's input when it was trained on a ``derive-eye-image`` cache. The
    receptors are sampled as ``ReceptorEncoder`` samples them (invalid sites 0), so the image
    matches the cache's."""

    eye: Eye
    valid: NDArray[np.bool_]
    grid: EyeGrid
    context_columns: tuple[int, ...]
    _mask: NDArray[np.float64] | None = field(default=None, init=False, repr=False)

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        image = np.asarray(rgb)
        if self._mask is None or self._mask.shape != image.shape[:2]:
            self._mask = np.zeros(image.shape[:2], dtype=np.float64)
        receptors, _ = self.eye.sample_arrays(image, self._mask)
        flat = np.where(self.valid[:, None], receptors, 0.0).reshape(1, -1)
        pixels = eye_images(flat, self.grid).ravel().astype(np.float32)
        return np.concatenate([pixels, _context(senses, self.context_columns)]).astype(np.float32)
