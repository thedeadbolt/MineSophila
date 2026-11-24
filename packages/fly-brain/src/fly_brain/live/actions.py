"""Bounded motor commands from the brain's action head (Slice 10).

``ActionMapper`` holds no navigation logic: it names the predicted teacher columns, clips them
to the server's motor limits and stops on a non-finite prediction.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from honey_factory_tools.control import Command

# Teacher action columns (fly_brain.adapters.honey_factory._ACTION_FIELDS) the mapper drives.
_DRIVEN = {0: "forward", 2: "turn_rate", 3: "pitch_rate"}


@dataclass(frozen=True)
class ActionMapper:
    columns: tuple[int, ...]
    motor: Mapping[str, float]
    # A neck limit: head pitch (degrees, positive down) stays within (low, high). The fly feels
    # its head angle (senses.pitch); the command stops at the limit, or returns into range.
    pitch_limits: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.pitch_limits is not None and not self.pitch_limits[0] < self.pitch_limits[1]:
            raise ValueError("pitch_limits must be (low, high) with low < high")
        if not self.columns or any(column not in _DRIVEN for column in self.columns):
            raise ValueError("action columns must be forward (0), turn_rate (2) or pitch_rate (3)")
        for limit in ("max_turn_rate", "max_pitch_rate"):
            value = self.motor.get(limit)
            if value is None or not np.isfinite(value) or value <= 0:
                raise ValueError(f"motor settings need a positive {limit}")

    @property
    def max_turn_rate(self) -> float:
        return float(self.motor["max_turn_rate"])

    def command(self, actions: NDArray[np.floating], pitch: float | None = None) -> Command:
        values = np.asarray(actions, dtype=np.float64)
        if values.shape != (len(self.columns),):
            raise ValueError(f"actions must have shape ({len(self.columns)},)")
        if not np.all(np.isfinite(values)):
            return Command()
        limits = {
            "forward": 1.0,
            "turn_rate": float(self.motor["max_turn_rate"]),
            "pitch_rate": float(self.motor["max_pitch_rate"]),
        }
        named = {"forward": 0.0, "turn_rate": 0.0, "pitch_rate": 0.0}
        for column, value in zip(self.columns, values, strict=True):
            name = _DRIVEN[column]
            named[name] = float(np.clip(value, -limits[name], limits[name]))
        if self.pitch_limits is not None and pitch is not None:
            low, high = self.pitch_limits
            limited = float(np.clip(named["pitch_rate"], low - pitch, high - pitch))
            named["pitch_rate"] = float(
                np.clip(limited, -limits["pitch_rate"], limits["pitch_rate"])
            )
        return Command(
            forward=named["forward"],
            turn_rate=named["turn_rate"],
            pitch_rate=named["pitch_rate"],
        )
