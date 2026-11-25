"""What the brain received and produced each tick of a live episode, for a later trace.

``fly-brain trace-live`` replays ``port_values`` through the run's model (the same frame
function live control uses) to get every neuron's activity, so the live run itself stays
fast. The agent's own outputs are kept beside them: ``actions`` (after any reflex, in
teacher units), ``presence_prob`` and, with a clearance readout, ``clearance``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.live.agent import AgentStep

INPUTS_FORMAT = "fly-brain-live-inputs-v1"


class EpisodeInputs:
    """Collects one episode's ticks; ``save`` writes them as an npz."""

    def __init__(self) -> None:
        self._values: list[NDArray[np.float32]] = []
        self._actions: list[NDArray[np.float32]] = []
        self._presence: list[float] = []
        self._clearance: list[NDArray[np.float32]] = []

    def add(
        self, port_values: NDArray[np.float32], output: AgentStep, actions: NDArray[np.float32]
    ) -> None:
        self._values.append(np.asarray(port_values, dtype=np.float32))
        self._actions.append(np.asarray(actions, dtype=np.float32))
        self._presence.append(output.presence_probability)
        if output.clearance is not None:
            self._clearance.append(np.asarray(output.clearance, dtype=np.float32))

    def save(self, path: Path, episode: Mapping[str, Any]) -> Path | None:
        """Write ``path`` with the episode's summary in the header; None with no ticks."""
        if not self._values:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, NDArray[Any]] = {
            "port_values": np.stack(self._values),
            "actions": np.stack(self._actions),
            "presence_prob": np.asarray(self._presence, dtype=np.float32),
        }
        if len(self._clearance) == len(self._values):
            arrays["clearance"] = np.stack(self._clearance)
        header = {"format": INPUTS_FORMAT, "episode": dict(episode)}
        np.savez_compressed(path, header=np.array(json.dumps(header)), **arrays)  # pyright: ignore[reportArgumentType]
        return path


def trace_columns(rows: Sequence[Mapping[str, Any]]) -> dict[str, NDArray[Any]]:
    """An episode's trace rows (``episodes.jsonl``) as per-step arrays: every numeric field as
    ``live_<name>`` (NaN where missing), and ``visible`` from the honey's visible pixels."""
    names = sorted({name for row in rows for name in row if name != "step"})
    columns: dict[str, NDArray[Any]] = {}
    for name in names:
        values = [row.get(name) for row in rows]
        if all(value is None or isinstance(value, int | float) for value in values):
            columns[f"live_{name}"] = np.asarray(
                [np.nan if value is None else float(value) for value in values], dtype=np.float32
            )
    if "live_visible_pixels" in columns:
        columns["visible"] = np.nan_to_num(columns["live_visible_pixels"]) > 0
    return columns
