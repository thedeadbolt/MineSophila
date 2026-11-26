"""DAgger data from live episodes (Slice 10).

While the fly drives, a privileged connection returns the clip generator's teacher's decision
for every observed state (``teacher_label``). ``DaggerRecorder`` keeps what the brain saw (its
port values and motion context), the localisation targets from the truth and those labels,
and writes them as a clip cache in the same format as ``prepare-port-clips``, so training can
merge them with the original clips (``merge_clip_caches``).

Conventions follow the clip datasets exactly:
- a frame carries the teacher's decision made from that frame (``OBSERVATION_ALIGNMENT``,
  audit 1): live, the label comes back with the observation it was decided on, and clip
  conversion pairs the generator's commands the same way;
- direction is the honey's bearing relative to the body's yaw from the eye
  (``ClipLabels.bearing``), as a (forward, right, up) unit vector;
- visible means at least one visible-mask pixel.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import CLEARANCE_MAX_BLOCKS, CLEARANCE_RAYS
from fly_brain.datasets.clips import BELIEF_CODES, OBSERVATION_ALIGNMENT, CachedClipDataset
from fly_vision.projection import to_unit

EYE_HEIGHT_BLOCKS = 1.62
_ACTION_FIELDS = ("forward", "strafe", "turn_rate", "pitch_rate", "jump", "delay_ticks")


class TruthTargets(NamedTuple):
    presence: float
    direction: NDArray[np.float32]  # (3,) forward, right, up; zero without honey
    visible: bool


def truth_targets(truth: Mapping[str, Any]) -> TruthTargets:
    target = cast(dict[str, Any], truth.get("target") or {})
    present = bool(target.get("target_present", False))
    visible = int(target.get("visible_pixels", 0)) > 0
    centre = truth.get("target_center")
    if not present or not isinstance(centre, list):
        return TruthTargets(0.0, np.zeros(3, dtype=np.float32), visible)
    position = cast(list[float], truth["position"])
    honey = cast(list[float], centre)
    dx = honey[0] - position[0]
    dy = honey[1] - (position[1] + EYE_HEIGHT_BLOCKS)
    dz = honey[2] - position[2]
    yaw = np.radians(float(truth["yaw"]))
    forward = -np.sin(yaw) * dx + np.cos(yaw) * dz
    right = -np.cos(yaw) * dx - np.sin(yaw) * dz
    azimuth = np.array(np.degrees(np.arctan2(float(right), float(forward))), dtype=np.float64)
    elevation = np.array(np.degrees(np.arctan2(dy, float(np.hypot(dx, dz)))), dtype=np.float64)
    direction = np.asarray(to_unit(azimuth, elevation), dtype=np.float32)
    return TruthTargets(1.0, direction, visible)


def truth_distance(truth: Mapping[str, Any]) -> float:
    """Blocks to the honey from live truth (``target.distance_blocks``), NaN without honey."""
    target = cast(dict[str, Any], truth.get("target") or {})
    value = target.get("distance_blocks")
    present = bool(target.get("target_present", False))
    return float(value) if present and isinstance(value, int | float) else float("nan")


def _command_row(label: Mapping[str, Any] | None) -> tuple[NDArray[np.float32], bool]:
    if label is None:
        return np.zeros(len(_ACTION_FIELDS), dtype=np.float32), False
    command = cast(dict[str, Any], label["command"])
    return np.array([float(command.get(name, 0.0)) for name in _ACTION_FIELDS], np.float32), True


def _belief_code(label: Mapping[str, Any] | None) -> int:
    """The live teacher's belief when it decided (audit 7), -1 when the label has none."""
    belief = None if label is None else label.get("belief")
    if not isinstance(belief, dict):
        return -1
    return BELIEF_CODES.get(str(cast(dict[str, Any], belief).get("source")), -1)


def clearance_row(truth: Mapping[str, Any]) -> tuple[NDArray[np.float32], bool]:
    """The (18,) wall-then-drop clearance row from live truth (ADR 0034), and whether it has one."""
    clearance = truth.get("clearance")
    if not isinstance(clearance, dict):
        return np.full(2 * CLEARANCE_RAYS, CLEARANCE_MAX_BLOCKS, dtype=np.float32), False
    record = cast(dict[str, Any], clearance)
    walls = cast(list[float], record["wall_blocks"])
    drops = cast(list[float], record["drop_blocks"])
    return np.array([*walls, *drops], dtype=np.float32), True


@dataclass
class DaggerRecorder:
    sensory_manifest: Mapping[str, Any]
    source: str
    _clips: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    _current: dict[str, Any] | None = None

    def start(self, clip_id: str, scene_id: str) -> None:
        if self._current is not None:
            raise ValueError("finish the current DAgger episode first")
        self._current = {"clip_id": clip_id, "scene_id": scene_id, "rows": []}

    def add(
        self,
        ports: NDArray[np.float32],
        motion: Sequence[float],
        truth: Mapping[str, Any],
        teacher_label: Mapping[str, Any] | None,
    ) -> None:
        """One observed tick: what the brain saw, the truth, and the teacher's decision on it."""
        current = self._current
        if current is None:
            raise ValueError("start a DAgger episode first")
        action, labelled = _command_row(teacher_label)
        clearance, cleared = clearance_row(truth)
        current["rows"].append(
            (
                np.asarray(ports, np.float32),
                list(motion),
                truth_targets(truth),
                action,
                labelled,
                clearance,
                cleared,
                truth_distance(truth),
                _belief_code(teacher_label),
                bool((teacher_label or {}).get("planned", False)),
            )
        )

    def finish(self) -> None:
        current = self._current
        if current is None:
            return
        if current["rows"]:
            self._clips.append(current)
        self._current = None

    @property
    def frames(self) -> int:
        return sum(len(clip["rows"]) for clip in self._clips)

    def dataset(self) -> CachedClipDataset:
        if not self._clips:
            raise ValueError("no DAgger episodes were recorded")
        rows = [row for clip in self._clips for row in clip["rows"]]
        offsets = np.cumsum([0] + [len(clip["rows"]) for clip in self._clips]).astype(np.int64)
        return CachedClipDataset(
            sensory_features=np.stack([row[0] for row in rows]),
            motion_context=np.asarray([row[1] for row in rows], dtype=np.float32),
            presence=np.array([row[2].presence for row in rows], dtype=np.float32),
            direction=np.stack([row[2].direction for row in rows]),
            visible=np.array([row[2].visible for row in rows], dtype=np.bool_),
            teacher_actions=np.stack([row[3] for row in rows]),
            teacher_action_mask=np.array([row[4] for row in rows], dtype=np.bool_),
            offsets=offsets,
            clearance=np.stack([row[5] for row in rows]),
            clearance_mask=np.array([row[6] for row in rows], dtype=np.bool_),
            distance=np.array([row[7] for row in rows], dtype=np.float32),
            belief=np.array([row[8] for row in rows], dtype=np.int8),
            planned=np.array([row[9] for row in rows], dtype=np.bool_),
            clip_ids=tuple(str(clip["clip_id"]) for clip in self._clips),
            scene_ids=tuple(str(clip["scene_id"]) for clip in self._clips),
            splits=tuple("train" for _ in self._clips),
            clip_types=tuple("dagger" for _ in self._clips),
            metadata={
                "format": "fly-brain-cached-clips-v1",
                "frame_selection": "tick",
                "action_alignment": OBSERVATION_ALIGNMENT,
                "source_dataset_id": f"dagger:{self.source}",
                "sensory_features": dict(self.sensory_manifest),
            },
        )

    def save(self, path: Path) -> Path:
        self.dataset().save(path)
        return path


def merge_clip_caches(datasets: Sequence[CachedClipDataset]) -> CachedClipDataset:
    """Concatenate clip caches built for the same brain inputs (for example the original clips
    and DAgger rounds). Clips keep their splits; metadata comes from the first."""
    if not datasets:
        raise ValueError("nothing to merge")
    first = datasets[0]
    reference = first.metadata.get("sensory_features")
    for other in datasets[1:]:
        if other.metadata.get("sensory_features") != reference:
            raise ValueError("clip caches with different sensory features cannot be merged")
        if other.motion_context.shape[1] != first.motion_context.shape[1]:
            raise ValueError("clip caches with different motion context cannot be merged")
        if other.action_alignment != first.action_alignment:
            raise ValueError(
                "clip caches with different action alignments cannot be merged: "
                f"{first.action_alignment!r} and {other.action_alignment!r}"
            )
    starts = np.cumsum([0] + [int(d.offsets[-1]) for d in datasets[:-1]])
    offsets = np.concatenate(
        [first.offsets]
        + [d.offsets[1:] + start for d, start in zip(datasets[1:], starts[1:], strict=True)]
    )
    sources = [str(d.metadata.get("source_dataset_id", "")) for d in datasets]
    return CachedClipDataset(
        sensory_features=np.concatenate([d.sensory_features for d in datasets]),
        motion_context=np.concatenate([d.motion_context for d in datasets]),
        presence=np.concatenate([d.presence for d in datasets]),
        direction=np.concatenate([d.direction for d in datasets]),
        visible=np.concatenate([d.visible for d in datasets]),
        teacher_actions=np.concatenate([d.teacher_actions for d in datasets]),
        teacher_action_mask=np.concatenate([d.teacher_action_mask for d in datasets]),
        offsets=offsets.astype(np.int64),
        clearance=np.concatenate([d.clearance for d in datasets]),
        clearance_mask=np.concatenate([d.clearance_mask for d in datasets]),
        distance=np.concatenate([d.distance for d in datasets]),
        linger=np.concatenate([d.linger for d in datasets]),
        belief=np.concatenate([d.belief for d in datasets]),
        visible_degrees=np.concatenate([d.visible_degrees for d in datasets]),
        planned=np.concatenate([d.planned for d in datasets]),
        clip_ids=tuple(c for d in datasets for c in d.clip_ids),
        scene_ids=tuple(c for d in datasets for c in d.scene_ids),
        splits=tuple(c for d in datasets for c in d.splits),
        clip_types=tuple(c for d in datasets for c in d.clip_types),
        metadata={**dict(first.metadata), "merged_sources": sources},
    )
