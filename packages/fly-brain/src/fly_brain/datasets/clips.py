"""Compact temporal caches derived from Honey Factory clips."""

import functools
import hashlib
import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters import EgocentricMotionContextAdapter, TeacherActionTargetAdapter
from fly_brain.adapters.honey_factory import (
    CLEARANCE_MAX_BLOCKS,
    CLEARANCE_RAYS,
    ClearanceTargetAdapter,
)
from fly_brain.contracts import BrainTargets
from fly_brain.contracts._arrays import readonly
from fly_brain.eye import fly_lattice
from fly_brain.models import (
    ActionTargets,
    ActionTemporalBatch,
    LocalizationBatch,
    SpatialBatch,
    TemporalBatch,
)
from fly_brain.tasks.perception_score import in_view
from fly_vision.config import FlyVisionConfig, config_hash
from fly_vision.eye import FlyEye
from fly_vision.lattice import lattice_hash
from fly_vision.projection import honey_factory_panorama, to_unit
from honey_factory_tools.clips import iter_clips

if TYPE_CHECKING:
    from fly_brain.tasks.action_eval import ActionEvaluation

# A teacher command that stands still without turning (see action_targets).
STILL_FORWARD = 0.1
STILL_TURN = 1.0

#: ``metadata["action_alignment"]`` of caches whose teacher command at a row was chosen from
#: that row's frame and senses, as live (audit 1).
OBSERVATION_ALIGNMENT = "chosen_from_this_frame"
#: Caches without the key: a row holds the command executed during its tick, chosen from the
#: previous tick's frame, next to the frame and senses recorded after it ran.
LEGACY_ALIGNMENT = "executed_this_tick"


#: ``CachedClipDataset.belief`` codes; -1 is unknown.
BELIEF_CODES = {"none": 0, "memory": 1, "seen": 2}


@dataclass(frozen=True)
class ClipLocalisationTargets:
    presence: NDArray[np.float32]  # (B, T)
    mask: NDArray[np.bool_]  # (B, T)


def clip_beliefs(
    records: Sequence[Mapping[str, Any]], source: NDArray[np.int64]
) -> NDArray[np.int8]:
    """Per row, the belief the teacher chose the row's command with: the belief recorded with
    the command (``source``, from ``align_commands_to_observations``), -1 without one."""
    codes = np.full(len(records), -1, dtype=np.int8)
    for row, index in enumerate(source):
        if index < 0:
            continue
        labels = cast(dict[str, Any], records[int(index)].get("tick_labels") or {})
        belief = labels.get("belief")
        if isinstance(belief, dict):
            name = cast(dict[str, Any], belief).get("source")
            codes[row] = BELIEF_CODES.get(str(name), -1)
    return codes


def clip_planned(
    records: Sequence[Mapping[str, Any]], source: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Per row, whether the command the teacher chose from it was planned (``planned`` in the
    command's tick labels, moved with the command; approach issue 4)."""
    planned = np.zeros(len(records), dtype=np.bool_)
    for row, index in enumerate(source):
        if index >= 0:
            labels = cast(dict[str, Any], records[int(index)].get("tick_labels") or {})
            planned[row] = bool(labels.get("planned", False))
    return planned


def teacher_visibility(
    records: Sequence[Mapping[str, Any]],
    *,
    width: int,
    height: int,
    min_pixels: int,
    min_degrees: float,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """The honey's visible size in degrees (a PANORAMA_310 frame, at the visible centroid's
    elevation) and whether the teacher's rule counts it as seen (``Perception``: at least
    ``min_pixels`` pixels and, when ``min_degrees`` > 0, that many degrees)."""
    degrees = np.zeros(len(records), dtype=np.float32)
    pixels = np.zeros(len(records), dtype=np.int64)
    for index, record in enumerate(records):
        target = cast(dict[str, Any], record.get("target") or {})
        pixels[index] = int(target.get("visible_pixels") or 0)
        centroid = target.get("visible_centroid_xy")
        if pixels[index] > 0 and isinstance(centroid, list):
            elevation = 90.0 - 160.0 * float(cast(list[float], centroid)[1]) / height
            area = (310.0 / width) * (160.0 / height) * np.cos(np.radians(elevation))
            degrees[index] = np.sqrt(pixels[index] * area)
    visible = pixels >= max(min_pixels, 1)
    if min_degrees > 0:
        visible &= degrees >= min_degrees
    return degrees, visible


def _check_chosen_from(record: Mapping[str, Any], tick: object) -> None:
    """A command the teacher chose on a sighting names the tick it saw the honey at."""
    belief = cast(dict[str, Any], record["tick_labels"]).get("belief")
    if not isinstance(belief, dict):
        return
    values = cast(dict[str, Any], belief)
    observed = values.get("observed_tick")
    if values.get("source") == "seen" and isinstance(tick, int) and observed != tick:
        raise ValueError(
            f"the command at tick {record.get('tick')} was observed at tick {observed}, "
            f"not at the previous tick {tick}"
        )


def align_commands_to_observations(
    records: Sequence[Mapping[str, Any]],
    actions: NDArray[np.float32],
    mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.int64]]:
    """Pair each teacher command with the frame it was chosen from (audit 1).

    ``ClipGenerator`` records under tick ``t`` the command run during tick ``t`` and the frame
    and senses captured after it; the teacher chose that command from tick ``t - 1``'s end
    frame. So the target of the tick-end row of tick ``t`` is the command recorded at the next
    tick-end row. Rows without tick labels and the clip's last tick get no target. Returns the
    aligned actions and mask and, per row, the index of the record the target came from
    (``-1`` without one), so other per-command labels can be moved the same way. A recorded
    ``belief.observed_tick`` that disagrees with this pairing is an error.
    """
    rows = len(records)
    if actions.shape[0] != rows or mask.shape != (rows,):
        raise ValueError("records, actions and mask must have one row per frame")
    ticks = [index for index, record in enumerate(records) if record.get("tick_labels")]
    aligned = np.zeros_like(actions)
    aligned_mask = np.zeros(rows, dtype=np.bool_)
    source = np.full(rows, -1, dtype=np.int64)
    for here, after in itertools.pairwise(ticks):
        if not mask[after]:
            continue
        _check_chosen_from(records[after], records[here].get("tick"))
        aligned[here] = actions[after]
        aligned_mask[here] = True
        source[here] = after
    return aligned, aligned_mask, source


def _no_clearance() -> NDArray[np.float32]:
    return np.zeros((0, 2 * CLEARANCE_RAYS), dtype=np.float32)


def _no_clearance_mask() -> NDArray[np.bool_]:
    return np.zeros(0, dtype=np.bool_)


def _no_distance() -> NDArray[np.float32]:
    return np.zeros(0, dtype=np.float32)


@dataclass(frozen=True)
class CachedClipDataset:
    """Concatenated clip features with offsets retaining variable sequence lengths."""

    sensory_features: NDArray[np.float32]  # (frames, F)
    motion_context: NDArray[np.float32]  # (frames, C)
    presence: NDArray[np.float32]  # (frames,)
    direction: NDArray[np.float32]  # (frames, 3)
    visible: NDArray[np.bool_]  # (frames,)
    teacher_actions: NDArray[np.float32]  # (frames, A)
    teacher_action_mask: NDArray[np.bool_]  # (frames,)
    offsets: NDArray[np.int64]  # (clips + 1,)
    clip_ids: tuple[str, ...]
    scene_ids: tuple[str, ...]
    splits: tuple[str, ...]
    clip_types: tuple[str, ...]
    metadata: dict[str, Any]
    # (frames, 18): 9 wall then 9 drop distances in blocks; empty means "no clearance labels".
    clearance: NDArray[np.float32] = dataclass_field(default_factory=_no_clearance)
    clearance_mask: NDArray[np.bool_] = dataclass_field(
        default_factory=_no_clearance_mask
    )  # (frames,)
    # (frames,): blocks from the eye to the honey, NaN without honey or in older caches
    # (dataset bias 6: results are broken down by distance).
    distance: NDArray[np.float32] = dataclass_field(default_factory=_no_distance)
    # (frames,): ticks after the clip reached the honey (dataset bias 10); all False without
    # labels. ``metadata["linger_labels"]`` is true when the source labelled them.
    linger: NDArray[np.bool_] = dataclass_field(default_factory=_no_clearance_mask)
    # (frames,): what the teacher knew when it chose the row's command (audit 7):
    # ``BELIEF_CODES`` (0 none, 1 memory, 2 seen), -1 unknown or in older caches.
    belief: NDArray[np.int8] = dataclass_field(default_factory=lambda: np.zeros(0, np.int8))
    # (frames,): the honey's visible size in degrees (side of a square of its solid angle),
    # NaN when unknown.
    visible_degrees: NDArray[np.float32] = dataclass_field(default_factory=_no_distance)
    # (frames,): the row's command came from the teacher planning over its map (approach
    # issue 4), which a student without a map cannot reproduce. All False when unknown.
    planned: NDArray[np.bool_] = dataclass_field(default_factory=_no_clearance_mask)

    def __post_init__(self) -> None:
        sensory = np.asarray(self.sensory_features, dtype=np.float32)
        context = np.asarray(self.motion_context, dtype=np.float32)
        presence = np.asarray(self.presence, dtype=np.float32)
        direction = np.asarray(self.direction, dtype=np.float32)
        visible = np.asarray(self.visible, dtype=np.bool_)
        actions = np.asarray(self.teacher_actions, dtype=np.float32)
        action_mask = np.asarray(self.teacher_action_mask, dtype=np.bool_)
        offsets = np.asarray(self.offsets, dtype=np.int64)
        rows = sensory.shape[0] if sensory.ndim == 2 else 0
        clearance = (
            np.full((rows, 2 * CLEARANCE_RAYS), CLEARANCE_MAX_BLOCKS, dtype=np.float32)
            if np.size(self.clearance) == 0
            else np.asarray(self.clearance, dtype=np.float32)
        )
        clearance_mask = (
            np.zeros(rows, dtype=np.bool_)
            if np.size(self.clearance_mask) == 0
            else np.asarray(self.clearance_mask, dtype=np.bool_)
        )
        distance = (
            np.full(rows, np.nan, dtype=np.float32)
            if np.size(self.distance) == 0
            else np.asarray(self.distance, dtype=np.float32)
        )
        if sensory.ndim != 2 or sensory.shape[0] == 0 or sensory.shape[1] == 0:
            raise ValueError("cached clip sensory features must have non-empty shape (frames, F)")
        frames = sensory.shape[0]
        if context.ndim != 2 or context.shape[0] != frames:
            raise ValueError("cached clip context must have shape (frames, C)")
        if presence.shape != (frames,) or direction.shape != (frames, 3):
            raise ValueError("cached clip localisation targets must name every frame")
        if visible.shape != (frames,) or action_mask.shape != (frames,):
            raise ValueError("cached clip masks must name every frame")
        if actions.ndim != 2 or actions.shape[0] != frames:
            raise ValueError("cached clip actions must have shape (frames, A)")
        if clearance.shape != (frames, 2 * CLEARANCE_RAYS) or clearance_mask.shape != (frames,):
            raise ValueError("cached clip clearance must have shape (frames, 18) with a mask")
        linger = (
            np.zeros(frames, dtype=np.bool_)
            if np.size(self.linger) == 0
            else np.asarray(self.linger, dtype=np.bool_)
        )
        if linger.shape != (frames,):
            raise ValueError("cached clip linger flags must name every frame")
        belief = (
            np.full(frames, -1, np.int8)
            if np.size(self.belief) == 0
            else np.asarray(self.belief, dtype=np.int8)
        )
        degrees = (
            np.full(frames, np.nan, np.float32)
            if np.size(self.visible_degrees) == 0
            else np.asarray(self.visible_degrees, dtype=np.float32)
        )
        if belief.shape != (frames,) or degrees.shape != (frames,):
            raise ValueError("cached clip beliefs and visible angles must name every frame")
        if np.any((belief < -1) | (belief > 2)):
            raise ValueError("cached clip beliefs must be -1, 0, 1 or 2")
        planned = (
            np.zeros(frames, dtype=np.bool_)
            if np.size(self.planned) == 0
            else np.asarray(self.planned, dtype=np.bool_)
        )
        if planned.shape != (frames,):
            raise ValueError("cached clip planned flags must name every frame")
        if distance.shape != (frames,) or np.any(distance[np.isfinite(distance)] < 0):
            raise ValueError("cached clip distances must name every frame and not be negative")
        numerical = (sensory, context, presence, direction, actions, clearance)
        if not all(np.isfinite(value).all() for value in numerical):
            raise ValueError("cached clip numerical arrays must be finite")
        if np.any((presence < 0) | (presence > 1)):
            raise ValueError("cached clip presence targets must lie in [0, 1]")
        clip_count = len(self.clip_ids)
        identifiers = (self.scene_ids, self.splits, self.clip_types)
        if any(len(values) != clip_count for values in identifiers):
            raise ValueError("cached clip identifiers must have equal lengths")
        if offsets.shape != (clip_count + 1,) or offsets[0] != 0 or offsets[-1] != frames:
            raise ValueError("cached clip offsets must bound every frame")
        if np.any(np.diff(offsets) <= 0):
            raise ValueError("cached clips must contain at least one frame")
        if any(split not in {"train", "validation", "test"} for split in self.splits):
            raise ValueError("cached clip splits must be train, validation or test")
        for name, value in (
            ("sensory_features", sensory),
            ("motion_context", context),
            ("presence", presence),
            ("direction", direction),
            ("visible", visible),
            ("teacher_actions", actions),
            ("teacher_action_mask", action_mask),
            ("offsets", offsets),
            ("clearance", clearance),
            ("clearance_mask", clearance_mask),
            ("distance", distance),
            ("linger", linger),
            ("belief", belief),
            ("visible_degrees", degrees),
            ("planned", planned),
        ):
            object.__setattr__(self, name, readonly(value))

    @property
    def clip_count(self) -> int:
        return len(self.clip_ids)

    @property
    def frame_count(self) -> int:
        return self.sensory_features.shape[0]

    @property
    def action_alignment(self) -> str:
        """How teacher commands are paired with frames (``OBSERVATION_ALIGNMENT`` or legacy)."""
        return str(self.metadata.get("action_alignment", LEGACY_ALIGNMENT))

    def require_observation_alignment(self) -> None:
        """Refuse caches whose targets sit beside the frame recorded after them (audit 1)."""
        if self.action_alignment != OBSERVATION_ALIGNMENT:
            raise ValueError(
                f"this cache's action alignment is {self.action_alignment!r}: each "
                "target sits beside the frame recorded after it ran; rebuild the cache so every "
                f"command is paired with the frame it was chosen from ({OBSERVATION_ALIGNMENT!r})"
            )

    def sensory_feature_indexes(self, group: str) -> NDArray[np.int64]:
        raw_manifest = self.metadata.get("sensory_features")
        if not isinstance(raw_manifest, dict):
            raise ValueError("cached sensory features do not define named groups")
        manifest = cast(dict[str, Any], raw_manifest)
        if not isinstance(manifest.get("groups"), dict):
            raise ValueError("cached sensory features do not define named groups")
        groups = cast(dict[str, Any], manifest["groups"])
        if group not in groups or not isinstance(groups[group], list):
            raise ValueError(f"cached sensory features do not define group {group!r}")
        indexes = np.asarray(groups[group], dtype=np.int64)
        if (
            indexes.ndim != 1
            or indexes.size == 0
            or np.unique(indexes).size != indexes.size
            or np.any((indexes < 0) | (indexes >= self.sensory_features.shape[1]))
        ):
            raise ValueError(f"cached sensory feature group {group!r} is invalid")
        return readonly(indexes)

    def batch(
        self,
        split: str,
        *,
        include_context: bool = False,
        feature_group: str | None = None,
    ) -> TemporalBatch:
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        lengths = [int(self.offsets[index + 1] - self.offsets[index]) for index in selected]
        maximum = max(lengths)
        feature_indexes = (
            None if feature_group is None else self.sensory_feature_indexes(feature_group)
        )
        width = self.sensory_features.shape[1] if feature_indexes is None else feature_indexes.size
        if include_context:
            width += self.motion_context.shape[1]
        features = np.zeros((len(selected), maximum, width), dtype=np.float32)
        mask = np.zeros((len(selected), maximum), dtype=np.bool_)
        presence = np.zeros((len(selected), maximum), dtype=np.float32)
        direction = np.zeros((len(selected), maximum, 3), dtype=np.float32)
        for row, (clip_index, length) in enumerate(zip(selected, lengths, strict=True)):
            start, stop = self.offsets[clip_index : clip_index + 2]
            sensory = self.sensory_features[start:stop]
            if feature_indexes is not None:
                sensory = sensory[:, feature_indexes]
            if include_context:
                features[row, :length] = np.concatenate(
                    [sensory, self.motion_context[start:stop]], axis=1
                )
            else:
                features[row, :length] = sensory
            mask[row, :length] = True
            presence[row, :length] = self.presence[start:stop]
            direction[row, :length] = self.direction[start:stop]
        return TemporalBatch(features, mask, presence, direction)

    def frame_batch(self, split: str, *, feature_group: str | None = None) -> LocalizationBatch:
        """Flatten every frame of a split's clips into independent localisation samples."""
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        spans: list[NDArray[np.int64]] = [
            np.arange(int(self.offsets[index]), int(self.offsets[index + 1]), dtype=np.int64)
            for index in selected
        ]
        rows = np.concatenate(spans)
        features = self.sensory_features[rows]
        if feature_group is not None:
            features = features[:, self.sensory_feature_indexes(feature_group)]
        return LocalizationBatch(
            features=features,
            time_mask=np.ones(rows.size, dtype=np.bool_),
            presence=self.presence[rows],
            direction=self.direction[rows],
            coverage=None,
            site_count=1,
        )

    def interval_mask(self, split: str, kind: str) -> NDArray[np.bool_]:
        """Return a padded visibility or occlusion mask aligned with ``batch(split)``."""
        if kind not in {"visible", "occluded"}:
            raise ValueError("interval kind must be 'visible' or 'occluded'")
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        maximum = max(int(self.offsets[index + 1] - self.offsets[index]) for index in selected)
        result = np.zeros((len(selected), maximum), dtype=np.bool_)
        for row, clip_index in enumerate(selected):
            start, stop = self.offsets[clip_index : clip_index + 2]
            values = self.visible[start:stop]
            result[row, : values.size] = values if kind == "visible" else ~values
        return result

    def clip_type_mask(self, split: str, clip_type: str) -> NDArray[np.bool_]:
        """Return a padded mask selecting every frame of one held-out clip type."""
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        if not any(self.clip_types[index] == clip_type for index in selected):
            raise ValueError(f"cached {split!r} split has no {clip_type!r} clips")
        maximum = max(int(self.offsets[index + 1] - self.offsets[index]) for index in selected)
        result = np.zeros((len(selected), maximum), dtype=np.bool_)
        for row, clip_index in enumerate(selected):
            if self.clip_types[clip_index] == clip_type:
                start, stop = self.offsets[clip_index : clip_index + 2]
                result[row, : stop - start] = True
        return result

    def padded_frame_index(self, split: str) -> NDArray[np.int64]:
        """Each padded (B, T) position's frame index, as ``batch(split)`` lays clips out; -1
        for padding. Any per-frame label can be gathered through it (endgame E1d)."""
        return self._padded(split, np.arange(self.frame_count, dtype=np.int64), -1)

    def _padded(self, split: str, values: NDArray[Any], fill: object) -> NDArray[Any]:
        """``values`` (frames,) laid out like ``batch(split)`` (B, T)."""
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        maximum = max(int(self.offsets[index + 1] - self.offsets[index]) for index in selected)
        result = np.full((len(selected), maximum), fill, dtype=values.dtype)
        for row, clip_index in enumerate(selected):
            start, stop = self.offsets[clip_index : clip_index + 2]
            result[row, : stop - start] = values[start:stop]
        return result

    def _frame_clip_types(self) -> NDArray[np.str_]:
        return np.repeat(np.asarray(self.clip_types), np.diff(self.offsets))

    def _split_frames(self, split: str) -> NDArray[np.bool_]:
        return np.repeat(np.asarray(self.splits) == split, np.diff(self.offsets))

    def clip_type_frame_shares(self, split: str, beliefs: Sequence[str] = ()) -> dict[str, float]:
        """The share of the split's trained frames (teacher-labelled, not lingering, of the
        chosen beliefs) in each clip type (audit 8): the frames the loss shares reweight."""
        labelled = self._split_frames(split) & self._action_mask(True, beliefs) & ~self.linger
        types = self._frame_clip_types()[labelled]
        names, counts = np.unique(types, return_counts=True)
        return {
            str(n): round(float(c) / max(int(labelled.sum()), 1), 6)
            for n, c in zip(names, counts, strict=True)
        }

    def clip_type_weights(
        self, labelled: NDArray[np.bool_], shares: Mapping[str, float]
    ) -> NDArray[np.float32]:
        """Per-frame weights (frames,) giving each clip type ``shares[type]`` (normalised) of
        the loss over the ``labelled`` frames, with a mean weight of 1 there (audit 8)."""
        types = self._frame_clip_types()
        present = set(types[labelled].tolist())
        missing = sorted(present - set(shares))
        if missing:
            raise ValueError(
                f"clip types {missing} have labelled frames but no share; the measured shares "
                f"are {self.clip_type_frame_shares('train')}"
            )
        if any(value < 0 for value in shares.values()):
            raise ValueError("clip type shares must not be negative")
        total = sum(shares[t] for t in present)
        if total <= 0:
            raise ValueError("clip type shares must not all be zero")
        weights = np.zeros(types.size, np.float32)
        count = int(labelled.sum())
        for clip_type in present:
            chosen = labelled & (types == clip_type)
            weights[chosen] = shares[clip_type] / total * count / int(chosen.sum())
        return weights

    def planned_share(self, split: str) -> float:
        """The share of the split's labelled, not lingering frames whose command was planned."""
        labelled = self._split_frames(split) & self.teacher_action_mask & ~self.linger
        return float(self.planned[labelled].mean()) if labelled.any() else 0.0

    @property
    def has_beliefs(self) -> bool:
        return bool(np.any(self.belief >= 0))

    def action_evaluation(self, split: str) -> "ActionEvaluation":
        """The shared action evaluator's layout of ``split`` (audit 9): every clip, in
        ``batch(split)`` order, scoring teacher-labelled frames that do not linger."""
        from fly_brain.tasks.action_eval import ActionEvaluation

        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        targets = self.action_targets(split, include_hidden=True)
        return ActionEvaluation(
            actions=targets.actions,
            mask=targets.mask,
            visible=self._padded(split, self.visible, False),
            belief=self._padded(split, self.belief, np.int8(-1)),
            planned=self._padded(split, self.planned, False),
            distance=self._padded(split, self.distance, np.float32(np.nan)),
            clip_types=tuple(self.clip_types[i] for i in selected),
            scene_ids=tuple(self.scene_ids[i] for i in selected),
        )

    def knowledge_masks(self, split: str) -> dict[str, NDArray[np.bool_]]:
        """``batch(split)``-aligned masks for report splits: each teacher belief (when the cache
        has them) and each clip type (audit 7)."""
        masks: dict[str, NDArray[np.bool_]] = {}
        if self.has_beliefs:
            for name in BELIEF_CODES:
                masks[f"belief_{name}"] = self.belief_mask(split, name)
        types = {t for t, s in zip(self.clip_types, self.splits, strict=True) if s == split}
        for clip_type in sorted(types):
            masks[f"clip_type_{clip_type}"] = self.clip_type_mask(split, clip_type)
        return masks

    def belief_mask(self, split: str, source: str) -> NDArray[np.bool_]:
        """Frames whose command the teacher chose with this belief (``seen``, ``memory``,
        ``none``), aligned with ``batch(split)``."""
        if source not in BELIEF_CODES:
            raise ValueError(f"belief source must be one of {sorted(BELIEF_CODES)}")
        return self._padded(split, self.belief == BELIEF_CODES[source], False)

    def localisation_targets(self, split: str, targets: str) -> "ClipLocalisationTargets":
        """Presence targets and scored frames for the localisation loss (audit 7).

        ``visible`` (endgame E3): presence is the honey in view, visible and at least
        ``IN_VIEW_MIN_DEGREES`` (the standard in-view rule, ADR 0040), on every frame.
        ``truth``: presence is the honey being in the scene, on every frame. ``teacher_belief``:
        presence is the teacher knowing where honey is (seen or remembered), so the bearing is
        asked for only then; frames with an unknown belief are not scored."""
        if targets == "visible":
            seen = in_view(self.visible, self.visible_degrees).astype(np.float32)
            return ClipLocalisationTargets(
                self._padded(split, seen, 0.0),
                self._padded(split, np.ones_like(self.visible), False),
            )
        if targets == "truth":
            presence = self._padded(split, self.presence, 0.0)
            return ClipLocalisationTargets(
                presence, self._padded(split, np.ones_like(self.visible), False)
            )
        if targets != "teacher_belief":
            raise ValueError("localisation targets must be 'teacher_belief', 'truth' or 'visible'")
        if not self.has_beliefs:
            raise ValueError(
                "this cache has no teacher beliefs; rebuild it, or train with "
                "localisation_targets 'truth'"
            )
        known = (self.belief >= BELIEF_CODES["memory"]).astype(np.float32)
        return ClipLocalisationTargets(
            self._padded(split, known, 0.0), self._padded(split, self.belief >= 0, False)
        )

    def distance_band_mask(self, split: str, low: float, high: float) -> NDArray[np.bool_]:
        """A padded mask of the split's frames whose honey is ``low`` to ``high`` blocks away
        (low inclusive); frames without a known distance are never selected."""
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        maximum = max(int(self.offsets[index + 1] - self.offsets[index]) for index in selected)
        result = np.zeros((len(selected), maximum), dtype=np.bool_)
        for row, clip_index in enumerate(selected):
            start, stop = self.offsets[clip_index : clip_index + 2]
            distance = self.distance[start:stop]
            with np.errstate(invalid="ignore"):
                result[row, : stop - start] = (distance >= low) & (distance < high)
        return result

    def action_batch(
        self,
        split: str,
        *,
        include_context: bool = True,
        feature_group: str | None = None,
        include_hidden: bool = False,
    ) -> ActionTemporalBatch:
        """Batch clips with teacher-labelled action targets: visible frames only, or also
        frames where the honey is hidden (the teacher still acts on its true position)."""
        labelled = self._action_mask(include_hidden) & ~self.linger
        selected = self._action_rows(split, include_hidden)
        lengths = [int(self.offsets[index + 1] - self.offsets[index]) for index in selected]
        maximum = max(lengths)
        feature_indexes = (
            None if feature_group is None else self.sensory_feature_indexes(feature_group)
        )
        width = self.sensory_features.shape[1] if feature_indexes is None else feature_indexes.size
        if include_context:
            width += self.motion_context.shape[1]
        features = np.zeros((len(selected), maximum, width), dtype=np.float32)
        sequence_mask = np.zeros((len(selected), maximum), dtype=np.bool_)
        action_mask = np.zeros((len(selected), maximum), dtype=np.bool_)
        actions = np.zeros(
            (len(selected), maximum, self.teacher_actions.shape[1]), dtype=np.float32
        )
        for row, (clip_index, length) in enumerate(zip(selected, lengths, strict=True)):
            start, stop = self.offsets[clip_index : clip_index + 2]
            sensory = self.sensory_features[start:stop]
            if feature_indexes is not None:
                sensory = sensory[:, feature_indexes]
            features[row, :length] = (
                np.concatenate([sensory, self.motion_context[start:stop]], axis=1)
                if include_context
                else sensory
            )
            sequence_mask[row, :length] = True
            action_mask[row, :length] = labelled[start:stop]
            actions[row, :length] = self.teacher_actions[start:stop]
        return ActionTemporalBatch(features, sequence_mask, action_mask, actions)

    def action_source(
        self,
        split: str,
        *,
        context_columns: Sequence[int] = (),
        include_sensory: bool = True,
        include_hidden: bool = False,
        pad_to: int = 1,
        beliefs: Sequence[str] = (),
        clip_type_shares: Mapping[str, float] | None = None,
        every_clip: bool = False,
        exclude_planned: bool = False,
    ) -> "ClipActionSource":
        """The clips of ``action_batch(split, ...)``, gathered on demand (audit 2): a raw
        receptor cache is too wide to pad every clip at once. ``context_columns`` picks
        motion-context columns to append after the sensory features."""
        clips = (
            [index for index, value in enumerate(self.splits) if value == split]
            if every_clip
            else self._action_rows(split, include_hidden, beliefs)
        )
        if not clips:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        return ClipActionSource(
            self,
            tuple(clips),
            tuple(int(c) for c in context_columns),
            include_sensory,
            include_hidden,
            pad_to,
            tuple(beliefs),
            dict(clip_type_shares or {}),
            exclude_planned,
        )

    def _action_rows(
        self, split: str, include_hidden: bool, beliefs: Sequence[str] = ()
    ) -> list[int]:
        labelled = self._action_mask(include_hidden, beliefs) & ~self.linger
        selected = [
            index
            for index, value in enumerate(self.splits)
            if value == split and np.any(labelled[self.offsets[index] : self.offsets[index + 1]])
        ]
        if not selected:
            raise ValueError(f"cached clip dataset has no supervised {split!r} actions")
        return selected

    def action_visible(self, split: str, *, include_hidden: bool = False) -> NDArray[np.bool_]:
        """Honey visibility (B, T), row-aligned with ``action_batch(split, include_hidden=...)``."""
        selected = self._action_rows(split, include_hidden)
        lengths = [int(self.offsets[index + 1] - self.offsets[index]) for index in selected]
        visible = np.zeros((len(selected), max(lengths)), dtype=np.bool_)
        for row, (clip_index, length) in enumerate(zip(selected, lengths, strict=True)):
            start = self.offsets[clip_index]
            visible[row, :length] = self.visible[start : start + length]
        return visible

    def _action_mask(
        self, include_hidden: bool, beliefs: Sequence[str] = (), exclude_planned: bool = False
    ) -> NDArray[np.bool_]:
        mask = np.asarray(self.teacher_action_mask, dtype=np.bool_)
        if exclude_planned:
            mask = mask & ~self.planned
        if not include_hidden:
            mask = mask & np.asarray(self.visible, dtype=np.bool_)
        if beliefs:
            unknown = set(beliefs) - set(BELIEF_CODES)
            if unknown or not self.has_beliefs:
                raise ValueError(
                    f"cannot select action beliefs {sorted(beliefs)}: "
                    + (f"unknown {sorted(unknown)}" if unknown else "the cache has none")
                )
            mask = mask & np.isin(self.belief, [BELIEF_CODES[name] for name in beliefs])
        return mask

    def clearance_targets(self, split: str) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Clearance nearness ``1 - min(d, 6) / 6`` and its mask, aligned with ``batch(split)``.

        Nearness is 1 against a wall or drop and 0 at 6 blocks or more. Frames without
        clearance labels (older clips, untimed frames) are masked out.
        """
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        lengths = [int(self.offsets[index + 1] - self.offsets[index]) for index in selected]
        maximum = max(lengths)
        nearness = np.zeros((len(selected), maximum, 2 * CLEARANCE_RAYS), dtype=np.float32)
        mask = np.zeros((len(selected), maximum), dtype=np.bool_)
        for row, (clip_index, length) in enumerate(zip(selected, lengths, strict=True)):
            start, stop = self.offsets[clip_index : clip_index + 2]
            distance = np.minimum(self.clearance[start:stop], CLEARANCE_MAX_BLOCKS)
            nearness[row, :length] = 1.0 - distance / CLEARANCE_MAX_BLOCKS
            mask[row, :length] = self.clearance_mask[start:stop]
        return nearness, mask

    def action_targets(
        self,
        split: str,
        *,
        include_hidden: bool = True,
        still_weight: float | None = None,
        mask_final_linger: bool = False,
        mask_linger: bool = True,
        beliefs: Sequence[str] = (),
        clip_type_shares: Mapping[str, float] | None = None,
        exclude_planned: bool = False,
    ) -> ActionTargets:
        """Teacher commands for every clip of ``split``, row-aligned with ``batch(split)``.

        Optional imitation weights fight the "inertia" of behaviour cloning, where standing still
        is the teacher's most common act: ``still_weight`` scales frames where the teacher stands
        still without turning (forward < 0.1, |turn| < 1 degree/tick), and
        ``mask_final_linger`` drops the stand-still run that ends a clip (the teacher lingering
        at the honey after reaching it), a guess for caches without linger labels.
        ``mask_linger`` (the default) leaves out the frames labelled as lingering (dataset
        bias 10), which only caches built from labelled clips have.
        """
        selected = [index for index, value in enumerate(self.splits) if value == split]
        if not selected:
            raise ValueError(f"cached clip dataset has no {split!r} clips")
        lengths = [int(self.offsets[index + 1] - self.offsets[index]) for index in selected]
        maximum = max(lengths)
        labelled = self._action_mask(include_hidden, beliefs, exclude_planned)
        actions = np.zeros(
            (len(selected), maximum, self.teacher_actions.shape[1]), dtype=np.float32
        )
        mask = np.zeros((len(selected), maximum), dtype=np.bool_)
        for row, (clip_index, length) in enumerate(zip(selected, lengths, strict=True)):
            start, stop = self.offsets[clip_index : clip_index + 2]
            actions[row, :length] = self.teacher_actions[start:stop]
            mask[row, :length] = labelled[start:stop]
            if mask_linger:
                mask[row, :length] &= ~self.linger[start:stop]
        if still_weight is None and not mask_final_linger and not clip_type_shares:
            return ActionTargets(actions, mask)
        weights = np.ones(mask.shape, dtype=np.float32)
        if clip_type_shares:
            labelled_frames = np.zeros(self.frame_count, dtype=np.bool_)
            for row, clip_index in enumerate(selected):
                start = int(self.offsets[clip_index])
                labelled_frames[start : start + lengths[row]] = mask[row, : lengths[row]]
            frame_weights = self.clip_type_weights(labelled_frames, clip_type_shares)
            for row, clip_index in enumerate(selected):
                start = int(self.offsets[clip_index])
                weights[row, : lengths[row]] = frame_weights[start : start + lengths[row]]
        for row, length in enumerate(lengths):
            command = actions[row, :length]
            still = (command[:, 0] < STILL_FORWARD) & (np.abs(command[:, 2]) < STILL_TURN)
            if still_weight is not None:
                weights[row, :length][still] *= still_weight
            if mask_final_linger:
                moving = np.flatnonzero(~still)
                linger = moving[-1] + 1 if moving.size else 0
                weights[row, linger:length] = 0.0
        return ActionTargets(actions, mask, weights)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sensory_features=self.sensory_features,
            motion_context=self.motion_context,
            presence=self.presence,
            direction=self.direction,
            visible=self.visible,
            teacher_actions=self.teacher_actions,
            teacher_action_mask=self.teacher_action_mask,
            offsets=self.offsets,
            clearance=self.clearance,
            clearance_mask=self.clearance_mask,
            distance=self.distance,
            linger=self.linger,
            belief=self.belief,
            visible_degrees=self.visible_degrees,
            planned=self.planned,
            clip_ids=np.asarray(self.clip_ids),
            scene_ids=np.asarray(self.scene_ids),
            splits=np.asarray(self.splits),
            clip_types=np.asarray(self.clip_types),
            metadata=np.asarray(json.dumps(self.metadata, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: Path) -> "CachedClipDataset":
        with np.load(path, allow_pickle=False) as values:
            return cls(
                sensory_features=values["sensory_features"],
                motion_context=values["motion_context"],
                presence=values["presence"],
                direction=values["direction"],
                visible=values["visible"],
                teacher_actions=values["teacher_actions"],
                teacher_action_mask=values["teacher_action_mask"],
                offsets=values["offsets"],
                clip_ids=tuple(str(value) for value in values["clip_ids"]),
                scene_ids=tuple(str(value) for value in values["scene_ids"]),
                splits=tuple(str(value) for value in values["splits"]),
                clip_types=tuple(str(value) for value in values["clip_types"]),
                metadata=json.loads(str(values["metadata"])),
                clearance=(values["clearance"] if "clearance" in values.files else _no_clearance()),
                clearance_mask=(
                    values["clearance_mask"]
                    if "clearance_mask" in values.files
                    else _no_clearance_mask()
                ),
                distance=(values["distance"] if "distance" in values.files else _no_distance()),
                linger=(values["linger"] if "linger" in values.files else _no_clearance_mask()),
                belief=(values["belief"] if "belief" in values.files else np.zeros(0, np.int8)),
                visible_degrees=(
                    values["visible_degrees"]
                    if "visible_degrees" in values.files
                    else _no_distance()
                ),
                planned=(values["planned"] if "planned" in values.files else _no_clearance_mask()),
            )


@dataclass(frozen=True)
class ClipActionSource:
    """Clips with teacher commands, padded per request to the longest clip asked for (rounded
    up to ``pad_to``), with the same frames and masks as ``CachedClipDataset.action_batch``."""

    dataset: CachedClipDataset
    clips: tuple[int, ...]
    context_columns: tuple[int, ...]
    include_sensory: bool = True
    include_hidden: bool = False
    pad_to: int = 1
    beliefs: tuple[str, ...] = ()
    clip_type_shares: dict[str, float] = dataclass_field(default_factory=dict[str, float])
    exclude_planned: bool = False

    def __post_init__(self) -> None:
        width = self.dataset.motion_context.shape[1]
        if any(not 0 <= column < width for column in self.context_columns):
            raise ValueError(f"context columns must lie in [0, {width})")
        if not self.include_sensory and not self.context_columns:
            raise ValueError("an action source needs sensory features or context columns")
        if self.pad_to < 1:
            raise ValueError("pad_to must be positive")

    @property
    def sequences(self) -> int:
        return len(self.clips)

    @property
    def input_width(self) -> int:
        sensory = self.dataset.sensory_features.shape[1] if self.include_sensory else 0
        return sensory + len(self.context_columns)

    @property
    def action_width(self) -> int:
        return self.dataset.teacher_actions.shape[1]

    def _spans(self, rows: Sequence[int]) -> list[tuple[int, int]]:
        offsets = self.dataset.offsets
        return [(int(offsets[self.clips[r]]), int(offsets[self.clips[r] + 1])) for r in rows]

    def _length(self, spans: Sequence[tuple[int, int]]) -> int:
        longest = max(stop - start for start, stop in spans)
        return -(-longest // self.pad_to) * self.pad_to

    def frame_rows(self, rows: Sequence[int] | None = None) -> NDArray[np.int64]:
        """(B, T) cache row of each step of the chosen clips, -1 where padded."""
        spans = self._spans(range(self.sequences) if rows is None else rows)
        index = np.full((len(spans), self._length(spans)), -1, dtype=np.int64)
        for row, (start, stop) in enumerate(spans):
            index[row, : stop - start] = np.arange(start, stop)
        return index

    def _gather(self, values: NDArray[Any], index: NDArray[np.int64]) -> NDArray[Any]:
        gathered = values[np.maximum(index, 0)]
        gathered[index < 0] = 0
        return gathered

    def features(self, index: NDArray[np.int64]) -> NDArray[np.float32]:
        parts: list[NDArray[np.float32]] = []
        if self.include_sensory:
            parts.append(self._gather(self.dataset.sensory_features, index))
        if self.context_columns:
            context = self.dataset.motion_context[:, list(self.context_columns)]
            parts.append(self._gather(context, index))
        return np.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]

    def targets(
        self, index: NDArray[np.int64]
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.float32]]:
        """Sequence mask, action mask and teacher commands for ``frame_rows`` output."""
        # The connectome's training masks (audit 9): labelled frames, not lingering ones.
        labelled = (
            self.dataset._action_mask(  # pyright: ignore[reportPrivateUsage]
                self.include_hidden, self.beliefs
            )
            & ~self.dataset.linger
        )
        sequence = index >= 0
        return (
            sequence,
            self._gather(labelled, index) & sequence,
            self._gather(self.dataset.teacher_actions, index),
        )

    def frame_values(
        self, values: NDArray[Any], index: NDArray[np.int64] | None = None
    ) -> NDArray[Any]:
        """Any per-frame array (frames, ...) laid out like ``frame_rows`` (B, T, ...)."""
        return self._gather(np.asarray(values), self.frame_rows() if index is None else index)

    def knowledge_masks(
        self, index: NDArray[np.int64] | None = None
    ) -> dict[str, NDArray[np.bool_]]:
        """Masks for report splits: the teacher's belief (when known) and each clip type."""
        layout = self.frame_rows() if index is None else index
        masks: dict[str, NDArray[np.bool_]] = {}
        if self.dataset.has_beliefs:
            belief = self.frame_values(self.dataset.belief, layout)
            for name, code in BELIEF_CODES.items():
                masks[f"belief_{name}"] = (belief == code) & (layout >= 0)
        types = np.asarray(self.dataset.clip_types)[list(self.clips)]
        for clip_type in sorted(set(types.tolist())):
            masks[f"clip_type_{clip_type}"] = (types == clip_type)[:, None] & (layout >= 0)
        return masks

    @functools.cached_property
    def frame_weights(self) -> NDArray[np.float32] | None:
        """Per-frame loss weights from ``clip_type_shares`` over this source's clips."""
        if not self.clip_type_shares:
            return None
        labelled = np.zeros(self.dataset.frame_count, dtype=np.bool_)
        mask = (
            self.dataset._action_mask(  # pyright: ignore[reportPrivateUsage]
                self.include_hidden, self.beliefs
            )
            & ~self.dataset.linger
        )
        for start, stop in self._spans(range(self.sequences)):
            labelled[start:stop] = mask[start:stop]
        return self.dataset.clip_type_weights(labelled, self.clip_type_shares)

    def gather(self, rows: Sequence[int] | None = None) -> ActionTemporalBatch:
        index = self.frame_rows(rows)
        sequence, action, actions = self.targets(index)
        weights = self.frame_weights
        return ActionTemporalBatch(
            self.features(index),
            sequence,
            action,
            actions,
            None if weights is None else self._gather(weights, index),
        )

    def feature_statistics(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Mean and standard deviation (1 where constant) of the inputs over the clips' frames."""
        rows = np.concatenate([np.arange(a, b) for a, b in self._spans(range(self.sequences))])
        total = np.zeros(self.input_width, np.float64)
        square = np.zeros(self.input_width, np.float64)
        for start in range(0, rows.size, 4096):
            chunk = self.features(rows[start : start + 4096][None])[0].astype(np.float64)
            total += chunk.sum(axis=0)
            square += np.square(chunk).sum(axis=0)
        mean = total / rows.size
        deviation = np.sqrt(np.maximum(square / rows.size - np.square(mean), 0.0))
        scale = np.where(deviation > 1e-6, deviation, 1.0)
        return mean.astype(np.float32), scale.astype(np.float32)


_ALIGNED_CLIP_FIELDS = (
    "motion_context",
    "presence",
    "direction",
    "visible",
    "teacher_actions",
    "teacher_action_mask",
    "offsets",
    "clearance",
    "clearance_mask",
    "distance",
    "linger",
    "belief",
    "visible_degrees",
    "planned",
    "clip_ids",
    "scene_ids",
    "splits",
    "clip_types",
)


def combine_clip_features(
    parts: Sequence[tuple[str, CachedClipDataset]],
    composite_groups: Mapping[str, Sequence[str]],
) -> CachedClipDataset:
    """Concatenate sensory features from caches of the same clips into named groups.

    Every part becomes a group of its own name, and named groups inside a part are kept with
    shifted column indexes. Composite groups concatenate existing groups in the given order.
    Targets, context, offsets and clip identities must match exactly.
    """
    if not parts:
        raise ValueError("combine_clip_features requires at least one part")
    first = parts[0][1]
    for name, part in parts[1:]:
        for field in _ALIGNED_CLIP_FIELDS:
            left, right = np.asarray(getattr(first, field)), np.asarray(getattr(part, field))
            # Unknown distances are NaN in both parts.
            if not np.array_equal(left, right, equal_nan=left.dtype.kind == "f"):
                raise ValueError(f"clip cache part {name!r} differs in {field}")
    groups: dict[str, list[int]] = {}
    sources: dict[str, Any] = {}
    start = 0
    for name, part in parts:
        width = part.sensory_features.shape[1]
        own: dict[str, list[int]] = {name: list(range(start, start + width))}
        manifest = part.metadata.get("sensory_features")
        part_groups = (
            cast(dict[str, Any], manifest).get("groups") if isinstance(manifest, dict) else None
        )
        if isinstance(part_groups, dict):
            for group in cast(dict[str, Any], part_groups):
                indexes = part.sensory_feature_indexes(group)
                own[group] = (indexes + start).tolist()
        for group, indexes in own.items():
            if group in groups:
                raise ValueError(f"sensory feature group {group!r} is defined twice")
            groups[group] = indexes
        sources[name] = part.metadata
        start += width
    for name, members in composite_groups.items():
        if name in groups:
            raise ValueError(f"sensory feature group {name!r} is defined twice")
        missing = [member for member in members if member not in groups]
        if missing or not members:
            raise ValueError(f"composite group {name!r} references unknown groups {missing}")
        indexes = [index for member in members for index in groups[member]]
        if len(set(indexes)) != len(indexes):
            raise ValueError(f"composite group {name!r} repeats feature columns")
        groups[name] = indexes
    metadata = {key: value for key, value in first.metadata.items() if key != "sensory_features"}
    metadata["sensory_features"] = {
        "kind": "combined_clip_features",
        "parts": [name for name, _ in parts],
        "composites": {name: list(members) for name, members in composite_groups.items()},
        "groups": groups,
        "width": start,
        "sources": sources,
    }
    return CachedClipDataset(
        sensory_features=np.concatenate([part.sensory_features for _, part in parts], axis=1),
        motion_context=first.motion_context,
        presence=first.presence,
        direction=first.direction,
        visible=first.visible,
        teacher_actions=first.teacher_actions,
        teacher_action_mask=first.teacher_action_mask,
        offsets=first.offsets,
        clearance=first.clearance,
        clearance_mask=first.clearance_mask,
        distance=first.distance,
        linger=first.linger,
        belief=first.belief,
        visible_degrees=first.visible_degrees,
        planned=first.planned,
        clip_ids=first.clip_ids,
        scene_ids=first.scene_ids,
        splits=first.splits,
        clip_types=first.clip_types,
        metadata=metadata,
    )


def convert_honey_factory_clips(
    dataset_dir: Path,
    output_path: Path,
    *,
    matrix_cache: Path,
    frame_selection: Literal["all", "tick"] = "tick",
    sensory_transform: Callable[[SpatialBatch], NDArray[np.float32]] | None = None,
    sensory_feature_manifest: object | None = None,
    progress: Callable[[int, int], None] | None = None,
    panorama_factor: int | None = None,
    labels_only: bool = False,
    allow_partial: bool = False,
) -> CachedClipDataset:
    """Convert RGB clips through fly-vision, then ``sensory_transform`` (raw receptors, or a
    connectome's port values).

    With ``panorama_factor``, each row's RGB panorama is also area-downscaled by that factor
    and written beside the cache (``panorama_path``), for models that see pixels (audit 2).

    With ``labels_only``, no video is decoded and no eye sampled: the sensory features are one
    zero column, and every label, sense and teacher command is kept. Such a cache serves
    fits and controls that need no vision, such as the compass refit (audit 10)."""
    if labels_only and (sensory_transform is not None or panorama_factor is not None):
        raise ValueError("a label-only cache takes no sensory transform or panoramas")
    if not labels_only and sensory_transform is None:
        raise ValueError("clip conversion needs a sensory transform, or labels_only")
    if panorama_factor is not None and panorama_factor < 1:
        raise ValueError("panorama_factor must be positive")
    if frame_selection not in {"all", "tick"}:
        raise ValueError("frame_selection must be 'all' or 'tick'")
    if sensory_transform is not None and sensory_feature_manifest is None:
        raise ValueError("a custom sensory transform requires a feature manifest")
    manifest_path = dataset_dir / "dataset.json"
    manifest = cast(dict[str, Any], json.loads(manifest_path.read_text()))
    lifecycle = manifest.get("lifecycle")
    partial = allow_partial and lifecycle == "generating"
    if (lifecycle != "complete" and not partial) or manifest.get("kind") != "clips":
        raise ValueError(
            f"{dataset_dir} is not a complete clip dataset"
            + (
                " (pass allow_partial for a stopped run's finished clips)"
                if lifecycle == "generating"
                else ""
            )
        )
    capture = cast(dict[str, Any], manifest["capture"])
    if capture.get("mode") != "PANORAMA_310":
        raise ValueError("clip conversion currently requires PANORAMA_310")
    width, height = int(capture["width"]), int(capture["height"])
    lattice = fly_lattice()
    vision_config = FlyVisionConfig()
    eye = (
        None
        if labels_only
        else FlyEye(
            lattice,
            honey_factory_panorama(width, height),
            vision_config,
            cache_dir=matrix_cache,
        )
    )
    directions = to_unit(lattice.direction_deg[:, 0], lattice.direction_deg[:, 1]).astype(
        np.float32
    )
    panorama_rows = 0
    panorama_stream = None if panorama_factor is None else panorama_path(output_path).open("wb")
    clips = list(iter_clips(dataset_dir))
    if not clips:
        raise ValueError("dataset contains no clips")
    sensory_rows: list[NDArray[np.float32]] = []
    context_rows: list[NDArray[np.float32]] = []
    presence_rows: list[NDArray[np.float32]] = []
    distance_rows: list[NDArray[np.float32]] = []
    linger_rows: list[NDArray[np.bool_]] = []
    direction_rows: list[NDArray[np.float32]] = []
    visible_rows: list[NDArray[np.bool_]] = []
    action_rows: list[NDArray[np.float32]] = []
    action_mask_rows: list[NDArray[np.bool_]] = []
    clearance_rows: list[NDArray[np.float32]] = []
    clearance_mask_rows: list[NDArray[np.bool_]] = []
    belief_rows: list[NDArray[np.int8]] = []
    planned_rows: list[NDArray[np.bool_]] = []
    degree_rows: list[NDArray[np.float32]] = []
    teacher = cast(
        dict[str, Any],
        cast(dict[str, Any], manifest.get("generator") or {}).get("clips", {}).get("teacher", {}),
    )
    min_pixels = int(teacher.get("min_visible_pixels", 1))
    min_degrees = float(teacher.get("min_visible_degrees", 0.0))
    offsets = [0]
    clip_ids: list[str] = []
    scene_ids: list[str] = []
    splits: list[str] = []
    clip_types: list[str] = []
    context_adapter = EgocentricMotionContextAdapter()
    teacher_adapter = TeacherActionTargetAdapter()
    clearance_adapter = ClearanceTargetAdapter()
    for clip_index, clip in enumerate(clips, start=1):
        records: list[dict[str, Any]] = []
        activations: list[NDArray[np.float32]] = []
        if labels_only:
            records = [
                record
                for record in clip.labels()
                if frame_selection == "all" or "tick_labels" in record
            ]
        for clip_frame in () if labels_only else clip.frames():
            assert eye is not None
            if frame_selection == "tick" and "tick_labels" not in clip_frame.labels:
                continue
            rgb = np.asarray(clip_frame.rgb, dtype=np.uint8)
            mask = (np.asarray(clip_frame.visible_mask) > 0).astype(np.float64)
            receptors, _ = eye.sample_arrays(rgb, mask)
            activations.append(receptors)
            if panorama_stream is not None:
                assert panorama_factor is not None
                panorama_stream.write(downscale_panorama(rgb, panorama_factor).tobytes())
                panorama_rows += 1
            records.append(clip_frame.labels)
        if labels_only:
            sensory_rows.append(np.zeros((len(records), 1), dtype=np.float32))
        else:
            assert eye is not None
            sensory_rows.append(
                _sensory(
                    np.stack(activations),
                    eye,
                    lattice,
                    directions,
                    records,
                    cast(Callable[[SpatialBatch], NDArray[np.float32]], sensory_transform),
                )
            )
        context = context_adapter.convert(records)
        context_rows.append(context.values)
        presence, direction, visible = _clip_localisation_targets(records)
        distance_rows.append(_clip_distances(records))
        lingers = _clip_lingers(records)
        degrees, teacher_visible = teacher_visibility(
            records, width=width, height=height, min_pixels=min_pixels, min_degrees=min_degrees
        )
        presence_rows.append(presence)
        direction_rows.append(direction)
        # Audit 7: "visible" is the teacher's rule, not one pixel.
        visible_rows.append(teacher_visible if min_degrees > 0 or min_pixels > 1 else visible)
        degree_rows.append(degrees)
        teacher = teacher_adapter.add_to(
            BrainTargets(time_mask=np.ones(len(records), dtype=np.bool_)), records
        )
        assert teacher.teacher_actions is not None
        assert teacher.teacher_action_mask is not None
        actions, action_mask, source = align_commands_to_observations(
            records, teacher.teacher_actions.values, teacher.teacher_action_mask
        )
        action_rows.append(actions)
        action_mask_rows.append(action_mask)
        # Linger flags mark commands given after the honey was reached: they move with them.
        linger_rows.append((source >= 0) & lingers[np.maximum(source, 0)])
        belief_rows.append(clip_beliefs(records, source))
        planned_rows.append(clip_planned(records, source))
        clearance, clearance_mask = clearance_adapter.convert(records)
        clearance_rows.append(clearance)
        clearance_mask_rows.append(clearance_mask)
        offsets.append(offsets[-1] + len(records))
        clip_ids.append(str(clip.record["clip_id"]))
        scene_ids.append(str(clip.record["scene_id"]))
        splits.append(str(clip.record["split"]))
        clip_types.append(str(clip.record["clip_type"]))
        if progress is not None:
            progress(clip_index, len(clips))
    panorama: dict[str, object] | None = None
    if panorama_stream is not None:
        panorama_stream.close()
        assert panorama_factor is not None
        panorama = {
            "file": panorama_path(output_path).name,
            "factor": panorama_factor,
            "shape": [panorama_rows, height // panorama_factor, width // panorama_factor, 3],
            "dtype": "uint8",
            "downscale": "area mean",
        }
    result = CachedClipDataset(
        sensory_features=np.concatenate(sensory_rows),
        motion_context=np.concatenate(context_rows),
        presence=np.concatenate(presence_rows),
        direction=np.concatenate(direction_rows),
        visible=np.concatenate(visible_rows),
        teacher_actions=np.concatenate(action_rows),
        teacher_action_mask=np.concatenate(action_mask_rows),
        offsets=np.asarray(offsets, dtype=np.int64),
        clearance=np.concatenate(clearance_rows),
        clearance_mask=np.concatenate(clearance_mask_rows),
        distance=np.concatenate(distance_rows),
        linger=np.concatenate(linger_rows),
        belief=np.concatenate(belief_rows),
        visible_degrees=np.concatenate(degree_rows),
        planned=np.concatenate(planned_rows),
        clip_ids=tuple(clip_ids),
        scene_ids=tuple(scene_ids),
        splits=tuple(splits),
        clip_types=tuple(clip_types),
        metadata={
            "format": "fly-brain-cached-clips-v1",
            "source_dataset_id": str(manifest["dataset_id"]),
            # Audit 12: live runs refuse this seed, which would rebuild training scenes.
            "source_seed": cast(dict[str, Any], manifest.get("generator") or {}).get("seed"),
            "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "source_clips_sha256": (
                hashlib.sha256((dataset_dir / "clips.jsonl").read_bytes()).hexdigest()
                if partial
                else manifest["integrity"]["indexes"]["clips"]["sha256"]
            ),
            # A stopped run: only the clips it finished (each clips.jsonl line is one).
            "partial_dataset": partial,
            "lattice_hash": lattice_hash(lattice),
            "sensor_config_hash": config_hash(vision_config),
            "sensory_features": (
                {"kind": LABELS_ONLY_KIND, "width": 1} if labels_only else sensory_feature_manifest
            ),
            "frame_selection": frame_selection,
            "linger_labels": True,
            "action_alignment": OBSERVATION_ALIGNMENT,
            # Audit 8: how the labelled frames divide between clip types.
            "clip_type_frames": {
                clip_type: int(
                    sum(
                        int(np.count_nonzero(mask & ~linger))
                        for mask, linger, other in zip(
                            action_mask_rows, linger_rows, clip_types, strict=True
                        )
                        if other == clip_type
                    )
                )
                for clip_type in sorted(set(clip_types))
            },
            "visible_rule": (
                {"min_visible_pixels": min_pixels, "min_visible_degrees": min_degrees}
                if min_degrees > 0 or min_pixels > 1
                else "any_pixel"
            ),
            **({} if panorama is None else {"panorama": panorama}),
        },
    )
    result.save(output_path)
    return result


#: ``sensory_features.kind`` of a raw-receptor clip cache.
RAW_RECEPTOR_KIND = "raw_receptors"


#: ``sensory_features.kind`` of a label-only clip cache (audit 10).
LABELS_ONLY_KIND = "labels_only"


def _sensory(
    signals: NDArray[np.float32],
    eye: FlyEye,
    lattice: Any,
    directions: NDArray[np.float32],
    records: Sequence[Mapping[str, Any]],
    sensory_transform: Callable[[SpatialBatch], NDArray[np.float32]],
) -> NDArray[np.float32]:
    """One clip's sensory features from its receptor signals (frames, sites, channels)."""
    batch = SpatialBatch(
        signals,
        eye.sm.valid,
        np.zeros((signals.shape[0], lattice.ommatidium_id.size), dtype=np.float32),
        directions,
    )
    sensory = np.asarray(sensory_transform(batch), dtype=np.float32)
    if sensory.ndim != 2 or sensory.shape[0] != len(records):
        raise ValueError("clip sensory transform must return shape (frames, features)")
    return sensory


def raw_receptor_features(batch: SpatialBatch) -> NDArray[np.float32]:
    """Every receptor value of every site, ``(frames, sites * channels)``, invalid sites zero:
    the input of the receptor GRU control (audit 2)."""
    values = np.where(batch.valid[None, :, None], batch.signals, 0.0)
    return values.reshape(values.shape[0], -1).astype(np.float32)


def port_values_from_receptors(
    dataset: CachedClipDataset,
    transform: Any,
    valid: NDArray[np.bool_],
    manifest: Mapping[str, Any],
    chunk: int = 4096,
) -> CachedClipDataset:
    """A connectome port-value cache computed from a raw-receptor cache, through a fixed
    (not learned) input transform: the same values ``prepare-port-clips`` would give, without
    sampling the eye again. ``valid`` names the eye's valid sites."""
    raw = dataset.metadata.get("sensory_features")
    if not isinstance(raw, dict) or cast(dict[str, Any], raw).get("kind") != RAW_RECEPTOR_KIND:
        raise ValueError("port values derive only from a raw receptor cache")
    sites = int(cast(dict[str, Any], raw)["sites"])
    features = dataset.sensory_features.reshape(dataset.frame_count, sites, -1)
    parts: list[NDArray[np.float32]] = []
    for start in range(0, dataset.frame_count, chunk):
        signals = np.asarray(features[start : start + chunk], dtype=np.float32)
        batch = SpatialBatch(
            signals,
            valid,
            np.zeros((signals.shape[0], sites), dtype=np.float32),
            np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (sites, 1)),
        )
        parts.append(np.asarray(transform.transform(batch), dtype=np.float32))
    metadata = {key: value for key, value in dataset.metadata.items() if key != "panorama"}
    metadata["sensory_features"] = {**dict(manifest), "derived_from": RAW_RECEPTOR_KIND}
    return replace(dataset, sensory_features=np.concatenate(parts), metadata=metadata)


def downscale_panorama(rgb: NDArray[np.uint8], factor: int) -> NDArray[np.uint8]:
    """Area-mean downscale of an (H, W, 3) panorama by ``factor`` (H and W are cropped to a
    multiple of it)."""
    image = np.asarray(rgb)
    height, width = image.shape[0] // factor, image.shape[1] // factor
    blocks = image[: height * factor, : width * factor].reshape(
        height, factor, width, factor, image.shape[2]
    )
    return np.rint(blocks.mean(axis=(1, 3), dtype=np.float64)).astype(np.uint8)


def panorama_path(cache_path: Path) -> Path:
    """Where a clip cache's downscaled panoramas are written: beside it, as raw uint8."""
    return cache_path.with_name(cache_path.name + ".panorama.u8")


def load_panorama(cache_path: Path, dataset: CachedClipDataset) -> NDArray[np.uint8]:
    """The cache's panoramas, ``(frames, h, w, 3)`` uint8, memory-mapped, one per cache row."""
    raw = dataset.metadata.get("panorama")
    if not isinstance(raw, dict):
        raise ValueError(f"{cache_path} has no panoramas; build it with --panorama-factor")
    shape = tuple(int(value) for value in cast(dict[str, Any], raw)["shape"])
    if shape[0] != dataset.frame_count:
        raise ValueError("the cache's panoramas do not have one image per row")
    return np.memmap(panorama_path(cache_path), dtype=np.uint8, mode="r", shape=shape)


def _clip_lingers(records: list[dict[str, Any]]) -> NDArray[np.bool_]:
    """Whether each frame's tick came after the clip reached the honey (``tick_labels.linger``)."""
    return np.array(
        [
            bool(cast(dict[str, Any], record.get("tick_labels") or {}).get("linger"))
            for record in records
        ],
        dtype=np.bool_,
    )


def _clip_distances(records: list[dict[str, Any]]) -> NDArray[np.float32]:
    """Each frame's distance to the honey in blocks (``target.distance_blocks``), NaN without it."""
    distance = np.full(len(records), np.nan, dtype=np.float32)
    for index, record in enumerate(records):
        target = cast(dict[str, Any], record["target"])
        value = target.get("distance_blocks")
        if target.get("target_present") and isinstance(value, int | float):
            distance[index] = float(value)
    return distance


def _clip_localisation_targets(
    records: list[dict[str, Any]],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    presence = np.zeros(len(records), dtype=np.float32)
    direction = np.zeros((len(records), 3), dtype=np.float32)
    visible = np.zeros(len(records), dtype=np.bool_)
    for index, record in enumerate(records):
        target = cast(dict[str, Any], record["target"])
        presence[index] = float(bool(target["target_present"]))
        visible[index] = int(target["visible_pixels"]) > 0
        bearing = record.get("bearing")
        if presence[index] and isinstance(bearing, dict):
            bearing_values = cast(dict[str, Any], bearing)
            direction[index] = to_unit(
                np.asarray(float(bearing_values["azimuth_degrees"])),
                np.asarray(float(bearing_values["elevation_degrees"])),
            )
    return presence, direction, visible
