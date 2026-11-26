"""Causal movement context and teacher targets from Honey Factory frame records."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.contracts import (
    Availability,
    BrainTargets,
    FeatureBlock,
    FeatureSchema,
    FeatureSpec,
)

type FrameRecord = dict[str, Any]


class ContextAdapter(Protocol):
    def convert(self, frame_records: Sequence[FrameRecord]) -> FeatureBlock | None: ...


@dataclass(frozen=True)
class NoContextAdapter:
    def convert(self, frame_records: Sequence[FrameRecord]) -> None:
        if not frame_records:
            raise ValueError("at least one frame record is required")
        return None


_CONTEXT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("forward_speed", "blocks/tick", "Measured egocentric forward speed"),
    ("strafe_speed", "blocks/tick", "Measured egocentric strafe speed"),
    ("vertical_speed", "blocks/tick", "Measured vertical speed"),
    ("yaw_rate", "degrees/tick", "Measured yaw rate"),
    ("pitch_rate", "degrees/tick", "Measured pitch rate"),
    ("pitch", "degrees", "Current head pitch"),
    ("on_ground", "1", "Whether the body is on the ground"),
    ("bumped", "1", "Whether the body collided this tick"),
    ("in_water", "1", "Whether the body is in water"),
    ("last_forward", "1", "Previous command forward value"),
    ("last_strafe", "1", "Previous command strafe value"),
    ("last_turn_rate", "degrees/tick", "Previous command turn rate"),
    ("last_pitch_rate", "degrees/tick", "Previous command pitch rate"),
    ("last_jump", "1", "Previous command jump value"),
    ("touch_left", "1", "Antenna touch on the left"),
    ("touch_front", "1", "Antenna touch in front"),
    ("touch_right", "1", "Antenna touch on the right"),
)

TOUCH_CONTEXT_NAMES = ("touch_left", "touch_front", "touch_right")
#: The motion-context columns, in order.
CONTEXT_NAMES = tuple(name for name, _, _ in _CONTEXT_FIELDS)
_TOUCH_SIDES = ("left", "front", "right")


def touch_context_indexes(width: int) -> NDArray[np.int64]:
    """The motion-context columns holding touch, for a context ``width`` wide."""
    names = [name for name, _, _ in _CONTEXT_FIELDS]
    indexes = np.asarray([names.index(name) for name in TOUCH_CONTEXT_NAMES], dtype=np.int64)
    if width <= int(indexes.max()):
        raise ValueError(
            "this cache's motion context has no touch; rebuild it with prepare-port-clips"
        )
    return indexes


EGOCENTRIC_MOTION_SCHEMA = FeatureSchema(
    tuple(
        FeatureSpec(name, units, description, "honey-factory senses", Availability.AGENT)
        for name, units, description in _CONTEXT_FIELDS
    )
)


def _number(record: FrameRecord, key: str) -> float:
    value = record.get(key)
    if not isinstance(value, int | float | bool):
        raise ValueError(f"Honey Factory record field {key!r} is not numeric")
    return float(value)


def _context_row(senses: FrameRecord) -> list[float]:
    command_value = senses.get("last_command")
    if not isinstance(command_value, dict):
        raise ValueError("Honey Factory senses have no last_command object")
    command = cast(FrameRecord, command_value)
    return [
        *[
            _number(senses, name)
            for name in (
                "forward_speed",
                "strafe_speed",
                "vertical_speed",
                "yaw_rate",
                "pitch_rate",
                "pitch",
                "on_ground",
                "bumped",
                "in_water",
            )
        ],
        *[
            _number(command, name)
            for name in ("forward", "strafe", "turn_rate", "pitch_rate", "jump")
        ],
        *_touch(senses),
    ]


def _touch(senses: FrameRecord) -> list[float]:
    """Antenna touch (left, front, right); senses recorded before touch existed read 0."""
    touch = senses.get("touch")
    if touch is None:
        return [0.0, 0.0, 0.0]
    if not isinstance(touch, dict):
        raise ValueError("Honey Factory senses have an invalid touch object")
    record = cast(FrameRecord, touch)
    return [float(bool(record.get(side, False))) for side in _TOUCH_SIDES]


@dataclass(frozen=True)
class EgocentricMotionContextAdapter:
    """Use the latest senses available at or before each captured frame."""

    def convert(self, frame_records: Sequence[FrameRecord]) -> FeatureBlock:
        if not frame_records:
            raise ValueError("at least one frame record is required")
        rows: list[list[float]] = []
        latest: FrameRecord | None = None
        for index, frame in enumerate(frame_records):
            labels = frame.get("tick_labels")
            if labels is not None:
                if not isinstance(labels, dict):
                    raise ValueError(f"frame record {index} has invalid tick_labels.senses")
                label_record = cast(FrameRecord, labels)
                senses = label_record.get("senses")
                if not isinstance(senses, dict):
                    raise ValueError(f"frame record {index} has invalid tick_labels.senses")
                latest = cast(FrameRecord, senses)
            if latest is None:
                raise ValueError("the first frame record must provide tick_labels.senses")
            rows.append(_context_row(latest))
        return FeatureBlock(np.asarray(rows, dtype=np.float32), EGOCENTRIC_MOTION_SCHEMA)


_ACTION_FIELDS: tuple[tuple[str, str], ...] = (
    ("forward", "1"),
    ("strafe", "1"),
    ("turn_rate", "degrees/tick"),
    ("pitch_rate", "degrees/tick"),
    ("jump", "1"),
    ("delay_ticks", "ticks"),
)

TEACHER_ACTION_SCHEMA = FeatureSchema(
    tuple(
        FeatureSpec(
            name,
            units,
            "Teacher command target",
            "honey-factory tick_labels.teacher",
            Availability.TEACHER,
        )
        for name, units in _ACTION_FIELDS
    )
)


@dataclass(frozen=True)
class TeacherActionTargetAdapter:
    """Add teacher commands only where a frame record actually carries one."""

    def add_to(self, targets: BrainTargets, frame_records: Sequence[FrameRecord]) -> BrainTargets:
        if len(frame_records) != targets.time_steps:
            raise ValueError("frame records and targets must have equal time lengths")
        values = np.zeros((targets.time_steps, TEACHER_ACTION_SCHEMA.width), dtype=np.float32)
        mask = np.zeros(targets.time_steps, dtype=np.bool_)
        for index, frame in enumerate(frame_records):
            labels = frame.get("tick_labels")
            label_record = cast(FrameRecord, labels) if isinstance(labels, dict) else None
            teacher = None if label_record is None else label_record.get("teacher")
            if teacher is None:
                continue
            if not isinstance(teacher, dict):
                raise ValueError(f"frame record {index} has an invalid teacher command")
            command = cast(FrameRecord, teacher)
            values[index] = [_number(command, name) for name, _ in _ACTION_FIELDS]
            mask[index] = True
        return replace(
            targets,
            teacher_actions=FeatureBlock(values, TEACHER_ACTION_SCHEMA),
            teacher_action_mask=mask,
        )


CLEARANCE_RAYS = 9
CLEARANCE_MAX_BLOCKS = 6.0


@dataclass(frozen=True)
class ClearanceTargetAdapter:
    """Privileged clearance rays (ADR 0034): wall then drop distances, where a tick has them."""

    def convert(
        self, frame_records: Sequence[FrameRecord]
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        values = np.full(
            (len(frame_records), 2 * CLEARANCE_RAYS), CLEARANCE_MAX_BLOCKS, dtype=np.float32
        )
        mask = np.zeros(len(frame_records), dtype=np.bool_)
        for index, frame in enumerate(frame_records):
            labels = frame.get("tick_labels")
            clearance = (
                cast(FrameRecord, labels).get("clearance") if isinstance(labels, dict) else None
            )
            if clearance is None:
                continue
            if not isinstance(clearance, dict):
                raise ValueError(f"frame record {index} has invalid tick_labels.clearance")
            record = cast(FrameRecord, clearance)
            walls, drops = record.get("wall_blocks"), record.get("drop_blocks")
            if not (
                isinstance(walls, list)
                and isinstance(drops, list)
                and len(cast(list[Any], walls)) == CLEARANCE_RAYS
                and len(cast(list[Any], drops)) == CLEARANCE_RAYS
            ):
                raise ValueError(f"frame record {index} clearance needs {CLEARANCE_RAYS} rays")
            rays = [*cast(list[Any], walls), *cast(list[Any], drops)]
            values[index] = [float(value) for value in rays]
            mask[index] = True
        return values, mask
