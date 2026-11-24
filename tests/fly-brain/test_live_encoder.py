from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from fly_brain.live import FrameEncoder
from fly_brain.models import SpatialBatch


class FakeEye:
    """Two sites; activation = mean red and green per half of the image; records masks."""

    def __init__(self) -> None:
        self.masks: list[NDArray[np.float64]] = []
        self.valid = np.ones(2, dtype=np.bool_)

    def sample_arrays(
        self, panorama: Any, mask: Any
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        self.masks.append(mask)
        left, right = panorama[:, :2].astype(np.float32), panorama[:, 2:].astype(np.float32)
        receptors = np.array([left.mean((0, 1))[:2], right.mean((0, 1))[:2]], dtype=np.float32)
        return receptors, np.zeros(2, dtype=np.float32)


def frontend(batch: SpatialBatch) -> NDArray[np.float32]:
    return batch.signals.reshape(batch.rows, -1) / 255.0


def senses(yaw_rate: float) -> dict[str, Any]:
    return {
        "forward_speed": 0.1,
        "strafe_speed": 0.0,
        "vertical_speed": 0.0,
        "yaw_rate": yaw_rate,
        "pitch_rate": 0.0,
        "pitch": 5.0,
        "on_ground": True,
        "bumped": False,
        "in_water": False,
        "last_command": {"forward": 1.0, "strafe": 0.0, "turn_rate": 2.0, "pitch_rate": 0.0},
    }


def test_encoder_builds_ports_then_signed_yaw_ports_from_a_maskless_eye() -> None:
    eye = FakeEye()
    encoder = FrameEncoder(
        eye,
        frontend,
        valid=eye.valid,
        directions=np.zeros((2, 3), dtype=np.float32),
        self_motion_signs=np.array([1.0, -1.0, 1.0], dtype=np.float32),
        self_motion_scale=0.5,
    )
    rgb = np.zeros((2, 4, 3), dtype=np.uint8)
    rgb[:, :2, 0] = 255

    values = encoder.encode(rgb, senses(yaw_rate=4.0))

    np.testing.assert_allclose(values, [1.0, 0.0, 0.0, 0.0, 2.0, -2.0, 2.0])
    assert values.dtype == np.float32
    assert not eye.masks[0].any()  # the student never sees the honey's mask


def test_encoder_without_self_motion_returns_only_the_frontend_ports() -> None:
    eye = FakeEye()
    encoder = FrameEncoder(eye, frontend, valid=eye.valid, directions=np.zeros((2, 3)))

    values = encoder.encode(np.zeros((2, 4, 3), dtype=np.uint8), senses(yaw_rate=4.0))

    assert values.shape == (4,)
    with pytest.raises(ValueError, match="rgb"):
        encoder.encode(np.zeros((2, 4), dtype=np.uint8), senses(0.0))


def test_motion_context_fills_absent_command_fields_as_the_protocol_defines() -> None:
    from fly_brain.live.encoder import motion_context

    row = motion_context(senses(yaw_rate=3.0))

    assert row[3] == 3.0
    assert len(row) == len(motion_context({**senses(0.0), "last_command": {}}))
