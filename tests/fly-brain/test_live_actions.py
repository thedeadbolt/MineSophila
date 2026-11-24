import numpy as np
import pytest

from fly_brain.live import ActionMapper
from honey_factory_tools.control import Command

MOTOR = {"max_turn_rate": 9.0, "max_turn_accel": 1.8, "max_pitch_rate": 6.0, "max_pitch_accel": 1.2}


def test_action_mapper_names_columns_and_clips_to_the_motor_limits() -> None:
    mapper = ActionMapper(columns=(0, 2, 3), motor=MOTOR)

    command = mapper.command(np.array([1.7, -12.0, 2.5], dtype=np.float32))

    assert command == Command(forward=1.0, turn_rate=-9.0, pitch_rate=2.5)
    assert mapper.command(np.array([-3.0, 4.0, 9.0])) == Command(
        forward=-1.0, turn_rate=4.0, pitch_rate=6.0
    )


def test_action_mapper_stops_on_non_finite_actions_and_rejects_bad_settings() -> None:
    mapper = ActionMapper(columns=(0, 2, 3), motor=MOTOR)

    assert mapper.command(np.array([np.nan, 1.0, 1.0])) == Command()
    with pytest.raises(ValueError, match="columns"):
        ActionMapper(columns=(0, 4), motor=MOTOR)
    with pytest.raises(ValueError, match="max_turn_rate"):
        ActionMapper(columns=(0, 2), motor={})
    with pytest.raises(ValueError, match="actions"):
        mapper.command(np.zeros(2))


def test_a_neck_limit_keeps_head_pitch_within_range() -> None:
    mapper = ActionMapper(columns=(0, 2, 3), motor=MOTOR, pitch_limits=(0.0, 45.0))

    # Looking down at 43 degrees, a +5 deg/tick command would pass 45: it stops at the limit.
    assert mapper.command(np.array([1.0, 0.0, 5.0]), pitch=43.0).pitch_rate == 2.0
    assert mapper.command(np.array([1.0, 0.0, 5.0]), pitch=50.0).pitch_rate == -5.0
    assert mapper.command(np.array([1.0, 0.0, -4.0]), pitch=2.0).pitch_rate == -2.0
    assert mapper.command(np.array([1.0, 0.0, 3.0]), pitch=10.0).pitch_rate == 3.0
    # Without a sensed pitch, or without limits, the command is only clipped to the motor.
    assert mapper.command(np.array([1.0, 0.0, 5.0])).pitch_rate == 5.0
    with pytest.raises(ValueError, match="pitch_limits"):
        ActionMapper(columns=(0, 2, 3), motor=MOTOR, pitch_limits=(45.0, 0.0))
