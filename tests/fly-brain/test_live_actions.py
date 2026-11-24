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
