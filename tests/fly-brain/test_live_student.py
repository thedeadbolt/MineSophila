from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.live import ActionMapper, AgentStep
from fly_brain.live.student import answer_student
from honey_factory_tools.control import Command
from honey_factory_tools.student import StudentMessage

MOTOR = {"max_turn_rate": 9.0, "max_pitch_rate": 6.0}


class FakeLink:
    def __init__(self, messages: list[StudentMessage]) -> None:
        self.messages = messages
        self.answers: list[Any] = []

    def __iter__(self) -> Iterator[StudentMessage]:
        return iter(self.messages)

    def ok(self) -> None:
        self.answers.append("ok")

    def command(self, command: Command) -> None:
        self.answers.append(command)


class Encoder:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        self.shapes.append(rgb.shape)
        return np.zeros(1, np.float32)


class Agent:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def step(self, port_values: NDArray[np.float32]) -> AgentStep:
        return AgentStep(0.5, np.zeros(3, np.float32), np.array([1.0, 12.0, 9.0], np.float32))


def observation(tick: int) -> StudentMessage:
    header = {
        "type": "observation",
        "clip_id": "c",
        "tick": tick,
        "frame_index": tick - 1,
        "width": 2,
        "height": 1,
        "senses": {"pitch": 44.0},
    }
    return StudentMessage("observation", header, bytes(6))


def test_the_brain_answers_each_student_tick_and_resets_per_clip() -> None:
    link = FakeLink(
        [
            StudentMessage("clip_start", {"clip_id": "c"}),
            observation(1),
            observation(2),
            StudentMessage("clip_end", {"clip_id": "c", "record": {"summary": {"reached": True}}}),
            StudentMessage("clip_start", {"clip_id": "d"}),
        ]
    )
    encoder, agent = Encoder(), Agent()

    summary = answer_student(
        link, encoder, agent, ActionMapper((0, 2, 3), MOTOR, pitch_limits=(0.0, 45.0))
    )

    assert agent.resets == 2
    assert encoder.shapes == [(1, 2, 3), (1, 2, 3)]
    assert link.answers[0] == "ok"
    assert link.answers[3] == "ok"
    assert link.answers[4] == "ok"
    # Clipped to the motor limits, and the neck limit stops pitch at 45 from a sensed 44.
    assert link.answers[1] == Command(forward=1.0, turn_rate=9.0, pitch_rate=1.0)
    assert summary == {"clips": 1, "reached": 1, "ticks": 2}
