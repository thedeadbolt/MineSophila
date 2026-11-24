"""The fly brain as the student of a student clip dataset (ADR 0033, Slice 10).

The game asks for the command of every tick the teacher would drive, from the frame that ended
the previous tick and the body's senses. The brain answers each with the same encoder, agent
and bounded mapping as ``run-live``. The dataset records everything else: the teacher's labels,
truth, reach and miss reasons.
"""

from collections.abc import Iterator, Mapping
from typing import Any, Protocol, cast

import numpy as np

from fly_brain.live.actions import ActionMapper
from fly_brain.live.episode import Agent, Encoder
from honey_factory_tools.control import Command
from honey_factory_tools.student import StudentMessage


class Link(Protocol):
    def __iter__(self) -> Iterator[StudentMessage]: ...

    def ok(self) -> None: ...

    def command(self, command: Command) -> None: ...


def answer_student(
    link: Link, encoder: Encoder, agent: Agent, mapper: ActionMapper
) -> dict[str, int]:
    """Answer the link until the game closes it; returns counts of kept clips, reached and ticks."""
    clips = reached = ticks = 0
    for message in link:
        if message.type == "clip_start":
            agent.reset()
            link.ok()
        elif message.type == "observation":
            if message.rgb is None:
                raise ValueError("an observation without its frame")
            rgb = np.frombuffer(message.rgb, dtype=np.uint8).reshape(
                message.height, message.width, 3
            )
            senses: Mapping[str, Any] = message.header.get("senses") or {}
            output = agent.step(encoder.encode(rgb, senses))
            pitch = senses.get("pitch")
            link.command(
                mapper.command(
                    output.actions, pitch=float(pitch) if isinstance(pitch, int | float) else None
                )
            )
            ticks += 1
        elif message.type == "clip_end":
            clips += 1
            record = cast(dict[str, Any], message.header.get("record") or {})
            summary = cast(dict[str, Any], record.get("summary") or {})
            reached += 1 if summary.get("reached") is True else 0
            link.ok()
        else:
            raise ValueError(f"unexpected student-link message {message.type!r}")
    return {"clips": clips, "reached": reached, "ticks": ticks}
