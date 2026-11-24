import json
import socket
import struct
import threading
from pathlib import Path
from typing import Any

from honey_factory_tools import student
from honey_factory_tools.control import Command

TOKEN = "b" * 64


def _send(
    connection: socket.socket, header: dict[str, Any], blobs: list[bytes] | None = None
) -> None:
    blobs = blobs or []
    if blobs:
        header = {**header, "blobs": [len(blob) for blob in blobs]}
    text = json.dumps(header).encode()
    connection.sendall(struct.pack(">I", len(text)) + text + b"".join(blobs))


def _receive(connection: socket.socket) -> dict[str, Any] | None:
    size = connection.recv(4, socket.MSG_WAITALL)
    if len(size) < 4:
        return None
    (length,) = struct.unpack(">I", size)
    return json.loads(connection.recv(length, socket.MSG_WAITALL))


class FakeGame:
    """Plays the game's side of the student link: one clip of two observations."""

    def __init__(self) -> None:
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.replies: list[dict[str, Any]] = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        connection, _ = self.listener.accept()
        with connection:
            hello = _receive(connection)
            assert hello is not None
            assert hello["token"] == TOKEN
            _send(connection, {"type": "hello", "version": 1})
            _send(connection, {"type": "clip_start", "dataset_id": "ds", "clip_id": "s000001-c00"})
            self.replies.append(_receive(connection) or {})
            for tick in (1, 2):
                header = {
                    "type": "observation",
                    "clip_id": "s000001-c00",
                    "tick": tick,
                    "frame_index": tick - 1,
                    "width": 2,
                    "height": 1,
                    "senses": {"pitch": 3.0},
                }
                _send(connection, header, [bytes([tick] * 6)])
                self.replies.append(_receive(connection) or {})
            _send(
                connection,
                {
                    "type": "clip_end",
                    "clip_id": "s000001-c00",
                    "record": {"summary": {"reached": True}},
                },
            )
            self.replies.append(_receive(connection) or {})

    def connection_file(self, tmp_path: Path) -> Path:
        path = tmp_path / "honey-factory-student.json"
        path.write_text(json.dumps({"port": self.port, "token": TOKEN, "kind": "student"}))
        return path


def test_a_student_answers_every_message_until_the_game_closes(tmp_path: Path) -> None:
    game = FakeGame()
    seen: list[str] = []

    with student.StudentClient.connect(game.connection_file(tmp_path)) as client:
        for message in client:
            seen.append(message.type)
            if message.type == "observation":
                assert message.rgb == bytes([message.header["tick"]] * 6)
                assert (message.width, message.height) == (2, 1)
                client.command(Command(forward=1.0, turn_rate=float(message.header["tick"])))
            else:
                client.ok()

    game.thread.join(timeout=5)
    assert seen == ["clip_start", "observation", "observation", "clip_end"]
    assert [r["type"] for r in game.replies] == ["ok", "command", "command", "ok"]
    assert game.replies[2]["command"]["turn_rate"] == 2.0
