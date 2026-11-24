"""Reference client for the student link of a student clip dataset (ADR 0033).

While a dataset whose config sets ``clips.student`` generates, the game writes
``honey-factory-student.json`` to its game directory and asks one connected program for the
command of every tick the teacher would drive. The game speaks and the program answers each
message once (``packages/honey-factory/docs/control-protocol.md``, "Student link"):
``clip_start`` and ``clip_end`` are answered with ``ok``, ``observation`` with ``command``.
"""

import json
import socket
import struct
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from honey_factory_tools.control import MAX_MESSAGE_BYTES, PROTOCOL_VERSION, Command

Json = dict[str, Any]
CONNECTION_FILE = "honey-factory-student.json"


@dataclass(frozen=True)
class StudentMessage:
    """One message from the game: its type, header and, for an observation, the RGB frame."""

    type: str
    header: Json
    rgb: bytes | None = None

    @property
    def width(self) -> int:
        return int(self.header["width"])

    @property
    def height(self) -> int:
        return int(self.header["height"])


class StudentClient:
    """A connection to a running student link; iterate it for messages and answer each."""

    def __init__(self, sock: socket.socket, token: str) -> None:
        self._socket = sock
        self._pending = False
        self._send({"type": "hello", "version": PROTOCOL_VERSION, "token": token})
        reply, _ = self._read()
        if reply.get("type") != "hello":
            raise ConnectionError(f"the student link refused the connection: {reply}")

    @classmethod
    def connect(cls, connection_file: Path, timeout: float | None = None) -> Self:
        details = json.loads(connection_file.read_text(encoding="utf-8"))
        sock = socket.create_connection(("127.0.0.1", int(details["port"])), timeout=timeout)
        sock.settimeout(None)
        try:
            return cls(sock, str(details["token"]))
        except BaseException:
            sock.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __iter__(self) -> Iterator[StudentMessage]:
        """Messages until the game closes the link; answer each before taking the next."""
        while True:
            if self._pending:
                raise RuntimeError("answer the previous student-link message first")
            try:
                header, blobs = self._read()
            except OSError:
                return
            self._pending = True
            yield StudentMessage(str(header.get("type")), header, blobs[0] if blobs else None)

    def ok(self) -> None:
        self._answer({"type": "ok"})

    def command(self, command: Command) -> None:
        self._answer({"type": "command", "command": asdict(command)})

    def close(self) -> None:
        self._socket.close()

    def _answer(self, header: Json) -> None:
        if not self._pending:
            raise RuntimeError("there is no student-link message to answer")
        self._pending = False
        self._send(header)

    def _send(self, header: Json) -> None:
        text = json.dumps(header).encode()
        self._socket.sendall(struct.pack(">I", len(text)) + text)

    def _read(self) -> tuple[Json, list[bytes]]:
        (length,) = struct.unpack(">I", self._exactly(4))
        if length > MAX_MESSAGE_BYTES:
            raise OSError(f"a {length}-byte header is too large")
        header: Json = json.loads(self._exactly(length))
        return header, [self._exactly(int(size)) for size in header.get("blobs", [])]

    def _exactly(self, size: int) -> bytes:
        chunks: list[bytes] = []
        while size:
            chunk = self._socket.recv(min(size, 1 << 20))
            if not chunk:
                raise OSError("the game closed the student link")
            chunks.append(chunk)
            size -= len(chunk)
        return b"".join(chunks)
