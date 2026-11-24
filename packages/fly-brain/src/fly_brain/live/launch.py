"""Launch Honey Factory for a hands-off live session (Slice 10).

The mod's ``LiveControl`` client game test creates and claims a dataset world, starts the
control server and runs until a stop file appears in its game directory. ``GameSession``
starts it, waits for the connection file and, on exit, writes the stop file and waits for the
game to close (killing it if it does not).
"""

import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Self

CONNECTION_FILE = "honey-factory-control.json"
STOP_FILE = "honey-factory-control.stop"


def live_control_command(
    mod_dir: Path, run_dir: Path, *, privileged: bool = True, minutes: int = 240
) -> list[str]:
    """The Gradle command that runs the LiveControl game test with its game folder at run_dir."""
    return [
        str(mod_dir / "gradlew"),
        "--no-daemon",
        "runClientGameTest",
        "-Dhoneyfactory.gametests=LiveControl",
        f"-Dhoneyfactory.liveControl={'privileged' if privileged else 'student'}",
        f"-Dhoneyfactory.liveMinutes={minutes}",
        f"-Dhoneyfactory.runDir={run_dir}",
    ]


class GameSession:
    def __init__(
        self,
        command: Sequence[str],
        run_dir: Path,
        *,
        log: Path,
        cwd: Path | None = None,
        start_timeout: float = 900.0,
        stop_timeout: float = 120.0,
    ) -> None:
        self.command = list(command)
        self.run_dir = run_dir
        self.log = log
        self.cwd = cwd
        self.start_timeout = start_timeout
        self.stop_timeout = stop_timeout
        self.connection_file = run_dir / CONNECTION_FILE
        self.exit_code: int | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._log_stream: IO[bytes] | None = None

    def __enter__(self) -> Self:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for name in (CONNECTION_FILE, STOP_FILE):
            (self.run_dir / name).unlink(missing_ok=True)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log_stream = self.log.open("wb")
        self._process = subprocess.Popen(
            self.command, cwd=self.cwd, stdout=self._log_stream, stderr=subprocess.STDOUT
        )
        deadline = time.monotonic() + self.start_timeout
        try:
            while not self.connection_file.exists():
                code = self._process.poll()
                if code is not None:
                    raise RuntimeError(
                        f"the game exited with {code} before connecting; see {self.log}"
                    )
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no {CONNECTION_FILE} within {self.start_timeout:.0f} s")
                time.sleep(0.5)
            time.sleep(0.5)  # let the server finish writing the file
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop()

    def _stop(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            (self.run_dir / STOP_FILE).write_text("stop\n")
            try:
                process.wait(timeout=self.stop_timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.exit_code = process.returncode
        (self.run_dir / STOP_FILE).unlink(missing_ok=True)
        if self._log_stream is not None:
            self._log_stream.close()
        self._process = None
