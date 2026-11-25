"""One MP4 per live episode: the fly's own camera frame each tick the brain drives, for
diagnosing what it saw and did.

Under each frame a status strip shows the tick without fonts:

- the left half is a green bar for forward speed (0 to 1);
- the right half is a blue marker for turn rate, centred at no turn (right of centre is a
  right turn), scaled to ``max_turn_rate``;
- a red top band marks a tick bumping a wall, an orange bottom band a tick touching one.

The per-tick numbers are in the run's ``episodes.jsonl`` trace, keyed by the same step.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray

STRIP_ROWS = 8
TICKS_PER_SECOND = 20
#: Frames wider than this are subsampled by a whole step (2480 wide becomes 1240).
MAX_WIDTH = 1280


def _value(status: Mapping[str, Any], name: str) -> float:
    value = status.get(name)
    return float(value) if isinstance(value, int | float) else 0.0


def status_strip(
    width: int, status: Mapping[str, Any], max_turn_rate: float = 9.0
) -> NDArray[np.uint8]:
    """The strip shown under a frame for one tick's ``status`` (a trace row)."""
    strip = np.full((STRIP_ROWS, width, 3), 24, np.uint8)
    half = width // 2
    forward = min(1.0, max(0.0, _value(status, "forward")))
    strip[2:-2, : round(forward * (half - 1)), 1] = 200
    turn = min(1.0, max(-1.0, _value(status, "turn_rate") / max_turn_rate))
    span = width - half
    centre = half + span // 2
    marker = round(centre + turn * (span // 2 - 1))
    strip[2:-2, centre, :] = 90
    strip[2:-2, max(half, marker - 1) : min(width, marker + 1), 2] = 230
    if _value(status, "bumped") > 0:
        strip[:2, :, :] = (230, 30, 30)
    if _value(status, "touch") > 0:
        strip[-2:, :, :] = (240, 150, 20)
    return strip


class EpisodeVideo:
    """Writes frames to ``path`` through ffmpeg (H.264), starting on the first frame."""

    def __init__(self, path: Path, fps: int = TICKS_PER_SECOND, max_turn_rate: float = 9.0) -> None:
        self.path = path
        self.fps = fps
        self.max_turn_rate = max_turn_rate
        self._process: subprocess.Popen[bytes] | None = None
        self._shape: tuple[int, int] | None = None

    def add(self, rgb: NDArray[np.uint8], status: Mapping[str, Any]) -> None:
        frame = np.asarray(rgb, dtype=np.uint8)
        step = -(-frame.shape[1] // MAX_WIDTH)
        frame = frame[::step, ::step]
        height, width = frame.shape[:2]
        if self._process is None:
            self._shape = (height, width)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._process = subprocess.Popen(
                [
                    "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height + STRIP_ROWS}", "-r", str(self.fps), "-i", "-",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20", str(self.path),
                ],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        elif self._shape != (height, width):
            raise ValueError(f"frame size changed from {self._shape} to {(height, width)}")
        strip = status_strip(width, status, self.max_turn_rate)
        stdin: IO[bytes] = self._process.stdin  # type: ignore[assignment]
        stdin.write(np.concatenate([frame, strip]).tobytes())

    def close(self) -> Path | None:
        """Finish the file; None when no frame was added (nothing is written)."""
        process = self._process
        if process is None:
            return None
        self._process = None
        assert process.stdin is not None
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")
        return self.path
