import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fly_brain.live.video import STRIP_ROWS, EpisodeVideo, status_strip

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")


@needs_ffmpeg
def test_an_episode_video_holds_one_frame_per_tick_with_a_status_strip(tmp_path: Path) -> None:
    path = tmp_path / "episode.mp4"
    video = EpisodeVideo(path)
    frame = np.full((7, 9, 3), 120, np.uint8)  # odd sizes: the writer pads to even
    for tick in range(5):
        video.add(frame, {"forward": 0.5, "turn_rate": 3.0, "bumped": float(tick == 2)})
    assert video.close() == path

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_read_frames"]) == 5
    assert stream["width"] == 10
    assert stream["height"] >= 7 + STRIP_ROWS


def test_a_video_without_frames_writes_nothing(tmp_path: Path) -> None:
    assert EpisodeVideo(tmp_path / "none.mp4").close() is None
    assert not (tmp_path / "none.mp4").exists()


def test_the_status_strip_shows_bumps_and_the_command() -> None:
    calm = status_strip(40, {"forward": 0.0, "turn_rate": 0.0, "bumped": 0.0, "touch": 0.0})
    bumped = status_strip(40, {"forward": 1.0, "turn_rate": 0.0, "bumped": 1.0, "touch": 0.0})
    assert calm.shape == (STRIP_ROWS, 40, 3)
    assert bumped[..., 0].mean() > calm[..., 0].mean()  # red for a bump
    assert bumped[..., 1].sum() > calm[..., 1].sum()  # green bar for forward speed


@needs_ffmpeg
def test_wide_frames_are_halved_to_keep_videos_small(tmp_path: Path) -> None:
    path = tmp_path / "wide.mp4"
    video = EpisodeVideo(path)
    video.add(np.zeros((640, 2480, 3), np.uint8), {})
    video.close()
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width", "-of", "csv=p=0", str(path)],
        capture_output=True, check=True, text=True,
    )  # fmt: skip
    assert int(probe.stdout) == 1240
