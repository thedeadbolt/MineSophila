import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fly_brain.datasets.frames import (
    FrameCache,
    FrameCacheSpec,
    angular_error_deg,
    build_frame_cache,
    coarsen_frame_cache,
    panorama_angles,
)

WIDTH, HEIGHT = 64, 32
FRAMES_PER_TICK = 3
TICKS = 7


def test_panorama_pixels_map_to_longitude_and_elevation() -> None:
    lon, el = panorama_angles(
        np.array([WIDTH / 2, 0.0, WIDTH]), np.array([HEIGHT * 90 / 160, 0.0, HEIGHT]), WIDTH, HEIGHT
    )
    assert lon == pytest.approx([0.0, -155.0, 155.0])
    assert el == pytest.approx([0.0, 90.0, -70.0])


def test_angular_error_is_the_great_circle_angle() -> None:
    assert angular_error_deg(
        np.array([10.0]), np.array([0.0]), np.array([30.0]), np.array([0.0])
    ) == pytest.approx([20.0])
    assert angular_error_deg(
        np.array([0.0]), np.array([89.0]), np.array([180.0]), np.array([89.0])
    ) == pytest.approx([2.0], abs=1e-6)


def _video(path: Path, frames: np.ndarray, pix_fmt: str) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            "20",
            "-i",
            "-",
            "-c:v",
            "ffv1",
            str(path),
        ],
        input=frames.tobytes(),
        check=True,
    )


def _dataset(root: Path) -> Path:
    clip_dir = root / "clips" / "train" / "ab" / "s000003-c01"
    clip_dir.mkdir(parents=True)
    # As the generator numbers them: frame 0 is tick 0; then each tick's sub-frames 1..3, the
    # last (partial tick 1.0) carrying the tick's labels.
    count = 1 + (TICKS - 1) * FRAMES_PER_TICK
    rgb = np.zeros((count, HEIGHT, WIDTH, 3), np.uint8)
    mask = np.zeros((count, HEIGHT, WIDTH), np.uint8)
    records: list[dict[str, object]] = []
    for frame in range(count):
        tick = 0 if frame == 0 else (frame - 1) // FRAMES_PER_TICK + 1
        sub = 0 if frame == 0 else (frame - 1) % FRAMES_PER_TICK + 1
        rgb[frame] = (10 * tick, 50, 90)
        present = tick >= 1
        if present:
            mask[frame, 8:16, 40:48] = 255  # an 8x8 square: centroid (44, 12)
        records.append(
            {
                "clip_id": "s000003-c01",
                "frame": frame,
                "tick": tick,
                "sub_frame": sub,
                "partial_tick": 1.0 if sub in (0, FRAMES_PER_TICK) else sub / FRAMES_PER_TICK,
                "target": {
                    "target_present": True,
                    "visible_pixels": 64 if present else 0,
                    "distance_blocks": 5.0 + tick,
                    "target_status": "fully_visible" if present else "not_visible",
                    "visible_centroid_xy": [44.0, 12.0] if present else None,
                },
            }
        )
    _video(clip_dir / "rgb.mkv", rgb, "rgb24")
    _video(clip_dir / "visible.mkv", mask, "gray")
    (clip_dir / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    clip = {
        "clip_id": "s000003-c01",
        "scene_id": "s000003",
        "split": "train",
        "clip_type": "approach",
        "frames_per_tick": FRAMES_PER_TICK,
        "tick_count": TICKS - 1,
        "frame_count": count,
        "files": {
            "rgb": {
                "path": "clips/train/ab/s000003-c01/rgb.mkv",
                "width": WIDTH,
                "height": HEIGHT,
                "frames": count,
            },
            "visible_mask": {
                "path": "clips/train/ab/s000003-c01/visible.mkv",
                "width": WIDTH,
                "height": HEIGHT,
                "frames": count,
            },
            "frames": {"path": "clips/train/ab/s000003-c01/frames.jsonl"},
        },
    }
    (root / "clips.jsonl").write_text(json.dumps(clip) + "\n")
    (root / "dataset.json").write_text(
        json.dumps({"dataset_id": "mini-0123456789ab", "difficulty": 1})
    )
    return root


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_cache_keeps_every_strided_tick_start_downsampled_with_its_labels(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "dataset")
    spec = FrameCacheSpec(factor=4, tick_stride=2, max_per_clip=10)
    build_frame_cache([dataset], tmp_path / "cache", spec, workers=1)
    cache = FrameCache.load(tmp_path / "cache")
    # The labelled frames of ticks 0, 2, 4 and 6.
    assert cache.labels["tick"].tolist() == [0, 2, 4, 6]
    assert cache.labels["frame"].tolist() == [0, 6, 12, 18]
    assert cache.images.shape == (4, HEIGHT // 4, WIDTH // 4, 3)
    assert np.abs(cache.images[2, 0, 0].astype(int) - (40, 50, 90)).max() <= 2
    # The 8x8 square covers 2x2 cells of 4x4 pixels fully.
    assert cache.masks[0].max() == 0
    assert cache.masks[1, 2:4, 10:12].min() >= 250
    assert cache.masks[1].sum() == pytest.approx(4 * 255, abs=8)
    assert cache.labels["visible"].tolist() == [False, True, True, True]
    lon, el = panorama_angles(np.array([44.0]), np.array([12.0]), WIDTH, HEIGHT)
    assert cache.labels["centroid_lon"][1] == pytest.approx(lon[0])
    assert cache.labels["centroid_el"][1] == pytest.approx(el[0])
    assert np.isnan(cache.labels["centroid_lon"][0])
    assert cache.labels["distance"].tolist() == [5.0, 7.0, 9.0, 11.0]
    assert cache.labels["scene_id"].tolist() == ["s000003"] * 4
    assert cache.labels["split"].tolist() == ["train"] * 4
    assert cache.metadata["source_width"] == WIDTH
    assert cache.metadata["datasets"] == ["mini-0123456789ab"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_split_selects_its_rows(tmp_path: Path) -> None:
    build_frame_cache(
        [_dataset(tmp_path / "dataset")],
        tmp_path / "cache",
        FrameCacheSpec(factor=4, tick_stride=3),
        workers=1,
    )
    cache = FrameCache.load(tmp_path / "cache")
    assert cache.rows("train").tolist() == [0, 1, 2]
    assert cache.rows("test").tolist() == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_coarser_cache_area_averages_an_existing_one(tmp_path: Path) -> None:
    """Fly-eye-like resolutions (5 degrees a pixel at 1/40) come from a finer cache, exactly."""
    build_frame_cache(
        [_dataset(tmp_path / "dataset")],
        tmp_path / "fine",
        FrameCacheSpec(factor=2, tick_stride=2),
        workers=1,
    )
    coarsen_frame_cache(tmp_path / "fine", tmp_path / "coarse", 2)
    fine = FrameCache.load(tmp_path / "fine")
    coarse = FrameCache.load(tmp_path / "coarse")
    assert coarse.images.shape == (4, HEIGHT // 4, WIDTH // 4, 3)
    expected = fine.masks[1].astype(float).reshape(HEIGHT // 4, 2, WIDTH // 4, 2).mean((1, 3))
    assert np.abs(coarse.masks[1] - expected).max() <= 0.5
    assert coarse.metadata["spec"]["factor"] == 4
    assert coarse.metadata["coarsened_from"] == str(tmp_path / "fine")
    assert coarse.labels["tick"].tolist() == fine.labels["tick"].tolist()
