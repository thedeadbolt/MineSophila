"""Render the sampling slide's panels: one real approach clip, seen by the camera and by the eye.

For three frames of one Level 1 approach clip (honey straight ahead at about 15, 10 and 5
blocks), write a camera crop and the same angular window as sampled by the fly eye. Also write
the far frame sampled with a near-point acceptance ("sample only") next to the default 5°
Gaussian ("blur, then sample"), to show what the acceptance filter does.

Usage (from the repository root):
    uv run python docs/presentation/deck/scripts/render_acuity_figure.py <clip-dir> <out-dir>

The clip used for the slide is hybrid-l1-v1, slice 3 of 6, validation, s000105-c02 (frames
0, 24 and 47).
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from fly_vision.config import FlyVisionConfig
from fly_vision.eye import FlyEye, linearise
from fly_vision.lattice import default_lattice
from fly_vision.projection import honey_factory_panorama
from fly_vision.sampler import apply_sampling

FRAMES = (0, 24, 47)
HALF_AZ, HALF_EL = 16.0, 9.6  # the angular window shown in every panel, degrees
PX_PER_DEG = 8.0  # 2,480 pixels over 310°
BACKGROUND = "#090b0a"


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    return np.where(values <= 0.0031308, 12.92 * values, 1.055 * np.power(values, 1 / 2.4) - 0.055)


def frame(video: Path, index: int) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{index})",
            "-vframes",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(1280, 2480, 3)


def camera_crop(panorama: np.ndarray, az: float, el: float) -> Image.Image:
    cx = 1240 + az * PX_PER_DEG
    cy = 720 - el * PX_PER_DEG  # the panorama spans +90° to -70°, so the horizon is row 720
    box = (
        round(cx - HALF_AZ * PX_PER_DEG),
        round(cy - HALF_EL * PX_PER_DEG),
        round(cx + HALF_AZ * PX_PER_DEG),
        round(cy + HALF_EL * PX_PER_DEG),
    )
    return Image.fromarray(panorama).crop(box)


def eye_view(
    panorama: np.ndarray, az: float, el: float, size: float, fwhm: float, out: Path
) -> None:
    lattice = default_lattice()
    eye = FlyEye(
        lattice, honey_factory_panorama(2480, 1280), FlyVisionConfig(acceptance_fwhm_deg=fwhm)
    )
    colours = np.clip(linear_to_srgb(apply_sampling(eye.sm, linearise(panorama))), 0, 1)
    d = lattice.direction_deg
    near = (
        (np.abs(d[:, 0] - az) < HALF_AZ + 4) & (np.abs(d[:, 1] - el) < HALF_EL + 4) & eye.sm.valid
    )
    figure = plt.figure(figsize=(5, 3), dpi=160, facecolor=BACKGROUND)
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set_facecolor(BACKGROUND)
    # Marker area in points²: scale the hexagons so neighbours 5° apart just touch.
    step_pt = 5.0 / (2 * HALF_AZ) * 5 * 72
    axis.scatter(
        d[near, 0], d[near, 1], marker="h", s=(1.12 * step_pt) ** 2, c=colours[near], linewidths=0
    )
    # Dashed outline: where the honey really is (its true angular size, centred on its bearing).
    axis.add_patch(
        plt.Rectangle(
            (az - size / 2, el - size / 2),
            size,
            size,
            fill=False,
            edgecolor="#ffc769",
            linewidth=1.6,
            linestyle=(0, (4, 3)),
        )
    )
    axis.set_xlim(az - HALF_AZ, az + HALF_AZ)
    axis.set_ylim(el - HALF_EL, el + HALF_EL)
    axis.axis("off")
    figure.savefig(out, facecolor=BACKGROUND)
    plt.close(figure)


def main() -> None:
    clip, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (clip / "frames.jsonl").open()]
    summary = []
    for index in FRAMES:
        record = records[index]
        az, el = record["bearing"]["azimuth_degrees"], record["bearing"]["elevation_degrees"]
        distance = record["target"]["distance_blocks"]
        panorama = frame(clip / "rgb.mkv", index)
        tag = f"{round(distance)}"
        size = 2 * np.degrees(np.arctan(0.5 / distance))
        camera_crop(panorama, az, el).save(out / f"camera-{tag}.png")
        eye_view(panorama, az, el, size, 5.0, out / f"eye-{tag}.png")
        if index == FRAMES[0]:
            eye_view(panorama, az, el, size, 0.3, out / f"eye-{tag}-point.png")
        summary.append(
            {
                "frame": index,
                "distance_blocks": round(distance, 2),
                "angular_size_deg": round(size, 2),
                "azimuth_deg": round(az, 2),
                "elevation_deg": round(el, 2),
            }
        )
    (out / "acuity.json").write_text(
        json.dumps({"clip": str(clip), "frames": summary}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
