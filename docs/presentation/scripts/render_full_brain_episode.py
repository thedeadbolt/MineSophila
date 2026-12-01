#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["matplotlib", "numpy", "pillow"]
# ///
"""Render the full-brain slide's clip from one real held-out live episode (decision 21):
the fly's view, its path from above, and per tick whether it saw the honey against whether it
turned toward it. Data: runs/live-final/l1-full-brain-long-s1003 (episode scene 6).

Run: uv run --with matplotlib --with numpy --with pillow python render_full_brain_episode.py
"""

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrow

RUN = Path("/mnt/fastvault/minesophila/runs/live-final/l1-full-brain-long-s1003")
SCENE = 6
OUT = Path(__file__).resolve().parents[1] / "deck/public/assets/full-brain-episode.mp4"
INK, BACKGROUND, GRID = "#dce3d8", "#111612", "#344139"
BRAIN, HONEY, DIM = "#d3b7ff", "#ffc769", "#8f9a91"
SEEN = 0.79  # the run's validation-selected presence cutoff
FPS = 12


def episode() -> dict:
    for line in (RUN / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["scene_index"] == SCENE:
            return e
    raise SystemExit("episode not found")


def video_frames(path: Path) -> list[np.ndarray]:
    w, h = map(
        int,
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
                str(path),
            ]
        )
        .decode()
        .split(","),
    )
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    picture = round(w * 1280 / 2480)  # drop the status strip under the panorama
    return [f[:picture] for f in frames]


def at(azimuth: float, elevation: float, w: int, h: int) -> tuple[float, float]:
    """Pixel of a direction in a PANORAMA_310 frame: equirectangular, 310° wide and 160° tall,
    centred ahead; right and up are positive."""
    return (azimuth / 310 + 0.5) * w, (0.5 - elevation / 160) * h


def main() -> None:
    e = episode()
    ticks = [t for t in e["trace"] if "presence" in t]
    frames = video_frames(RUN / "videos" / f"s1003-scene{SCENE}.mp4")
    n = min(len(ticks), len(frames))
    xs = np.array([t["x"] for t in ticks[:n]])
    zs = np.array([t["z"] for t in ticks[:n]])
    hx, hz = ticks[0]["honey_x"], ticks[0]["honey_z"]
    visible = np.array([t["visible_pixels"] > 0 for t in ticks[:n]])
    seen = np.array([t["presence"] >= SEEN for t in ticks[:n]])
    toward = np.array([(t["turn_rate"] > 0) == (t["true_azimuth_deg"] > 0) for t in ticks[:n]])
    off_axis = np.array([abs(t["true_azimuth_deg"]) > 15 for t in ticks[:n]])
    distance = np.array([t["distance"] for t in ticks[:n]])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
        }
    )
    fig = plt.figure(figsize=(10.24, 4.8), dpi=125)
    view = fig.add_axes((0.02, 0.34, 0.57, 0.57))
    top = fig.add_axes((0.63, 0.34, 0.34, 0.57))
    strip = fig.add_axes((0.2, 0.1, 0.6, 0.17))
    tmp = OUT.with_suffix(".frames")
    tmp.mkdir(exist_ok=True)
    pad = 6
    for i in range(n):
        for ax in (view, top, strip):
            ax.clear()
        view.imshow(frames[i])
        view.set_axis_off()
        h, w = frames[i].shape[:2]

        tick = ticks[i]
        if visible[i]:
            tx, ty = at(tick["true_azimuth_deg"], tick["true_elevation_deg"], w, h)
            view.add_patch(Circle((tx, ty), h * 0.07, fill=False, edgecolor=HONEY, linewidth=2.2))
        if seen[i]:
            px, py = at(tick["bearing_deg"], tick["elevation_deg"], w, h)
            mark = BRAIN if visible[i] else "#e8a08a"
            view.plot(px, py, "+", color=mark, markersize=26, markeredgewidth=3)
            view.add_patch(Circle((px, py), h * 0.045, fill=False, edgecolor=mark, linewidth=2))
        view.set_xlim(0, w)
        view.set_ylim(h, 0)
        view.set_title(
            f"What the fly sees · tick {i + 1}/{n}", loc="left", fontsize=15, weight="bold", pad=8
        )
        if visible[i]:
            label, colour = (
                ("honey in view · brain sees it", BRAIN)
                if seen[i]
                else ("honey in view · missed", DIM)
            )
        else:
            label, colour = (
                ("honey out of view · false alarm", "#e8a08a")
                if seen[i]
                else ("honey out of view", DIM)
            )
        view.text(
            0.012,
            0.04,
            label,
            transform=view.transAxes,
            fontsize=15,
            weight="bold",
            color=colour,
            bbox={"facecolor": BACKGROUND, "edgecolor": "none", "alpha": 0.8, "pad": 5},
        )

        top.plot(xs[: i + 1], zs[: i + 1], color=BRAIN, linewidth=2)
        top.plot(xs[0], zs[0], "o", color=DIM, markersize=6)
        top.annotate(
            "start", (xs[0], zs[0]), (6, -12), textcoords="offset points", color=DIM, fontsize=13
        )
        top.add_patch(Circle((hx, hz), 1.5, color=HONEY, alpha=0.18))
        top.plot(hx, hz, "s", color=HONEY, markersize=11)
        yaw = np.radians(ticks[i]["yaw"])
        dx, dz = -np.sin(yaw), np.cos(yaw)  # Minecraft: yaw 0 faces +z, 90 faces -x
        top.add_patch(
            FancyArrow(
                xs[i],
                zs[i],
                dx * 1.6,
                dz * 1.6,
                width=0.35,
                head_width=1.1,
                head_length=0.9,
                color=BRAIN,
                length_includes_head=True,
            )
        )
        cx, cz = (xs.min() + xs.max() + hx) / 3, (zs.min() + zs.max() + hz) / 3
        half = (
            max(xs.max() - xs.min(), zs.max() - zs.min(), abs(hx - cx) * 2, abs(hz - cz) * 2) / 2
            + pad
        )
        top.set_xlim(cx - half, cx + half)
        top.set_ylim(cz + half, cz - half)
        top.set_aspect("equal")
        top.set_xticks([])
        top.set_yticks([])
        for side in top.spines.values():
            side.set_color(GRID)
        top.set_title(
            f"Path · honey {distance[i]:.0f} blocks", loc="left", fontsize=14, weight="bold", pad=8
        )

        t = np.arange(n)
        strip.fill_between(
            t[: i + 1],
            1.05,
            1.95,
            where=(seen & visible)[: i + 1],
            color=BRAIN,
            alpha=0.9,
            step="mid",
            linewidth=0,
        )
        good = seen & visible & off_axis & toward
        bad = seen & visible & off_axis & ~toward
        strip.fill_between(
            t[: i + 1], 0.05, 0.95, where=good[: i + 1], color="#a7d6ba", step="mid", linewidth=0
        )
        strip.fill_between(
            t[: i + 1], 0.05, 0.95, where=bad[: i + 1], color="#e8a08a", step="mid", linewidth=0
        )
        strip.set_xlim(0, n)
        strip.set_ylim(0, 2)
        strip.set_yticks([0.5, 1.5], ["turns toward it?", "sees the honey"], fontsize=14)
        strip.set_title(
            "Only ticks with the honey truly in view", loc="left", fontsize=12, color=DIM, pad=4
        )
        strip.set_xlabel("tick", fontsize=12)
        strip.tick_params(labelsize=12)
        strip.tick_params(length=0)
        for side in strip.spines.values():
            side.set_visible(False)
        strip.axvline(i, color=INK, linewidth=0.8, alpha=0.6)
        view.text(
            0.99,
            0.95,
            "○ honey   ⊕ where the brain says it is",
            transform=view.transAxes,
            ha="right",
            va="top",
            fontsize=12,
            color=INK,
            bbox={"facecolor": BACKGROUND, "edgecolor": "none", "alpha": 0.8, "pad": 4},
        )
        strip.text(
            n * 1.02,
            1.5,
            "purple: honey seen",
            va="center",
            fontsize=13,
            color=BRAIN,
            clip_on=False,
        )
        strip.text(
            n * 1.02,
            0.5,
            "green: turns toward\nred: turns away",
            va="center",
            fontsize=13,
            color=DIM,
            clip_on=False,
        )
        fig.savefig(tmp / f"{i:04d}.png", facecolor=BACKGROUND)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(tmp / "%04d.png"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-crf",
            "22",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT),
        ],
        check=True,
    )
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    sw = seen & visible & off_axis
    print(
        f"{OUT}: {n} ticks; seen {seen[visible].mean():.0%} of visible ticks; "
        f"turned toward on {toward[sw].mean():.0%} of seen off-axis ticks; "
        f"min distance {distance.min():.1f}"
    )


if __name__ == "__main__":
    main()
