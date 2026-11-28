"""diagnose-perception: why the fly does not see the honey (``tasks.perception_diagnosis``).

For one live run (``run-live --out-dir``), and optionally the training cache of its
perception model, it writes ``report.md`` with:
- each episode: reached, floor group, honey in view, detected, false alarms;
- live detection, false alarms and bearing error by floor, distance, apparent size, honey
  height and light; the same offline on the training cache's test split;
- training coverage: how many training frames each floor group had;
- for each missed episode, a timeline and the worst moments (the largest honey missed, the
  most confident false alarms) as frames with the true and reported bearing drawn on them.

With ``--perception`` the CNN is replayed on each tick's frame, rebuilt from the run's video
(half resolution, scaled back up), with no smoothing: perception alone. Without it, the
trace's ``presence`` and ``bearing_deg`` are used: whatever the run's policy reported.
"""

import argparse
import json
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.cli.live import eye_image_function, load_perception_run
from fly_brain.cli.perception import seen_labels
from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import load_panorama
from fly_brain.live.reach import honey_bearing
from fly_brain.live.video import STRIP_ROWS
from fly_brain.models.perception_cnn import PerceptionCnn, PerceptionParameters
from fly_brain.tasks.perception_diagnosis import (
    SEEN_MIN_DEGREES,
    FloorGroups,
    Row,
    breakdown,
    distance_band,
    image_context,
    markdown_table,
    size_band,
    size_deg_from_pixels,
    worst_moments,
)
from fly_brain.tasks.perception_score import angles_deg, unit_direction

#: Training frames sampled for the floor groups and the coverage table (every n-th).
TRAIN_STRIDE = 4
FLOOR_GROUP_COUNT = 8
#: Video frames are the panorama at half resolution (``live.video``).
VIDEO_SCALE = 2
PANORAMA_DEG = 310.0


@dataclass
class Ticks:
    """One row per tick (live) or frame (offline)."""

    episode: NDArray[np.int64]
    step: NDArray[np.int64]
    seen: NDArray[np.float64]
    bearing: NDArray[np.float64]
    size_deg: NDArray[np.float64]
    distance: NDArray[np.float64]
    true_bearing: NDArray[np.float64]
    elevation: NDArray[np.float64]  # reported; NaN when the source has none
    true_elevation: NDArray[np.float64]
    floor: NDArray[np.int64]
    sky: NDArray[np.float64]
    honey_height: NDArray[np.float64]
    reported: NDArray[np.float64]  # what the run's policy reported live (trace presence)

    @property
    def visible(self) -> NDArray[np.bool_]:
        return self.size_deg >= SEEN_MIN_DEGREES

    @property
    def predicted_direction(self) -> NDArray[np.float64]:
        """(forward, right, up); a source without elevation counts as level."""
        return unit_direction(self.bearing, np.nan_to_num(self.elevation, nan=0.0))

    @property
    def true_direction(self) -> NDArray[np.float64]:
        return unit_direction(self.true_bearing, np.nan_to_num(self.true_elevation, nan=0.0))


def _video_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    width, height = (int(v) for v in out.split(",")[:2])
    return width, height


def video_frames(path: Path, indexes: list[int] | None = None) -> Iterator[NDArray[np.uint8]]:
    """The run video's panorama frames (without the status strip), all or the given ones."""
    width, height = _video_size(path)
    command = ["ffmpeg", "-v", "error", "-i", str(path)]
    if indexes is not None:
        select = "+".join(f"eq(n\\,{i})" for i in indexes)
        command += ["-vf", f"select={select}", "-fps_mode", "passthrough"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        size = width * height * 3
        while chunk := process.stdout.read(size):
            if len(chunk) < size:
                break
            frame = np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
            yield frame[: height - STRIP_ROWS - (height - STRIP_ROWS) % 2]


def full_resolution(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return np.repeat(np.repeat(frame, VIDEO_SCALE, axis=0), VIDEO_SCALE, axis=1)


def _truth_angles(row: Mapping[str, Any]) -> tuple[float, float]:
    """The honey's true azimuth and elevation at a trace row, as the mod labels clip frames
    (``live.reach.honey_bearing``), from the recorded pose and honey centre (works for runs
    recorded before the trace had them)."""
    keys = ("x", "y", "z", "yaw", "honey_x", "honey_y", "honey_z")
    values = [row.get(k) for k in keys]
    if any(not isinstance(v, int | float) for v in values):
        return float("nan"), float("nan")
    x, y, z, yaw, hx, hy, hz = (float(cast(float, v)) for v in values)
    azimuth, elevation, _ = honey_bearing((x, y, z), yaw, (hx, hy, hz))
    return azimuth, elevation


def _float(value: Any) -> float:
    return float(value) if isinstance(value, int | float) else float("nan")


@dataclass
class Episode:
    index: int
    reached: bool
    honey_height: float
    start_distance: float
    floor: int
    ticks: int
    video: Path | None
    images: NDArray[np.uint8]


def live_ticks(
    run: Path,
    to_image: Callable[[NDArray[np.uint8]], NDArray[np.uint8]],
    groups: FloorGroups | None,
    perception: tuple[PerceptionCnn, PerceptionParameters] | None,
) -> tuple[Ticks, list[Episode], NDArray[np.float64]]:
    """Every driven tick of the run, with floor colours; the floor groups are fit on these
    colours when no training cache gives them (returned for that)."""
    columns: dict[str, list[float]] = {name: [] for name in Ticks.__dataclass_fields__}
    episodes: list[Episode] = []
    colours: list[NDArray[np.float64]] = []
    lines = (run / "episodes.jsonl").read_text().splitlines()
    for line in lines:
        record = cast(dict[str, Any], json.loads(line))
        index = int(record["scene_index"])
        trace = [
            row for row in cast(list[dict[str, Any]], record["trace"]) if row.get("reached") is None
        ]
        video = run / "videos" / f"s{record['seed']}-scene{index}.mp4"
        images = (
            np.stack([to_image(full_resolution(f)) for f in video_frames(video)])
            if video.is_file()
            else np.zeros((0, 64, 128, 3), np.uint8)
        )
        count = min(len(trace), len(images)) if len(images) else len(trace)
        trace, images = trace[:count], images[:count]
        if perception is not None and len(images):
            model, parameters = perception
            out = model.predict(parameters, images)
            seen = out.seen_probability.astype(np.float64)
            bearing = out.bearing_deg.astype(np.float64)
            elevation = out.elevation_deg.astype(np.float64)
        else:
            seen = np.array([_float(r.get("presence")) for r in trace])
            bearing = np.array([_float(r.get("bearing_deg")) for r in trace])
            elevation = np.array([_float(r.get("elevation_deg")) for r in trace])
        truth = [_truth_angles(r) for r in trace]
        floor_colour, sky_colour = (
            image_context(images) if len(images) else (np.zeros((count, 3)), np.zeros((count, 3)))
        )
        colours.append(floor_colour)
        columns["episode"] += [index] * count
        columns["step"] += [_float(r.get("step")) for r in trace]
        columns["seen"] += seen.tolist()
        columns["bearing"] += bearing.tolist()
        columns["size_deg"] += size_deg_from_pixels(
            np.array([_float(r.get("visible_pixels")) for r in trace])
        ).tolist()
        columns["distance"] += [_float(r.get("distance")) for r in trace]
        columns["true_bearing"] += [a for a, _ in truth]
        columns["elevation"] += elevation.tolist()
        columns["true_elevation"] += [e for _, e in truth]
        columns["sky"] += sky_colour.mean(-1).tolist()
        columns["honey_height"] += [_float(record.get("honey_height_blocks"))] * count
        columns["reported"] += [_float(r.get("presence")) for r in trace]
        columns["floor"] += [0] * count
        episodes.append(
            Episode(
                index,
                bool(record["reached"]),
                _float(record.get("honey_height_blocks")),
                _float(record.get("start_distance")),
                0,
                count,
                video if video.is_file() else None,
                images,
            )
        )
    floor_colours = np.concatenate(colours) if colours else np.zeros((0, 3))
    if groups is not None and len(floor_colours):
        tick_floor = groups.assign(floor_colours)
        columns["floor"] = tick_floor.tolist()
        start = 0
        for episode in episodes:
            part = tick_floor[start : start + episode.ticks]
            # The scene's floor: the most common group over its ticks.
            episode.floor = Counter(part.tolist()).most_common(1)[0][0] if len(part) else -1
            start += episode.ticks

    def ints(name: str) -> NDArray[np.int64]:
        return np.asarray(columns[name], np.int64)

    def floats(name: str) -> NDArray[np.float64]:
        return np.asarray(columns[name], np.float64)

    ticks = Ticks(
        ints("episode"),
        ints("step"),
        floats("seen"),
        floats("bearing"),
        floats("size_deg"),
        floats("distance"),
        floats("true_bearing"),
        floats("elevation"),
        floats("true_elevation"),
        ints("floor"),
        floats("sky"),
        floats("honey_height"),
        floats("reported"),
    )
    return ticks, episodes, floor_colours


@dataclass
class Training:
    groups: FloorGroups
    coverage: dict[int, tuple[int, int]]  # group -> (frames, frames with the honey in view)
    examples: dict[int, NDArray[np.uint8]]
    offline: Ticks | None


def training_side(
    cache: Path, perception: tuple[PerceptionCnn, PerceptionParameters] | None
) -> Training:
    dataset = CachedClipDataset.load(cache)
    frames = load_panorama(cache, dataset)
    offsets = np.asarray(dataset.offsets, np.int64)
    visible = seen_labels(
        np.asarray(dataset.visible, np.bool_),
        np.asarray(dataset.visible_degrees),
        min_degrees=SEEN_MIN_DEGREES,
    )

    def rows(split: str, stride: int) -> NDArray[np.int64]:
        clips = [i for i, name in enumerate(dataset.splits) if name == split]
        pieces = [np.arange(int(offsets[i]), int(offsets[i + 1]), dtype=np.int64) for i in clips]
        return np.concatenate(pieces)[::stride]

    train = rows("train", TRAIN_STRIDE)
    train_images = np.asarray(frames[train])
    floor, _ = image_context(train_images)
    groups = FloorGroups.fit(floor, k=FLOOR_GROUP_COUNT, seed=0)
    labels = groups.assign(floor)
    coverage = {
        g: (int((labels == g).sum()), int(((labels == g) & visible[train]).sum()))
        for g in range(FLOOR_GROUP_COUNT)
    }
    examples = {
        g: train_images[int(np.flatnonzero(labels == g)[0])]
        for g in range(FLOOR_GROUP_COUNT)
        if (labels == g).any()
    }
    offline = None
    if perception is not None:
        model, parameters = perception
        test = rows("test", 1)
        images = np.asarray(frames[test])
        out = model.predict(parameters, images)
        test_floor, test_sky = image_context(images)
        direction = np.asarray(dataset.direction, np.float64)[test]
        degrees = np.asarray(dataset.visible_degrees, np.float64)[test]
        offline = Ticks(
            episode=np.searchsorted(offsets, test, side="right") - 1,
            step=test,
            seen=out.seen_probability.astype(np.float64),
            bearing=out.bearing_deg.astype(np.float64),
            size_deg=np.where(visible[test], np.maximum(degrees, SEEN_MIN_DEGREES), degrees),
            distance=np.asarray(dataset.distance, np.float64)[test],
            true_bearing=angles_deg(direction)[0],
            elevation=out.elevation_deg.astype(np.float64),
            true_elevation=angles_deg(direction)[1],
            floor=groups.assign(test_floor),
            sky=test_sky.mean(-1),
            honey_height=np.full(len(test), np.nan),
            reported=np.full(len(test), np.nan),
        )
    return Training(groups, coverage, examples, offline)


def _tables(ticks: Ticks, groups: FloorGroups | None) -> dict[str, list[Row]]:
    seen, visible = ticks.seen, ticks.visible
    error = (ticks.predicted_direction, ticks.true_direction)
    order = np.argsort(ticks.floor, kind="stable")
    floor_names = np.array(
        [groups.label(int(f)) if groups is not None else str(f) for f in ticks.floor]
    )
    tables = {
        "Floor": breakdown(
            floor_names[order], seen[order], error[0][order], error[1][order], visible[order]
        ),
        "Distance (blocks)": _ordered(
            [distance_band(d) if np.isfinite(d) else "no honey in scene" for d in ticks.distance],
            seen, visible, error, ["0-6", "6-10", "10-16", "16+", "no honey in scene"],
        ),
        "Apparent size": _ordered(
            [size_band(s) for s in ticks.size_deg], seen, visible, error,
            ["not visible", "<2.5°", "2.5-5°", "5-10°", "10°+"],
        ),
    }  # fmt: skip
    if np.isfinite(ticks.honey_height).any():
        tables["Honey height (blocks)"] = _ordered(
            [f"{h:.0f}" for h in ticks.honey_height], seen, visible, error,
            sorted({f"{h:.0f}" for h in ticks.honey_height}),
        )  # fmt: skip
    return tables


def _ordered(
    keys: list[str],
    seen: NDArray[np.float64],
    visible: NDArray[np.bool_],
    error: tuple[NDArray[np.float64], NDArray[np.float64]],
    order: list[str],
) -> list[Row]:
    rows = {row.group: row for row in breakdown(keys, seen, error[0], error[1], visible)}
    return [rows[k] for k in order if k in rows]


def _x(bearing: float, width: int) -> int:
    return round((bearing + PANORAMA_DEG / 2) / PANORAMA_DEG * width)


def filmstrip(episode: Episode, ticks: Ticks, out: Path, groups: FloorGroups | None) -> Path | None:
    """The episode's worst moments: video frame, true (green) and reported (red) bearing,
    and the fly-eye image the perception saw."""
    from PIL import Image, ImageDraw

    mask = ticks.episode == episode.index
    size, seen = ticks.size_deg[mask], ticks.seen[mask]
    missed, false = worst_moments(size, seen, k=3)
    picks = [(i, "missed") for i in missed] + [(i, "false alarm") for i in false[:2]]
    if not picks or episode.video is None:
        return None
    picks.sort()
    frames = dict(
        zip([i for i, _ in picks], video_frames(episode.video, [i for i, _ in picks]), strict=False)
    )
    panels: list[Image.Image] = []
    for i, kind in picks:
        if i not in frames:
            continue
        frame = Image.fromarray(frames[i])
        width = frame.width
        draw = ImageDraw.Draw(frame)
        true_b, said_b = ticks.true_bearing[mask][i], ticks.bearing[mask][i]
        if np.isfinite(true_b) and abs(true_b) <= PANORAMA_DEG / 2:
            x = _x(float(true_b), width)
            draw.line([(x, 0), (x, frame.height)], fill=(0, 220, 0), width=3)
        if np.isfinite(said_b):
            x = _x(float(said_b), width)
            draw.line([(x, 0), (x, frame.height)], fill=(230, 30, 30), width=3)
        text = (
            f"tick {i}  {kind}: seen {seen[i]:.2f} | honey {size[i]:.1f} deg, "
            f"{ticks.distance[mask][i]:.1f} blocks | true bearing {true_b:.0f}, said {said_b:.0f}"
        )
        draw.rectangle([(0, 0), (width, 22)], fill=(0, 0, 0))
        draw.text((6, 5), text, fill=(255, 255, 255))
        big = np.repeat(np.repeat(episode.images[i], 3, axis=0), 3, axis=1)
        eye = Image.fromarray(big)
        panel = Image.new("RGB", (width, frame.height + eye.height), (20, 20, 20))
        panel.paste(frame, (0, 0))
        panel.paste(eye, ((width - eye.width) // 2, frame.height))
        panels.append(panel)
    if not panels:
        return None
    sheet = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)), (0, 0, 0))
    y = 0
    for panel in panels:
        sheet.paste(panel, (0, y))
        y += panel.height
    sheet = sheet.resize((sheet.width // 2, sheet.height // 2))
    path = out / f"episode-{episode.index}-moments.png"
    sheet.save(path)
    return path


def timeline(episode: Episode, ticks: Ticks, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = ticks.episode == episode.index
    t = np.arange(int(mask.sum()))
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    axes[0].fill_between(
        t, 0, ticks.size_deg[mask], color="#e8a33d", alpha=0.5, label="honey size (deg)"
    )
    axes[0].axhline(SEEN_MIN_DEGREES, color="#999", lw=0.8, ls="--")
    axes[0].set_ylabel("honey in view\n(deg)")
    seen_axis = axes[0].twinx()
    seen_axis.plot(t, ticks.seen[mask], color="#c0392b", lw=1.2, label="reported seen")
    seen_axis.set_ylim(0, 1)
    seen_axis.set_ylabel("seen", color="#c0392b")
    visible = ticks.visible[mask]
    axes[1].plot(
        t,
        np.where(visible, ticks.true_bearing[mask], np.nan),
        color="#27ae60",
        label="true (in view)",
    )
    axes[1].plot(
        t,
        np.where(ticks.seen[mask] >= 0.5, ticks.bearing[mask], np.nan),
        ".",
        color="#c0392b",
        ms=3,
        label="reported (seen)",
    )
    axes[1].set_ylabel("bearing (deg)")
    axes[1].legend(loc="upper right", fontsize=7)
    axes[2].plot(t, ticks.distance[mask], color="#2c3e50")
    axes[2].set_ylabel("distance\n(blocks)")
    axes[2].set_xlabel("tick")
    fig.suptitle(  # pyright: ignore[reportUnknownMemberType]
        f"scene {episode.index}: {'reached' if episode.reached else 'missed'}"
    )
    fig.tight_layout()
    path = out / f"episode-{episode.index}-timeline.png"
    fig.savefig(path, dpi=90)  # pyright: ignore[reportUnknownMemberType]
    plt.close(fig)
    return path


def floor_sheet(
    training: Training | None, episodes: list[Episode], groups: FloorGroups, out: Path
) -> Path:
    """One example fly-eye image per floor group (training), beside a live one if any."""
    from PIL import Image, ImageDraw

    panels: list[Image.Image] = []
    for g in range(len(groups.centres)):
        tiles: list[NDArray[np.uint8]] = []
        if training is not None and g in training.examples:
            tiles.append(training.examples[g])
        live = next((e for e in episodes if e.floor == g and len(e.images)), None)
        if live is not None:
            tiles.append(live.images[0])
        if not tiles:
            continue
        row = np.concatenate([np.repeat(np.repeat(t, 2, axis=0), 2, axis=1) for t in tiles], axis=1)
        panel = Image.new("RGB", (2 * 256 + 4, row.shape[0] + 16), (30, 30, 30))
        panel.paste(Image.fromarray(row), (0, 16))
        ImageDraw.Draw(panel).text(
            (4, 2), f"{groups.label(g)}: training | live", fill=(255, 255, 255)
        )
        panels.append(panel)
    sheet = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)))
    y = 0
    for panel in panels:
        sheet.paste(panel, (0, y))
        y += panel.height
    path = out / "floors.png"
    sheet.save(path)
    return path


def _fidelity(ticks: Ticks, replayed: bool) -> str:
    """How far the replay matches the run: the share of ticks where replayed and live
    'seen' agree (the live policy smooths, holding a sighting for 2 frames)."""
    if not replayed:
        return "- **Replay check:** not replayed."
    live = ticks.reported
    known = np.isfinite(live)
    if not known.any():
        return "- **Replay check:** the run's trace has no presence."
    same: NDArray[np.bool_] = (ticks.seen[known] >= 0.5) == (live[known] >= 0.5)
    agree = float(same.mean())
    return (
        f"- **Replay check:** replayed and live 'seen' agree on {100 * agree:.0f}% of ticks "
        "(the live policy holds a sighting for 2 frames; the replay does not)."
    )


def diagnose_perception_command(args: argparse.Namespace) -> int:
    run = Path(args.live_run)
    out = Path(args.out_dir) if args.out_dir else run / "diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    perception = load_perception_run(args.perception) if args.perception else None
    cache = args.training_cache
    if cache is None and args.perception is not None:
        manifest = json.loads((args.perception / "manifest.json").read_text())
        cache = Path(manifest["inputs"]["cache"]["path"])
    training = training_side(cache, perception) if cache is not None else None
    to_image = eye_image_function(args, 64, 128)
    ticks, episodes, floor_colours = live_ticks(
        run, to_image, training.groups if training else None, perception
    )
    groups = training.groups if training else FloorGroups.fit(floor_colours, k=FLOOR_GROUP_COUNT)
    if training is None:
        ticks, episodes, _ = live_ticks(run, to_image, groups, perception)
    live_tables = _tables(ticks, groups)
    lines = [
        f"# Perception diagnosis: {run.name}",
        "",
        f"- **Episodes reached:** {sum(e.reached for e in episodes)}/{len(episodes)}.",
        "- **Perception:** "
        + (
            f"`{args.perception}` replayed on every tick's frame, no smoothing."
            if perception
            else "the run's own reports (trace `presence`, `bearing_deg`)."
        ),
        _fidelity(ticks, perception is not None),
        f"- **Honey in view:** {SEEN_MIN_DEGREES}° or more (the teacher's sighting rule). "
        "Live sizes come from visible pixels at 0.125° a pixel (exact at the horizon).",
        "- **Metrics:** the standard perception metrics (`tasks.perception_score`, ADR 0040). "
        "**Detected** = seen ≥ 0.5 while in view; **false alarm** = seen ≥ 0.5 with no honey "
        "in view. **Azimuth, elevation and 3D errors** are medians over **every in-view tick, "
        "detected or not**, against the honey block's centre as the mod labels it. A source "
        "with no elevation (pre-E1d runs, bearing-only models) is scored as level.",
        "- **Floor groups** are colour clusters of the floor in the fly-eye image (receptor "
        "values R1-6, R7, R8), fit on the training frames; F0 is the darkest. See `floors.png`.",
        "",
        "## Episodes",
        "",
        "| Scene | Reached | Floor | Honey height | Start distance | Ticks in view | Detected "
        "| False alarms | First detection (tick) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in episodes:
        mask = ticks.episode == e.index
        shown = ticks.visible[mask]
        said = ticks.seen[mask] >= 0.5
        first = np.flatnonzero(shown & said)
        floor = groups.label(e.floor) if e.floor >= 0 else "?"
        in_view = f"{int(shown.sum())}/{int(mask.sum())}"
        lines.append(
            f"| {e.index} | {'yes' if e.reached else 'no'} | {floor} "
            f"| {e.honey_height:.0f} | {e.start_distance:.1f} | {in_view} "
            f"| {100 * float((shown & said).sum()) / max(int(shown.sum()), 1):.0f}% "
            f"| {100 * float((~shown & said).sum()) / max(int((~shown).sum()), 1):.0f}% "
            f"| {int(first[0]) if first.size else '—'} |"
        )
    lines += ["", "## Live, by condition", ""]
    for title, rows in live_tables.items():
        lines += [markdown_table(rows, title), ""]
    if training is not None:
        live_by_floor = {r.group: r for r in live_tables["Floor"]}
        offline_by_floor: dict[str, Row] = {}
        if training.offline is not None:
            offline_tables = _tables(training.offline, groups)
            offline_by_floor = {r.group: r for r in offline_tables["Floor"]}
            lines += ["## Offline (training cache, test split), by condition", ""]
            for title, rows in offline_tables.items():
                lines += [markdown_table(rows, title), ""]
        total = sum(n for n, _ in training.coverage.values())
        lines += [
            "## Training coverage by floor",
            "",
            f"Training frames sampled every {TRAIN_STRIDE}th ({total} frames).",
            "",
            "| Floor | Training frames | With honey in view | Live episodes | Live detected "
            "| Offline detected |",
            "|---|---|---|---|---|---|",
        ]
        for g in range(len(groups.centres)):
            name = groups.label(g)
            frames, honey = training.coverage.get(g, (0, 0))
            live_row, off_row = live_by_floor.get(name), offline_by_floor.get(name)

            def rate(row: Row | None) -> str:
                return (
                    "—"
                    if row is None or row.detection_rate is None
                    else f"{100 * row.detection_rate:.0f}% of {row.visible}"
                )

            lines.append(
                f"| {name} | {frames} ({100 * frames / max(total, 1):.0f}%) | {honey} "
                f"| {sum(e.floor == g for e in episodes)} | {rate(live_row)} | {rate(off_row)} |"
            )
        lines.append("")
    lines += [
        "## Floors",
        "",
        f"![floors]({floor_sheet(training, episodes, groups, out).name})",
        "",
    ]
    lines += ["## Missed episodes", ""]
    for e in episodes:
        if e.reached:
            continue
        lines += [f"### Scene {e.index}", "", f"![timeline]({timeline(e, ticks, out).name})", ""]
        strip = filmstrip(e, ticks, out, groups)
        if strip is not None:
            lines += [
                "Worst moments: green line = true bearing, red = reported bearing; "
                "under each frame, the fly-eye image perception saw.",
                "",
                f"![moments]({strip.name})",
                "",
            ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "diagnosis.json").write_text(
        json.dumps(
            {
                "run": str(run),
                "perception": str(args.perception) if args.perception else None,
                "training_cache": str(cache) if cache else None,
                "floor_centres": groups.centres.tolist(),
                "live": {k: [asdict(r) for r in v] for k, v in live_tables.items()},
            },
            indent=2,
        )
        + "\n"
    )
    print(out / "report.md")
    return 0
