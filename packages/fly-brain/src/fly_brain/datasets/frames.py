"""Per-frame image caches from clip datasets, for vision models that read the panorama.

A clip stores its frames as a 2480x1280 ``PANORAMA_310`` video and the honey's visible mask
as a second video. ``build_frame_cache`` decodes a strided subset of each clip's labelled
frames (one per tick, the frame ending it), area-downsampled by ``factor`` (the mask becomes
the share of each cell the honey covers), with each frame's labels. Frames from one clip are
strongly correlated, so a few per clip (``max_per_clip``) carry most of what the clip has to
teach.

The panorama is equirectangular: pixel ``x`` looks along longitude ``-155 + 310 x / W`` and
elevation ``90 - 160 y / H`` degrees (``panorama_angles``); longitude is the clip's bearing
azimuth, positive to the camera's right.
"""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FORMAT = "fly-brain-frame-cache-v1"
LONGITUDE_MAX_DEG = 155.0
ELEVATION_MAX_DEG = 90.0
ELEVATION_SPAN_DEG = 160.0


@dataclass(frozen=True)
class FrameCacheSpec:
    """``factor``: area-downsampling factor; ``tick_stride``: keep every n-th tick's labelled
    frame (the one ending it); ``max_per_clip``: at most this many, evenly spaced over the
    kept ones."""

    factor: int = 8
    tick_stride: int = 10
    max_per_clip: int = 24

    def __post_init__(self) -> None:
        if self.factor < 1 or self.tick_stride < 1 or self.max_per_clip < 1:
            raise ValueError("frame cache factor, stride and cap must be positive")


def panorama_angles(
    x: NDArray[np.float64], y: NDArray[np.float64], width: int, height: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Longitude and elevation in degrees of continuous panorama pixel coordinates."""
    lon = -LONGITUDE_MAX_DEG + 2 * LONGITUDE_MAX_DEG * np.asarray(x, np.float64) / width
    el = ELEVATION_MAX_DEG - ELEVATION_SPAN_DEG * np.asarray(y, np.float64) / height
    return lon, el


def _unit(lon: NDArray[np.float64], el: NDArray[np.float64]) -> NDArray[np.float64]:
    lon_r, el_r = np.radians(lon), np.radians(el)
    return np.stack([np.cos(el_r) * np.sin(lon_r), np.sin(el_r), np.cos(el_r) * np.cos(lon_r)], -1)


def angular_error_deg(
    lon_a: NDArray[np.float64],
    el_a: NDArray[np.float64],
    lon_b: NDArray[np.float64],
    el_b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Great-circle angle between two directions given as longitude and elevation."""
    dot = np.sum(_unit(lon_a, el_a) * _unit(lon_b, el_b), -1)
    return np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))


@dataclass(frozen=True)
class FrameCache:
    images: NDArray[np.uint8]
    masks: NDArray[np.uint8]
    labels: dict[str, NDArray[Any]]
    metadata: dict[str, Any]

    @classmethod
    def load(cls, path: Path, mmap: bool = True) -> "FrameCache":
        mode = "r" if mmap else None
        labels = dict(np.load(path / "labels.npz", allow_pickle=False))
        return cls(
            np.load(path / "images.npy", mmap_mode=mode),
            np.load(path / "masks.npy", mmap_mode=mode),
            labels,
            json.loads((path / "metadata.json").read_text()),
        )

    def rows(self, split: str) -> NDArray[np.int64]:
        return np.flatnonzero(self.labels["split"] == split)


def _clips(dataset: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (dataset / "clips.jsonl").read_text().splitlines()
        if line.strip()
    ]


def _frames(dataset: Path, clip: dict[str, Any]) -> list[dict[str, Any]]:
    path = dataset / clip["files"]["frames"]["path"]
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _chosen(records: list[dict[str, Any]], spec: FrameCacheSpec) -> list[dict[str, Any]]:
    # A tick's labelled frame ends it (partial tick 1.0); tick 0's is the clip's first frame.
    starts: list[dict[str, Any]] = [
        r
        for r in records
        if r.get("partial_tick", 1.0) == 1.0 and r["tick"] % spec.tick_stride == 0
    ]
    if len(starts) > spec.max_per_clip:
        keep = np.unique(np.linspace(0, len(starts) - 1, spec.max_per_clip).round().astype(int))
        starts = [starts[int(i)] for i in keep]
    return starts


def _decode(
    path: Path, width: int, height: int, factor: int, gray: bool, frames: list[int]
) -> NDArray[np.uint8]:
    """The listed frames of a video, area-downsampled by ``factor``."""
    w, h = width // factor, height // factor
    channels = 1 if gray else 3
    picks = "+".join(f"eq(n\\,{n})" for n in frames)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        str(path),
        "-vf",
        f"select='{picks}',scale={w}:{h}:flags=area",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray" if gray else "rgb24",
        "-",
    ]
    out = subprocess.run(command, capture_output=True, check=True).stdout
    data = np.frombuffer(out, np.uint8)
    if data.size != len(frames) * h * w * channels:
        raise ValueError(
            f"{path}: decoded {data.size} bytes, "
            f"expected {len(frames)} frames of {w}x{h}x{channels}"
        )
    return data.reshape(len(frames), h, w) if gray else data.reshape(len(frames), h, w, channels)


_LABEL_KEYS = (
    "dataset",
    "clip_id",
    "scene_id",
    "split",
    "clip_type",
    "frame",
    "tick",
    "present",
    "visible",
    "visible_pixels",
    "distance",
    "centroid_lon",
    "centroid_el",
    "status",
)


def _labels(
    dataset_id: str, clip: dict[str, Any], records: list[dict[str, Any]], width: int, height: int
) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {key: [] for key in _LABEL_KEYS}
    for r in records:
        target = r["target"]
        centroid = target.get("visible_centroid_xy")
        lon, el = (
            panorama_angles(np.array([centroid[0]]), np.array([centroid[1]]), width, height)
            if centroid
            else ([np.nan], [np.nan])
        )
        distance = target.get("distance_blocks")
        values = (
            dataset_id,
            clip["clip_id"],
            clip["scene_id"],
            clip["split"],
            clip["clip_type"],
            r["frame"],
            r["tick"],
            bool(target["target_present"]),
            target.get("visible_pixels", 0) > 0,
            target.get("visible_pixels", 0),
            np.nan if distance is None else float(distance),
            float(lon[0]),
            float(el[0]),
            target.get("target_status", ""),
        )
        for key, value in zip(_LABEL_KEYS, values, strict=True):
            out[key].append(value)
    return out


def build_frame_cache(
    datasets: list[Path], out: Path, spec: FrameCacheSpec, workers: int = 8
) -> dict[str, Any]:
    """Decode the chosen frames of every clip in ``datasets`` (dataset or slice folders)."""
    jobs: list[tuple[Path, str, dict[str, Any], list[dict[str, Any]]]] = []
    dataset_ids: list[str] = []
    for dataset in datasets:
        dataset_id = json.loads((dataset / "dataset.json").read_text())["dataset_id"]
        dataset_ids.append(dataset_id)
        for clip in _clips(dataset):
            chosen = _chosen(_frames(dataset, clip), spec)
            if chosen:
                jobs.append((dataset, dataset_id, clip, chosen))
    if not jobs:
        raise ValueError("no frames to cache")
    width, height = jobs[0][2]["files"]["rgb"]["width"], jobs[0][2]["files"]["rgb"]["height"]
    h, w = height // spec.factor, width // spec.factor
    total = sum(len(job[3]) for job in jobs)
    out.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        out / "images.npy", mode="w+", dtype=np.uint8, shape=(total, h, w, 3)
    )
    masks = np.lib.format.open_memmap(
        out / "masks.npy", mode="w+", dtype=np.uint8, shape=(total, h, w)
    )
    offsets = np.cumsum([0] + [len(job[3]) for job in jobs])

    def work(index: int) -> dict[str, list[Any]]:
        dataset, dataset_id, clip, chosen = jobs[index]
        frames = [r["frame"] for r in chosen]
        files = clip["files"]
        start, end = offsets[index], offsets[index + 1]
        images[start:end] = _decode(
            dataset / files["rgb"]["path"], width, height, spec.factor, False, frames
        )
        masks[start:end] = _decode(
            dataset / files["visible_mask"]["path"], width, height, spec.factor, True, frames
        )
        return _labels(dataset_id, clip, chosen, width, height)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        parts = list(pool.map(work, range(len(jobs))))
    labels = {key: np.asarray([v for part in parts for v in part[key]]) for key in _LABEL_KEYS}
    images.flush()
    masks.flush()
    np.savez(out / "labels.npz", allow_pickle=False, **labels)
    metadata = {
        "format": FORMAT,
        "datasets": dataset_ids,
        "spec": asdict(spec),
        "source_width": width,
        "source_height": height,
        "frames": int(total),
        "clips": len(jobs),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def coarsen_frame_cache(
    source: Path, out: Path, extra_factor: int, chunk: int = 512
) -> dict[str, Any]:
    """Area-average an existing cache by ``extra_factor`` more: the same frames and labels at
    a coarser resolution (``factor`` times ``extra_factor``), without decoding the videos."""
    fine = FrameCache.load(source)
    count, height, width = fine.masks.shape
    if extra_factor < 1 or height % extra_factor or width % extra_factor:
        raise ValueError(f"{height}x{width} frames do not divide by {extra_factor}")
    h, w = height // extra_factor, width // extra_factor
    out.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        out / "images.npy", mode="w+", dtype=np.uint8, shape=(count, h, w, 3)
    )
    masks = np.lib.format.open_memmap(
        out / "masks.npy", mode="w+", dtype=np.uint8, shape=(count, h, w)
    )
    for start in range(0, count, chunk):
        end = min(count, start + chunk)
        block = np.asarray(fine.images[start:end], np.float32).reshape(
            end - start, h, extra_factor, w, extra_factor, 3
        )
        images[start:end] = np.round(block.mean((2, 4))).astype(np.uint8)
        mask = np.asarray(fine.masks[start:end], np.float32).reshape(
            end - start, h, extra_factor, w, extra_factor
        )
        masks[start:end] = np.round(mask.mean((2, 4))).astype(np.uint8)
    images.flush()
    masks.flush()
    np.savez(out / "labels.npz", allow_pickle=False, **fine.labels)
    metadata = dict(fine.metadata)
    metadata["spec"] = {**metadata["spec"], "factor": metadata["spec"]["factor"] * extra_factor}
    metadata["coarsened_from"] = str(source)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
