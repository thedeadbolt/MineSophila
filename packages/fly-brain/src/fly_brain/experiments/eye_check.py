"""Check A: can the fly's eye signal support finding the honey, and up to what distance?

The frames of a frame cache are sampled through the fly-vision eye (the default lattice of
about 1,726 ommatidia ~5° apart, Gaussian acceptance, spectral receptor channels), exactly as
the connectome's photoreceptors would receive them, and a non-fly model (the topology-aware
spatial network, ``models.spatial``) learns honey presence and direction from the receptor
values alone. It is scored with the same evaluation as the panorama U-Net
(``tasks.heatmap_eval``), so the two say how much the eye's sampling costs, by distance and by
the honey's size. A good score here means the information reaches the photoreceptors; it
says nothing about whether the connectome can use it.
"""

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.datasets.frames import FrameCache
from fly_brain.experiments.checkpoints import save_checkpoint
from fly_brain.models.spatial import (
    SpatialBatch,
    SpatialLocalizationModel,
    SpatialModelConfig,
    SpatialTrainingConfig,
    build_angular_topology,
    train_spatial,
)
from fly_brain.tasks.heatmap_eval import best_threshold, evaluate_frames

REPORT_FORMAT = "fly-brain-eye-check-report-v1"


def unit_to_angles(units: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Azimuth and elevation in degrees of (forward, right, up) vectors (fly-vision's frame)."""
    units = np.asarray(units, np.float64)
    norm = np.maximum(np.linalg.norm(units, axis=-1), 1e-12)
    az = np.degrees(np.arctan2(units[..., 1], units[..., 0]))
    el = np.degrees(np.arcsin(np.clip(units[..., 2] / norm, -1.0, 1.0)))
    return az, el


def pixel_of_angles(
    lon: NDArray[np.float64], el: NDArray[np.float64], *, factor: int, width: int, height: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Continuous frame-cache pixel coordinates (at ``1 / factor``) of panorama angles."""
    x = (np.asarray(lon) + 155.0) / 310.0 * width / factor
    y = (90.0 - np.asarray(el)) / 160.0 * height / factor
    return x, y


def sample_cache(
    cache: FrameCache, chunk: int = 512, channels: str = "receptors"
) -> tuple[NDArray[np.float32], NDArray[np.float32], Any]:
    """Activations ``(frames, ommatidia, channels)`` and honey coverage per ommatidium.

    ``channels``: ``receptors`` (R1-6, R7, R8 through the spectral model, as the connectome
    gets them) or ``rgb`` (linear RGB through the same lattice and acceptance, to separate
    what the sampling costs from what the spectral transform costs)."""
    if channels not in ("receptors", "rgb"):
        raise ValueError(f"unknown eye-check channels {channels!r}")
    from fly_vision.config import FlyVisionConfig
    from fly_vision.eye import FlyEye, linearise
    from fly_vision.lattice import default_lattice
    from fly_vision.projection import honey_factory_panorama
    from fly_vision.sampler import apply_sampling

    count, height, width = cache.masks.shape
    lattice = default_lattice()
    eye = FlyEye(lattice, honey_factory_panorama(width, height), FlyVisionConfig())
    activations: NDArray[np.float32] | None = None
    coverage = np.zeros((count, lattice.direction_deg.shape[0]), np.float32)
    for start in range(0, count, chunk):
        images = np.asarray(cache.images[start : start + chunk])
        masks = np.asarray(cache.masks[start : start + chunk], np.float64) / 255.0
        for offset in range(len(images)):
            values, cover = eye.sample_arrays(images[offset], masks[offset])
            if channels == "rgb":
                sampled = apply_sampling(eye.sm, linearise(images[offset]))
                values = np.where(eye.sm.valid[:, None], sampled, 0.0).astype(np.float32)
            if activations is None:
                activations = np.zeros((count, *values.shape), np.float32)
            activations[start + offset] = values
            coverage[start + offset] = cover
    assert activations is not None
    return activations, np.clip(coverage, 0.0, 1.0), (eye, lattice)


def run(
    cache_dir: Path,
    model_config: SpatialModelConfig,
    training_config: SpatialTrainingConfig,
    run_dir: Path,
    *,
    bootstrap: int = 1000,
    channels: str = "receptors",
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cache = FrameCache.load(cache_dir)
    meta = cache.metadata
    factor, width, height = meta["spec"]["factor"], meta["source_width"], meta["source_height"]
    activations, coverage, (eye, lattice) = sample_cache(cache, channels=channels)
    from fly_vision.projection import to_unit

    directions = to_unit(lattice.direction_deg[:, 0], lattice.direction_deg[:, 1]).astype(
        np.float32
    )
    valid = np.asarray(eye.sm.valid, bool)
    rows = {split: np.sort(cache.rows(split)) for split in ("train", "validation", "test")}

    def batch(split: str) -> SpatialBatch:
        r = rows[split]
        return SpatialBatch(activations[r], valid, coverage[r], directions)

    train, validation, test = batch("train"), batch("validation"), batch("test")
    topology = build_angular_topology(
        directions,
        lattice.eye,
        neighbor_count=model_config.neighbor_count,
        radius_deg=model_config.neighbor_radius_deg,
    )
    model = SpatialLocalizationModel(train.channel_count, train.site_count, model_config)
    result = train_spatial(model, train, validation, topology, training_config)
    visible = np.asarray(cache.labels["visible"], bool)

    def predict(split: str, data: SpatialBatch) -> tuple[NDArray[np.float64], ...]:
        prediction = model.predict(
            result.parameters, data, topology, batch_size=training_config.batch_size
        )
        az, el = unit_to_angles(np.asarray(prediction.direction, np.float64))
        x, y = pixel_of_angles(az, el, factor=factor, width=width, height=height)
        return np.asarray(prediction.presence_probability, np.float64), x, y

    labels = {split: {k: v[rows[split]] for k, v in cache.labels.items()} for split in rows}
    presence, x, y = predict("validation", validation)
    threshold = best_threshold(presence, visible[rows["validation"]])

    def score(split: str, values: tuple[NDArray[np.float64], ...]) -> dict[str, Any]:
        return evaluate_frames(
            values[0], values[1], values[2], labels[split], threshold=threshold, factor=int(factor),
            width=int(width), height=int(height), bootstrap=bootstrap,
        )  # fmt: skip

    report: dict[str, Any] = {
        "format": REPORT_FORMAT,
        "cache": str(cache_dir),
        "cache_metadata": meta,
        "eye": {
            "ommatidia": int(directions.shape[0]),
            "valid": int(valid.sum()),
            "channels": int(activations.shape[2]),
            "kind": channels,
        },
        "model": asdict(model_config),
        "training": {
            **asdict(training_config),
            "best_step": result.best_step,
            "final_loss": result.losses[-1],
            "seconds": time.time() - started,
        },
        "threshold": threshold,
        "validation": score("validation", (presence, x, y)),
    }
    presence, x, y = predict("test", test)
    report["test"] = score("test", (presence, x, y))
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        run_dir / "checkpoint.npz",
        result.parameters._asdict(),
        {"format": REPORT_FORMAT, "model": asdict(model_config)},
    )
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
