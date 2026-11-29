#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["fly-vision", "numpy>=2.5.4", "scipy>=1.18.1", "pillow>=13", "matplotlib>=3.11.2"]
# [tool.uv.sources]
# fly-vision = { path = "../../../packages/fly-vision", editable = true }
# ///
"""Render camera-format and geometry-reuse examples through the actual FlyEye.

Panoramas are existing committed captures. Perspective inputs are reprojected by
viewing rays in linear light, not cropped. Every output is computed by fly-vision.
The two source frames are different captured scenes, not a claimed video sequence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from fly_vision.eye import FlyEye, linearise
from fly_vision.lattice import default_lattice
from fly_vision.plot import CHANNEL_COLOURMAPS
from fly_vision.projection import PerspectiveSpec, direction_to_pixel, honey_factory_panorama

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "docs/presentation/deck/public/assets"
SOURCES = ["level4-premise-s000015-c00-f000.png", "level4-world-s000005-c01.png"]
CHANNELS = ["R1_6", "R7", "R8"]


def perspective_image(image, source, destination):
    rays = destination.rays()
    az = np.degrees(np.arctan2(rays[..., 1], rays[..., 0]))
    el = np.degrees(np.arcsin(np.clip(rays[..., 2], -1, 1)))
    x, y = direction_to_pixel(az, el, source)
    linear = linearise(image)
    values = np.stack(
        [
            map_coordinates(linear[..., c], [y - 0.5, x - 0.5], order=1, mode="nearest")
            for c in range(3)
        ],
        axis=-1,
    )
    srgb = np.where(
        values <= 0.0031308, 12.92 * values, 1.055 * np.maximum(values, 0) ** (1 / 2.4) - 0.055
    )
    return np.round(np.clip(srgb, 0, 1) * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("/tmp/minesophila-eye-sampling"))
    args = parser.parse_args()
    lattice = default_lattice()
    images = [np.asarray(Image.open(ASSETS / name).convert("RGB")) for name in SOURCES]
    assert images[0].shape == images[1].shape
    h, w = images[0].shape[:2]
    projections = {
        "panorama": honey_factory_panorama(w, h),
        "perspective": PerspectiveSpec(640, 400, 100.0),
    }
    records = {
        "sources": [
            {"file": name, "sha256": hashlib.sha256((ASSETS / name).read_bytes()).hexdigest()}
            for name in SOURCES
        ],
        "channels": CHANNELS,
        "receptor_count": int(lattice.eye.size),
        "cameras": {},
    }
    frames = {}
    for camera, projection in projections.items():
        print(f"Building/loading {camera} geometry", flush=True)
        eye = FlyEye(lattice, projection, cache_dir=args.cache)
        shared = eye.sm
        camera_record = {
            "projection": projection.describe(),
            "matrix_key": shared.key,
            "matrix_shape": list(shared.W.shape),
            "nonzero_weights": int(shared.W.nnz),
            "frames": [],
        }
        for index, image in enumerate(images):
            pixels = (
                image
                if camera == "panorama"
                else perspective_image(image, projections["panorama"], projection)
            )
            frame, _ = eye.sample(pixels)
            assert eye.sm is shared
            frames[camera, index] = frame
            preview = Image.fromarray(pixels)
            preview.thumbnail((900, 500))
            filename = f"eye-cap-{camera}-{index}.webp"
            preview.save(ASSETS / filename, quality=90)
            camera_record["frames"].append(
                {
                    "input": filename,
                    "valid_count": int(frame.valid.sum()),
                    "encoder_version": frame.meta["fly_vision_version"],
                    "config_hash": frame.meta["config_hash"],
                    "spectral_hash": frame.meta["spectral_hash"],
                    "sampling_matrix_reused": eye.sm is shared,
                    "activation_sha256": hashlib.sha256(frame.activations.tobytes()).hexdigest(),
                    "outputs": {},
                }
            )
            print(f"  frame {index}: {frame.valid.sum()}/{frame.valid.size} valid", flush=True)
        # A binned view of actual CSR nonzeros for the cache's matrix glyph.
        counts = np.zeros((12, 24), dtype=np.int64)
        for row in range(shared.W.shape[0]):
            cols = shared.W.indices[shared.W.indptr[row] : shared.W.indptr[row + 1]]
            counts[row * 12 // shared.W.shape[0]] += np.bincount(
                cols.astype(np.int64) * 24 // shared.W.shape[1], minlength=24
            )
        camera_record["sparsity_bins"] = (
            (np.log1p(counts) / np.log1p(counts.max())).round(3).tolist()
        )
        records["cameras"][camera] = camera_record
    maximum = {
        channel: max(float(f.activations[:, i].max()) for f in frames.values())
        for i, channel in enumerate(CHANNELS)
    }
    records["channel_display_max"] = maximum
    for (camera, index), frame in frames.items():
        for channel_index, channel in enumerate(CHANNELS):
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
            fig.patch.set_alpha(0)
            for ax, side in zip(axes, "LR", strict=True):
                mask = lattice.eye == side
                coords = lattice.direction_deg[mask]
                valid = frame.valid[mask]
                ax.scatter(
                    coords[~valid, 0],
                    coords[~valid, 1],
                    s=26,
                    marker="h",
                    facecolors="none",
                    edgecolors="#424f3a",
                    linewidths=0.45,
                )
                ax.scatter(
                    coords[valid, 0],
                    coords[valid, 1],
                    c=frame.activations[mask, channel_index][valid],
                    s=30,
                    marker="h",
                    cmap=CHANNEL_COLOURMAPS[channel],
                    vmin=0,
                    vmax=maximum[channel],
                    linewidths=0,
                )
                ax.set_xlim(float(coords[:, 0].min()) - 3, float(coords[:, 0].max()) + 3)
                ax.set_ylim(-74, 90)
                ax.set_aspect("equal")
                ax.set_axis_off()
                ax.set_title(f"{side} eye", color="#a7b49b", fontsize=12, pad=2)
            fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.90, wspace=0.04)
            filename = f"eye-cap-{camera}-{index}-{channel}.png"
            fig.savefig(ASSETS / filename, transparent=True)
            plt.close(fig)
            records["cameras"][camera]["frames"][index]["outputs"][channel] = filename
    out = ROOT / "docs/presentation/deck/figure-data/eye-capabilities.json"
    out.write_text(json.dumps(records, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
