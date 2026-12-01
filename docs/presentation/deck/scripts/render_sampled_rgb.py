"""Render the eye-aligned linear-RGB samples used before spectral conversion."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from fly_vision.eye import FlyEye, linearise
from fly_vision.lattice import default_lattice
from fly_vision.projection import honey_factory_panorama
from fly_vision.sampler import apply_sampling


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    return np.where(
        values <= 0.0031308,
        12.92 * values,
        1.055 * np.power(values, 1 / 2.4) - 0.055,
    )


def main() -> None:
    image_path, output_path = (Path(value) for value in sys.argv[1:3])
    panorama = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    height, width = panorama.shape[:2]
    lattice = default_lattice()
    eye = FlyEye(lattice, honey_factory_panorama(width, height))
    sampled = apply_sampling(eye.sm, linearise(panorama))
    colours = np.clip(linear_to_srgb(sampled), 0, 1)
    colours[~eye.sm.valid] = (0.18, 0.2, 0.19)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor="#090b0a")
    for axis, side in zip(axes, "LR", strict=True):
        selected = lattice.eye == side
        axis.set_facecolor("#090b0a")
        axis.scatter(
            lattice.direction_deg[selected, 0],
            lattice.direction_deg[selected, 1],
            marker="h",
            s=52,
            c=colours[selected],
            linewidths=0.25,
            edgecolors=(0.04, 0.05, 0.045, 0.65),
        )
        axis.set_xlim((-162, 17) if side == "L" else (-17, 162))
        axis.set_ylim(-76, 92)
        axis.set_aspect("equal")
        axis.axis("off")
        axis.text(
            0.5,
            1.015,
            f"{side} EYE",
            transform=axis.transAxes,
            ha="center",
            color="#858a84",
            fontsize=10,
            fontweight="bold",
        )

    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=0.015)
    figure.savefig(output_path, dpi=180, facecolor=figure.get_facecolor(), transparent=False)
    plt.close(figure)


if __name__ == "__main__":
    main()
