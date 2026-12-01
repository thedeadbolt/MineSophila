"""Render a presentation-only false-colour view from a saved FlyFrame."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fly_vision.lattice import default_lattice


def normalise(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(values[valid], (2, 98))
    return np.clip((values - lo) / max(hi - lo, 1e-12), 0, 1)


def main() -> None:
    frame_path, output_path = (Path(value) for value in sys.argv[1:3])
    with np.load(frame_path, allow_pickle=False) as frame:
        activations = frame["activations"]
        valid = frame["valid"]

    lattice = default_lattice()
    r16, r7, r8 = (normalise(activations[:, index], valid) for index in range(3))
    brightness = 0.12 + 0.72 * r16
    colours = np.column_stack(
        (
            brightness + 0.28 * r7,
            brightness + 0.32 * r8,
            brightness + 0.42 * r7,
        )
    )
    colours = np.clip(colours, 0, 1)
    colours[~valid] = (0.18, 0.2, 0.19)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor="#090b0a")
    for axis, eye in zip(axes, "LR", strict=True):
        selected = lattice.eye == eye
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
        axis.set_xlim((-162, 17) if eye == "L" else (-17, 162))
        axis.set_ylim(-76, 92)
        axis.set_aspect("equal")
        axis.axis("off")
        axis.text(
            0.5,
            1.015,
            f"{eye} EYE",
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
