"""Render the physical and remapped pigment curves for the spectral slide."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fly_vision.config import FWHM_PER_SIGMA
from fly_vision.spectral import (
    RHODOPSIN_PEAKS_NM,
    SPECTRAL_MODES,
    PrimaryConfig,
    govardovskii_a1,
)

PIGMENT_COLOURS = {
    "Rh1": "#e7e6e0",
    "Rh3": "#a382ff",
    "Rh4": "#e0bcff",
    "Rh5": "#62beff",
    "Rh6": "#79dba2",
}


def main() -> None:
    wavelengths = np.arange(300.0, 701.0)
    primaries = PrimaryConfig()
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 1.65), sharex=True, sharey=True)
    for axis, mode in zip(axes, ("physical", "remapped"), strict=True):
        for band, peak, fwhm, colour in zip(
            primaries.names,
            primaries.peaks_nm,
            primaries.fwhm_nm,
            ("#ff806f", "#6add83", "#5f9dff"),
            strict=True,
        ):
            sigma = fwhm / FWHM_PER_SIGMA
            profile = np.exp(-0.5 * ((wavelengths - peak) / sigma) ** 2)
            axis.fill_between(wavelengths, profile, color=colour, alpha=0.23, linewidth=0)
            axis.text(peak, 0.08, band, ha="center", color=colour, fontsize=8)

        source = SPECTRAL_MODES[mode].source_wavelength(wavelengths)
        for pigment, colour in PIGMENT_COLOURS.items():
            peak = RHODOPSIN_PEAKS_NM[pigment]
            sensitivity = govardovskii_a1(peak, source)
            focus = pigment == "Rh4"
            axis.plot(
                wavelengths,
                sensitivity,
                color=colour,
                linewidth=2 if focus else 1,
                alpha=1 if focus else 0.75,
            )
            if focus:
                mapped_peak = np.interp(peak, source, wavelengths)
                axis.annotate(
                    f"Rh4 · {mapped_peak:.0f} nm",
                    (mapped_peak, 1),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    color=colour,
                    fontsize=8,
                    fontweight="bold",
                )

        axis.set(xlim=(300, 700), ylim=(0, 1.23), xticks=[300, 400, 500, 600, 700], yticks=[])
        axis.tick_params(axis="x", colors="#c0c2ba", labelsize=8, length=3, pad=2)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#655875")

    figure.subplots_adjust(left=0.04, right=0.96, bottom=0.16, top=0.98, wspace=0.18)
    output = Path(__file__).resolve().parents[1] / "public/assets/pigment-remap.png"
    figure.savefig(output, dpi=220, transparent=True)
    plt.close(figure)


if __name__ == "__main__":
    main()
