"""The fly-eye receptors as an image (issue #50, run 9).

The CNN + GRU reference reads the downscaled RGB panorama (64 x 124 pixels). The fly brain and
the receptor GRU read the eye instead: 1,726 ommatidia, each with three receptor channels
(R1-6, R7, R8). To tell whether the CNN does better because of convolution or because of its
sharper input, the same CNN is given the eye: each frame's receptor values are placed on an
equirectangular grid of view directions, every cell taking its nearest ommatidium, and the
three channels become the three image channels. Cells that no ommatidium reaches (the blind
zone behind the fly) stay black.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

CHANNELS = 3  # R1_6, R7, R8


@dataclass(frozen=True)
class EyeGrid:
    """Which ommatidium fills each cell of a ``rows`` x ``columns`` view grid (-1: none).

    Row 0 is the highest elevation and column 0 the largest azimuth (the fly's far left), so
    the image looks out from the fly."""

    site: NDArray[np.int64]  # (rows, columns)
    azimuth_range: tuple[float, float]
    elevation_range: tuple[float, float]

    @classmethod
    def build(
        cls,
        directions: NDArray[np.floating],
        *,
        rows: int,
        columns: int,
        azimuth_range: tuple[float, float],
        elevation_range: tuple[float, float],
        reach_deg: float,
    ) -> "EyeGrid":
        """``directions`` (N, 3) are head-centred unit vectors (x ahead, y left, z up). A cell
        takes the nearest ommatidium within ``reach_deg`` of its centre."""
        az_low, az_high = azimuth_range
        el_low, el_high = elevation_range
        az_step = (az_high - az_low) / columns
        el_step = (el_high - el_low) / rows
        azimuth = az_high - az_step * (np.arange(columns) + 0.5)
        elevation = el_high - el_step * (np.arange(rows) + 0.5)
        az, el = np.meshgrid(np.radians(azimuth), np.radians(elevation))
        centres = np.stack(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1
        ).reshape(-1, 3)
        units = np.asarray(directions, dtype=np.float64)
        units = units / np.linalg.norm(units, axis=1, keepdims=True)
        cosine = np.clip(centres @ units.T, -1.0, 1.0)  # (cells, N)
        nearest = np.argmax(cosine, axis=1)
        angle = np.degrees(np.arccos(cosine[np.arange(nearest.size), nearest]))
        site = np.where(angle <= reach_deg, nearest, -1).astype(np.int64).reshape(rows, columns)
        if not np.any(site >= 0):
            raise ValueError("no ommatidium falls within reach of any grid cell")
        return cls(site, azimuth_range, elevation_range)

    def cell_of(self, azimuth_deg: float, elevation_deg: float) -> tuple[int, int]:
        """The (row, column) of the cell holding a view direction."""
        rows, columns = self.site.shape
        az_low, az_high = self.azimuth_range
        el_low, el_high = self.elevation_range
        column = int((az_high - azimuth_deg) / (az_high - az_low) * columns)
        row = int((el_high - elevation_deg) / (el_high - el_low) * rows)
        return min(max(row, 0), rows - 1), min(max(column, 0), columns - 1)


#: The view grid ``derive-eye-image`` uses: 320 degrees of azimuth (the eye's 310 plus a
#: margin), -72 to 88 degrees of elevation, cells reaching 1.2 cell widths.
AZIMUTH_RANGE = (-160.0, 160.0)
ELEVATION_RANGE = (-72.0, 88.0)
EYE_IMAGE_CHANNELS = ("R1_6", "R7", "R8")


def fly_eye_grid(directions: NDArray[np.floating], rows: int, columns: int) -> EyeGrid:
    """The grid of ``derive-eye-image`` for an image ``rows`` x ``columns``: shared with the
    live encoder so the live image is the training image."""
    width = AZIMUTH_RANGE[1] - AZIMUTH_RANGE[0]
    return EyeGrid.build(
        directions,
        rows=rows,
        columns=columns,
        azimuth_range=AZIMUTH_RANGE,
        elevation_range=ELEVATION_RANGE,
        reach_deg=1.2 * width / columns,
    )


def eye_images(features: NDArray[np.floating], grid: EyeGrid) -> NDArray[np.uint8]:
    """(F, rows, columns, 3) uint8 images from (F, sites * 3) site-major receptor features
    (site 0 R1_6, R7, R8, site 1, ...), each value clipped to 0..1 and scaled to 0..255."""
    values = np.asarray(features, dtype=np.float32)
    frames = values.shape[0]
    sites = values.reshape(frames, -1, CHANNELS)
    flat = grid.site.ravel()
    images = np.zeros((frames, flat.size, CHANNELS), dtype=np.uint8)
    filled = flat >= 0
    chosen = np.clip(sites[:, flat[filled]], 0.0, 1.0)
    images[:, filled] = np.round(chosen * 255.0).astype(np.uint8)
    return images.reshape(frames, *grid.site.shape, CHANNELS)
