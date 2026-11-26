"""Issue #50 run 9: the fly-eye receptors as an image, for the CNN + GRU on the fly's input."""

import numpy as np
import pytest

from fly_brain.datasets.eye_image import EyeGrid, eye_images


def directions(azimuth_deg: list[float], elevation_deg: list[float]) -> np.ndarray:
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)


def test_each_cell_takes_its_nearest_ommatidium_and_cells_far_from_all_stay_empty() -> None:
    # Three ommatidia: straight ahead, 10 deg left (positive azimuth), and 20 deg up.
    grid = EyeGrid.build(
        directions([0.0, 10.0, 0.0], [0.0, 0.0, 20.0]),
        rows=8,
        columns=8,
        azimuth_range=(-20.0, 20.0),
        elevation_range=(-20.0, 20.0),
        reach_deg=6.0,
    )

    assert grid.site.shape == (8, 8)
    # Cell centres are 5 deg apart: the cell at (az 2.5, el 2.5) is nearest the first site.
    row, column = grid.cell_of(2.5, 2.5)
    assert grid.site[row, column] == 0
    assert grid.site[grid.cell_of(12.5, 2.5)] == 1
    assert grid.site[grid.cell_of(2.5, 17.5)] == 2
    # Behind every ommatidium's reach: empty.
    assert grid.site[grid.cell_of(-17.5, -17.5)] == -1


def test_eye_images_put_the_three_receptor_channels_in_the_image_channels() -> None:
    grid = EyeGrid.build(
        directions([0.0, 10.0], [0.0, 0.0]),
        rows=4,
        columns=4,
        azimuth_range=(-10.0, 10.0),
        elevation_range=(-10.0, 10.0),
        reach_deg=20.0,
    )
    # Two frames, two sites, site-major R1_6, R7, R8; the second frame is out of range.
    features = np.array([[0.2, 0.4, 0.6, 1.0, 0.0, 0.5], [2.0, -1.0, 0.0, 0.0, 0.0, 0.0]])

    images = eye_images(features, grid)

    assert images.shape == (2, 4, 4, 3)
    assert images.dtype == np.uint8
    first = images[0][grid.cell_of(-2.5, 2.5)]  # nearest the site straight ahead
    np.testing.assert_array_equal(first, np.round(np.array([0.2, 0.4, 0.6]) * 255))
    assert images[0][grid.cell_of(7.5, 2.5)].tolist() == [255, 0, 128]
    assert images[1][grid.cell_of(-2.5, 2.5)].tolist() == [255, 0, 0]  # clipped to 0..1


def test_the_grid_refuses_sites_it_cannot_place() -> None:
    with pytest.raises(ValueError, match="no ommatidium"):
        EyeGrid.build(
            directions([90.0], [0.0]),
            rows=4,
            columns=4,
            azimuth_range=(-10.0, 10.0),
            elevation_range=(-10.0, 10.0),
            reach_deg=5.0,
        )
