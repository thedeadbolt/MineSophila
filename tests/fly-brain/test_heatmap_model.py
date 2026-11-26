import numpy as np
import pytest

from fly_brain.models.heatmap import HeatmapConfig, HeatmapModel, decode_heatmap, train_heatmap


def _blobs(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """32x62 noisy grey frames, most holding a 3x3 yellow blob.

    Returns images, masks, visible and centres."""
    random = np.random.default_rng(seed)
    images = random.integers(60, 120, size=(count, 32, 62, 3), dtype=np.uint8)
    masks = np.zeros((count, 32, 62), np.uint8)
    visible = random.random(count) < 0.7
    centres = np.full((count, 2), np.nan)
    for i in np.flatnonzero(visible):
        y, x = random.integers(2, 29), random.integers(2, 59)
        images[i, y - 1 : y + 2, x - 1 : x + 2] = (230, 180, 40)
        masks[i, y - 1 : y + 2, x - 1 : x + 2] = 255
        centres[i] = (x + 0.5, y + 0.5)
    return images, masks, visible, centres


def test_the_heatmap_has_the_image_size_whatever_the_padding() -> None:
    model = HeatmapModel(HeatmapConfig(widths=(4, 8, 8)))
    parameters = model.initialize(np.zeros((2, 32, 62, 3), np.uint8), seed=0)
    logits = model.logits(parameters, np.zeros((2, 32, 62, 3), np.uint8))
    assert logits.shape == (2, 32, 62)


def test_decoding_finds_the_peak_and_its_weighted_centre() -> None:
    logits = np.full((2, 10, 20), -8.0)
    logits[0, 4, 6] = 3.0
    logits[0, 4, 7] = 3.0  # two equal cells: the centre is between them
    presence, x, y = decode_heatmap(logits)
    assert presence[0] == pytest.approx(1 / (1 + np.exp(-3.0)))
    assert x[0] == pytest.approx(7.0, abs=0.05)
    assert y[0] == pytest.approx(4.5, abs=0.05)
    assert presence[1] < 0.01


def test_the_centre_is_the_whole_blobs_not_the_peaks() -> None:
    """A near honey covers many pixels; its centre is the blob's, wherever the peak falls in it."""
    logits = np.full((1, 40, 60), -8.0)
    logits[0, 10:30, 20:40] = 2.0
    logits[0, 10, 20] = 6.0  # the peak sits in the blob's corner
    logits[0, 35, 5] = 1.0  # a separate weaker blob is not part of it
    _, x, y = decode_heatmap(logits)
    assert x[0] == pytest.approx(30.0, abs=0.3)
    assert y[0] == pytest.approx(20.0, abs=0.3)


def test_it_learns_to_find_small_blobs() -> None:
    images, masks, visible, centres = _blobs(600, seed=1)
    config = HeatmapConfig(widths=(8, 16, 16), steps=300, batch_size=32, learning_rate=3e-3)
    model = HeatmapModel(config)
    train = np.arange(500)
    result = train_heatmap(model, images, masks, visible, train, np.arange(500, 600))
    presence, x, y = decode_heatmap(model.logits(result.parameters, images[500:]))
    truth = visible[500:]
    assert np.mean((presence > 0.5) == truth) >= 0.95
    error = np.hypot(x - centres[500:, 0], y - centres[500:, 1])[truth]
    assert np.median(error) < 1.0
    assert result.losses[-1] < result.losses[0]
