from pathlib import Path

import numpy as np
import pytest

from fly_brain.datasets import CachedStillDataset, combine_batches, convert_honey_factory_dataset


def cached_stills() -> CachedStillDataset:
    return CachedStillDataset(
        activations=np.array(
            [
                [[1.0, 2.0], [9.0, 9.0]],
                [[3.0, 4.0], [8.0, 8.0]],
                [[5.0, 6.0], [7.0, 7.0]],
            ],
            dtype=np.float32,
        ),
        valid=np.array([True, False]),
        coverage=np.array([[1.0, 0.0], [0.0, 0.0], [0.5, 0.0]], dtype=np.float32),
        directions=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        scene_ids=("scene-train", "scene-validation", "scene-test"),
        sample_ids=("sample-train", "sample-validation", "sample-test"),
        splits=("train", "validation", "test"),
        metadata={"format": "fixture-v1"},
    )


def test_cached_stills_round_trip_without_pickle(tmp_path: Path) -> None:
    source = cached_stills()
    path = tmp_path / "stills.npz"

    source.save(path)
    loaded = CachedStillDataset.load(path)

    np.testing.assert_array_equal(loaded.activations, source.activations)
    np.testing.assert_array_equal(loaded.coverage, source.coverage)
    assert loaded.scene_ids == source.scene_ids
    assert loaded.sample_ids == source.sample_ids
    assert loaded.splits == source.splits
    assert loaded.metadata == source.metadata


def test_cached_stills_build_masked_localization_batch() -> None:
    batch = cached_stills().batch("train", include_coverage=True)

    assert batch.features.tolist() == [[1.0, 2.0, 0.0, 0.0, 1.0, 0.0]]
    assert batch.presence.tolist() == [1.0]
    assert batch.direction.tolist() == [[0.0, 1.0, 0.0]]
    assert batch.coverage is not None
    assert batch.coverage.tolist() == [[1.0, 0.0]]


def test_combine_batches_preserves_optional_coverage() -> None:
    dataset = cached_stills()

    combined = combine_batches(
        [
            dataset.batch("train", include_coverage=True),
            dataset.batch("test", include_coverage=True),
        ]
    )

    assert combined.features.shape == (2, 6)
    assert combined.coverage is not None
    assert combined.coverage.tolist() == [[1.0, 0.0], [0.5, 0.0]]


def test_converter_rejects_non_positive_worker_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="workers must be at least 1"):
        convert_honey_factory_dataset(
            tmp_path, tmp_path / "cache.npz", matrix_cache=tmp_path, workers=0
        )


def test_stills_keep_each_samples_distance_and_visible_pixels(tmp_path: Path) -> None:
    # Dataset bias 6: check A reports by distance and by the honey's size in pixels.
    from dataclasses import replace

    source = replace(
        cached_stills(),
        distance=np.array([4.0, np.nan, 12.5], dtype=np.float32),
        visible_pixels=np.array([900, 0, 40], dtype=np.int64),
    )
    path = tmp_path / "stills.npz"
    source.save(path)
    loaded = CachedStillDataset.load(path)

    assert loaded.split_distance("test").tolist() == [12.5]
    assert loaded.split_visible_pixels("test").tolist() == [40]
    assert np.isnan(loaded.split_distance("validation")).all()


def test_an_old_still_cache_loads_with_unknown_distances(tmp_path: Path) -> None:
    path = tmp_path / "old.npz"
    cached_stills().save(path)
    with np.load(path) as values:
        kept = {
            key: values[key] for key in values.files if key not in ("distance", "visible_pixels")
        }
    np.savez_compressed(path, **kept)

    loaded = CachedStillDataset.load(path)

    assert np.isnan(loaded.distance).all()
    assert (loaded.visible_pixels == -1).all()
