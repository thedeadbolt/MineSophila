from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fly_brain.datasets import CachedClipDataset, combine_clip_features


def dataset() -> CachedClipDataset:
    frames = 5
    return CachedClipDataset(
        sensory_features=np.arange(frames * 4, dtype=np.float32).reshape(frames, 4),
        motion_context=np.ones((frames, 2), dtype=np.float32),
        presence=np.array([1, 1, 0, 1, 1], dtype=np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (frames, 1)),
        visible=np.array([True, False, False, True, True]),
        teacher_actions=np.zeros((frames, 6), dtype=np.float32),
        teacher_action_mask=np.array([True, False, True, True, False]),
        offsets=np.array([0, 2, 5]),
        clip_ids=("train-clip", "test-clip"),
        scene_ids=("train-scene", "test-scene"),
        splits=("train", "test"),
        clip_types=("approach", "occlusion"),
        metadata={
            "format": "fixture",
            "sensory_features": {"groups": {"small": [1, 3]}},
        },
    )


def test_clip_cache_batches_variable_sequences_with_optional_context() -> None:
    cached = dataset()

    vision = cached.batch("test")
    context = cached.batch("test", include_context=True)

    assert vision.features.shape == (1, 3, 4)
    assert context.features.shape == (1, 3, 6)
    assert vision.presence.tolist() == [[0.0, 1.0, 1.0]]


def test_clip_cache_exposes_visible_and_occluded_intervals() -> None:
    cached = dataset()

    assert cached.interval_mask("test", "visible").tolist() == [[False, True, True]]
    assert cached.interval_mask("test", "occluded").tolist() == [[True, False, False]]
    assert cached.clip_type_mask("test", "occlusion").tolist() == [[True, True, True]]


def test_clip_cache_selects_named_sensory_feature_groups() -> None:
    cached = dataset()

    batch = cached.batch("test", feature_group="small")

    assert batch.features.shape == (1, 3, 2)
    np.testing.assert_array_equal(batch.features[0], cached.sensory_features[2:5][:, [1, 3]])


def test_clip_cache_action_batch_requires_visible_teacher_labels() -> None:
    cached = dataset()

    batch = cached.action_batch("test")

    assert batch.features.shape == (1, 3, 6)
    assert batch.sequence_mask.tolist() == [[True, True, True]]
    assert batch.action_mask.tolist() == [[False, True, False]]


def test_clip_cache_action_batch_can_supervise_hidden_frames() -> None:
    cached = dataset()

    batch = cached.action_batch("test", include_hidden=True)

    assert batch.action_mask.tolist() == [[True, True, False]]
    assert cached.action_visible("test", include_hidden=True).tolist() == [[False, True, True]]


def test_clip_cache_action_targets_align_with_the_clip_batch() -> None:
    cached = replace(dataset(), teacher_actions=np.arange(30, dtype=np.float32).reshape(5, 6))

    every = cached.action_targets("test", include_hidden=True)
    visible = cached.action_targets("test", include_hidden=False)

    assert every.actions.shape == (1, 3, 6)
    np.testing.assert_array_equal(every.actions[0], cached.teacher_actions[2:5])
    assert every.mask.tolist() == [[True, True, False]]
    assert visible.mask.tolist() == [[False, True, False]]
    assert cached.batch("test").time_mask.shape == every.mask.shape


def test_clip_cache_round_trips_without_pickle(tmp_path: Path) -> None:
    original = dataset()
    path = tmp_path / "clips.npz"

    original.save(path)
    loaded = CachedClipDataset.load(path)

    assert loaded.clip_ids == original.clip_ids
    assert loaded.metadata == original.metadata
    np.testing.assert_array_equal(loaded.sensory_features, original.sensory_features)


def test_combined_clip_features_name_each_part_and_composite_groups() -> None:
    connectome = dataset()
    frontend = replace(
        connectome,
        sensory_features=-np.arange(10, dtype=np.float32).reshape(5, 2),
        metadata={"format": "fixture", "sensory_features": ["a", "b"]},
    )

    combined = combine_clip_features(
        [("frontend", frontend), ("connectome", connectome)],
        {"frontend_small": ("frontend", "small")},
    )

    assert combined.sensory_features.shape == (5, 6)
    np.testing.assert_array_equal(
        combined.batch("test", feature_group="frontend").features[0],
        frontend.sensory_features[2:5],
    )
    np.testing.assert_array_equal(
        combined.batch("test", feature_group="small").features[0],
        connectome.sensory_features[2:5][:, [1, 3]],
    )
    assert combined.sensory_feature_indexes("connectome").tolist() == [2, 3, 4, 5]
    assert combined.sensory_feature_indexes("frontend_small").tolist() == [0, 1, 3, 5]


def test_combined_clip_features_reject_misaligned_targets() -> None:
    first = dataset()
    shifted = replace(first, presence=np.array([1, 0, 0, 1, 1], dtype=np.float32))

    with pytest.raises(ValueError, match="presence"):
        combine_clip_features([("a", first), ("b", shifted)], {})


def test_combine_clip_features_command_round_trips(tmp_path: Path) -> None:
    from fly_brain.cli import main

    connectome = dataset()
    frontend = replace(
        connectome,
        sensory_features=np.zeros((5, 2), dtype=np.float32),
        metadata={"format": "fixture", "sensory_features": ["a", "b"]},
    )
    connectome.save(tmp_path / "connectome.npz")
    frontend.save(tmp_path / "frontend.npz")
    out = tmp_path / "combined.npz"

    status = main(
        [
            "combine-clip-features",
            "--part",
            f"frontend={tmp_path / 'frontend.npz'}",
            "--part",
            f"connectome={tmp_path / 'connectome.npz'}",
            "--group",
            "frontend_small=frontend,small",
            "--out",
            str(out),
        ]
    )

    combined = CachedClipDataset.load(out)
    assert status == 0
    assert combined.sensory_feature_indexes("frontend_small").tolist() == [0, 1, 3, 5]


def test_clip_cache_flattens_split_frames_for_framewise_probes() -> None:
    cached = dataset()

    frames = cached.frame_batch("test", feature_group="small")

    assert frames.features.shape == (3, 2)
    np.testing.assert_array_equal(frames.features, cached.sensory_features[2:5][:, [1, 3]])
    assert frames.presence.tolist() == [0.0, 1.0, 1.0]
    assert frames.time_mask.all()
    assert frames.coverage is None


def test_probe_clip_features_command_reports_each_group(tmp_path: Path) -> None:
    import json

    from fly_brain.cli import main

    cached = replace(
        dataset(),
        splits=("train", "validation"),
        metadata={"format": "fixture", "sensory_features": {"groups": {"a": [0], "b": [1, 2]}}},
    )
    cached.save(tmp_path / "cache.npz")
    report = tmp_path / "probe.json"

    status = main(
        [
            "probe-clip-features",
            str(tmp_path / "cache.npz"),
            "--groups",
            "a",
            "b",
            "--steps",
            "5",
            "--seeds",
            "0",
            "1",
            "--evaluation-split",
            "validation",
            "--report",
            str(report),
        ]
    )

    written = json.loads(report.read_text())
    assert status == 0
    assert [entry["group"] for entry in written["groups"]] == ["a", "b"]
    assert [entry["input_width"] for entry in written["groups"]] == [1, 2]
    assert len(written["groups"][0]["seeds"]) == 2


def test_action_targets_weight_standing_still_and_mask_the_final_linger() -> None:
    actions = np.zeros((5, 6), dtype=np.float32)
    # test clip frames 2..4: walk, stand and turn, stand still (the final linger)
    actions[2] = [1.0, 0, 0.0, 0, 0, 0]
    actions[3] = [0.0, 0, 6.0, 0, 0, 0]
    actions[4] = [0.0, 0, 0.0, 0, 0, 0]
    cached = replace(
        dataset(), teacher_actions=actions, teacher_action_mask=np.ones(5, dtype=np.bool_)
    )

    plain = cached.action_targets("test", include_hidden=True)
    weighted = cached.action_targets(
        "test", include_hidden=True, still_weight=0.25, mask_final_linger=True
    )

    assert plain.weights is None
    assert weighted.weights is not None
    np.testing.assert_allclose(weighted.weights[0], [1.0, 1.0, 0.0])
    assert weighted.mask.tolist() == [[True, True, True]]
    stand_still = replace(
        cached, teacher_actions=np.where(np.arange(5)[:, None] == 3, 0.0, actions)
    )
    middle = stand_still.action_targets(
        "test", include_hidden=True, still_weight=0.25, mask_final_linger=True
    )
    assert middle.weights is not None
    np.testing.assert_allclose(middle.weights[0], [1.0, 0.0, 0.0])  # the linger now starts at 3
    early = replace(cached, teacher_actions=actions[[0, 1, 4, 3, 2]]).action_targets(
        "test", include_hidden=True, still_weight=0.25, mask_final_linger=True
    )
    assert early.weights is not None
    np.testing.assert_allclose(
        early.weights[0],
        [0.25, 1.0, 1.0],
    )


def test_an_old_cache_loads_with_no_clearance(tmp_path: Path) -> None:
    original = dataset()
    path = tmp_path / "old.npz"
    original.save(path)
    with np.load(path) as values:
        kept = {key: values[key] for key in values.files if not key.startswith("clearance")}
    np.savez_compressed(path, **kept)

    loaded = CachedClipDataset.load(path)

    assert loaded.clearance.shape == (5, 18)
    assert not loaded.clearance_mask.any()


def test_clearance_round_trips_and_reads_as_nearness(tmp_path: Path) -> None:
    clearance = np.full((5, 18), 6.0, dtype=np.float32)
    clearance[0, :4] = [0.0, 3.0, 6.0, 9.0]
    original = replace(
        dataset(),
        clearance=clearance,
        clearance_mask=np.array([True, False, True, True, True]),
    )
    path = tmp_path / "clips.npz"
    original.save(path)

    loaded = CachedClipDataset.load(path)
    nearness, mask = loaded.clearance_targets("train")

    assert nearness.shape == (1, 2, 18)
    assert nearness[0, 0, :4].tolist() == pytest.approx([1.0, 0.5, 0.0, 0.0])
    assert mask[0].tolist() == [True, False]


def test_distance_round_trips_and_selects_frames_by_band(tmp_path: Path) -> None:
    # Dataset bias 6: every result is broken down by the honey's distance.
    distance = np.array([4.0, 7.0, np.nan, 12.0, 5.0], dtype=np.float32)
    original = replace(dataset(), distance=distance)
    path = tmp_path / "clips.npz"
    original.save(path)

    loaded = CachedClipDataset.load(path)

    np.testing.assert_array_equal(np.isnan(loaded.distance), np.isnan(distance))
    assert loaded.distance_band_mask("test", 3.0, 6.0).tolist() == [[False, False, True]]
    assert loaded.distance_band_mask("test", 10.0, 16.0).tolist() == [[False, True, False]]
    assert loaded.distance_band_mask("test", 6.0, 10.0).tolist() == [[False, False, False]]


def test_an_old_cache_loads_with_unknown_distances(tmp_path: Path) -> None:
    path = tmp_path / "old.npz"
    dataset().save(path)
    with np.load(path) as values:
        kept = {key: values[key] for key in values.files if key != "distance"}
    np.savez_compressed(path, **kept)

    loaded = CachedClipDataset.load(path)

    assert loaded.distance.shape == (5,)
    assert np.isnan(loaded.distance).all()
    assert not loaded.distance_band_mask("test", 0.0, 100.0).any()


def test_labelled_linger_frames_are_masked_out_of_imitation_by_default(tmp_path: Path) -> None:
    # Dataset bias 10: frames after the honey was reached teach "stop when it looks near".
    actions = np.ones((5, 6), dtype=np.float32)
    linger = np.array([False, False, False, True, True])
    labelled = replace(
        dataset(),
        teacher_actions=actions,
        teacher_action_mask=np.ones(5, dtype=np.bool_),
        linger=linger,
        metadata={**dataset().metadata, "linger_labels": True},
    )
    path = tmp_path / "clips.npz"
    labelled.save(path)
    loaded = CachedClipDataset.load(path)

    masked = loaded.action_targets("test", include_hidden=True)
    kept = loaded.action_targets("test", include_hidden=True, mask_linger=False)

    assert loaded.linger.tolist() == linger.tolist()
    assert masked.mask.tolist() == [[True, False, False]]
    assert kept.mask.tolist() == [[True, True, True]]


def test_caches_without_linger_labels_keep_every_frame() -> None:
    unlabelled = replace(
        dataset(), teacher_actions=np.ones((5, 6), np.float32), teacher_action_mask=np.ones(5, bool)
    )

    assert not unlabelled.linger.any()
    assert unlabelled.action_targets("test", include_hidden=True).mask.tolist() == [[True] * 3]
