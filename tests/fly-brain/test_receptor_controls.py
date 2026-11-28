"""Audit 2: the receptor input path, the raw-receptor GRU control and the CNN + GRU ceiling."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fly_brain import Eye, SensorLayout
from fly_brain.cli.parser import build_parser
from fly_brain.connectome import (
    BiologicalStatus,
    ComponentResolver,
    ComponentRole,
    ComponentSpec,
    ConnectomeGraph,
    ConnectomeRelease,
    ExplicitIds,
    NeuronTable,
    SynapseTable,
    build_receptor_input_map,
)
from fly_brain.datasets.clips import (
    convert_honey_factory_clips,
    downscale_panorama,
    raw_receptor_features,
)
from fly_brain.live.agent import CnnGruAgent, RecurrentActionAgent
from fly_brain.live.encoder import PanoramaEncoder, ReceptorEncoder
from fly_brain.models import RecurrentActionModel, SpatialBatch
from fly_brain.models.cnn_gru import (
    CnnGruActionModel,
    CnnGruConfig,
    PanoramaActionBatch,
    train_cnn_gru_actions,
)
from fly_brain.models.connectome import DirectReceptorInputTransform
from fly_brain.models.temporal import RecurrentTrainingConfig


def input_map():
    cell_types = np.tile(np.array(["R1-R6", "R1-R6", "R7d", "R7p", "R8d", "R8p"]), 2)
    graph = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "78" * 32, "fixture://receptors", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 14),
            cell_types=np.concatenate([cell_types, ["output"]]),
            classes=np.concatenate([np.full(12, "sensory"), ["visual_projection"]]),
            neuropils=np.concatenate([np.full(12, "retina"), ["optic"]]),
            neurotransmitters=np.concatenate([np.full(12, "His"), ["ACh"]]),
            sides=np.concatenate([np.full(6, "L"), np.full(6, "R"), ["L"]]),
        ),
        SynapseTable(np.arange(1, 13), np.full(12, 13), np.ones(12, dtype=np.int64)),
    )
    component = ComponentResolver(graph).resolve(
        ComponentSpec(
            "photoreceptors",
            ExplicitIds(tuple(range(1, 13))),
            ComponentRole.SENSORY,
            "Fixture photoreceptors",
            BiologicalStatus.ANATOMICAL,
        )
    )
    layout = SensorLayout(
        "fixture-layout",
        np.array([10, 11, 20, 21]),
        (Eye.LEFT, Eye.LEFT, Eye.RIGHT, Eye.RIGHT),
        np.eye(3, dtype=np.float32)[[0, 1, 0, 1]] * np.array([[1], [1], [-1], [-1]]),
        ("pale", "yellow", "pale", "yellow"),
        ("R1_6", "R7", "R8"),
        "fixture",
        "geometry",
        "config",
    )
    return build_receptor_input_map(layout, graph, component)


def spatial(signals: np.ndarray, valid: np.ndarray) -> SpatialBatch:
    rows, sites, _ = signals.shape
    return SpatialBatch(
        signals.astype(np.float32),
        valid,
        np.zeros((rows, sites), np.float32),
        np.tile(np.array([1.0, 0.0, 0.0], np.float32), (sites, 1)),
    )


def test_the_receptor_transform_is_the_input_maps_own_mapping() -> None:
    mapping = input_map()
    valid = np.array([True, False, True, True])
    batch = spatial(np.arange(24).reshape(2, 4, 3), valid)

    transform = DirectReceptorInputTransform(mapping)

    np.testing.assert_array_equal(
        transform.transform(batch), mapping.transform(batch.signals, valid=valid)
    )
    assert transform.parameter_count == 0
    assert transform.biological_status == mapping.biological_status


def test_raw_receptor_features_flatten_sites_and_zero_invalid_ones() -> None:
    batch = spatial(np.ones((2, 4, 3)), np.array([True, False, True, True]))

    features = raw_receptor_features(batch)

    assert features.shape == (2, 12)
    assert features[:, 3:6].sum() == 0
    assert features.sum() == 2 * 9


def test_clip_conversion_needs_a_sensory_transform(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sensory transform"):
        convert_honey_factory_clips(tmp_path, tmp_path / "out.npz", matrix_cache=tmp_path)


def test_prepare_commands_and_live_runs_need_no_frontend_checkpoint() -> None:
    parser = build_parser()
    connectome = ("--connectome-root", "c", "--config", "c.json")
    for argv in (
        ["prepare-port-clips", "d", "--out", "o", "--matrix-cache", "m", *connectome],
        ["prepare-receptor-clips", "d", "--out", "o", "--matrix-cache", "m"],
        ["run-live", "--run-dir", "r", "--matrix-cache", "m", "--out-dir", "o", "--seed", "1"],
    ):
        assert getattr(parser.parse_args(argv), "frontend_checkpoint", None) is None


def test_panoramas_are_downscaled_by_area() -> None:
    image = np.zeros((4, 6, 3), np.uint8)
    image[:2, :2] = 200

    small = downscale_panorama(image, 2)

    assert small.shape == (2, 3, 3)
    assert small.dtype == np.uint8
    assert small[0, 0].tolist() == [200, 200, 200]
    assert small[1, 2].tolist() == [0, 0, 0]


def toy_panoramas(clips: int = 12, steps: int = 6) -> PanoramaActionBatch:
    """Turn toward the bright half of the image: left half bright means turn -1."""
    rng = np.random.default_rng(0)
    images = np.zeros((clips, steps, 8, 16, 3), np.uint8)
    actions = np.zeros((clips, steps, 6), np.float32)
    for clip in range(clips):
        side = rng.choice([-1.0, 1.0])
        half = slice(0, 8) if side < 0 else slice(8, 16)
        images[clip, :, :, half] = 255
        actions[clip, :, 2] = side
    mask = np.ones((clips, steps), bool)
    return PanoramaActionBatch.from_sequences(
        images, np.zeros((clips, steps, 2), np.float32), mask, mask, actions
    )


def test_the_cnn_gru_learns_to_turn_toward_the_bright_side() -> None:
    batch = toy_panoramas()
    model = CnnGruActionModel(
        (8, 16), 2, (1.0, 1.0, 1.0, 1.0, 1.0, 1.0), CnnGruConfig((4, 8), 8, 8)
    )
    config = RecurrentTrainingConfig(
        steps=150, batch_size=4, learning_rate=1e-2, truncation_steps=3
    )

    result = train_cnn_gru_actions(model, batch, config)
    prediction = model.run(result.parameters, batch.images(), batch.context, batch.sequence_mask)

    assert result.losses[-1] < 0.5 * result.losses[0]
    assert np.mean(np.sign(prediction.values[:, -1, 2]) == batch.actions[:, -1, 2]) == 1.0


def test_live_recurrent_agents_step_like_the_offline_run() -> None:
    rng = np.random.default_rng(1)
    gru = RecurrentActionModel(5, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 4)
    parameters = gru.initialize(0, np.zeros(5, np.float32), np.ones(5, np.float32))
    features = rng.normal(size=(1, 3, 5)).astype(np.float32)
    offline, _ = gru.run(parameters, features, np.ones((1, 3), bool))
    agent = RecurrentActionAgent(gru, parameters, (0, 2, 3))
    live = [agent.step(features[0, t]).actions for t in range(3)]
    np.testing.assert_allclose(np.stack(live), offline.values[0][:, [0, 2, 3]], rtol=1e-4)

    batch = toy_panoramas(clips=1, steps=3)
    cnn = CnnGruActionModel((8, 16), 2, (1.0,) * 6, CnnGruConfig((4, 8), 8, 8))
    weights = cnn.initialize(0, np.zeros(2, np.float32), np.ones(2, np.float32))
    images = batch.images()
    offline = cnn.run(weights, images, batch.context, batch.sequence_mask)
    agent = CnnGruAgent(cnn, weights, (0, 2, 3))
    values = [
        np.concatenate([images[0, t].ravel(), batch.context[0, t]]).astype(np.float32)
        for t in range(3)
    ]
    live = [agent.step(value).actions for value in values]
    np.testing.assert_allclose(
        np.stack(live), offline.values[0][:, [0, 2, 3]], rtol=1e-4, atol=1e-6
    )


class FlatEye:
    def sample_arrays(self, panorama: object, mask: object) -> tuple[np.ndarray, np.ndarray]:
        return np.ones((4, 3), np.float32), np.zeros(4, np.float32)


def test_live_encoders_build_the_rows_the_caches_hold() -> None:
    senses = {
        **dict.fromkeys(
            ("strafe_speed", "vertical_speed", "pitch_rate", "pitch", "on_ground", "bumped"), 0.0
        ),
        "in_water": False,
        "yaw_rate": 2.0,
        "forward_speed": 0.5,
    }
    receptors = ReceptorEncoder(FlatEye(), np.array([True, True, False, True]), (0, 3))
    row = receptors.encode(np.zeros((4, 6, 3), np.uint8), senses)
    assert row.shape == (12 + 2,)
    assert row[6:9].sum() == 0
    assert row[-2:].tolist() == [0.5, 2.0]

    image = np.full((4, 6, 3), 90, np.uint8)
    panorama = PanoramaEncoder(2, (3,))
    row = panorama.encode(image, senses)
    assert row.shape == (2 * 3 * 3 + 1,)
    assert row[:-1].tolist() == [90.0] * 18
    assert row[-1] == 2.0


def control_cache(tmp_path: Path) -> Path:
    """A raw-receptor clip cache of 4 sites with 2 x 3 panoramas, as prepare-receptor-clips
    writes it, and one clip per split."""
    from fly_brain.datasets import CachedClipDataset
    from fly_brain.datasets.clips import OBSERVATION_ALIGNMENT, RAW_RECEPTOR_KIND, panorama_path

    frames, rng = 12, np.random.default_rng(0)
    actions = np.zeros((frames, 6), np.float32)
    actions[:, 2] = rng.normal(size=frames)
    cached = CachedClipDataset(
        sensory_features=rng.normal(size=(frames, 12)).astype(np.float32),
        motion_context=rng.normal(size=(frames, 17)).astype(np.float32),
        presence=np.ones(frames, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (frames, 1)),
        visible=np.ones(frames, bool),
        teacher_actions=actions,
        teacher_action_mask=np.ones(frames, bool),
        offsets=np.array([0, 4, 8, 12]),
        clip_ids=("a", "b", "c"),
        scene_ids=("a", "b", "c"),
        splits=("train", "validation", "test"),
        clip_types=("approach",) * 3,
        metadata={
            "action_alignment": OBSERVATION_ALIGNMENT,
            "sensory_features": {"kind": RAW_RECEPTOR_KIND, "width": 12},
            "panorama": {"file": "x", "factor": 2, "shape": [frames, 2, 3, 3], "dtype": "uint8"},
        },
    )
    path = tmp_path / "receptors.fly-brain.npz"
    cached.save(path)
    rng.integers(0, 255, (frames, 2, 3, 3), dtype=np.uint8).tofile(panorama_path(path))
    return path


class LiveEye(FlatEye):
    class sm:  # noqa: N801 - mirrors FlyEye.sm
        valid = np.ones(4, bool)


def test_run_live_drives_receptor_gru_and_cnn_gru_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from fly_brain.cli import live, main

    cache = control_cache(tmp_path)
    configs: dict[str, dict[str, Any]] = {
        "gru": {
            "format": "fly-brain-recurrent-action-experiment-v1",
            "model": {"hidden_width": 4, "action_scales": [1.0] * 6},
        },
        "cnn": {
            "format": "fly-brain-cnn-gru-action-experiment-v1",
            "model": {
                "widths": [2],
                "feature_width": 4,
                "hidden_width": 4,
                "action_scales": [1.0] * 6,
            },
        },
    }

    def fake_eye(args: object) -> LiveEye:
        return LiveEye()

    monkeypatch.setattr(live, "_live_eye", fake_eye)
    command = {"gru": "train-recurrent-actions", "cnn": "train-cnn-gru-actions"}
    for name, config in configs.items():
        config["training"] = {"steps": 2, "batch_size": 2, "truncation_steps": 2}
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(config))
        run = tmp_path / f"{name}-run"
        assert main([command[name], str(cache), "--config", str(path), "--run-dir", str(run)]) == 0
        report = json.loads((run / "report.json").read_text())
        assert report["model"]["input_kind"] in {"raw_receptors", "panorama_rgb"}

        args = build_parser().parse_args(
            [
                "run-live",
                "--run-dir",
                str(run),
                "--matrix-cache",
                "m",
                "--out-dir",
                "o",
                "--seed",
                "1",
                "--width",
                "6",
                "--height",
                "4",
            ]
        )
        controller = live._live_controller(args)  # pyright: ignore[reportPrivateUsage]
        senses = dict.fromkeys(
            ("forward_speed", "strafe_speed", "vertical_speed", "yaw_rate", "pitch_rate"), 0.0
        ) | {"pitch": 0.0, "on_ground": True, "bumped": False, "in_water": False}
        values = controller.encoder.encode(np.zeros((4, 6, 3), np.uint8), senses)
        step = controller.agent().step(values)
        assert controller.columns == (0, 2, 3)
        assert step.actions.shape == (3,)


def test_the_contrast_arm_divides_each_eye_and_channel_by_its_mean() -> None:
    # Audit 11: a one-ommatidium change is small next to sky and floor in raw responses; the
    # contrast arm feeds I / mean(I) - 1 per eye and channel, like global light adaptation.
    mapping = input_map()
    valid = np.array([True, True, True, True])
    signals = np.ones((1, 4, 3)) * np.array([2.0, 4.0, 8.0])
    signals[0, 0] *= 1.5  # one left ommatidium brighter

    eyes = (Eye.LEFT, Eye.LEFT, Eye.RIGHT, Eye.RIGHT)
    contrast = DirectReceptorInputTransform(mapping, contrast=True, eyes=eyes)
    batch = spatial(signals, valid)

    expected = signals.copy()
    for eye in (slice(0, 2), slice(2, 4)):
        expected[:, eye] = signals[:, eye] / signals[:, eye].mean(axis=1, keepdims=True) - 1.0
    np.testing.assert_allclose(
        contrast.transform(batch), mapping.transform(expected, valid=valid), atol=1e-6
    )
    assert np.abs(expected[:, 2:4]).max() < 1e-12  # the uniform right eye has no contrast
    with pytest.raises(ValueError, match="eyes"):
        DirectReceptorInputTransform(mapping, contrast=True)


def test_port_values_derive_from_a_raw_receptor_cache_without_the_eye() -> None:
    from dataclasses import replace

    from fly_brain.datasets import CachedClipDataset
    from fly_brain.datasets.clips import (
        OBSERVATION_ALIGNMENT,
        RAW_RECEPTOR_KIND,
        port_values_from_receptors,
    )

    mapping = input_map()
    rng = np.random.default_rng(0)
    signals = rng.uniform(0.0, 1.0, (5, 4, 3)).astype(np.float32)
    valid = np.array([True, True, False, True])
    raw = raw_receptor_features(spatial(signals, valid))
    cached = CachedClipDataset(
        sensory_features=raw,
        motion_context=np.zeros((5, 17), np.float32),
        presence=np.ones(5, np.float32),
        direction=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (5, 1)),
        visible=np.ones(5, bool),
        teacher_actions=np.zeros((5, 6), np.float32),
        teacher_action_mask=np.ones(5, bool),
        offsets=np.array([0, 5]),
        clip_ids=("a",),
        scene_ids=("a",),
        splits=("train",),
        clip_types=("approach",),
        metadata={
            "action_alignment": OBSERVATION_ALIGNMENT,
            "sensory_features": {"kind": RAW_RECEPTOR_KIND, "sites": 4, "width": 12},
            "panorama": {"file": "x"},
        },
    )

    ports = port_values_from_receptors(
        cached, DirectReceptorInputTransform(mapping), valid, {"kind": "connectome_port_values"}
    )

    np.testing.assert_allclose(
        ports.sensory_features, mapping.transform(signals, valid=valid), rtol=1e-6
    )
    assert ports.metadata["sensory_features"]["kind"] == "connectome_port_values"
    assert ports.metadata["sensory_features"]["derived_from"] == RAW_RECEPTOR_KIND
    assert "panorama" not in ports.metadata
    with pytest.raises(ValueError, match="raw receptor"):
        port_values_from_receptors(
            replace(cached, metadata={"sensory_features": {"kind": "other"}}),
            DirectReceptorInputTransform(mapping),
            valid,
            {},
        )


def test_the_live_eye_image_encoder_builds_the_row_derive_eye_image_caches() -> None:
    from fly_brain.datasets.eye_image import EyeGrid, eye_images
    from fly_brain.live.encoder import EyeImageEncoder

    senses = {
        **dict.fromkeys(
            ("strafe_speed", "vertical_speed", "pitch_rate", "pitch", "on_ground", "bumped"), 0.0
        ),
        "in_water": False,
        "yaw_rate": 2.0,
        "forward_speed": 0.5,
    }
    az, el = np.radians([-10.0, 0.0, 10.0, 20.0]), np.zeros(4)
    directions = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    grid = EyeGrid.build(
        directions,
        rows=2,
        columns=4,
        azimuth_range=(-20.0, 20.0),
        elevation_range=(-10.0, 10.0),
        reach_deg=15.0,
    )
    valid = np.array([True, True, False, True])
    encoder = EyeImageEncoder(FlatEye(), valid, grid, (3,))

    row = encoder.encode(np.zeros((4, 6, 3), np.uint8), senses)

    receptors = np.where(valid[:, None], np.ones((4, 3)), 0.0).reshape(1, -1)
    expected = eye_images(receptors, grid).ravel().astype(np.float32)
    assert row.shape == (2 * 4 * 3 + 1,)
    np.testing.assert_array_equal(row[:-1], expected)
    assert row[-1] == 2.0


def test_a_cnn_reports_whether_it_read_the_panorama_or_the_fly_eye_image() -> None:
    from fly_brain.cli.actions import panorama_input_kind

    assert panorama_input_kind({"factor": 20, "shape": [5, 64, 124, 3]}) == "panorama_rgb"
    eye = {"shape": [5, 64, 128, 3], "channels": ["R1_6", "R7", "R8"]}
    assert panorama_input_kind(eye) == "fly_eye_image"


def test_train_perception_writes_a_run_with_test_scores(tmp_path: Path) -> None:
    import json

    from fly_brain.cli import main

    cache = control_cache(tmp_path)
    config = tmp_path / "perception.json"
    config.write_text(
        json.dumps(
            {
                "format": "fly-brain-perception-cnn-v1",
                "model": {"widths": [4], "feature_width": 4},
                "training": {"steps": 3, "batch_size": 4, "learning_rate": 0.001, "seed": 0},
            }
        )
    )
    run = tmp_path / "run"

    assert (
        main(["train-perception", str(cache), "--config", str(config), "--run-dir", str(run)]) == 0
    )

    report = json.loads((run / "report.json").read_text())
    # Endgame E1d: the standard metrics, with the pre-E1d ones kept as "legacy".
    assert report["test"]["legacy"]["frames"] > 0
    assert set(report["test"]["legacy"]) >= {"seen_balanced_accuracy", "bearing_error_deg"}
    assert set(report["test"]["standard"]) >= {
        "detection_rate",
        "false_alarm_rate",
        "azimuth_error_deg_median",
        "elevation_error_deg_median",
        "angular_error_deg_median",
        "by_distance",
    }
    assert report["model"]["direction"] == "3d"
    assert (run / "checkpoint.npz").is_file()


def test_perception_counts_honey_as_seen_by_the_teachers_sighting_angle() -> None:
    from fly_brain.cli.perception import seen_labels

    visible = np.array([True, True, True, False])
    degrees = np.array([0.4, 2.5, 6.0, 0.0], np.float32)

    assert seen_labels(visible, degrees, min_degrees=0.0).tolist() == [True, True, True, False]
    assert seen_labels(visible, degrees, min_degrees=2.5).tolist() == [False, True, True, False]


def test_an_encoder_with_no_sense_columns_needs_no_senses() -> None:
    from fly_brain.datasets.eye_image import EyeGrid
    from fly_brain.live.encoder import EyeImageEncoder

    az = np.radians([-10.0, 0.0, 10.0, 20.0])
    directions = np.stack([np.cos(az), np.sin(az), np.zeros(4)], axis=1)
    grid = EyeGrid.build(
        directions,
        rows=2,
        columns=4,
        azimuth_range=(-20.0, 20.0),
        elevation_range=(-10.0, 10.0),
        reach_deg=15.0,
    )
    encoder = EyeImageEncoder(FlatEye(), np.ones(4, np.bool_), grid, ())

    assert encoder.encode(np.zeros((4, 6, 3), np.uint8), {}).shape == (2 * 4 * 3,)
