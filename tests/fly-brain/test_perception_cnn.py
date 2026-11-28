"""Navigation A step 6: the perception CNN learns honey seen, bearing, distance and clearance."""

import numpy as np
import pytest

from fly_brain.models.perception_cnn import (
    PerceptionBatch,
    PerceptionCnn,
    PerceptionCnnConfig,
    perception_metrics,
    train_perception_cnn,
)

H, W = 16, 32


def synthetic(count: int, seed: int) -> PerceptionBatch:
    """A bright blob present in half the frames, left or right; its column gives the bearing,
    its size the distance. Clearance: the left rays near when the image's left half is dark."""
    rng = np.random.default_rng(seed)
    images = np.full((count, H, W, 3), 60, np.uint8)
    seen = rng.random(count) < 0.5
    bearing = rng.uniform(-60.0, 60.0, count)
    distance = rng.uniform(2.0, 10.0, count)
    clearance = np.full((count, 18), 6.0, np.float32)
    for i in range(count):
        if seen[i]:
            column = int((bearing[i] + 90.0) / 180.0 * W)
            half = max(1, int(6 / distance[i] * 2))
            images[i, H // 2 - half : H // 2 + half, max(0, column - half) : column + half] = 250
        if rng.random() < 0.5:
            images[i, :, : W // 2] //= 3
            clearance[i, :4] = 1.0
    angle = np.radians(bearing)
    direction = np.stack([np.cos(angle), np.sin(angle), np.zeros(count)], axis=1).astype(np.float32)
    return PerceptionBatch(
        images, seen, direction, distance.astype(np.float32), clearance, np.ones(count, np.bool_)
    )


def test_the_network_outputs_one_percept_per_frame() -> None:
    model = PerceptionCnn((H, W), PerceptionCnnConfig(widths=(8, 16), feature_width=32))
    outputs = model.predict(model.initialize(0), synthetic(5, 0).images)

    assert outputs.seen_probability.shape == (5,)
    assert outputs.bearing_deg.shape == (5,)
    assert outputs.distance_blocks.shape == (5,)
    assert outputs.clearance_blocks.shape == (5, 18)
    assert np.all((outputs.clearance_blocks >= 0) & (outputs.clearance_blocks <= 6))
    assert np.all(outputs.distance_blocks > 0)


def test_training_learns_to_see_and_place_the_honey() -> None:
    model = PerceptionCnn((H, W), PerceptionCnnConfig(widths=(8, 16), feature_width=32))
    train, test = synthetic(512, 1), synthetic(256, 2)

    parameters, losses = train_perception_cnn(
        model, train, steps=400, batch_size=32, learning_rate=3e-3, seed=0
    )
    metrics = perception_metrics(model.predict(parameters, test.images), test)

    assert np.mean(losses[-20:]) < np.mean(losses[:20])
    assert metrics["seen_balanced_accuracy"] > 0.9
    assert metrics["bearing_error_deg"] < 15.0
    assert metrics["clearance_error_blocks"] < 1.5


def test_metrics_score_bearing_and_distance_only_on_frames_with_the_honey() -> None:
    batch = synthetic(4, 3)
    model = PerceptionCnn((H, W), PerceptionCnnConfig(widths=(8,), feature_width=8))
    metrics = perception_metrics(model.predict(model.initialize(0), batch.images), batch)
    assert set(metrics) >= {
        "seen_balanced_accuracy",
        "bearing_error_deg",
        "distance_error_blocks",
        "clearance_error_blocks",
        "frames",
    }
    with pytest.raises(ValueError, match="frames"):
        perception_metrics(model.predict(model.initialize(0), batch.images[:2]), batch)


def test_parameters_round_trip_through_numpy() -> None:
    from fly_brain.models.perception_cnn import (
        perception_parameters_from_numpy,
        perception_parameters_to_numpy,
    )

    model = PerceptionCnn((H, W), PerceptionCnnConfig(widths=(8, 16), feature_width=16))
    parameters = model.initialize(1)
    images = synthetic(3, 4).images

    restored = perception_parameters_from_numpy(perception_parameters_to_numpy(parameters))

    np.testing.assert_allclose(
        model.predict(restored, images).clearance_blocks,
        model.predict(parameters, images).clearance_blocks,
    )


def test_cnn_perception_turns_each_frame_into_a_percept() -> None:
    from fly_brain.navigation.perception import CnnPerception
    from fly_brain.navigation.types import Observation

    model = PerceptionCnn((H, W), PerceptionCnnConfig(widths=(8, 16), feature_width=16))
    parameters = model.initialize(0)
    images = synthetic(2, 5).images
    calls: list[tuple[int, ...]] = []

    def to_image(frame: np.ndarray) -> np.ndarray:
        calls.append(frame.shape)
        return images[0]

    perception = CnnPerception(model, parameters, to_image)
    percept = perception.perceive(Observation(np.zeros((8, 8, 3), np.uint8), {}))

    expected = model.predict(parameters, images[:1])
    assert calls == [(8, 8, 3)]
    assert percept.honey_seen == pytest.approx(float(expected.seen_probability[0]))
    assert percept.honey_bearing_deg == pytest.approx(float(expected.bearing_deg[0]), abs=1e-4)
    assert percept.honey_distance == pytest.approx(float(expected.distance_blocks[0]), rel=1e-5)
    assert percept.clearance_blocks.shape == (18,)
