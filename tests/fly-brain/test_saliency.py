"""Post-model explanations (TP13, explainable AI): where each perception model looks.

Gradient saliency (Simonyan et al. 2014) and Grad-CAM (Selvaraju et al. 2017) for the
perception CNN; the gradient of the connectome's presence readout with respect to its
photoreceptor inputs, carried back to the ommatidia through the linear input map."""

from typing import Any, cast

import numpy as np
import pytest

from fly_brain.models.connectome_clips import ConnectomeClipModel
from fly_brain.models.perception_cnn import PerceptionCnn, PerceptionCnnConfig
from fly_brain.tasks.saliency import (
    cnn_saliency,
    connectome_input_gradient,
    on_target_share,
    sites_from_ports,
)


def _small_cnn() -> tuple[PerceptionCnn, Any, np.ndarray]:
    cnn = PerceptionCnn((8, 16), PerceptionCnnConfig((4, 6), 8, "3d"))
    parameters = cnn.initialize(1)
    images = np.random.default_rng(0).integers(0, 255, (2, 8, 16, 3)).astype(np.uint8)
    return cnn, parameters, images


def test_the_cnn_gradient_is_the_presence_logits_derivative() -> None:
    from fly_brain.models.perception_cnn import presence_logit

    _, parameters, images = _small_cnn()
    gradient, _ = cnn_saliency(parameters, images)
    assert gradient.shape == (2, 8, 16, 3)
    # Finite difference on one input value (images are 0..255 bytes; the gradient is per byte).
    base = images.astype(np.float32)
    bumped = base.copy()
    bumped[0, 3, 5, 1] += 1.0
    step = float(
        presence_logit(parameters, bumped[:1])[0] - presence_logit(parameters, base[:1])[0]
    )
    assert gradient[0, 3, 5, 1] == pytest.approx(step, rel=0.05, abs=1e-5)


def test_grad_cam_is_a_nonnegative_map_the_size_of_the_image() -> None:
    _, parameters, images = _small_cnn()
    _, cam = cnn_saliency(parameters, images)
    assert cam.shape == (2, 8, 16)
    assert np.all(cam >= 0.0)


def test_the_cnn_split_into_features_and_head_is_the_same_forward_pass() -> None:
    from fly_brain.models.perception_cnn import (
        _forward,  # pyright: ignore[reportPrivateUsage]
        conv_features,
        head_from_features,
    )

    _, parameters, images = _small_cnn()
    whole = np.asarray(_forward(parameters, images))
    split = np.asarray(head_from_features(parameters, conv_features(parameters, images)))
    np.testing.assert_allclose(whole, split, rtol=1e-6)


def test_port_gradients_go_back_to_the_ommatidia_through_the_input_map() -> None:
    """The input map is linear (port = sum of weight x source), so the gradient with respect
    to each source is the map's transpose applied to the port gradient."""
    targets = np.array([0, 0, 1, 2, 2])
    sources = np.array([0, 3, 1, 4, 5])
    weights = np.array([0.5, 2.0, 1.0, 1.5, -1.0], np.float32)
    matrix = np.zeros((3, 6))
    np.add.at(matrix, (targets, sources), weights)
    port_gradient = np.array([[1.0, -2.0, 0.5], [0.0, 1.0, 3.0]])

    sites = sites_from_ports(port_gradient, targets, sources, weights, channels=3)

    expected = (port_gradient @ matrix).reshape(2, 2, 3)
    np.testing.assert_allclose(sites, expected)


def test_the_connectome_gradient_matches_finite_differences(clip_parts: Any) -> None:
    model = ConnectomeClipModel(clip_parts.brain, 2)
    parameters = model.initialize(3)
    values = np.asarray(clip_parts.batch.features[0], np.float32)
    frame = values.shape[0] - 1

    # Parameters as loaded from a checkpoint are NumPy arrays (the live failure, 2026-11-30).
    numpy_parameters = type(parameters)(*cast(Any, [np.asarray(p) for p in parameters]))
    gradient = connectome_input_gradient(model, numpy_parameters, values, frame)

    assert gradient.shape == values.shape

    def logit(v: np.ndarray) -> float:
        raw = model.run(parameters, v[None], np.ones((1, v.shape[0]), bool))
        p = float(raw.presence_probability[0, frame])
        return float(np.log(p / (1.0 - p)))

    bumped = values.copy()
    bumped[1, 0] += 1e-2
    finite = (logit(bumped) - logit(values)) / 1e-2
    assert gradient[1, 0] == pytest.approx(finite, rel=0.05, abs=1e-4)


def test_the_on_target_share_counts_saliency_near_the_honey() -> None:
    saliency = np.zeros((4, 8))
    saliency[1, 2] = 3.0
    saliency[3, 7] = 1.0
    near = np.zeros((4, 8), bool)
    near[1, 2] = True
    assert on_target_share(saliency, near) == pytest.approx(0.75)
    assert on_target_share(np.zeros((4, 8)), near) == 0.0


def test_split_rows_maps_each_clip_of_a_split_to_its_batch_row() -> None:
    """The connectome's saliency reads its inputs from the training batch (eye ports, then
    self-motion and touch ports for the full brain), whose rows are that split's clips in
    cache order."""
    from fly_brain.cli.saliency import split_rows

    clip_ids = ["a", "b", "c", "d", "e"]
    splits = ["train", "test", "val", "test", "test"]

    assert split_rows(clip_ids, splits, "test") == {"b": 0, "d": 1, "e": 2}
