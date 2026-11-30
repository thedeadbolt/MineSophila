# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownLambdaType=false
"""The perception CNN (navigation A, step 6; ADR 0038): from one fly-eye image to a percept.

The convolutional encoder is the CNN + GRU's (3x3, stride-2 layers, then a dense layer on the
flattened map, so where something is in the image survives), without the GRU: perception is
per frame, and memory is the navigator's (path integration). Four heads:
- **seen:** a logit, trained against whether any honey pixel is visible;
- **direction:** a unit 3-vector (forward, right, up), trained on frames with the honey
  visible (endgame E1d: azimuth and elevation, the standard metrics' input). Runs trained
  before E1d have the old bearing head, a unit 2-vector (forward, right), and load with
  ``direction="bearing"``: their elevation is 0;
- **distance:** log blocks, on the same frames;
- **clearance:** the 9 wall and 9 drop rays, as a fraction of 6 blocks.

It is trained supervised on the true labels the clip caches hold, not by imitating the
teacher: the controller is rules."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import NDArray

CLEARANCE_RAYS = 18
CLEARANCE_MAX_BLOCKS = 6.0


@dataclass(frozen=True)
class PerceptionCnnConfig:
    widths: tuple[int, ...] = (16, 32, 64, 64)  # one 3x3 stride-2 layer each
    feature_width: int = 128
    #: "3d": a (forward, right, up) direction head; "bearing": the pre-E1d (forward, right).
    direction: str = "3d"

    def __post_init__(self) -> None:
        if self.direction not in {"3d", "bearing"}:
            raise ValueError("direction must be '3d' or 'bearing'")

    @property
    def direction_width(self) -> int:
        return 3 if self.direction == "3d" else 2

    @property
    def outputs(self) -> int:
        """seen, direction, log distance, clearance rays."""
        return 1 + self.direction_width + 1 + CLEARANCE_RAYS


class PerceptionParameters(NamedTuple):
    conv_weights: tuple[jax.Array, ...]
    conv_biases: tuple[jax.Array, ...]
    feature_weights: jax.Array
    feature_bias: jax.Array
    head_weights: jax.Array
    head_bias: jax.Array


@dataclass(frozen=True)
class PerceptionBatch:
    """Frames and their true labels. ``direction`` is a unit vector (forward, right, up);
    ``clearance`` 9 wall then 9 drop distances in blocks, used where ``clearance_mask``.
    ``images`` may be a whole cache's memory-mapped frames, with ``rows`` naming this batch's
    frames in it (None: the images are this batch's, in order)."""

    images: NDArray[np.uint8]  # (N, h, w, 3), or the cache's frames with ``rows``
    seen: NDArray[np.bool_]  # (N,)
    direction: NDArray[np.float32]  # (N, 3)
    distance: NDArray[np.float32]  # (N,)
    clearance: NDArray[np.float32]  # (N, 18)
    clearance_mask: NDArray[np.bool_]  # (N,)
    rows: NDArray[np.int64] | None = None

    def image_array(self, selection: NDArray[np.integer] | None = None) -> NDArray[np.uint8]:
        chosen = np.arange(self.frames) if selection is None else np.asarray(selection)
        index = chosen if self.rows is None else self.rows[chosen]
        return np.asarray(self.images[index])

    def take(self, selection: NDArray[np.integer]) -> "PerceptionBatch":
        return PerceptionBatch(
            self.image_array(selection),
            self.seen[selection],
            self.direction[selection],
            self.distance[selection],
            self.clearance[selection],
            self.clearance_mask[selection],
        )

    @property
    def frames(self) -> int:
        return int(self.seen.shape[0])


@dataclass(frozen=True)
class PerceptionOutputs:
    seen_probability: NDArray[np.float32]
    bearing_deg: NDArray[np.float32]  # azimuth, positive right
    distance_blocks: NDArray[np.float32]
    clearance_blocks: NDArray[np.float32]  # (N, 18)
    direction: NDArray[np.float32]  # (N, 3) unit (forward, right, up)
    elevation_deg: NDArray[np.float32]  # positive up; 0 for a bearing-only model


def conv_features(parameters: PerceptionParameters, images: ArrayLike) -> jax.Array:
    """The last convolution's activations (N, h, w, channels), as Grad-CAM reads them."""
    values = jnp.asarray(images).astype(jnp.float32) / 255.0 - 0.5
    for weights, bias in zip(parameters.conv_weights, parameters.conv_biases, strict=True):
        values = jax.lax.conv_general_dilated(
            values, weights, (2, 2), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        values = jax.nn.relu(values + bias)
    return values


def head_from_features(parameters: PerceptionParameters, features: ArrayLike) -> jax.Array:
    """The raw outputs from the last convolution's activations."""
    values = jnp.asarray(features)
    flat = values.reshape(values.shape[0], -1)
    feature = jax.nn.relu(flat @ parameters.feature_weights + parameters.feature_bias)
    return feature @ parameters.head_weights + parameters.head_bias


def _forward(parameters: PerceptionParameters, images: ArrayLike) -> jax.Array:
    return head_from_features(parameters, conv_features(parameters, images))


def presence_logit(parameters: PerceptionParameters, images: ArrayLike) -> jax.Array:
    """The "honey seen" logit per image (raw output 0), for saliency."""
    return _forward(parameters, images)[:, 0]


_FORWARD = jax.jit(_forward)


@dataclass(frozen=True)
class PerceptionCnn:
    image_shape: tuple[int, int]
    config: PerceptionCnnConfig = PerceptionCnnConfig()

    @property
    def flat_width(self) -> int:
        height, width = self.image_shape
        for _ in self.config.widths:
            height, width = -(-height // 2), -(-width // 2)
        return height * width * self.config.widths[-1]

    def initialize(self, seed: int) -> PerceptionParameters:
        keys = jax.random.split(jax.random.key(seed), len(self.config.widths) + 2)
        weights: list[jax.Array] = []
        channels = 3
        for key, width in zip(keys[:-2], self.config.widths, strict=True):
            weights.append(
                jax.random.normal(key, (3, 3, channels, width)) * np.sqrt(2.0 / (9 * channels))
            )
            channels = width
        feature = self.config.feature_width
        return PerceptionParameters(
            tuple(weights),
            tuple(jnp.zeros(width) for width in self.config.widths),
            jax.random.normal(keys[-2], (self.flat_width, feature))
            * np.sqrt(2.0 / self.flat_width),
            jnp.zeros(feature),
            jax.random.normal(keys[-1], (feature, self.config.outputs)) * np.sqrt(1.0 / feature),
            jnp.zeros(self.config.outputs),
        )

    def predict(
        self, parameters: PerceptionParameters, images: NDArray[np.uint8], chunk: int = 256
    ) -> PerceptionOutputs:
        apply = _FORWARD
        raw = np.concatenate(
            [
                np.asarray(apply(parameters, jnp.asarray(images[i : i + chunk])))
                for i in range(0, images.shape[0], chunk)
            ]
        ).astype(np.float64)
        width = self.config.direction_width
        seen = 1.0 / (1.0 + np.exp(-raw[:, 0]))
        vector = raw[:, 1 : 1 + width]
        if width == 2:
            vector = np.concatenate([vector, np.zeros((len(vector), 1))], axis=1)
        vector = vector / np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), 1e-12)
        bearing = np.degrees(np.arctan2(vector[:, 1], vector[:, 0]))
        elevation = np.degrees(np.arctan2(vector[:, 2], np.hypot(vector[:, 0], vector[:, 1])))
        distance = np.exp(np.clip(raw[:, 1 + width], -3.0, 4.0))
        clearance = CLEARANCE_MAX_BLOCKS / (1.0 + np.exp(-raw[:, 2 + width :]))
        return PerceptionOutputs(
            seen.astype(np.float32),
            bearing.astype(np.float32),
            distance.astype(np.float32),
            clearance.astype(np.float32),
            vector.astype(np.float32),
            elevation.astype(np.float32),
        )


def _loss(
    parameters: PerceptionParameters,
    images: jax.Array,
    seen: jax.Array,
    direction: jax.Array,
    distance: jax.Array,
    clearance: jax.Array,
    clearance_mask: jax.Array,
    width: int = 3,
) -> jax.Array:
    raw = _forward(parameters, images)
    seen_loss = jnp.mean(
        jnp.maximum(raw[:, 0], 0) - raw[:, 0] * seen + jnp.log1p(jnp.exp(-jnp.abs(raw[:, 0])))
    )
    visible = seen.astype(jnp.float32)
    count = jnp.maximum(visible.sum(), 1.0)
    w = width
    vector = raw[:, 1 : 1 + w] / (jnp.linalg.norm(raw[:, 1 : 1 + w], axis=1, keepdims=True) + 1e-6)
    target = direction[:, :w] / (jnp.linalg.norm(direction[:, :w], axis=1, keepdims=True) + 1e-6)
    bearing_loss = jnp.sum(visible * (1.0 - jnp.sum(vector * target, axis=1))) / count
    distance_loss = (
        jnp.sum(visible * jnp.abs(raw[:, 1 + w] - jnp.log(jnp.maximum(distance, 0.1)))) / count
    )
    near = jax.nn.sigmoid(raw[:, 2 + w :])
    labelled = clearance_mask.astype(jnp.float32)[:, None]
    clearance_loss = jnp.sum(
        labelled * jnp.abs(near - clearance / CLEARANCE_MAX_BLOCKS)
    ) / jnp.maximum(labelled.sum() * CLEARANCE_RAYS, 1.0)
    return seen_loss + bearing_loss + 0.5 * distance_loss + 2.0 * clearance_loss


def train_perception_cnn(
    model: PerceptionCnn,
    batch: PerceptionBatch,
    *,
    steps: int,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 0,
) -> tuple[PerceptionParameters, list[float]]:
    """Adam on random frames."""
    parameters = model.initialize(seed)
    first = jax.tree.map(jnp.zeros_like, parameters)
    second = jax.tree.map(jnp.zeros_like, parameters)
    step_fn = jax.jit(jax.value_and_grad(partial(_loss, width=model.config.direction_width)))
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    for step in range(1, steps + 1):
        rows = np.sort(rng.integers(0, batch.frames, batch_size))
        part = batch.take(rows)
        loss, grads = step_fn(
            parameters,
            jnp.asarray(part.images),
            jnp.asarray(part.seen),
            jnp.asarray(part.direction),
            jnp.asarray(part.distance),
            jnp.asarray(part.clearance),
            jnp.asarray(part.clearance_mask),
        )
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, grads)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, grads)
        c1, c2 = 1 - 0.9**step, 1 - 0.999**step

        def update(
            p: jax.Array, m: jax.Array, v: jax.Array, c1: float = c1, c2: float = c2
        ) -> jax.Array:
            return p - learning_rate * (m / c1) / (jnp.sqrt(v / c2) + 1e-8)

        parameters = jax.tree.map(update, parameters, first, second)
        losses.append(float(loss))
    return parameters, losses


def perception_metrics(outputs: PerceptionOutputs, batch: PerceptionBatch) -> dict[str, float]:
    """Seen balanced accuracy (threshold 0.5); mean absolute bearing error (degrees) and
    distance error (blocks) on frames with the honey visible; clearance error (blocks)."""
    if outputs.seen_probability.shape[0] != batch.frames:
        raise ValueError("outputs and labels must have the same frames")
    guess = outputs.seen_probability >= 0.5
    truth = batch.seen.astype(np.bool_)
    rates = [
        float(np.mean(guess[truth == side] == side))
        for side in (True, False)
        if (truth == side).any()
    ]
    visible = truth
    true_bearing = np.degrees(np.arctan2(batch.direction[:, 1], batch.direction[:, 0]))
    error = np.abs((outputs.bearing_deg - true_bearing + 180.0) % 360.0 - 180.0)
    labelled = batch.clearance_mask.astype(np.bool_)
    return {
        "frames": float(batch.frames),
        "seen_balanced_accuracy": float(np.mean(rates)) if rates else float("nan"),
        "bearing_error_deg": float(error[visible].mean()) if visible.any() else float("nan"),
        "distance_error_blocks": float(
            np.abs(outputs.distance_blocks - batch.distance)[visible].mean()
        )
        if visible.any()
        else float("nan"),
        "clearance_error_blocks": float(
            np.abs(outputs.clearance_blocks - batch.clearance)[labelled].mean()
        )
        if labelled.any()
        else float("nan"),
    }


def perception_parameters_to_numpy(
    parameters: PerceptionParameters,
) -> dict[str, NDArray[np.generic]]:
    values: dict[str, NDArray[np.generic]] = {}
    for index, (weights, bias) in enumerate(
        zip(parameters.conv_weights, parameters.conv_biases, strict=True)
    ):
        values[f"conv{index}_weights"] = np.asarray(weights)
        values[f"conv{index}_bias"] = np.asarray(bias)
    for name in ("feature_weights", "feature_bias", "head_weights", "head_bias"):
        values[name] = np.asarray(getattr(parameters, name))
    return values


def perception_parameters_from_numpy(
    values: dict[str, NDArray[np.generic]],
) -> PerceptionParameters:
    layers = sum(1 for name in values if name.startswith("conv") and name.endswith("_weights"))
    return PerceptionParameters(
        tuple(jnp.asarray(values[f"conv{index}_weights"]) for index in range(layers)),
        tuple(jnp.asarray(values[f"conv{index}_bias"]) for index in range(layers)),
        jnp.asarray(values["feature_weights"]),
        jnp.asarray(values["feature_bias"]),
        jnp.asarray(values["head_weights"]),
        jnp.asarray(values["head_bias"]),
    )
