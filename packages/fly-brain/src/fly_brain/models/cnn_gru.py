# pyright: reportUnknownArgumentType=false, reportUnknownLambdaType=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""The CNN + GRU ceiling (audit 2): teacher imitation from the downscaled RGB panorama.

A small convolutional encoder (3x3, stride-2 layers, then a dense layer on the flattened map,
so where something is in the image survives) feeds a GRU, together with the chosen body senses,
and a linear readout gives the commands in teacher units. It is trained like the receptor GRU
(``models.temporal``): whole clips, truncated backpropagation, the same scaled Huber loss and
Adam. The encoder is rematerialised in the backward pass so 400-tick clips fit in memory.

It is a non-fly reference: it says how well the teacher can be imitated from pixels, which
bounds what a brain fed the same frames could reach.
"""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.models.temporal import (
    ActionPrediction,
    RecurrentParameters,
    RecurrentState,
    RecurrentTrainingConfig,
    _adam_update,  # pyright: ignore[reportPrivateUsage]
    _initialize_parameters,  # pyright: ignore[reportPrivateUsage]
    _run,  # pyright: ignore[reportPrivateUsage]
    scaled_action_loss,
)


@dataclass(frozen=True)
class CnnGruConfig:
    widths: tuple[int, ...] = (16, 32, 64, 64)  # one 3x3 stride-2 layer each
    feature_width: int = 64
    hidden_width: int = 64

    def __post_init__(self) -> None:
        if not self.widths or min(*self.widths, self.feature_width, self.hidden_width) < 1:
            raise ValueError("CNN + GRU widths must be positive")


class CnnGruParameters(NamedTuple):
    conv_weights: tuple[jax.Array, ...]
    conv_biases: tuple[jax.Array, ...]
    feature_weights: jax.Array
    feature_bias: jax.Array
    gru: RecurrentParameters


@dataclass(frozen=True)
class CnnGruTrainingResult:
    parameters: CnnGruParameters
    losses: tuple[float, ...]


@dataclass(frozen=True)
class PanoramaActionBatch:
    """Clips of panoramas with body senses and teacher commands, padded to (B, T).

    ``frames`` holds the images, ``(frames, h, w, 3)`` uint8 (a memory map is fine), and
    ``frame_rows`` (B, T) the frame of each step, -1 for padding."""

    frames: NDArray[np.uint8]
    frame_rows: NDArray[np.int64]
    context: NDArray[np.float32]  # (B, T, C)
    sequence_mask: NDArray[np.bool_]  # (B, T)
    action_mask: NDArray[np.bool_]  # (B, T)
    actions: NDArray[np.float32]  # (B, T, A)
    action_weights: NDArray[np.float32] | None = None  # (B, T), audit 8; None: all 1

    @classmethod
    def from_sequences(
        cls,
        images: NDArray[np.uint8],
        context: NDArray[np.float32],
        sequence_mask: NDArray[np.bool_],
        action_mask: NDArray[np.bool_],
        actions: NDArray[np.float32],
    ) -> "PanoramaActionBatch":
        clips, steps = images.shape[:2]
        rows = np.arange(clips * steps, dtype=np.int64).reshape(clips, steps)
        return cls(
            images.reshape(clips * steps, *images.shape[2:]),
            np.where(sequence_mask, rows, -1),
            context,
            sequence_mask,
            action_mask,
            actions,
        )

    @property
    def sequences(self) -> int:
        return self.frame_rows.shape[0]

    @property
    def image_shape(self) -> tuple[int, int]:
        return int(self.frames.shape[1]), int(self.frames.shape[2])

    def images(self, rows: NDArray[np.int64] | None = None) -> NDArray[np.uint8]:
        """(B, T, h, w, 3) images of the selected clips, black where padded."""
        index = self.frame_rows if rows is None else self.frame_rows[rows]
        images = np.array(self.frames[np.maximum(index, 0).ravel()]).reshape(
            *index.shape, *self.frames.shape[1:]
        )
        images[index < 0] = 0
        return images


def _encode(
    parameters: CnnGruParameters, images: jax.Array
) -> jax.Array:  # (N, h, w, 3) uint8 -> (N, F)
    values = images.astype(jnp.float32) / 255.0 - 0.5
    for weights, bias in zip(parameters.conv_weights, parameters.conv_biases, strict=True):
        values = jax.lax.conv_general_dilated(
            values, weights, (2, 2), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        values = jax.nn.relu(values + bias)
    flat = values.reshape(values.shape[0], -1)
    return jax.nn.relu(flat @ parameters.feature_weights + parameters.feature_bias)


def _features(
    parameters: CnnGruParameters, images: jax.Array, context: jax.Array
) -> jax.Array:  # (B, T, ...) -> (B, T, F + C)
    batch, steps = images.shape[:2]
    encoded = jax.checkpoint(_encode)(parameters, images.reshape(batch * steps, *images.shape[2:]))
    return jnp.concatenate([encoded.reshape(batch, steps, -1), context], axis=2)


@dataclass(frozen=True)
class CnnGruActionModel:
    image_shape: tuple[int, int]
    context_width: int
    action_scales: tuple[float, ...]
    config: CnnGruConfig = CnnGruConfig()

    @property
    def action_width(self) -> int:
        return len(self.action_scales)

    @property
    def flat_width(self) -> int:
        height, width = self.image_shape
        for _ in self.config.widths:
            height, width = -(-height // 2), -(-width // 2)
        return height * width * self.config.widths[-1]

    def initialize_state(self, batch_size: int) -> RecurrentState:
        return RecurrentState(jnp.zeros((batch_size, self.config.hidden_width), jnp.float32))

    def initialize(
        self, seed: int, context_mean: NDArray[np.float32], context_scale: NDArray[np.float32]
    ) -> CnnGruParameters:
        """Random weights; the body senses are standardised with the given statistics."""
        if context_mean.shape != (self.context_width,) or context_scale.shape != (
            self.context_width,
        ):
            raise ValueError("context statistics must match the context width")
        keys = jax.random.split(jax.random.key(seed), len(self.config.widths) + 1)
        weights: list[jax.Array] = []
        channels = 3
        for key, width in zip(keys[:-1], self.config.widths, strict=True):
            weights.append(
                jax.random.normal(key, (3, 3, channels, width)) * np.sqrt(2.0 / (9 * channels))
            )
            channels = width
        feature = self.config.feature_width
        mean = np.concatenate([np.zeros(feature, np.float32), context_mean]).astype(np.float32)
        scale = np.concatenate([np.ones(feature, np.float32), context_scale]).astype(np.float32)
        return CnnGruParameters(
            tuple(weights),
            tuple(jnp.zeros(width) for width in self.config.widths),
            jax.random.normal(keys[-1], (self.flat_width, feature))
            * np.sqrt(2.0 / self.flat_width),
            jnp.zeros(feature),
            _initialize_parameters(
                seed + 1, mean, scale, self.config.hidden_width, self.action_width
            ),
        )

    def step(
        self,
        parameters: CnnGruParameters,
        images: NDArray[np.uint8],
        context: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
        state: RecurrentState,
    ) -> tuple[NDArray[np.float32], RecurrentState]:
        """Raw outputs (B, T, A) in teacher units and the final state."""
        raw, final = _cnn_gru_run(
            parameters, state, jnp.asarray(images), jnp.asarray(context), jnp.asarray(time_mask)
        )
        scales = np.asarray(self.action_scales, np.float32)
        return np.asarray(jax.device_get(raw), np.float32) * scales, final

    def run(
        self,
        parameters: CnnGruParameters,
        images: NDArray[np.uint8],
        context: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
    ) -> ActionPrediction:
        if images.ndim != 5 or tuple(images.shape[2:4]) != self.image_shape:
            raise ValueError(f"images must have shape (B, T, {self.image_shape}, 3)")
        values, _ = self.step(
            parameters, images, context, time_mask, self.initialize_state(images.shape[0])
        )
        return ActionPrediction(values, np.asarray(time_mask, np.bool_))


@jax.jit
def _cnn_gru_run(
    parameters: CnnGruParameters,
    state: RecurrentState,
    images: jax.Array,
    context: jax.Array,
    time_mask: jax.Array,
) -> tuple[jax.Array, RecurrentState]:
    return _run(parameters.gru, state, _features(parameters, images, context), time_mask)


def _loss(
    parameters: CnnGruParameters,
    images: jax.Array,
    context: jax.Array,
    sequence_mask: jax.Array,
    action_mask: jax.Array,
    actions: jax.Array,
    action_weights: jax.Array,
    *,
    model: CnnGruActionModel,
    truncation_steps: int,
) -> jax.Array:
    state = model.initialize_state(images.shape[0])
    parts: list[jax.Array] = []
    for start in range(0, images.shape[1], truncation_steps):
        stop = min(start + truncation_steps, images.shape[1])
        features = _features(parameters, images[:, start:stop], context[:, start:stop])
        raw, state = _run(parameters.gru, state, features, sequence_mask[:, start:stop])
        parts.append(raw)
        state = jax.tree.map(jax.lax.stop_gradient, state)
    raw = jnp.concatenate(parts, axis=1)
    return scaled_action_loss(raw, action_mask, actions, model.action_scales, action_weights)


def train_cnn_gru_actions(
    model: CnnGruActionModel,
    batch: PanoramaActionBatch,
    config: RecurrentTrainingConfig,
) -> "CnnGruTrainingResult":
    """Adam on random clips, as ``train_recurrent_actions`` (the normalisation statistics stay
    fixed: ``_run`` stops their gradients)."""
    if batch.image_shape != model.image_shape or batch.context.shape[2] != model.context_width:
        raise ValueError("model dimensions do not match the panorama batch")
    valid = batch.context[batch.sequence_mask]
    mean = valid.mean(axis=0, dtype=np.float64).astype(np.float32)
    deviation = valid.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(deviation > 1e-6, deviation, 1.0).astype(np.float32)
    parameters = model.initialize(config.seed, mean, scale)
    first = jax.tree.map(jnp.zeros_like, parameters)
    second = jax.tree.map(jnp.zeros_like, parameters)
    rng = np.random.default_rng(config.seed)
    loss_and_grad = jax.jit(
        jax.value_and_grad(partial(_loss, model=model, truncation_steps=config.truncation_steps))
    )
    losses: list[float] = []
    for step in range(1, config.steps + 1):
        rows = rng.integers(0, batch.sequences, size=config.batch_size)
        loss, gradients = loss_and_grad(
            parameters,
            jnp.asarray(batch.images(rows)),
            jnp.asarray(batch.context[rows]),
            jnp.asarray(batch.sequence_mask[rows]),
            jnp.asarray(batch.action_mask[rows]),
            jnp.asarray(batch.actions[rows]),
            jnp.asarray(
                np.ones(batch.action_mask[rows].shape, np.float32)
                if batch.action_weights is None
                else batch.action_weights[rows]
            ),
        )
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, gradients)
        second = jax.tree.map(lambda m, g: 0.999 * m + 0.001 * jnp.square(g), second, gradients)
        parameters = jax.tree.map(
            partial(
                _adam_update,
                learning_rate=config.learning_rate,
                first_correction=1.0 - 0.9**step,
                second_correction=1.0 - 0.999**step,
            ),
            parameters,
            first,
            second,
        )
        losses.append(float(loss))
    return CnnGruTrainingResult(parameters, tuple(losses))


def cnn_gru_parameters_to_numpy(parameters: CnnGruParameters) -> dict[str, NDArray[np.float32]]:
    """Flat arrays for ``save_checkpoint``; ``cnn_gru_parameters_from_numpy`` reverses it."""
    values: dict[str, NDArray[np.float32]] = {}
    for index, (weights, bias) in enumerate(
        zip(parameters.conv_weights, parameters.conv_biases, strict=True)
    ):
        values[f"conv{index}_weights"] = np.asarray(weights)
        values[f"conv{index}_bias"] = np.asarray(bias)
    values["feature_weights"] = np.asarray(parameters.feature_weights)
    values["feature_bias"] = np.asarray(parameters.feature_bias)
    for name, value in parameters.gru._asdict().items():
        values[f"gru_{name}"] = np.asarray(value)
    return values


def cnn_gru_parameters_from_numpy(values: dict[str, NDArray[np.float32]]) -> CnnGruParameters:
    layers = sum(1 for name in values if name.startswith("conv") and name.endswith("_weights"))
    return CnnGruParameters(
        tuple(jnp.asarray(values[f"conv{index}_weights"]) for index in range(layers)),
        tuple(jnp.asarray(values[f"conv{index}_bias"]) for index in range(layers)),
        jnp.asarray(values["feature_weights"]),
        jnp.asarray(values["feature_bias"]),
        RecurrentParameters(
            **{name: jnp.asarray(values[f"gru_{name}"]) for name in RecurrentParameters._fields}
        ),
    )
