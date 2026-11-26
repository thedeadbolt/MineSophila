# pyright: reportUnknownArgumentType=false, reportUnknownLambdaType=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""A small U-Net that maps a downsampled panorama to a per-pixel honey heatmap.

This is the non-fly vision reference: no connectome, no fly eye, the camera's own pixels.
It answers "is honey visible, and where" by segmentation: every output pixel predicts the
share of it the honey covers (trained on the clip's visible-mask video), the frame's presence
is the heatmap's peak, and the honey's direction is the probability-weighted centre around the
peak, mapped to longitude and elevation by the panorama projection.

Dense per-pixel targets give a small, distant honey many supervised pixels instead of one
frame label, which is why segmentation suits this task better than a global classifier.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

Parameters = dict[str, jax.Array]


@dataclass(frozen=True)
class HeatmapConfig:
    """``widths``: channels at full, half and quarter resolution (two 3x3 convolutions each,
    the quarter level dilated for reach). ``positive_weight`` scales the loss on honey pixels,
    which are a tiny share of each frame."""

    widths: tuple[int, ...] = (16, 32, 64)
    steps: int = 3000
    batch_size: int = 32
    learning_rate: float = 2e-3
    weight_decay: float = 1e-5
    positive_weight: float = 20.0
    dice_weight: float = 1.0
    presence_weight: float = 1.0
    flip: bool = True
    brightness_jitter: float = 0.15
    seed: int = 0
    validation_interval: int = 250

    def __post_init__(self) -> None:
        if len(self.widths) != 3 or min(self.widths) < 1:
            raise ValueError("heatmap widths are three positive channel counts")
        if self.steps < 1 or self.batch_size < 1:
            raise ValueError("heatmap steps and batch size must be positive")


def _conv(
    x: jax.Array, kernel: jax.Array, bias: jax.Array, stride: int = 1, dilation: int = 1
) -> jax.Array:
    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        (stride, stride),
        "SAME",
        rhs_dilation=(dilation, dilation),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + bias


def _up(x: jax.Array) -> jax.Array:
    return jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)


#: (name, input channels from widths, output channels from widths, kernel size); -1 is RGB.
def _layers(widths: tuple[int, ...]) -> list[tuple[str, int, int, int]]:
    a, b, c = widths
    return [
        ("enc1a", 3, a, 3),
        ("enc1b", a, a, 3),
        ("down2", a, b, 3),
        ("enc2", b, b, 3),
        ("down3", b, c, 3),
        ("enc3a", c, c, 3),
        ("enc3b", c, c, 3),
        ("dec2", c + b, b, 3),
        ("dec1", b + a, a, 3),
        ("head", a, 1, 1),
    ]


class HeatmapModel:
    def __init__(self, config: HeatmapConfig) -> None:
        self.config = config

    def initialize(self, sample: NDArray[np.uint8], seed: int) -> Parameters:
        """He-initialised weights; input normalisation from ``sample``'s channel statistics."""
        key = jax.random.PRNGKey(seed)
        parameters: Parameters = {}
        for name, cin, cout, size in _layers(self.config.widths):
            key, sub = jax.random.split(key)
            scale = np.sqrt(2.0 / (size * size * cin))
            parameters[f"{name}.w"] = jax.random.normal(sub, (size, size, cin, cout)) * scale
            parameters[f"{name}.b"] = jnp.zeros((cout,))
        pixels = np.asarray(sample, np.float32).reshape(-1, 3) / 255.0
        parameters["mean"] = jnp.asarray(pixels.mean(0))
        parameters["scale"] = jnp.asarray(pixels.std(0) + 1e-3)
        return parameters

    def logits(
        self, parameters: Parameters, images: NDArray[np.uint8], batch_size: int = 64
    ) -> NDArray[np.float32]:
        out = [
            np.asarray(_forward(parameters, jnp.asarray(images[i : i + batch_size])))
            for i in range(0, len(images), batch_size)
        ]
        return np.concatenate(out) if out else np.zeros((0, *images.shape[1:3]), np.float32)


@jax.jit
def _forward(parameters: Parameters, images: jax.Array) -> jax.Array:
    """Logits ``[B, H, W]`` for uint8 images ``[B, H, W, 3]``."""
    height, width = images.shape[1], images.shape[2]
    x = (images.astype(jnp.float32) / 255.0 - parameters["mean"]) / parameters["scale"]
    pad_h, pad_w = (-height) % 4, (-width) % 4
    x = jnp.pad(x, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    p = parameters

    def layer(name: str, value: jax.Array, stride: int = 1, dilation: int = 1) -> jax.Array:
        return jax.nn.relu(_conv(value, p[f"{name}.w"], p[f"{name}.b"], stride, dilation))

    s1 = layer("enc1b", layer("enc1a", x))
    s2 = layer("enc2", layer("down2", s1, stride=2))
    s3 = layer("enc3b", layer("enc3a", layer("down3", s2, stride=2), dilation=2), dilation=4)
    d2 = layer("dec2", jnp.concatenate([_up(s3), s2], -1))
    d1 = layer("dec1", jnp.concatenate([_up(d2), s1], -1))
    logits = _conv(d1, p["head.w"], p["head.b"])[..., 0]
    return logits[:, :height, :width]


def _component(mask: NDArray[np.bool_], seed: tuple[int, int]) -> NDArray[np.bool_]:
    """The 4-connected part of ``mask`` that contains ``seed``."""
    part = np.zeros_like(mask)
    part[seed] = True
    while True:
        grown = part.copy()
        grown[1:] |= part[:-1]
        grown[:-1] |= part[1:]
        grown[:, 1:] |= part[:, :-1]
        grown[:, :-1] |= part[:, 1:]
        grown &= mask
        if (grown == part).all():
            return part
        part = grown


def decode_heatmap(
    logits: NDArray[np.float32], window: int = 2
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per frame: presence (sigmoid of the peak), and the probability-weighted centre of the
    blob around the peak, in continuous pixel coordinates (centres at +0.5).

    The blob is the 4-connected region of probability at least 0.5 that holds the peak, so a
    near honey covering many pixels is centred as a whole, wherever its peak falls; a weak
    peak (below 0.5) uses the ``2 window + 1`` square around it instead."""
    values = np.asarray(logits, np.float64)
    count, height, width = values.shape
    flat = values.reshape(count, -1)
    peak = flat.argmax(1)
    presence = 1.0 / (1.0 + np.exp(-flat[np.arange(count), peak]))
    py, px = np.divmod(peak, width)
    x = np.empty(count)
    y = np.empty(count)
    for i in range(count):
        probability = 1.0 / (1.0 + np.exp(-values[i]))
        if presence[i] >= 0.5:
            region = _component(probability >= 0.5, (int(py[i]), int(px[i])))
        else:
            region = np.zeros((height, width), bool)
            region[
                max(0, py[i] - window) : py[i] + window + 1,
                max(0, px[i] - window) : px[i] + window + 1,
            ] = True
        ys, xs = np.nonzero(region)
        weights = probability[ys, xs]
        total = weights.sum()
        x[i] = (weights * (xs + 0.5)).sum() / total
        y[i] = (weights * (ys + 0.5)).sum() / total
    return presence, x, y


@dataclass(frozen=True)
class HeatmapTrainingResult:
    parameters: Parameters
    losses: tuple[float, ...]
    validation: tuple[tuple[int, float], ...]
    best_step: int


def _loss(
    parameters: Parameters,
    images: jax.Array,
    masks: jax.Array,
    visible: jax.Array,
    config: HeatmapConfig,
) -> jax.Array:
    logits = _forward(parameters, images)
    target = masks.astype(jnp.float32) / 255.0
    bce = config.positive_weight * target * jax.nn.softplus(-logits) + (
        1.0 - target
    ) * jax.nn.softplus(logits)
    probability = jax.nn.sigmoid(logits)
    overlap = (probability * target).sum((1, 2))
    dice = 1.0 - (2.0 * overlap + 1.0) / (probability.sum((1, 2)) + target.sum((1, 2)) + 1.0)
    peak = logits.reshape(logits.shape[0], -1).max(1)
    label = visible.astype(jnp.float32)
    presence = label * jax.nn.softplus(-peak) + (1.0 - label) * jax.nn.softplus(peak)
    return bce.mean() + config.dice_weight * dice.mean() + config.presence_weight * presence.mean()


@partial(jax.jit, static_argnames=("config",))
def _step(
    parameters: Parameters,
    first: Parameters,
    second: Parameters,
    step: jax.Array,
    images: jax.Array,
    masks: jax.Array,
    visible: jax.Array,
    config: HeatmapConfig,
) -> tuple[Parameters, Parameters, Parameters, jax.Array]:
    trainable = {k: v for k, v in parameters.items() if k not in ("mean", "scale")}
    fixed = {k: parameters[k] for k in ("mean", "scale")}
    loss, grads = jax.value_and_grad(
        lambda t: _loss({**t, **fixed}, images, masks, visible, config)
    )(trainable)
    b1, b2 = 0.9, 0.999
    first = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, first, grads)
    second = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, second, grads)
    c1, c2 = 1 - b1 ** (step + 1), 1 - b2 ** (step + 1)
    lr = (
        config.learning_rate
        * jnp.minimum(1.0, (step + 1) / 100.0)
        * 0.5
        * (1 + jnp.cos(jnp.pi * step / config.steps))
    )
    trainable = jax.tree.map(
        lambda w, m, v: w - lr * ((m / c1) / (jnp.sqrt(v / c2) + 1e-8) + config.weight_decay * w),
        trainable,
        first,
        second,
    )
    return {**trainable, **fixed}, first, second, loss


def _augment(
    images: NDArray[np.uint8],
    masks: NDArray[np.uint8],
    random: np.random.Generator,
    config: HeatmapConfig,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    if config.flip:
        flip = random.random(len(images)) < 0.5
        images = np.where(flip[:, None, None, None], images[:, :, ::-1], images)
        masks = np.where(flip[:, None, None], masks[:, :, ::-1], masks)
    if config.brightness_jitter > 0:
        gain = 1.0 + random.uniform(
            -config.brightness_jitter, config.brightness_jitter, (len(images), 1, 1, 3)
        )
        images = np.clip(images.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return images, masks


def train_heatmap(
    model: HeatmapModel,
    images: NDArray[np.uint8],
    masks: NDArray[np.uint8],
    visible: NDArray[np.bool_],
    train_rows: NDArray[np.int64],
    validation_rows: NDArray[np.int64],
    log: Callable[[str], None] | None = None,
    validation_metric: Callable[[Parameters], float] | None = None,
) -> HeatmapTrainingResult:
    """Adam with warm-up and cosine decay; keeps the parameters with the best validation
    metric (lower is better; by default the validation loss) at each ``validation_interval``."""
    config = model.config
    random = np.random.default_rng(config.seed)
    sample = images[
        np.sort(random.choice(train_rows, size=min(256, len(train_rows)), replace=False))
    ]
    parameters = model.initialize(sample, config.seed)
    zeros = {k: jnp.zeros_like(v) for k, v in parameters.items() if k not in ("mean", "scale")}
    first, second = zeros, dict(zeros)

    def metric(current: Parameters) -> float:
        if validation_metric is not None:
            return validation_metric(current)
        rows = np.sort(validation_rows[: min(512, len(validation_rows))])
        values = [
            float(
                _loss(
                    current,
                    jnp.asarray(images[rows[i : i + 64]]),
                    jnp.asarray(masks[rows[i : i + 64]]),
                    jnp.asarray(visible[rows[i : i + 64]]),
                    config,
                )
            )
            for i in range(0, len(rows), 64)
        ]
        return float(np.mean(values))

    losses: list[float] = []
    history: list[tuple[int, float]] = []
    best: tuple[float, int, Parameters] = (float("inf"), 0, parameters)
    for step in range(config.steps):
        rows = np.sort(
            random.choice(
                train_rows, size=config.batch_size, replace=len(train_rows) < config.batch_size
            )
        )
        batch_images, batch_masks = _augment(
            np.asarray(images[rows]), np.asarray(masks[rows]), random, config
        )
        parameters, first, second, loss = _step(
            parameters,
            first,
            second,
            jnp.asarray(step),
            jnp.asarray(batch_images),
            jnp.asarray(batch_masks),
            jnp.asarray(visible[rows]),
            config,
        )
        losses.append(float(loss))
        last = step == config.steps - 1
        if len(validation_rows) and ((step + 1) % config.validation_interval == 0 or last):
            value = metric(parameters)
            history.append((step + 1, value))
            if value < best[0]:
                best = (value, step + 1, parameters)
            if log is not None:
                log(
                    f"step {step + 1}: train loss "
                    f"{np.mean(losses[-config.validation_interval :]):.4f}, validation {value:.4f}"
                )
    final = best[2] if len(validation_rows) else parameters
    return HeatmapTrainingResult(
        final, tuple(losses), tuple(history), best[1] if len(validation_rows) else config.steps
    )


def parameters_to_numpy(parameters: Parameters) -> dict[str, Any]:
    return {k: np.asarray(v) for k, v in parameters.items()}
