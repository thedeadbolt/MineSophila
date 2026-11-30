# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownLambdaType=false
"""Post-model explanations (TP13, explainable AI): where each perception model looks.

**The perception CNN:**
- **Gradient saliency** (Simonyan, Vedaldi and Zisserman 2014): the derivative of the "honey
  seen" logit with respect to every input value of the fly-eye image.
- **Grad-CAM** (Selvaraju et al. 2017): the last convolution's activations, each channel
  weighted by the spatial mean of the logit's gradient with respect to it, summed, passed
  through ReLU and upsampled to the image.

**The connectome:** the derivative of its presence readout at one frame with respect to every
photoreceptor port value over the clip, back-propagated through the recurrent dynamics. The
input map is linear (each port is a weighted sum of receptor sources), so the gradient with
respect to each ommatidium and channel is the map's transpose applied to the port gradient
(``sites_from_ports``). It is then drawn on the same fly-eye raster as the CNN's input.

Both explain fixed, trained models; nothing here changes a result.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy import sparse  # pyright: ignore[reportMissingTypeStubs]

from fly_brain.connectome import BrainParameters
from fly_brain.models.connectome_clips import (
    ConnectomeClipModel,
    _apply_truncated,  # pyright: ignore[reportPrivateUsage]
)
from fly_brain.models.perception_cnn import (
    PerceptionParameters,
    conv_features,
    head_from_features,
    presence_logit,
)


def cnn_saliency(
    parameters: PerceptionParameters, images: NDArray[np.uint8]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per image: the gradient of the presence logit with respect to each input byte value
    (N, H, W, 3), and the Grad-CAM map upsampled to the image (N, H, W), non-negative."""
    values = jnp.asarray(images, jnp.float32)
    gradient = jax.grad(lambda x: jnp.sum(presence_logit(parameters, x)))(values)
    features = conv_features(parameters, values)
    feature_gradient = jax.grad(lambda f: jnp.sum(head_from_features(parameters, f)[:, 0]))(
        features
    )
    weights = jnp.mean(feature_gradient, axis=(1, 2))  # (N, channels)
    cam = np.asarray(jax.nn.relu(jnp.einsum("nhwc,nc->nhw", features, weights)), np.float32)
    rows, columns = values.shape[1:3]
    up_rows = -(-rows // cam.shape[1])
    up_columns = -(-columns // cam.shape[2])
    cam = np.repeat(np.repeat(cam, up_rows, axis=1), up_columns, axis=2)[:, :rows, :columns]
    return np.asarray(gradient, np.float32), cam


def sites_from_ports(
    port_gradient: NDArray[np.floating],
    target_indices: NDArray[np.integer],
    source_indices: NDArray[np.integer],
    weights: NDArray[np.floating],
    *,
    channels: int,
    source_width: int | None = None,
) -> NDArray[np.float64]:
    """The gradient with respect to each receptor source, (..., sites, channels), from the
    gradient with respect to each port (..., ports), through the linear input map
    port[t] = sum of weight x source[s] over the map's (t, s) assignments."""
    gradient = np.asarray(port_gradient, np.float64)
    width = source_width
    if width is None:
        width = -(-(int(np.max(source_indices)) + 1) // channels) * channels
    matrix = sparse.coo_matrix(
        (np.asarray(weights, np.float64), (np.asarray(target_indices), np.asarray(source_indices))),
        shape=(gradient.shape[-1], width),
    ).tocsr()
    flat = gradient.reshape(-1, gradient.shape[-1])
    sources = np.asarray((matrix.T @ flat.T).T)  # pyright: ignore[reportUnknownMemberType]
    return sources.reshape(*gradient.shape[:-1], width // channels, channels)


def connectome_input_gradient(
    model: ConnectomeClipModel,
    parameters: BrainParameters,
    port_values: NDArray[np.floating],
    frame: int,
) -> NDArray[np.float32]:
    """The derivative of the presence logit at ``frame`` with respect to every port value of
    the clip (T, ports), through the whole clip's dynamics (no truncation)."""
    values = jnp.asarray(port_values, jnp.float32)[None]
    mask = jnp.ones(values.shape[:2], bool)
    # A checkpoint loads as NumPy arrays; the dynamics index them with traced indices (per-type
    # parameters), which only JAX arrays accept, as ``jit`` arranges for normal evaluation.
    parameters = jax.tree.map(jnp.asarray, parameters)
    apply = partial(_apply_truncated, model=model, truncation_steps=values.shape[1])

    def logit(v: jax.Array) -> jax.Array:
        return apply(parameters, v, mask)[0, frame, 0]

    return np.asarray(jax.grad(logit)(values)[0], np.float32)


def on_target_share(saliency: NDArray[np.floating], near: NDArray[np.bool_]) -> float:
    """The share of a non-negative saliency map's mass within ``near`` (e.g. the cells within a
    few degrees of the honey); 0 for an empty map."""
    values = np.abs(np.asarray(saliency, np.float64))
    total = float(values.sum())
    return float(values[np.asarray(near, bool)].sum() / total) if total > 0 else 0.0


__all__ = [
    "cnn_saliency",
    "connectome_input_gradient",
    "on_target_share",
    "sites_from_ports",
]
