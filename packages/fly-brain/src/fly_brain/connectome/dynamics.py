"""Functional neuron dynamics with explicit recurrent state."""

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

ActivationName = Literal["relu", "tanh", "graded"]


@dataclass(frozen=True)
class LeakyRateDynamics:
    """Leaky neuron state with a policy-defined target and presynaptic release.

    ``relu`` and ``tanh`` are rate policies: state relaxes toward ``f(drive)`` and the state is
    itself the presynaptic signal. ``graded`` is a signed potential policy (ADR 0027): state
    relaxes toward the drive and may fall below rest. Targets receive release measured relative to
    tonic release at rest, ``0.5 * tanh(2 * state)``: bounded, unit slope at rest and signed, so
    hyperpolarisation reduces downstream drive and small signals pass at the edge gain.
    ``release_thresholds`` names cell types whose graded release sits behind a smooth threshold
    (ADR 0028), such as spiking neurons that must combine two inputs before they signal.
    """

    time_constant: float = 2.0
    activation: ActivationName = "tanh"
    release_thresholds: tuple[tuple[str, float], ...] = ()
    release_sharpness: float = 20.0
    # Treat the thresholds above as initial values of trainable parameters, one per cell type.
    learn_release_thresholds: bool = False
    # Cell types simulated as spiking: all-or-none release when the state crosses the type's
    # release threshold, then a reset to rest. Trained with a surrogate gradient.
    spiking_types: tuple[str, ...] = ()
    # ADR 0037: train one resting potential and one time constant per cell type.
    type_parameters: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_constant) or self.time_constant <= 0:
            raise ValueError("time_constant must be positive")
        if self.activation not in {"relu", "tanh", "graded"}:
            raise ValueError(f"unsupported dynamics activation {self.activation!r}")
        if not np.isfinite(self.release_sharpness) or self.release_sharpness <= 0:
            raise ValueError("release_sharpness must be positive")
        names = [name for name, _ in self.release_thresholds]
        if len(names) != len(set(names)):
            raise ValueError("release threshold cell types must be unique")
        missing = set(self.spiking_types) - {name for name, _ in self.release_thresholds}
        if missing:
            raise ValueError(f"spiking types need a release threshold: {sorted(missing)}")
        if self.learn_release_thresholds and not self.release_thresholds:
            raise ValueError("learn_release_thresholds needs release_thresholds to learn")
        if self.release_thresholds and self.activation != "graded":
            raise ValueError("release thresholds need graded dynamics")
        if not all(np.isfinite(value) for _, value in self.release_thresholds):
            raise ValueError("release thresholds must be finite")

    def transition(
        self,
        state: jax.Array,
        drive: jax.Array,
        dt: float,
        time_constant: jax.Array | None = None,
    ) -> jax.Array:
        """One step toward the target; ``time_constant`` (per neuron) overrides the shared one
        (it must exceed ``dt``, as per-type time constants do by construction)."""
        if time_constant is None and not 0 < dt <= self.time_constant:
            raise ValueError("dt must satisfy 0 < dt <= time_constant")
        if self.activation == "relu":
            target = jax.nn.relu(drive)
        elif self.activation == "tanh":
            target = jnp.tanh(drive)
        else:
            target = drive
        leak = dt / (self.time_constant if time_constant is None else time_constant)
        return state + leak * (target - state)

    def release(self, state: jax.Array) -> jax.Array:
        """Return the presynaptic signal that a neuron's state sends along its edges."""
        if self.activation == "graded":
            return 0.5 * jnp.tanh(2.0 * state)
        return state

    def spike(self, state: jax.Array, threshold: jax.Array) -> jax.Array:
        """All-or-none spike (0 or 1) forward; fast-sigmoid surrogate gradient backward."""
        distance = state - threshold
        sharpness = self.release_sharpness
        surrogate = 0.5 * (1.0 + sharpness * distance / (1.0 + jnp.abs(sharpness * distance)))
        hard = (distance > 0).astype(state.dtype)
        return surrogate + jax.lax.stop_gradient(hard - surrogate)

    def thresholded_release(self, state: jax.Array, threshold: jax.Array) -> jax.Array:
        """Graded release behind a smooth threshold (ADR 0028), zero at rest.

        ``0.5 * tanh(2 * softplus_k(state - threshold))`` minus its value at rest, where
        ``softplus_k(x) = softplus(k x) / k`` and ``k`` is ``release_sharpness``. Below threshold
        the neuron passes almost nothing; above it, release rises with unit slope to the bound.
        """
        sharpness = self.release_sharpness

        def soft(value: jax.Array) -> jax.Array:
            return jax.nn.softplus(sharpness * (value - threshold)) / sharpness

        rest = soft(jnp.zeros(state.shape, dtype=state.dtype))  # pyright: ignore[reportUnknownMemberType]
        return 0.5 * jnp.tanh(2.0 * soft(state)) - 0.5 * jnp.tanh(2.0 * rest)
