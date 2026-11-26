# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Activity calibration of a connectome model before training (ADR 0037).

Sum-to-one inputs and saturating gains made activity fall about 200-fold from the eye to the
steering outputs (fly-brain approach issue 7). Calibration multiplies the gains of every
input to a cell type by one factor per type, over a few passes on real inputs, so that each
type's mean |activity| reaches a target. It is the layer-sequential unit-variance
initialisation of deep networks (Mishkin and Matas, 2016), applied per cell type. The
connectome is unchanged: the same edges, counts and signs; only the type-pair gains, which
training sets anyway, start elsewhere.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, eigs

from fly_brain.connectome.compiler import BrainParameters, BrainState, CompiledBrain


def calibration_factors(
    measured: Mapping[str, float],
    *,
    target: float,
    exponent: float = 0.7,
    bounds: tuple[float, float] = (0.25, 4.0),
    floor: float = 0.0,
) -> dict[str, float]:
    """Per type, ``(target / measured) ** exponent`` within ``bounds``. ``exponent`` below 1
    damps the passes, since types feed one another. Types measured at or below ``floor``
    keep a factor of 1: they get no effective input on these clips, and growing their gains
    only compounds over passes (to 455-fold on level 1), which made training diverge."""
    low, high = bounds
    factors: dict[str, float] = {}
    for name, value in measured.items():
        if value <= floor:
            factors[name] = 1.0
            continue
        ratio = high if value <= 0 else (target / value) ** exponent
        factors[name] = float(min(max(ratio, low), high))
    return factors


def scale_type_inputs(
    parameters: BrainParameters,
    brain: CompiledBrain,
    types: NDArray[np.str_],
    scales: Mapping[str, float],
    stage_of_type: Mapping[str, str] | None = None,
) -> BrainParameters:
    """Multiply the effective gain of every edge group into a type of ``scales`` by its
    factor. ``types`` is the cell type of each compiled neuron. Type-pair groups have one
    target type each.

    With ``stage_of_type``, only inputs from another stage are scaled: the recurrent edges
    within a stage (ring neurons onto ring neurons, the compass, the goal circuit) keep their
    gains, because scaling them tips attractor circuits between silent and saturated."""
    if brain.parameter_policy.edge_gain_mode != "cell_type_pair":
        raise ValueError("type input scales need cell-type-pair gains")
    gains = np.asarray(brain.effective_edge_gain(parameters), dtype=np.float64).copy()
    target_types = types[brain.target_indexes]
    feedforward = np.ones(target_types.size, dtype=np.bool_)
    if stage_of_type is not None:
        source_stage = np.array([stage_of_type.get(str(t), str(t)) for t in types])
        feedforward = source_stage[brain.source_indexes] != source_stage[brain.target_indexes]
    for name, factor in scales.items():
        groups = np.unique(brain.edge_group_indexes[(target_types == name) & feedforward])
        gains[groups] *= factor
    return parameters._replace(edge_gain=jnp.asarray(brain.raw_edge_gain(gains), dtype=jnp.float32))


def activity_spread(
    level: NDArray[np.floating],
    saturated: NDArray[np.floating],
    *,
    silent_below: float = 0.01,
    saturated_above: float = 0.5,
) -> dict[str, float]:
    """How a stage's activity is spread over its neurons, not only its mean. ``level`` is each
    neuron's mean |activity|; ``saturated`` the fraction of frames it spent near the release
    bound. A neuron is silent below ``silent_below`` and mostly saturated when more than
    ``saturated_above`` of its frames were."""
    values = np.asarray(level, dtype=np.float64)
    p10, median, p90 = np.percentile(values, [10, 50, 90])
    return {
        "p10": float(p10),
        "median": float(median),
        "p90": float(p90),
        "silent_fraction": float(np.mean(values < silent_below)),
        "mostly_saturated_fraction": float(np.mean(np.asarray(saturated) > saturated_above)),
    }


def type_moments(
    total: NDArray[np.floating],
    squares: NDArray[np.floating],
    frames: int,
    index_of: Mapping[str, NDArray[np.integer]],
) -> dict[str, tuple[float, float]]:
    """Per type, the mean of its neurons' mean states and the mean of their frame-to-frame
    standard deviations, from per-neuron sums and sums of squares over ``frames``. The spread,
    not the mean, is the part of the activity that can carry a signal."""
    mean = np.asarray(total, dtype=np.float64) / max(frames, 1)
    variance = np.maximum(np.asarray(squares, dtype=np.float64) / max(frames, 1) - mean**2, 0.0)
    std = np.sqrt(variance)
    return {
        name: (float(mean[index].mean()), float(std[index].mean()))
        for name, index in index_of.items()
    }


def shift_type_bias(
    parameters: BrainParameters,
    brain: CompiledBrain,
    types: NDArray[np.str_],
    shifts: Mapping[str, float],
) -> BrainParameters:
    """Add ``shifts`` to the resting potential (type bias) of the named cell types."""
    if brain.neuron_type_index is None or parameters.type_bias.shape[0] == 0:
        raise ValueError("resting-potential shifts need type_parameters")
    bias = np.asarray(parameters.type_bias, dtype=np.float32).copy()
    index = np.asarray(brain.neuron_type_index)
    for name, shift in shifts.items():
        chosen = np.unique(index[types == name])
        if chosen.size != 1:
            raise ValueError(f"cell type {name!r} matches no compiled type")
        bias[chosen[0]] += shift
    return parameters._replace(type_bias=jnp.asarray(bias))


def limit_saturation(
    factors: Mapping[str, float],
    saturated: Mapping[str, float],
    *,
    maximum: float = 0.05,
    shrink: float = 0.8,
) -> dict[str, float]:
    """Spread is grown only while a type stays out of saturation: a type that spent more than
    ``maximum`` of its frames on the flat top of its release gets at most ``shrink``."""
    return {
        name: min(factor, shrink) if saturated.get(name, 0.0) > maximum else factor
        for name, factor in factors.items()
    }


def centring_shifts(
    mean_state: NDArray[np.floating],
    centre: NDArray[np.floating],
    index_of: Mapping[str, NDArray[np.integer]],
    *,
    damping: float = 0.5,
) -> tuple[dict[str, float], NDArray[np.float64]]:
    """Shifts that move each neuron's mean state ``damping`` of the way to its ``centre``
    (its release threshold, or rest), split into a per-type part (for the trained resting
    potential) and each neuron's remainder (for the fixed neuron bias). Neurons of one type
    can sit far apart, for instance by the columns they sample, and a type-only shift leaves
    such neurons saturated."""
    offset = np.asarray(mean_state, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    neuron_shift = np.zeros(offset.size)
    type_shift: dict[str, float] = {}
    for name, index in index_of.items():
        part = -damping * offset[index]
        type_shift[name] = float(part.mean())
        neuron_shift[index] = part - part.mean()
    return type_shift, neuron_shift


def save_neuron_shift(
    path: Path, neuron_ids: NDArray[np.integer], shift: NDArray[np.floating]
) -> None:
    """Per-neuron resting shifts, keyed by neuron id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        format=np.asarray("fly-brain-neuron-rest-v1"),
        neuron_ids=np.asarray(neuron_ids, dtype=np.int64),
        shift=np.asarray(shift, dtype=np.float32),
    )


def load_neuron_shift(
    path: Path, brain: CompiledBrain, parameters: BrainParameters
) -> BrainParameters:
    """Add the saved per-neuron shifts to ``neuron_bias`` (neurons the file does not name, or
    that this brain lacks, are left alone)."""
    with np.load(path) as data:
        if str(data["format"]) != "fly-brain-neuron-rest-v1":
            raise ValueError(f"{path} is not a neuron-rest file")
        ids, shift = np.asarray(data["neuron_ids"]), np.asarray(data["shift"], dtype=np.float32)
    bias = np.asarray(parameters.neuron_bias, dtype=np.float32).copy()
    position = np.searchsorted(brain.neuron_ids, ids)
    position = np.minimum(position, brain.neuron_ids.size - 1)
    found = brain.neuron_ids[position] == ids
    bias[position[found]] += shift[found]
    return parameters._replace(neuron_bias=jnp.asarray(bias))


def cap_total_scale(
    factors: Mapping[str, float], totals: Mapping[str, float], *, maximum: float = 20.0
) -> dict[str, float]:
    """Factors trimmed so no type's accumulated input scale (``totals`` times the factor)
    leaves ``[1 / maximum, maximum]``."""
    capped: dict[str, float] = {}
    for name, factor in factors.items():
        total = totals.get(name, 1.0)
        capped[name] = float(min(max(factor, 1.0 / (maximum * total)), maximum / total))
    return capped


def leading_mode(
    brain: CompiledBrain,
    parameters: BrainParameters,
    state: BrainState,
    external_input: jax.Array,
    *,
    seed: int = 0,
) -> tuple[float, NDArray[np.float64]]:
    """The magnitude of the leading eigenvalue of one transition's Jacobian (state to state)
    at ``state``, and the real part of its mode (unit norm). The same estimator as
    ``radius_sensitivity``, so a stopping test and a gradient never disagree.

    Above 1 the linearised network is unstable: the forward pass stays bounded because
    release saturates, but backpropagation through hundreds of transitions multiplies by
    the radius at every step and overflows (Pascanu, Mikolov and Bengio, 2013)."""

    def product(direction: jax.Array) -> jax.Array:
        def transition(activity: jax.Array) -> jax.Array:
            return brain.step(
                parameters, state._replace(activity=activity), external_input
            ).activity

        return jax.jvp(transition, (state.activity,), (direction[None, :],))[1][0]

    values, vectors = eigenpairs(product, int(state.activity.shape[1]), count=6, seed=seed)
    value, vector = values[0], vectors[:, 0]
    mode = vector.real if np.linalg.norm(vector.real) > 0 else vector.imag
    return abs(value), mode / np.linalg.norm(mode)


def scale_type_pairs(
    parameters: BrainParameters,
    brain: CompiledBrain,
    types: NDArray[np.str_],
    scales: Mapping[str, float],
) -> BrainParameters:
    """Multiply the gains of ``SOURCE>TARGET`` cell-type pairs (pairs absent here are skipped)."""
    if not scales:
        return parameters
    gains = np.asarray(brain.effective_edge_gain(parameters), dtype=np.float64).copy()
    pairs = np.char.add(
        np.char.add(types[brain.source_indexes].astype(str), ">"),
        types[brain.target_indexes].astype(str),
    )
    for key, factor in scales.items():
        gains[np.unique(brain.edge_group_indexes[pairs == key])] *= factor
    return parameters._replace(edge_gain=jnp.asarray(brain.raw_edge_gain(gains), dtype=jnp.float32))


def eigenpairs(
    product: Callable[[jax.Array], jax.Array], size: int, *, count: int, seed: int
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """The ``count`` largest-magnitude eigenvalues of a linear map and their eigenvectors
    (columns, unit norm), largest first. Implicitly restarted Arnoldi (ARPACK, through
    ``scipy.sparse.linalg.eigs``) on large maps: it converges where subspace iteration
    stalls on clustered spectra. Small maps are solved exactly from their dense matrix."""
    apply = jax.jit(product)

    def matvec(vector: NDArray[np.float64]) -> NDArray[np.float64]:
        flat = np.asarray(vector, dtype=np.float32).reshape(size)
        return np.asarray(apply(jnp.asarray(flat)), dtype=np.float64)

    if size <= 64:
        dense = np.stack([matvec(column) for column in np.eye(size)], axis=1)
        values, vectors = np.linalg.eig(dense)
    else:
        operator = LinearOperator((size, size), matvec=matvec, dtype=np.float64)
        start = np.random.default_rng(seed).normal(size=size)
        values, vectors = eigs(
            operator, k=min(count, size - 2), which="LM", v0=start, tol=1e-6, maxiter=5000
        )
    order = np.argsort(-np.abs(values))[:count]
    chosen = np.asarray(vectors[:, order], dtype=np.complex128)
    return np.asarray(values[order], dtype=np.complex128), chosen / np.linalg.norm(chosen, axis=0)


def radius_sensitivity(
    brain: CompiledBrain,
    parameters: BrainParameters,
    state: BrainState,
    external_input: jax.Array,
    *,
    seed: int = 0,
) -> tuple[NDArray[np.float64], float]:
    """How the leading eigenvalue's magnitude of one transition's Jacobian moves with each
    edge-gain parameter, and that magnitude.

    First-order eigenvalue perturbation: with right and left eigenvectors ``v`` and ``u``
    (``J v = lambda v``, ``J^T u = lambda u``), ``d lambda = u^T dJ v / (u^T v)``. Both may be
    complex (an oscillating mode); the magnitude then moves by
    ``Re(conj(lambda) d lambda) / |lambda|``. All gains at once, by differentiating that
    scalar with ``u`` and ``v`` held fixed."""
    width = int(state.activity.shape[1])

    def jacobian_product(theta: BrainParameters, direction: jax.Array) -> jax.Array:
        def transition(activity: jax.Array) -> jax.Array:
            return brain.step(theta, state._replace(activity=activity), external_input).activity

        return jax.jvp(transition, (state.activity,), (direction[None, :],))[1][0]

    def transpose_product(direction: jax.Array) -> jax.Array:
        def transition(activity: jax.Array) -> jax.Array:
            return brain.step(
                parameters, state._replace(activity=activity), external_input
            ).activity

        _, pullback = jax.vjp(transition, state.activity)
        return pullback(direction[None, :])[0][0]

    values, rights = eigenpairs(partial(jacobian_product, parameters), width, count=6, seed=seed)
    value, right = complex(values[0]), rights[:, 0]
    left_values, lefts = eigenpairs(transpose_product, width, count=6, seed=seed + 1)
    # The left eigenvector of lambda: J^T u = lambda u (for a pair, the conjugate's partner).
    distance = np.abs(left_values - value)
    match = int(np.argmin(distance))
    if distance[match] > 1e-3 * max(abs(value), 1e-6):
        raise FloatingPointError(f"no left eigenvalue matches {value}: {left_values.tolist()}")
    left = lefts[:, match]
    overlap = complex(left @ right)
    if abs(overlap) < 1e-8:
        raise FloatingPointError("left and right leading eigenvectors are orthogonal")
    weight = np.conj(value) / (abs(value) * overlap)
    v_real = jnp.asarray(right.real, dtype=jnp.float32)
    v_imag = jnp.asarray(right.imag, dtype=jnp.float32)
    u_real = jnp.asarray(np.real(left), dtype=jnp.float32)
    u_imag = jnp.asarray(np.imag(left), dtype=jnp.float32)

    def magnitude_change(theta: BrainParameters) -> jax.Array:
        jv_real = jacobian_product(theta, v_real)
        jv_imag = jacobian_product(theta, v_imag)
        real = jnp.sum(u_real * jv_real) - jnp.sum(u_imag * jv_imag)
        imag = jnp.sum(u_real * jv_imag) + jnp.sum(u_imag * jv_real)
        return weight.real * real - weight.imag * imag

    gradient = jax.grad(magnitude_change)(parameters)
    return np.asarray(gradient.edge_gain, dtype=np.float64), abs(value)


def search_step(
    radius_at: Callable[[float], float],
    *,
    target: float,
    low: float = 0.9,
    iterations: int = 10,
) -> tuple[float, float]:
    """The fraction of a step at which the radius falls into ``[low * target, target]``,
    by bisection (the radius falls as the fraction grows). The full step is taken when it
    stays above the target, since the next round continues from there."""
    full = radius_at(1.0)
    if full >= low * target:
        return 1.0, full
    below, above = 0.0, 1.0  # radius above target at ``below``, under ``low`` at ``above``
    fraction, radius = 1.0, full
    for _ in range(iterations):
        fraction = 0.5 * (below + above)
        radius = radius_at(fraction)
        if radius > target:
            below = fraction
        elif radius < low * target:
            above = fraction
        else:
            break
    return fraction, radius


def stabilise_gains(
    brain: CompiledBrain,
    parameters: BrainParameters,
    operating_points: Sequence[tuple[BrainState, jax.Array]],
    frozen: NDArray[np.bool_],
    *,
    target: float = 0.98,
    rounds: int = 12,
    max_step: float = float(np.log(2.0)),
) -> tuple[BrainParameters, list[dict[str, float]]]:
    """Lower the gains that drive the leading eigenvalue of one transition's Jacobian until
    its magnitude is at most ``target`` at every operating point (state and input).

    Each round takes the worst operating point and makes a Newton step on the radius along
    its sensitivity (``radius_sensitivity``): only gains that raise the radius move, each by
    at most ``max_step`` in log gain. ``frozen`` marks gain parameters that stay (the fitted
    compass). Above 1, backpropagation through hundreds of transitions overflows."""
    log: list[dict[str, float]] = []
    for _ in range(rounds):
        radii = [
            leading_mode(brain, parameters, state, external)[0]
            for state, external in operating_points
        ]
        worst = int(np.argmax(radii))
        radius = radii[worst]
        log.append({"radius": radius})
        if radius <= target:
            break
        state, external = operating_points[worst]
        sensitivity, _ = radius_sensitivity(brain, parameters, state, external)
        direction = np.where(frozen | (sensitivity < 0), 0.0, sensitivity)
        squared = float(np.sum(direction**2))
        if squared == 0.0:
            break
        step = np.clip(-(radius - target) / squared * direction, -max_step, 0.0)
        start = parameters

        def stepped(
            fraction: float, start: BrainParameters = start, step: NDArray[np.float64] = step
        ) -> BrainParameters:
            change = jnp.asarray(fraction * step, dtype=jnp.float32)
            return start._replace(edge_gain=start.edge_gain + change)

        def worst_radius(fraction: float) -> float:
            candidate = stepped(fraction)
            return max(
                leading_mode(brain, candidate, point_state, point_input)[0]
                for point_state, point_input in operating_points
            )

        fraction, after = search_step(worst_radius, target=target)
        log[-1].update(
            {"changed_gains": float(np.count_nonzero(step)), "fraction": fraction, "after": after}
        )
        parameters = stepped(fraction)
    return parameters, log
