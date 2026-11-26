"""Activity calibration of a connectome model before training (ADR 0037).

Sum-to-one inputs and saturating gains made activity fall about 200-fold from the eye to the
steering outputs (fly-brain approach issue 7). Calibration multiplies the gains of every
input to a cell type by one factor per type, over a few passes on real inputs, so that each
type's mean |activity| reaches a target. It is the layer-sequential unit-variance
initialisation of deep networks (Mishkin and Matas, 2016), applied per cell type. The
connectome is unchanged: the same edges, counts and signs; only the type-pair gains, which
training sets anyway, start elsewhere.
"""

from collections.abc import Mapping
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.connectome.compiler import BrainParameters, CompiledBrain


def calibration_factors(
    measured: Mapping[str, float],
    *,
    target: float,
    exponent: float = 0.7,
    bounds: tuple[float, float] = (0.25, 4.0),
) -> dict[str, float]:
    """Per type, ``(target / measured) ** exponent`` within ``bounds`` (silent types get the
    upper bound). ``exponent`` below 1 damps the passes, since types feed one another."""
    low, high = bounds
    factors: dict[str, float] = {}
    for name, value in measured.items():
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
    return parameters._replace(
        edge_gain=jnp.asarray(brain.raw_edge_gain(gains), dtype=jnp.float32)  # pyright: ignore[reportUnknownMemberType]
    )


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
    return parameters._replace(type_bias=jnp.asarray(bias))  # pyright: ignore[reportUnknownMemberType]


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
    return parameters._replace(neuron_bias=jnp.asarray(bias))  # pyright: ignore[reportUnknownMemberType]
