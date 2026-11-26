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
    return parameters._replace(edge_gain=np.asarray(brain.raw_edge_gain(gains), np.float32))
