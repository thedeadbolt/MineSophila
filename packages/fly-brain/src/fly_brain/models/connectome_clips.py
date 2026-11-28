"""Connectome localisation trained on clips, with state carried across frames (Slice 9g).

Each frame holds its port values for ``transitions_per_frame`` brain transitions; the state
then carries into the next frame, so recurrent circuits such as the central-complex compass
can hold information through occlusion. Training uses truncated backpropagation through time
and the same balanced localisation loss and evaluator as the recurrent (GRU) control.
"""

# pyright: reportUnknownArgumentType=false, reportUnknownLambdaType=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.connectome import BrainParameters, BrainState, CompiledBrain
from fly_brain.contracts._arrays import readonly
from fly_brain.models.connectome import _adamw_update, readout_scale  # pyright: ignore[reportPrivateUsage]
from fly_brain.models.temporal import (
    TemporalBatch,
    TemporalPrediction,
    temporal_localisation_loss,
)


@dataclass(frozen=True)
class ConnectomeClipTrainingConfig:
    steps: int = 2_000
    batch_size: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    # Global gradient-norm clip (None: off, as before ADR 0037). A batch whose gradient is
    # not finite is skipped either way.
    gradient_clip: float | None = None
    truncation_steps: int = 16
    seed: int = 0
    # Audit 7: the presence and bearing readout loss, weighted (0 turns it off), and its
    # targets: "teacher_belief" asks only for what the teacher knew (presence = it knows where
    # honey is; bearing only then), "truth" for the scene's truth on every frame, "visible"
    # (endgame E3) for the honey in view at 2.5 degrees or more, the standard in-view rule.
    localisation_weight: float = 1.0
    localisation_targets: str = "teacher_belief"

    def __post_init__(self) -> None:
        if self.steps < 1 or self.batch_size < 1:
            raise ValueError("clip training steps and batch size must be positive")
        if not np.isfinite(self.localisation_weight) or self.localisation_weight < 0:
            raise ValueError("localisation_weight must be non-negative")
        if self.localisation_targets not in {"teacher_belief", "truth", "visible"}:
            raise ValueError("localisation_targets must be 'teacher_belief', 'truth' or 'visible'")
        if self.truncation_steps < 1:
            raise ValueError("truncation_steps must be positive")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")


@dataclass(frozen=True)
class LocalisationTargets:
    """Presence targets (B, T) and the frames (B, T) the localisation loss scores (audit 7)."""

    presence: NDArray[np.float32]
    mask: NDArray[np.bool_]


@dataclass(frozen=True)
class ConnectomeClipTrainingResult:
    parameters: BrainParameters
    losses: tuple[float, ...]


class GoalAuxiliary(NamedTuple):
    """Training-only target for the fan-shaped-body goal (ADR 0032).

    On frames with honey present, the goal population's phase should equal the heading bump's
    phase plus ``bump_gain`` times the honey's egocentric bearing (constant for still honey, so
    it holds through occlusion). It is a target, never an input; the heading phase is treated
    as fixed so the term trains the goal store, not the compass.
    """

    heading_indexes: NDArray[np.integer]
    heading_angles: NDArray[np.floating]
    goal_indexes: NDArray[np.integer]
    goal_angles: NDArray[np.floating]
    bump_gain: float
    weight: float


class ClipProbe(NamedTuple):
    activity: NDArray[np.float32]  # (B, T, chosen neurons)
    readout: NDArray[np.float32]  # (B, T, 4) raw localisation output
    fast: NDArray[np.float32]  # (B, T, plastic edges)


class ActionHead(NamedTuple):
    """Teacher-command imitation read from the release of action neurons (Slice 9).

    ``indexes`` are compiled neuron indexes (steering outputs and descending neurons);
    ``columns`` pick teacher-action columns (forward, strafe, turn_rate, pitch_rate, jump,
    delay_ticks); each is predicted in units of its ``scale``. A linear map from descending
    release to commands stands in for the ventral nerve cord's motor circuits.
    """

    indexes: NDArray[np.integer]
    columns: tuple[int, ...]
    scales: tuple[float, ...]
    weight: float


class ActionTargets(NamedTuple):
    """Teacher commands (B, T, all action columns), the frames that carry one (B, T), and
    optional per-frame imitation weights (B, T)."""

    actions: NDArray[np.float32]
    mask: NDArray[np.bool_]
    weights: NDArray[np.float32] | None = None


CLEARANCE_OUTPUTS = 18  # 9 wall then 9 drop rays (ADR 0034)


class ClearanceHead(NamedTuple):
    """Clearance nearness read from the release of collision and descending neurons (ADR 0034).

    An auxiliary target: predicting how near walls and drops are along nine rays shapes the
    collision pathway to carry obstacles, as free-space targets do in camera-only driving.
    """

    indexes: NDArray[np.integer]
    weight: float


class ClearanceTargets(NamedTuple):
    """Ray nearness (B, T, 18), 1 at a wall or drop and 0 at 6 blocks, and its mask (B, T)."""

    nearness: NDArray[np.float32]
    mask: NDArray[np.bool_]


@dataclass(frozen=True)
class ConnectomeClipModel:
    """Run a compiled brain over clips and read localisation from its readout neurons."""

    brain: CompiledBrain
    transitions_per_frame: int = 2
    readout_mean: NDArray[np.float32] | None = None
    readout_scale: NDArray[np.float32] | None = None
    # "release": the readout sees presynaptic release (thresholded where gated), as downstream
    # neurons do, instead of the readout neurons' linear state (ADR 0032).
    readout_signal: Literal["state", "release"] = "state"
    goal_auxiliary: GoalAuxiliary | None = None
    action_head: ActionHead | None = None
    # z-scoring of the action neurons' release, measured like the readout's; folded into the
    # action weights after training. Descending release varies by only about 1e-4.
    action_mean: NDArray[np.float32] | None = None
    action_scale: NDArray[np.float32] | None = None
    clearance_head: ClearanceHead | None = None
    clearance_mean: NDArray[np.float32] | None = None
    clearance_scale: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        if self.clearance_head is not None:
            indexes = np.asarray(self.clearance_head.indexes)
            if (
                indexes.ndim != 1
                or indexes.size == 0
                or np.any((indexes < 0) | (indexes >= self.brain.neuron_ids.size))
            ):
                raise ValueError("clearance head indexes must name compiled neurons")
            if not np.isfinite(self.clearance_head.weight) or self.clearance_head.weight < 0:
                raise ValueError("clearance loss weight must be non-negative")
        if self.action_head is not None:
            head = self.action_head
            indexes = np.asarray(head.indexes)
            if (
                indexes.ndim != 1
                or indexes.size == 0
                or np.any((indexes < 0) | (indexes >= self.brain.neuron_ids.size))
            ):
                raise ValueError("action head indexes must name compiled neurons")
            if not head.columns or len(head.columns) != len(head.scales):
                raise ValueError("action head needs one scale per action column")
            if not all(np.isfinite(scale) and scale > 0 for scale in head.scales):
                raise ValueError("action scales must be positive")
            if not np.isfinite(head.weight) or head.weight < 0:
                raise ValueError("action loss weight must be non-negative")
        if self.readout_signal not in {"state", "release"}:
            raise ValueError(f"unsupported readout_signal {self.readout_signal!r}")
        if self.brain.output_width != 4:
            raise ValueError("localisation output head must have width four")
        if self.transitions_per_frame < 1:
            raise ValueError("transitions_per_frame must be positive")
        if (self.readout_mean is None) != (self.readout_scale is None):
            raise ValueError("readout mean and scale must be set together")
        if self.readout_mean is not None and self.readout_scale is not None:
            shape = (self.brain.readout_indexes.size,)
            mean = np.asarray(self.readout_mean, dtype=np.float32)
            scale = np.asarray(self.readout_scale, dtype=np.float32)
            if mean.shape != shape or scale.shape != shape or not np.all(scale > 0):
                raise ValueError("readout statistics must match the readout neurons")
            object.__setattr__(self, "readout_mean", readonly(mean))
            object.__setattr__(self, "readout_scale", readonly(scale))

    def initialize(self, seed: int = 0) -> BrainParameters:
        parameters = self.with_action_parameters(self.brain.initialize_parameters(seed), seed)
        return self.with_clearance_parameters(parameters, seed)

    def with_clearance_parameters(
        self,
        parameters: BrainParameters,
        seed: int = 0,
        targets: ClearanceTargets | None = None,
    ) -> BrainParameters:
        """Add fresh clearance weights unless ``parameters`` already has matching ones; with
        ``targets``, a fresh (all-zero) bias starts at the mean labelled nearness."""
        head = self.clearance_head
        if head is None:
            return parameters
        shape = (np.asarray(head.indexes).size, CLEARANCE_OUTPUTS)
        if tuple(parameters.clearance_weights.shape) != shape:
            key = jax.random.PRNGKey(seed + 104729)
            weights = jax.random.normal(key, shape, dtype=jnp.float32) * 0.1 / np.sqrt(shape[0])
            parameters = parameters._replace(
                clearance_weights=weights,
                clearance_bias=jnp.zeros(CLEARANCE_OUTPUTS, dtype=jnp.float32),
            )
        fresh = not np.any(np.asarray(parameters.clearance_bias))
        if targets is not None and fresh and np.asarray(targets.mask).any():
            labelled = np.asarray(targets.nearness)[np.asarray(targets.mask)]
            bias = labelled.mean(axis=0).astype(np.float32)
            parameters = parameters._replace(clearance_bias=jnp.asarray(bias))
        return parameters

    def predict_clearance(
        self,
        parameters: BrainParameters,
        port_values: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
        *,
        chunk: int | None = 16,
    ) -> NDArray[np.float32]:
        """Predicted ray nearness (B, T, 18)."""
        if self.clearance_head is None:
            raise ValueError("this model has no clearance head")
        values, mask = self._check(port_values, time_mask)
        apply = jax.jit(partial(_apply_all, model=self, truncation_steps=values.shape[1]))
        return _in_chunks(
            lambda v, m: apply(parameters, v, m)["clearance"], values, mask, chunk
        ).astype(np.float32)

    def with_action_parameters(
        self, parameters: BrainParameters, seed: int = 0, targets: ActionTargets | None = None
    ) -> BrainParameters:
        """Add fresh action-head weights unless ``parameters`` already has matching ones.

        With ``targets``, a fresh (all-zero) bias starts at the mean labelled command, in scaled
        units.
        """
        head = self.action_head
        if head is None:
            return parameters
        shape = (np.asarray(head.indexes).size, len(head.columns))
        if tuple(parameters.action_weights.shape) != shape:
            key = jax.random.PRNGKey(seed + 7919)
            weights = jax.random.normal(key, shape, dtype=jnp.float32) * 0.1 / np.sqrt(shape[0])
            parameters = parameters._replace(
                action_weights=weights, action_bias=jnp.zeros(shape[1], dtype=jnp.float32)
            )
        fresh = not np.any(np.asarray(parameters.action_bias))
        if targets is not None and fresh and np.asarray(targets.mask).any():
            labelled = np.asarray(targets.actions)[np.asarray(targets.mask)][:, list(head.columns)]
            bias = (labelled.mean(axis=0) / np.asarray(head.scales)).astype(np.float32)
            parameters = parameters._replace(action_bias=jnp.asarray(bias))
        return parameters

    def without_normalization(self) -> "ConnectomeClipModel":
        """The plain model to use with ``fold_readout_normalization``'s parameters."""
        return replace(
            self,
            readout_mean=None,
            readout_scale=None,
            action_mean=None,
            action_scale=None,
            clearance_mean=None,
            clearance_scale=None,
        )

    def predict_actions(
        self,
        parameters: BrainParameters,
        port_values: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
        *,
        chunk: int | None = 16,
    ) -> NDArray[np.float32]:
        """Predicted teacher commands (B, T, action columns), in teacher units."""
        if self.action_head is None:
            raise ValueError("this model has no action head")
        values, mask = self._check(port_values, time_mask)
        apply = jax.jit(partial(_apply_outputs, model=self, truncation_steps=values.shape[1]))
        actions = _in_chunks(lambda v, m: apply(parameters, v, m)[2], values, mask, chunk)
        scales = np.asarray(self.action_head.scales, dtype=np.float32)
        return (actions * scales).astype(np.float32)

    def run(
        self,
        parameters: BrainParameters,
        port_values: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
        *,
        truncation_steps: int | None = None,
        chunk: int | None = 16,
    ) -> TemporalPrediction:
        """Predictions for every clip, ``chunk`` clips at a time (None: all at once). A whole
        evaluation split at once runs a 73k-neuron model out of GPU memory."""
        values, mask = self._check(port_values, time_mask)
        apply = jax.jit(
            partial(
                _apply_truncated, model=self, truncation_steps=truncation_steps or values.shape[1]
            )
        )
        raw = _in_chunks(lambda v, m: apply(parameters, v, m), values, mask, chunk)
        return _prediction(raw, mask)

    def activity(
        self,
        parameters: BrainParameters,
        port_values: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
        neuron_indexes: NDArray[np.integer],
    ) -> NDArray[np.float32]:
        """State of ``neuron_indexes`` after each frame, shape (B, T, len(neuron_indexes))."""
        values, mask = self._check(port_values, time_mask)
        indexes = np.asarray(neuron_indexes, dtype=np.int32)
        if indexes.ndim != 1 or np.any((indexes < 0) | (indexes >= self.brain.neuron_ids.size)):
            raise ValueError("neuron indexes must name compiled neurons")
        collect = jax.jit(partial(_neuron_activity, model=self, indexes=indexes))
        return np.asarray(
            jax.device_get(collect(parameters, jnp.asarray(values), jnp.asarray(mask))),
            dtype=np.float32,
        )

    def probe(
        self,
        parameters: BrainParameters,
        port_values: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
        neuron_indexes: NDArray[np.integer],
        *,
        erase_fast: NDArray[np.bool_] | None = None,
        permute_fast: NDArray[np.bool_] | None = None,
        permutation: NDArray[np.integer] | None = None,
    ) -> ClipProbe:
        """Run clips with interventions on plastic weights, before the flagged (B, T) frames.

        ``erase_fast`` zeroes the fast weights; ``permute_fast`` reorders them by
        ``permutation`` (new edge e takes old edge ``permutation[e]``).
        """
        values, mask = self._check(port_values, time_mask)
        indexes = np.asarray(neuron_indexes, dtype=np.int32)
        flags = np.zeros(mask.shape, dtype=np.bool_)
        erase = flags if erase_fast is None else np.asarray(erase_fast, dtype=np.bool_)
        permute = flags if permute_fast is None else np.asarray(permute_fast, dtype=np.bool_)
        plastic = (
            0 if self.brain.plastic_edge_indexes is None else self.brain.plastic_edge_indexes.size
        )
        order = np.arange(plastic) if permutation is None else np.asarray(permutation)
        if order.shape != (plastic,):
            raise ValueError("permutation must reorder every plastic edge")
        collect = jax.jit(partial(_probe_frames, model=self, indexes=indexes))
        activity, readout, fast = jax.device_get(
            collect(
                parameters,
                jnp.asarray(values),
                jnp.asarray(mask),
                jnp.asarray(erase),
                jnp.asarray(permute),
                jnp.asarray(order, dtype=jnp.int32),
            )
        )
        return ClipProbe(
            np.asarray(activity, np.float32),
            np.asarray(readout, np.float32),
            np.asarray(fast, np.float32),
        )

    def fast_weights(
        self,
        parameters: BrainParameters,
        port_values: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
    ) -> NDArray[np.float32]:
        """Plastic synapses' fast weights after each frame, shape (B, T, plastic edges)."""
        values, mask = self._check(port_values, time_mask)
        collect = jax.jit(partial(_fast_weights, model=self))
        return np.asarray(
            jax.device_get(collect(parameters, jnp.asarray(values), jnp.asarray(mask))),
            dtype=np.float32,
        )

    def with_readout_normalization(
        self,
        parameters: BrainParameters,
        port_values: NDArray[np.float32],
        time_mask: NDArray[np.bool_],
    ) -> "ConnectomeClipModel":
        """Measure readout activity over clips under ``parameters`` and z-score it from now on."""
        values, mask = self._check(port_values, time_mask)
        plain = self.without_normalization()
        collect = jax.jit(partial(_readout_activity, model=plain))
        activity = np.asarray(
            jax.device_get(collect(parameters, jnp.asarray(values), jnp.asarray(mask)))
        )[mask].astype(np.float64)
        action_mean = action_scale = clearance_mean = clearance_scale = None
        if self.action_head is not None or self.clearance_head is not None:
            apply = jax.jit(
                partial(
                    _apply_all,
                    model=plain,
                    truncation_steps=values.shape[1],
                    raw_actions=True,
                )
            )
            outputs = apply(
                plain.with_clearance_parameters(plain.with_action_parameters(parameters)),
                jnp.asarray(values),
                jnp.asarray(mask),
            )
            if self.action_head is not None:
                release = np.asarray(jax.device_get(outputs["actions"]))[mask].astype(np.float64)
                action_mean = release.mean(axis=0).astype(np.float32)
                action_scale = readout_scale(release.std(axis=0))
            if self.clearance_head is not None:
                release = np.asarray(jax.device_get(outputs["clearance"]))[mask]
                release = release.astype(np.float64)
                clearance_mean = release.mean(axis=0).astype(np.float32)
                clearance_scale = readout_scale(release.std(axis=0))
        return replace(
            self,
            readout_mean=activity.mean(axis=0).astype(np.float32),
            readout_scale=readout_scale(activity.std(axis=0)),
            action_mean=action_mean,
            action_scale=action_scale,
            clearance_mean=clearance_mean,
            clearance_scale=clearance_scale,
        )

    def fold_readout_normalization(self, parameters: BrainParameters) -> BrainParameters:
        return _effective_parameters(parameters, self)

    def _check(
        self, port_values: NDArray[np.float32], time_mask: NDArray[np.bool_]
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        values = np.asarray(port_values, dtype=np.float32)
        mask = np.asarray(time_mask, dtype=np.bool_)
        if values.ndim != 3 or values.shape[2] != self.brain.input_width:
            raise ValueError("clip port values must have shape (B, T, brain.input_width)")
        if mask.shape != values.shape[:2]:
            raise ValueError("clip time mask must match (B, T)")
        return values, mask


def train_connectome_clips(
    model: ConnectomeClipModel,
    batch: TemporalBatch,
    config: ConnectomeClipTrainingConfig,
    initial: BrainParameters | None = None,
    *,
    progress: Callable[[int, float], None] | None = None,
    progress_interval: int = 50,
    actions: ActionTargets | None = None,
    clearance: ClearanceTargets | None = None,
    localisation: LocalisationTargets | None = None,
    frozen: BrainParameters | None = None,
    monitor: Callable[[int, BrainParameters], None] | None = None,
    first_step: int = 1,
) -> ConnectomeClipTrainingResult:
    """Train with truncated backpropagation through time on randomly drawn clips.

    ``frozen`` (from ``freeze_mask``) marks parameter entries kept at their starting value.
    ``monitor`` is called with the step and the parameters at every progress step.
    ``first_step`` resumes a run (from ``load_partial``) at that step.

    ``progress`` receives the step and the mean loss of the last ``progress_interval`` steps.
    ``actions`` (rows matching ``batch``) adds the action head's imitation loss.
    """
    if batch.input_width != model.brain.input_width:
        raise ValueError("clip batch width does not match the compiled brain")
    if localisation is not None and localisation.mask.shape != batch.time_mask.shape:
        raise ValueError("localisation targets must match the clip batch (B, T)")
    trains_goal = model.goal_auxiliary is not None and model.goal_auxiliary.weight != 0.0
    if (
        config.localisation_weight == 0.0
        and actions is None
        and clearance is None
        and not trains_goal
    ):
        raise ValueError("localisation_weight 0 with no other target leaves nothing to train")
    presence = batch.presence if localisation is None else localisation.presence
    if actions is not None:
        if model.action_head is None:
            raise ValueError("action targets need a model with an action head")
        if actions.mask.shape != batch.time_mask.shape or actions.actions.shape[:2] != (
            batch.time_mask.shape
        ):
            raise ValueError("action targets must match the clip batch (B, T)")
    parameters = initial if initial is not None else model.initialize(config.seed)
    if clearance is not None:
        if model.clearance_head is None:
            raise ValueError("clearance targets need a model with a clearance head")
        if clearance.mask.shape != batch.time_mask.shape:
            raise ValueError("clearance targets must match the clip batch (B, T)")
    parameters = model.with_action_parameters(parameters, config.seed, actions)
    parameters = model.with_clearance_parameters(parameters, config.seed, clearance)
    first_moment = jax.tree.map(jnp.zeros_like, parameters)
    second_moment = jax.tree.map(jnp.zeros_like, parameters)
    frozen_mask = None
    if frozen is not None:
        # Readout and action entries added above have no mask yet: they train.
        frozen_mask = BrainParameters(
            **{
                name: (
                    mask
                    if np.asarray(mask).shape == np.asarray(getattr(parameters, name)).shape
                    else jnp.zeros(np.asarray(getattr(parameters, name)).shape, dtype=jnp.bool_)
                )
                for name, mask in frozen._asdict().items()
            }
        )
    rng = np.random.default_rng(config.seed)
    lengths = batch.time_mask.sum(axis=1)
    loss_and_grad = jax.jit(
        jax.value_and_grad(
            partial(
                _loss,
                model=model,
                truncation_steps=config.truncation_steps,
                localisation_weight=config.localisation_weight,
            )
        ),
        static_argnames=(),
    )
    losses: list[float] = []
    skipped = 0
    if not 1 <= first_step <= config.steps:
        raise ValueError("first_step must lie within the training steps")
    for _ in range(1, first_step):  # the draws a resumed run already used
        rng.integers(0, batch.sequences, size=config.batch_size)
    for step in range(first_step, config.steps + 1):
        rows = rng.integers(0, batch.sequences, size=config.batch_size)
        # Pad each draw to a multiple of the truncation length to bound recompilation.
        longest = int(lengths[rows].max())
        width = min(
            batch.time_steps,
            int(np.ceil(longest / config.truncation_steps)) * config.truncation_steps,
        )
        extra = (
            {}
            if actions is None
            else {
                "actions": jnp.asarray(actions.actions[rows, :width]),
                "action_mask": jnp.asarray(actions.mask[rows, :width]),
                **(
                    {}
                    if actions.weights is None
                    else {"action_weights": jnp.asarray(actions.weights[rows, :width])}
                ),
            }
        )
        if clearance is not None:
            extra["clearance"] = jnp.asarray(clearance.nearness[rows, :width])
            extra["clearance_mask"] = jnp.asarray(clearance.mask[rows, :width])
        if localisation is not None:
            extra["localisation_mask"] = jnp.asarray(localisation.mask[rows, :width])
        loss, gradients = loss_and_grad(
            parameters,
            jnp.asarray(batch.features[rows, :width]),
            jnp.asarray(batch.time_mask[rows, :width]),
            jnp.asarray(presence[rows, :width]),
            jnp.asarray(batch.direction[rows, :width]),
            **extra,
        )
        gradients, finite = guard_gradients(gradients, maximum_norm=config.gradient_clip)
        if not finite or not np.isfinite(float(loss)):
            skipped += 1
            if skipped > max(10, config.steps // 10):
                raise FloatingPointError(f"{skipped} batches gave non-finite gradients")
            continue
        first_moment = jax.tree.map(
            lambda moment, gradient: 0.9 * moment + 0.1 * gradient, first_moment, gradients
        )
        second_moment = jax.tree.map(
            lambda moment, gradient: 0.999 * moment + 0.001 * jnp.square(gradient),
            second_moment,
            gradients,
        )
        updated = jax.tree.map(
            partial(
                _adamw_update,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
                first_correction=1.0 - 0.9**step,
                second_correction=1.0 - 0.999**step,
            ),
            parameters,
            first_moment,
            second_moment,
        )
        if frozen_mask is not None:
            # Frozen entries keep their value (weight decay included).
            updated = jax.tree.map(
                lambda keep, old, new: jnp.where(keep, old, new) if keep.size else new,
                frozen_mask,
                parameters,
                updated,
            )
        parameters = updated
        losses.append(float(loss))
        if step % progress_interval == 0 or step == config.steps:
            if progress is not None:
                progress(step, float(np.mean(losses[-progress_interval:])))
            if monitor is not None:
                monitor(step, parameters)
    return ConnectomeClipTrainingResult(parameters, tuple(losses))


#: |state| past which a neuron's release has lost most of its slope (0.5 tanh(2 s): slope
#: 1 - tanh(2)^2 = 0.07 at 1).
SATURATED_STATE = 1.0


def saturation_summary(
    activity: NDArray[np.floating], stages: Mapping[str, NDArray[np.integer]]
) -> dict[str, dict[str, float]]:
    """Per stage, the mean |state| and the share of neuron-frames past ``SATURATED_STATE``,
    from ``activity`` (frames, neurons)."""
    values = np.abs(np.asarray(activity, dtype=np.float64))
    return {
        name: {
            "mean_abs": float(values[:, index].mean()),
            "saturated": float(np.mean(values[:, index] > SATURATED_STATE)),
        }
        for name, index in stages.items()
    }


def freeze_mask(
    brain: CompiledBrain, parameters: BrainParameters, frozen_neurons: NDArray[np.bool_]
) -> BrainParameters:
    """Which entries of each parameter stay fixed in training (True), so that the ``frozen``
    neurons' responses do not change: the gains of every edge group that reaches one of them,
    their biases, and the resting potential, time constant and release threshold of every
    cell type with a frozen neuron. Everything else (the rest of the brain, the readouts)
    trains as usual. Used to keep a pretrained optic lobe fixed (staged vision)."""
    frozen = np.asarray(frozen_neurons, dtype=np.bool_)
    if frozen.shape != (brain.neuron_ids.size,):
        raise ValueError("frozen_neurons must have one entry per compiled neuron")
    groups = np.asarray(brain.edge_group_indexes)
    reaches = frozen[np.asarray(brain.target_indexes)]
    edge = np.zeros(np.asarray(parameters.edge_gain).shape, dtype=np.bool_)
    if edge.size:
        if edge.ndim == 1 and edge.size == groups.max() + 1:
            edge[np.unique(groups[reaches])] = True
        else:
            edge = np.asarray(reaches.reshape(edge.shape), dtype=np.bool_)
    masks: dict[str, NDArray[np.bool_]] = {
        name: np.zeros(np.asarray(value).shape, dtype=np.bool_)
        for name, value in parameters._asdict().items()
    }
    masks["edge_gain"] = edge
    if masks["neuron_bias"].shape == frozen.shape:
        masks["neuron_bias"] = frozen.copy()
    if brain.neuron_type_index is not None and masks["type_bias"].size:
        types = np.unique(np.asarray(brain.neuron_type_index)[frozen])
        for name in ("type_bias", "type_time_constant"):
            masks[name][types] = True
    if brain.release_group is not None and masks["release_threshold"].size:
        gated = np.asarray(brain.release_group)[frozen]
        masks["release_threshold"][np.unique(gated[gated >= 0])] = True
    return BrainParameters(**{name: jnp.asarray(mask) for name, mask in masks.items()})


def save_partial(path: Path, step: int, parameters: BrainParameters) -> None:
    """Every parameter after ``step`` training steps, written atomically, so a run that
    crashes (the GPU reset twice on 2026-11-27) can resume there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".writing.npz")
    arrays: dict[str, NDArray[Any]] = {
        f"parameter.{name}": np.asarray(value) for name, value in parameters._asdict().items()
    }
    arrays["step"] = np.asarray(step)
    np.savez(temporary, **arrays)  # pyright: ignore[reportArgumentType]
    temporary.replace(path)


def load_partial(path: Path) -> tuple[int, BrainParameters] | None:
    """The step and parameters ``save_partial`` wrote, or None when there are none."""
    if not path.exists():
        return None
    with np.load(path) as data:
        values = {
            name.removeprefix("parameter."): jnp.asarray(data[name])
            for name in data.files
            if name.startswith("parameter.")
        }
        return int(data["step"]), BrainParameters(**values)


def guard_gradients(gradients: Any, *, maximum_norm: float | None) -> tuple[Any, bool]:
    """Gradients made safe for one update: all zero (and ``False``) when any is not finite,
    else scaled down to ``maximum_norm`` in global norm when that is set."""
    leaves = jax.tree.leaves(gradients)
    finite = bool(all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves))
    if not finite:
        return jax.tree.map(jnp.zeros_like, gradients), False
    if maximum_norm is None:
        return gradients, True
    norm = float(jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves)))
    if norm <= maximum_norm:
        return gradients, True
    return jax.tree.map(lambda leaf: leaf * (maximum_norm / norm), gradients), True


CLEARANCE_MAX_BLOCKS = 6.0
BLOCKED_AHEAD_BLOCKS = 1.5
_AHEAD_RAY = 4


def clearance_metrics(
    predicted: NDArray[np.float32], target: NDArray[np.float32], mask: NDArray[np.bool_]
) -> dict[str, object]:
    """Clearance readout scores in blocks over masked frames: mean absolute error of the wall
    and drop rays, of the wall straight ahead, and how well "a wall within 1.5 blocks ahead"
    is detected (balanced accuracy; None when a class is absent)."""
    chosen = np.asarray(mask, dtype=np.bool_)
    frames = int(chosen.sum())
    if frames == 0:
        return {"frames": 0}
    p = np.asarray(predicted, dtype=np.float64)[chosen] * CLEARANCE_MAX_BLOCKS
    t = np.asarray(target, dtype=np.float64)[chosen] * CLEARANCE_MAX_BLOCKS
    error = np.abs(p - t)
    near = CLEARANCE_MAX_BLOCKS - BLOCKED_AHEAD_BLOCKS
    truth = t[:, _AHEAD_RAY] > near
    guess = p[:, _AHEAD_RAY] > near
    balanced: float | None = None
    auc: float | None = None
    if truth.any() and (~truth).any():
        balanced = float(0.5 * (guess[truth].mean() + (~guess[~truth]).mean()))
        # Rank-based: how often a blocked frame is predicted nearer than an open one.
        score = p[:, _AHEAD_RAY]
        ranks = np.empty(score.size, dtype=np.float64)
        order = np.argsort(score, kind="mergesort")
        ranks[order] = np.arange(1, score.size + 1)
        for value in np.unique(score):
            tied = score == value
            ranks[tied] = ranks[tied].mean()
        positives = int(truth.sum())
        negatives = int((~truth).sum())
        auc = float(
            (ranks[truth].sum() - positives * (positives + 1) / 2) / (positives * negatives)
        )
    return {
        "frames": frames,
        "wall_mae_blocks": float(error[:, :9].mean()),
        "drop_mae_blocks": float(error[:, 9:].mean()),
        "wall_ahead_mae_blocks": float(error[:, _AHEAD_RAY].mean()),
        "blocked_ahead_fraction": float(truth.mean()),
        "blocked_ahead_balanced_accuracy": balanced,
        "blocked_ahead_auc": auc,
    }


def self_motion_port_values(
    context: NDArray[np.float32],
    *,
    yaw_index: int,
    signs: NDArray[np.float32],
    scale: float,
) -> NDArray[np.float32]:
    """Map measured yaw rate onto angular-velocity port neurons, signed by brain side.

    ``context`` is (B, T, C) egocentric motion context; the result is (B, T, len(signs)).
    """
    values = np.asarray(context, dtype=np.float32)
    if values.ndim != 3 or not 0 <= yaw_index < values.shape[2]:
        raise ValueError("yaw_index must name a context feature of a (B, T, C) array")
    side = np.asarray(signs, dtype=np.float32)
    if side.ndim != 1 or side.size == 0 or not np.all(np.isin(side, (-1.0, 1.0))):
        raise ValueError("signs must be a non-empty vector of +1 and -1")
    return (values[:, :, yaw_index, None] * scale * side[None, None, :]).astype(np.float32)


def _effective_parameters(
    parameters: BrainParameters, model: ConnectomeClipModel
) -> BrainParameters:
    if model.readout_mean is not None and model.readout_scale is not None:
        scale = jnp.asarray(model.readout_scale)[:, None]
        weights = parameters.readout_weights / scale
        bias = parameters.readout_bias - jnp.asarray(model.readout_mean) @ weights
        parameters = parameters._replace(readout_weights=weights, readout_bias=bias)
    if model.action_mean is not None and model.action_scale is not None:
        scale = jnp.asarray(model.action_scale)[:, None]
        weights = parameters.action_weights / scale
        bias = parameters.action_bias - jnp.asarray(model.action_mean) @ weights
        parameters = parameters._replace(action_weights=weights, action_bias=bias)
    if model.clearance_mean is not None and model.clearance_scale is not None:
        scale = jnp.asarray(model.clearance_scale)[:, None]
        weights = parameters.clearance_weights / scale
        bias = parameters.clearance_bias - jnp.asarray(model.clearance_mean) @ weights
        parameters = parameters._replace(clearance_weights=weights, clearance_bias=bias)
    return parameters


def _frames(
    parameters: BrainParameters,
    state: BrainState,
    values: jax.Array,
    mask: jax.Array,
    *,
    model: ConnectomeClipModel,
    indexes: NDArray[np.int32] | None = None,
) -> tuple[BrainState, jax.Array]:
    """Run frames of shape (B, T, F); return the final state and activity (B, T, R).

    The activity is of the readout neurons unless ``indexes`` names others.
    """
    readout = jnp.asarray(model.brain.readout_indexes if indexes is None else indexes)

    def frame(current: BrainState, item: tuple[jax.Array, jax.Array]):
        frame_values, active = item

        def transition(_: int, inner: BrainState) -> BrainState:
            return model.brain.step(parameters, inner, frame_values).state

        updated = jax.lax.fori_loop(0, model.transitions_per_frame, transition, current)
        next_state = BrainState(
            jnp.where(active[:, None], updated.activity, current.activity),
            jnp.where(active[:, None], updated.fast, current.fast),
        )
        if indexes is None and model.readout_signal == "release":
            return next_state, model.brain.release(next_state.activity, parameters)[:, readout]
        return next_state, next_state.activity[:, readout]

    final, activity = jax.lax.scan(
        jax.checkpoint(frame), state, (jnp.swapaxes(values, 0, 1), jnp.swapaxes(mask, 0, 1))
    )
    return final, jnp.swapaxes(activity, 0, 1)


def _apply_truncated(
    parameters: BrainParameters,
    values: jax.Array,
    mask: jax.Array,
    *,
    model: ConnectomeClipModel,
    truncation_steps: int,
) -> jax.Array:
    effective = _effective_parameters(parameters, model)
    state = model.brain.initialize_state(values.shape[0])
    parts: list[jax.Array] = []
    for start in range(0, values.shape[1], truncation_steps):
        stop = min(start + truncation_steps, values.shape[1])
        state, activity = _frames(
            effective, state, values[:, start:stop], mask[:, start:stop], model=model
        )
        parts.append(activity @ effective.readout_weights + effective.readout_bias)
        state = jax.tree.map(jax.lax.stop_gradient, state)
    return jnp.concatenate(parts, axis=1)


def _readout_activity(
    parameters: BrainParameters, values: jax.Array, mask: jax.Array, *, model: ConnectomeClipModel
) -> jax.Array:
    _, activity = _frames(
        parameters, model.brain.initialize_state(values.shape[0]), values, mask, model=model
    )
    return activity


def _probe_frames(
    parameters: BrainParameters,
    values: jax.Array,
    mask: jax.Array,
    erase: jax.Array,
    permute: jax.Array,
    order: jax.Array,
    *,
    model: ConnectomeClipModel,
    indexes: NDArray[np.int32],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    effective = _effective_parameters(parameters, model)
    chosen = jnp.asarray(indexes)
    readout = jnp.asarray(model.brain.readout_indexes)

    def frame(current: BrainState, item: tuple[jax.Array, ...]):
        frame_values, active, wipe, shuffle = item
        fast = jnp.where(wipe[:, None], 0.0, current.fast)
        fast = jnp.where(shuffle[:, None], fast[:, order], fast)
        current = BrainState(current.activity, fast)

        def transition(_: int, inner: BrainState) -> BrainState:
            return model.brain.step(effective, inner, frame_values).state

        updated = jax.lax.fori_loop(0, model.transitions_per_frame, transition, current)
        next_state = BrainState(
            jnp.where(active[:, None], updated.activity, current.activity),
            jnp.where(active[:, None], updated.fast, current.fast),
        )
        signal = (
            model.brain.release(next_state.activity, effective)
            if model.readout_signal == "release"
            else next_state.activity
        )
        output = signal[:, readout] @ effective.readout_weights + effective.readout_bias
        return next_state, (next_state.activity[:, chosen], output, next_state.fast)

    _, (activity, output, fast) = jax.lax.scan(
        frame,
        model.brain.initialize_state(values.shape[0]),
        tuple(jnp.swapaxes(x, 0, 1) for x in (values, mask, erase, permute)),
    )
    return tuple(jnp.swapaxes(x, 0, 1) for x in (activity, output, fast))  # type: ignore[return-value]


def _fast_weights(
    parameters: BrainParameters, values: jax.Array, mask: jax.Array, *, model: ConnectomeClipModel
) -> jax.Array:
    effective = _effective_parameters(parameters, model)

    def frame(current: BrainState, item: tuple[jax.Array, jax.Array]):
        frame_values, active = item

        def transition(_: int, inner: BrainState) -> BrainState:
            return model.brain.step(effective, inner, frame_values).state

        updated = jax.lax.fori_loop(0, model.transitions_per_frame, transition, current)
        next_state = BrainState(
            jnp.where(active[:, None], updated.activity, current.activity),
            jnp.where(active[:, None], updated.fast, current.fast),
        )
        return next_state, next_state.fast

    _, fast = jax.lax.scan(
        frame,
        model.brain.initialize_state(values.shape[0]),
        (jnp.swapaxes(values, 0, 1), jnp.swapaxes(mask, 0, 1)),
    )
    return jnp.swapaxes(fast, 0, 1)


def _neuron_activity(
    parameters: BrainParameters,
    values: jax.Array,
    mask: jax.Array,
    *,
    model: ConnectomeClipModel,
    indexes: NDArray[np.int32],
) -> jax.Array:
    _, activity = _frames(
        _effective_parameters(parameters, model),
        model.brain.initialize_state(values.shape[0]),
        values,
        mask,
        model=model,
        indexes=indexes,
    )
    return activity


def _loss(
    parameters: BrainParameters,
    values: jax.Array,
    mask: jax.Array,
    presence: jax.Array,
    direction: jax.Array,
    *,
    model: ConnectomeClipModel,
    truncation_steps: int,
    actions: jax.Array | None = None,
    action_mask: jax.Array | None = None,
    action_weights: jax.Array | None = None,
    clearance: jax.Array | None = None,
    clearance_mask: jax.Array | None = None,
    localisation_mask: jax.Array | None = None,
    localisation_weight: float = 1.0,
) -> jax.Array:
    auxiliary = model.goal_auxiliary
    scored = mask if localisation_mask is None else mask & localisation_mask
    head = model.action_head
    clear = model.clearance_head
    use_goal = auxiliary is not None and auxiliary.weight != 0.0
    use_actions = head is not None and head.weight != 0.0 and actions is not None
    use_clearance = clear is not None and clear.weight != 0.0 and clearance is not None
    if not use_goal and not use_actions and not use_clearance:
        raw = _apply_truncated(
            parameters, values, mask, model=model, truncation_steps=truncation_steps
        )
        return localisation_weight * temporal_localisation_loss(raw, scored, presence, direction)
    outputs = _apply_all(parameters, values, mask, model=model, truncation_steps=truncation_steps)
    raw, vectors, predicted = outputs["readout"], outputs.get("vectors"), outputs.get("actions")
    total = localisation_weight * temporal_localisation_loss(raw, scored, presence, direction)
    if use_clearance:
        assert clear is not None
        assert clearance is not None
        labelled = mask & (jnp.ones_like(mask) if clearance_mask is None else clearance_mask)
        weight = labelled.astype(jnp.float32)[..., None]
        squared = jnp.square(outputs["clearance"] - clearance) * weight
        total = total + clear.weight * squared.sum() / jnp.maximum(
            weight.sum() * CLEARANCE_OUTPUTS, 1.0
        )
    if use_actions:
        assert head is not None
        assert actions is not None
        assert predicted is not None
        labelled = mask & (jnp.ones_like(mask) if action_mask is None else action_mask)
        target = actions[..., jnp.asarray(head.columns)] / jnp.asarray(head.scales)
        weight = labelled.astype(jnp.float32)
        if action_weights is not None:
            weight = weight * action_weights
        weight = weight[..., None]
        squared = jnp.square(predicted - target) * weight
        total = total + head.weight * squared.sum() / jnp.maximum(
            weight.sum() * len(head.columns), 1.0
        )
    if not use_goal:
        return total
    assert auxiliary is not None
    assert vectors is not None
    heading = jax.lax.stop_gradient(jnp.arctan2(vectors[..., 1], vectors[..., 0]))
    bearing = jnp.arctan2(direction[..., 1], direction[..., 0])
    target = heading + auxiliary.bump_gain * bearing
    goal_c, goal_s = vectors[..., 2], vectors[..., 3]
    agreement = (goal_c * jnp.cos(target) + goal_s * jnp.sin(target)) / jnp.sqrt(
        goal_c**2 + goal_s**2 + 1e-4
    )
    present = mask.astype(jnp.float32) * presence
    goal_loss = ((1.0 - agreement) * present).sum() / jnp.maximum(present.sum(), 1.0)
    return total + auxiliary.weight * goal_loss


def _population_vector(
    activity: jax.Array, indexes: NDArray[np.integer], angles: NDArray[np.floating]
) -> jax.Array:
    """Rectified, baseline-subtracted release of ``indexes`` as a (B, 2) population vector."""
    release = jnp.clip(0.5 * jnp.tanh(2.0 * activity[:, jnp.asarray(indexes)]), 0.0, None)
    release = release - jnp.min(release, axis=1, keepdims=True)
    theta = jnp.asarray(angles, dtype=jnp.float32)
    return jnp.stack([release @ jnp.cos(theta), release @ jnp.sin(theta)], axis=1)


def frame_outputs(
    effective: BrainParameters,
    current: BrainState,
    frame_values: jax.Array,
    active: jax.Array,
    *,
    model: ConnectomeClipModel,
    raw_actions: bool = False,
) -> tuple[BrainState, dict[str, jax.Array]]:
    """One frame: ``transitions_per_frame`` brain transitions, then the frame's outputs.

    ``effective`` parameters have any normalisation folded in. The outputs are ``readout``
    (the readout neurons' signal, before the readout weights), ``vectors`` (heading and goal,
    with a goal auxiliary) and ``actions`` (scaled commands, or the action neurons' release
    with ``raw_actions``). Offline clips and the live agent both run frames through this.
    """
    auxiliary = model.goal_auxiliary
    head = model.action_head

    def transition(_: int, inner: BrainState) -> BrainState:
        return model.brain.step(effective, inner, frame_values).state

    updated = jax.lax.fori_loop(0, model.transitions_per_frame, transition, current)
    next_state = BrainState(
        jnp.where(active[:, None], updated.activity, current.activity),
        jnp.where(active[:, None], updated.fast, current.fast),
    )
    release = model.brain.release(next_state.activity, effective)
    signal = release if model.readout_signal == "release" else next_state.activity
    outputs: dict[str, jax.Array] = {"readout": signal[:, jnp.asarray(model.brain.readout_indexes)]}
    if auxiliary is not None:
        outputs["vectors"] = jnp.concatenate(
            [
                _population_vector(
                    next_state.activity, auxiliary.heading_indexes, auxiliary.heading_angles
                ),
                _population_vector(
                    next_state.activity, auxiliary.goal_indexes, auxiliary.goal_angles
                ),
            ],
            axis=1,
        )
    if head is not None:
        neurons = release[:, jnp.asarray(head.indexes)]
        outputs["actions"] = (
            neurons if raw_actions else neurons @ effective.action_weights + effective.action_bias
        )
    if model.clearance_head is not None:
        neurons = release[:, jnp.asarray(model.clearance_head.indexes)]
        outputs["clearance"] = (
            neurons
            if raw_actions
            else neurons @ effective.clearance_weights + effective.clearance_bias
        )
    return next_state, outputs


def _apply_outputs(
    parameters: BrainParameters,
    values: jax.Array,
    mask: jax.Array,
    *,
    model: ConnectomeClipModel,
    truncation_steps: int,
    raw_actions: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Like ``_apply_truncated``, also returning the (B, T, 4) heading and goal vectors when
    the model has a goal auxiliary, and the (B, T, columns) scaled actions when it has an
    action head (or, with ``raw_actions``, the action neurons' release itself)."""
    outputs = _apply_all(
        parameters,
        values,
        mask,
        model=model,
        truncation_steps=truncation_steps,
        raw_actions=raw_actions,
    )
    return outputs["readout"], outputs.get("vectors"), outputs.get("actions")


def _apply_all(
    parameters: BrainParameters,
    values: jax.Array,
    mask: jax.Array,
    *,
    model: ConnectomeClipModel,
    truncation_steps: int,
    raw_actions: bool = False,
) -> dict[str, jax.Array]:
    """Every per-frame output over clips: ``readout`` (after the readout weights) and, when
    the model has them, ``vectors``, ``actions`` and ``clearance`` (the heads' neurons' raw
    release with ``raw_actions``)."""
    effective = _effective_parameters(parameters, model)

    def frame(current: BrainState, item: tuple[jax.Array, jax.Array]):
        return frame_outputs(
            effective, current, item[0], item[1], model=model, raw_actions=raw_actions
        )

    state = model.brain.initialize_state(values.shape[0])
    parts: dict[str, list[jax.Array]] = {}
    for start in range(0, values.shape[1], truncation_steps):
        stop = min(start + truncation_steps, values.shape[1])
        state, outputs = jax.lax.scan(
            jax.checkpoint(frame),
            state,
            (jnp.swapaxes(values[:, start:stop], 0, 1), jnp.swapaxes(mask[:, start:stop], 0, 1)),
        )
        for name, value in outputs.items():
            value = jnp.swapaxes(value, 0, 1)
            if name == "readout":
                value = value @ effective.readout_weights + effective.readout_bias
            parts.setdefault(name, []).append(value)
        state = jax.tree.map(jax.lax.stop_gradient, state)
    return {name: jnp.concatenate(value, axis=1) for name, value in parts.items()}


def _in_chunks(
    apply: Callable[[jax.Array, jax.Array], jax.Array],
    values: NDArray[np.float32],
    mask: NDArray[np.bool_],
    chunk: int | None,
) -> NDArray[np.float32]:
    """``apply`` over ``chunk`` clips at a time (None: all at once), joined along the clips.
    The last chunk is padded with masked-out clips so every chunk shares one compiled shape:
    a whole evaluation split at once runs a 73k-neuron model out of GPU memory."""
    size = values.shape[0] if chunk is None else max(1, min(chunk, values.shape[0]))
    parts: list[NDArray[np.float32]] = []
    for start in range(0, values.shape[0], size):
        part_values, part_mask = values[start : start + size], mask[start : start + size]
        short = size - part_values.shape[0]
        if short:
            part_values = np.concatenate(
                [part_values, np.zeros((short, *part_values.shape[1:]), part_values.dtype)]
            )
            part_mask = np.concatenate(
                [part_mask, np.zeros((short, *part_mask.shape[1:]), part_mask.dtype)]
            )
        out = apply(jnp.asarray(part_values), jnp.asarray(part_mask))  # pyright: ignore[reportUnknownMemberType]
        parts.append(np.asarray(jax.device_get(out))[: size - short])
    return np.concatenate(parts)


def _prediction(raw: NDArray[np.float32], mask: NDArray[np.bool_]) -> TemporalPrediction:
    presence = 1.0 / (1.0 + np.exp(-raw[:, :, 0]))
    direction = raw[:, :, 1:]
    direction = direction / np.maximum(np.linalg.norm(direction, axis=2, keepdims=True), 1e-6)
    return TemporalPrediction(
        presence.astype(np.float32), direction.astype(np.float32), mask.copy()
    )


_TURN_COLUMN = 2


def action_metrics(
    predicted: NDArray[np.floating],
    actions: NDArray[np.floating],
    mask: NDArray[np.bool_],
    *,
    columns: tuple[int, ...],
    names: tuple[str, ...],
    turn_threshold: float = 1.0,
) -> dict[str, object]:
    """Imitation scores on ``mask`` frames: mean absolute error per command, how often the
    predicted turn has the teacher's direction (where the teacher turns faster than
    ``turn_threshold`` degrees per tick), and the error of always predicting the mean.

    Turn agreement is also given on sign changes (audit 6): the turning frames whose turn has
    the other sign from the clip's previous turning frame, where continuing the current
    motion fails. ``predicted`` and ``mask`` are (B, T, ...) clips."""
    chosen = np.asarray(mask, dtype=np.bool_)
    changes = _turn_sign_changes(np.asarray(actions)[..., _TURN_COLUMN], chosen, turn_threshold)
    guess = np.asarray(predicted, dtype=np.float64)[chosen]
    truth = np.asarray(actions, dtype=np.float64)[chosen][:, list(columns)]
    frames = int(guess.shape[0])
    metrics: dict[str, object] = {"frames": frames}
    if frames == 0:
        return metrics
    metrics["mean_absolute_error"] = {
        name: float(np.mean(np.abs(guess[:, i] - truth[:, i]))) for i, name in enumerate(names)
    }
    metrics["constant_baseline_mean_absolute_error"] = {
        name: float(np.mean(np.abs(truth[:, i] - truth[:, i].mean())))
        for i, name in enumerate(names)
    }
    if _TURN_COLUMN in columns:
        turn = columns.index(_TURN_COLUMN)
        turning = np.abs(truth[:, turn]) > turn_threshold
        metrics["turn_direction_agreement"] = (
            float(np.mean(np.sign(guess[turning, turn]) == np.sign(truth[turning, turn])))
            if turning.any()
            else None
        )
        changed = changes[chosen]
        metrics["turn_sign_change_frames"] = int(changed.sum())
        metrics["turn_direction_agreement_on_sign_changes"] = (
            float(np.mean(np.sign(guess[changed, turn]) == np.sign(truth[changed, turn])))
            if changed.any()
            else None
        )
    return metrics


def _turn_sign_changes(
    turns: NDArray[np.floating], mask: NDArray[np.bool_], threshold: float
) -> NDArray[np.bool_]:
    """(B, T): turning frames whose sign differs from the clip's previous turning frame."""
    changes = np.zeros(mask.shape, dtype=np.bool_)
    if turns.ndim != 2:
        return changes
    for row in range(mask.shape[0]):
        previous = 0.0
        for step in np.flatnonzero(mask[row] & (np.abs(turns[row]) > threshold)):
            sign = float(np.sign(turns[row, step]))
            changes[row, step] = previous != 0.0 and sign != previous
            previous = sign
    return changes


#: BrainParameters fields that belong to the connectome's own synapses and neurons, and the
#: learned maps outside it (audit 5).
_INSIDE = {
    "edge_gain": ("edge_gain",),
    "neuron_bias": ("neuron_bias",),
    "release_threshold": ("release_threshold",),
    "plasticity_rule": ("plastic_log_rate", "plastic_threshold", "plastic_log_decay"),
}
_OUTSIDE = {
    "egocentric_projection": ("egocentric_weights",),
    "gate": ("gate_weights", "gate_bias"),
    "localisation_readout": ("readout_weights", "readout_bias"),
    "action_head": ("action_weights", "action_bias"),
    "clearance_readout": ("clearance_weights", "clearance_bias"),
}


def parameter_split(
    parameters: BrainParameters, *, train_neuron_bias: bool = True
) -> dict[str, Any]:
    """Trained parameter counts inside the connectome (synapse gains, biases, thresholds, the
    plasticity rule) and in the learned maps outside it (egocentric projection, write gate,
    readouts), so a result's share explained by the wiring can be judged (audit 5). Neuron
    biases count only when they are trained; otherwise they are listed as fixed."""

    def count(groups: dict[str, tuple[str, ...]]) -> dict[str, int]:
        return {
            name: int(sum(np.size(getattr(parameters, field)) for field in fields))
            for name, fields in groups.items()
        }

    inside, outside = count(_INSIDE), count(_OUTSIDE)
    fixed: dict[str, int] = {}
    if not train_neuron_bias:
        fixed["neuron_bias"] = inside.pop("neuron_bias")
    return {
        "inside": inside,
        "outside": outside,
        "fixed": fixed,
        "inside_total": sum(inside.values()),
        "outside_total": sum(outside.values()),
    }


def without_egocentric(parameters: BrainParameters) -> BrainParameters:
    """The egocentric projection knocked out: its readout weights set to zero (audit 5)."""
    return parameters._replace(egocentric_weights=jnp.zeros_like(parameters.egocentric_weights))
