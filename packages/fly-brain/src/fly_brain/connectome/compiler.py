# pyright: reportUnknownMemberType=false
"""Compile an immutable structural network into sparse JAX execution arrays."""

from dataclasses import dataclass, field, replace
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.connectome.dynamics import LeakyRateDynamics
from fly_brain.connectome.network import BrainNetwork
from fly_brain.connectome.ports import (
    EgocentricProjection,
    InjectionRule,
    InputPort,
    OutputHead,
    PlasticSynapses,
)
from fly_brain.contracts._arrays import readonly

EdgeGainMode = Literal["global", "cell_type_pair", "per_edge"]


@dataclass(frozen=True)
class SynapseCountPolicy:
    """Configure trainable gains over normalized anatomical synapse counts."""

    initial_edge_gain: float = 1.0
    train_neuron_bias: bool = True
    edge_gain_mode: EdgeGainMode = "global"
    maximum_edge_gain: float | None = None
    use_neurotransmitter_signs: bool = False
    # "loaded": each neuron's inputs sum to one over the loaded network (the original policy).
    # "full": divide by the neuron's total input in the whole connectome, so inputs from neurons
    # left out of the model stay missing instead of being rescaled into the loaded ones.
    weight_normalization: Literal["loaded", "full", "counts"] = "loaded"
    # "default": the gain itself, or ``maximum_edge_gain * sigmoid(theta)`` with a cap.
    # "log": ``exp(theta)``, positive and unbounded (ADR 0037).
    gain_parameterization: Literal["default", "log"] = "default"

    def __post_init__(self) -> None:
        if self.gain_parameterization not in {"default", "log"}:
            raise ValueError(f"unsupported gain_parameterization {self.gain_parameterization!r}")
        if self.gain_parameterization == "log" and (
            self.maximum_edge_gain is not None or self.initial_edge_gain <= 0
        ):
            raise ValueError("log gains take no maximum_edge_gain and a positive initial gain")
        if self.weight_normalization not in {"loaded", "full", "counts"}:
            raise ValueError(f"unsupported weight normalization {self.weight_normalization!r}")
        if not np.isfinite(self.initial_edge_gain) or self.initial_edge_gain < 0:
            raise ValueError("initial_edge_gain must be finite and non-negative")
        if self.edge_gain_mode not in {"global", "cell_type_pair", "per_edge"}:
            raise ValueError(f"unsupported edge gain mode {self.edge_gain_mode!r}")
        if self.maximum_edge_gain is not None and (
            not np.isfinite(self.maximum_edge_gain)
            or self.maximum_edge_gain <= 0
            or not 0 < self.initial_edge_gain < self.maximum_edge_gain
        ):
            raise ValueError("bounded edge gains require 0 < initial < maximum")


@dataclass(frozen=True)
class BrainModelSpec:
    network: BrainNetwork
    input_ports: tuple[InputPort, ...]
    output_head: OutputHead
    dynamics: LeakyRateDynamics = field(default_factory=LeakyRateDynamics)
    parameter_policy: SynapseCountPolicy = field(default_factory=SynapseCountPolicy)
    dt: float = 1.0
    egocentric: EgocentricProjection | None = None
    plasticity: PlasticSynapses | None = None

    def __post_init__(self) -> None:
        if not self.input_ports:
            raise ValueError("brain model must have at least one input port")
        names = [port.name for port in self.input_ports]
        if len(names) != len(set(names)):
            raise ValueError("input port names must be unique")
        all_targets = np.concatenate([port.neuron_ids for port in self.input_ports])
        if np.unique(all_targets).size != all_targets.size:
            raise ValueError("input ports must not target the same neuron more than once")
        if not 0 < self.dt <= self.dynamics.time_constant:
            raise ValueError("dt must satisfy 0 < dt <= dynamics time_constant")


@dataclass(frozen=True)
class CompilationPlan:
    neuron_count: int
    edge_count: int
    input_width: int
    readout_neuron_count: int
    output_width: int
    trainable_parameter_count: int
    topology_bytes: int
    disconnected_ports: tuple[str, ...]


class BrainParameters(NamedTuple):
    edge_gain: jax.Array
    neuron_bias: jax.Array
    readout_weights: jax.Array
    readout_bias: jax.Array
    # (egocentric sources, 2); empty for brains without an egocentric projection and for
    # checkpoints written before it existed.
    egocentric_weights: jax.Array = jnp.zeros((0, 2), dtype=jnp.float32)
    # Plastic synapses (ADR 0032): a learning rate per presynaptic cell type, the postsynaptic
    # threshold and decay of the rule, and the write gate's readout. Empty without plasticity.
    plastic_log_rate: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    plastic_threshold: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    plastic_log_decay: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    gate_weights: jax.Array = jnp.zeros((0, 1), dtype=jnp.float32)
    gate_bias: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    # ADR 0037: per-cell-type resting potential and time constant (``dt + softplus``); empty
    # when the dynamics have no type parameters.
    type_bias: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    type_time_constant: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    # Learned release thresholds, one per gated cell type (empty when thresholds are fixed).
    release_threshold: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    # Action head (Slice 9): a linear map from the release of action neurons to teacher
    # commands, (action neurons, commands); empty without an action head.
    action_weights: jax.Array = jnp.zeros((0, 0), dtype=jnp.float32)
    action_bias: jax.Array = jnp.zeros((0,), dtype=jnp.float32)
    # Clearance readout (ADR 0034): a linear map from the release of collision and descending
    # neurons to ray nearness, (clearance neurons, rays); empty without a clearance readout.
    clearance_weights: jax.Array = jnp.zeros((0, 0), dtype=jnp.float32)
    clearance_bias: jax.Array = jnp.zeros((0,), dtype=jnp.float32)


class BrainState(NamedTuple):
    activity: jax.Array
    # Fast weights of plastic synapses, (B, plastic edges); (1, 0) when there are none.
    fast: jax.Array = jnp.zeros((1, 0), dtype=jnp.float32)


class BrainStep(NamedTuple):
    state: BrainState
    activity: jax.Array
    output: jax.Array


class BrainRun(NamedTuple):
    final_state: BrainState
    activity: jax.Array
    output: jax.Array


@dataclass(frozen=True)
class CompiledBrain:
    neuron_ids: NDArray[np.int64]
    source_indexes: NDArray[np.int32]
    target_indexes: NDArray[np.int32]
    anatomical_weights: NDArray[np.float32]
    edge_group_indexes: NDArray[np.int32]
    edge_gain_count: int
    port_target_indexes: tuple[NDArray[np.int32], ...]
    port_offsets: tuple[int, ...]
    port_rules: tuple[InjectionRule, ...]
    readout_indexes: NDArray[np.int32]
    dynamics: LeakyRateDynamics
    parameter_policy: SynapseCountPolicy
    dt: float
    output_width: int
    release_gate: NDArray[np.bool_] | None = None
    release_threshold: NDArray[np.float32] | None = None
    release_group: NDArray[np.int32] | None = None  # gated type per neuron, -1 if graded
    release_group_initial: NDArray[np.float32] | None = None
    spike_gate: NDArray[np.bool_] | None = None  # spiking neurons (a subset of the gated ones)
    egocentric_source_indexes: NDArray[np.int32] | None = None
    egocentric_target_indexes: NDArray[np.int32] | None = None
    egocentric_target_offsets: NDArray[np.float32] | None = None
    plastic_edge_indexes: NDArray[np.int32] | None = None
    plastic_rate_group: NDArray[np.int32] | None = None
    plastic_rate_count: int = 0
    gate_source_indexes: NDArray[np.int32] | None = None
    plastic_sign: NDArray[np.float32] | None = None  # +1 excitatory, -1 inhibitory synapse
    # Audit 5 arm: the write gate fixed open, so no learned readout decides when to write.
    gate_open: bool = False
    # Knockout (evaluation only): silenced neurons release nothing, so they reach no synapse,
    # readout or action head.
    silenced: NDArray[np.bool_] | None = None
    # Each neuron's cell type, indexing the type parameters (ADR 0037).
    neuron_type_index: NDArray[np.int32] | None = None
    type_count: int = 0

    def with_silenced(self, indexes: NDArray[np.integer]) -> "CompiledBrain":
        """This brain with the neurons at ``indexes`` silenced (on top of any already silenced)."""
        chosen = np.asarray(indexes, dtype=np.int64)
        if chosen.ndim != 1 or np.any((chosen < 0) | (chosen >= self.neuron_ids.size)):
            raise ValueError("silenced indexes must name compiled neurons")
        mask = (
            np.zeros(self.neuron_ids.size, dtype=np.bool_)
            if self.silenced is None
            else np.array(self.silenced, dtype=np.bool_)
        )
        mask[chosen] = True
        return replace(self, silenced=mask)

    def release(self, activity: jax.Array, parameters: BrainParameters | None = None) -> jax.Array:
        """Presynaptic release per neuron: graded, or thresholded for gated cell types.

        With learned thresholds, pass ``parameters`` to use them; otherwise the initial values
        apply. Silenced neurons release nothing.
        """
        released = self._release(activity, parameters)
        if self.silenced is None:
            return released
        return jnp.where(jnp.asarray(self.silenced)[None, :], 0.0, released)

    def _release(self, activity: jax.Array, parameters: BrainParameters | None) -> jax.Array:
        graded = self.dynamics.release(activity)
        if self.release_gate is None or self.release_threshold is None:
            return graded
        threshold = jnp.asarray(self.release_threshold)
        if (
            parameters is not None
            and self.release_group is not None
            and parameters.release_threshold.shape[0] > 0
        ):
            group = jnp.asarray(self.release_group)
            learned = parameters.release_threshold[jnp.maximum(group, 0)]
            threshold = jnp.where(group >= 0, learned, threshold)
        gated = self.dynamics.thresholded_release(activity, threshold[None, :])
        if self.spike_gate is not None:
            spikes = 0.5 * self.dynamics.spike(activity, threshold[None, :])
            gated = jnp.where(jnp.asarray(self.spike_gate)[None, :], spikes, gated)
        return jnp.where(jnp.asarray(self.release_gate)[None, :], gated, graded)

    def _threshold(self, parameters: BrainParameters) -> jax.Array:
        threshold = jnp.asarray(self.release_threshold)
        if self.release_group is not None and parameters.release_threshold.shape[0] > 0:
            group = jnp.asarray(self.release_group)
            learned = parameters.release_threshold[jnp.maximum(group, 0)]
            threshold = jnp.where(group >= 0, learned, threshold)
        return threshold

    def effective_edge_gain(self, parameters: BrainParameters) -> jax.Array:
        """The gain of each edge group from its trained parameter."""
        raw = parameters.edge_gain
        if self.parameter_policy.gain_parameterization == "log":
            return jnp.exp(raw)
        if self.parameter_policy.maximum_edge_gain is not None:
            return self.parameter_policy.maximum_edge_gain * jax.nn.sigmoid(raw)
        return raw

    def raw_edge_gain(self, gains: NDArray[np.floating]) -> NDArray[np.float64]:
        """The trained parameters that give ``gains`` (the inverse of ``effective_edge_gain``)."""
        values = np.asarray(gains, dtype=np.float64)
        if self.parameter_policy.gain_parameterization == "log":
            return np.log(np.maximum(values, 1e-12))
        maximum = self.parameter_policy.maximum_edge_gain
        if maximum is not None:
            ratio = np.clip(values / maximum, 1e-6, 1.0 - 1e-6)
            return np.log(ratio / (1.0 - ratio))
        return values

    def time_constants(self, parameters: BrainParameters) -> jax.Array:
        """Each neuron's time constant: its type's (``dt + softplus``) or the shared one."""
        if self.neuron_type_index is None or parameters.type_time_constant.shape[0] == 0:
            return jnp.full(self.neuron_ids.size, self.dynamics.time_constant)
        per_type = self.dt + jax.nn.softplus(parameters.type_time_constant)
        return per_type[jnp.asarray(self.neuron_type_index)]

    def initialize_parameters(self, seed: int = 0) -> BrainParameters:
        key = jax.random.key(seed)
        scale = np.sqrt(1.0 / self.readout_indexes.size)
        neuron_bias = jnp.zeros(self.neuron_ids.size)
        if not self.parameter_policy.train_neuron_bias:
            neuron_bias = jax.lax.stop_gradient(neuron_bias)
        initial_gain = float(
            self.raw_edge_gain(np.array([self.parameter_policy.initial_edge_gain]))[0]
        )
        egocentric = jnp.zeros((0, 2), dtype=jnp.float32)
        if self.egocentric_source_indexes is not None:
            egocentric = 1e-3 * jax.random.normal(
                jax.random.fold_in(key, 1), (self.egocentric_source_indexes.size, 2)
            )
        plastic: dict[str, jax.Array] = {}
        if self.plastic_edge_indexes is not None and self.gate_source_indexes is not None:
            plastic = {
                "plastic_log_rate": jnp.full(self.plastic_rate_count, np.log(0.05), jnp.float32),
                "plastic_threshold": jnp.zeros(1, dtype=jnp.float32),
                "plastic_log_decay": jnp.full(1, np.log(0.01), jnp.float32),
                "gate_weights": jnp.zeros((self.gate_source_indexes.size, 1), jnp.float32),
                # Closed at the start (sigmoid(-3) ~ 0.05): writing must be learned (ADR 0032).
                "gate_bias": jnp.full(1, -3.0, dtype=jnp.float32),
            }
        if self.release_group_initial is not None:
            plastic["release_threshold"] = jnp.asarray(self.release_group_initial)
        if self.dynamics.type_parameters and self.type_count:
            excess = max(self.dynamics.time_constant - self.dt, 1e-3)
            plastic["type_bias"] = jnp.zeros(self.type_count, dtype=jnp.float32)
            plastic["type_time_constant"] = jnp.full(
                self.type_count, float(np.log(np.expm1(excess))), dtype=jnp.float32
            )
        return BrainParameters(
            **plastic,
            edge_gain=jnp.full(self.edge_gain_count, initial_gain, dtype=jnp.float32),
            neuron_bias=neuron_bias,
            readout_weights=jax.random.normal(key, (self.readout_indexes.size, self.output_width))
            * scale,
            readout_bias=jnp.zeros(self.output_width),
            egocentric_weights=egocentric,
        )

    def initialize_state(self, batch_size: int) -> BrainState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        plastic = 0 if self.plastic_edge_indexes is None else self.plastic_edge_indexes.size
        return BrainState(
            jnp.zeros((batch_size, self.neuron_ids.size), dtype=jnp.float32),
            jnp.zeros((batch_size, plastic), dtype=jnp.float32),
        )

    @property
    def input_width(self) -> int:
        return self.port_offsets[-1]

    def step(
        self, parameters: BrainParameters, state: BrainState, external_input: jax.Array
    ) -> BrainStep:
        values = jnp.asarray(external_input, dtype=jnp.float32)
        if values.ndim != 2 or values.shape != (state.activity.shape[0], self.input_width):
            raise ValueError(
                f"external_input must have shape {(state.activity.shape[0], self.input_width)}"
            )
        edge_gain = self.effective_edge_gain(parameters)[self.edge_group_indexes]
        release = self.release(state.activity, parameters)
        recurrent = (
            release[:, self.source_indexes]
            * jnp.asarray(self.anatomical_weights)[None, :]
            * edge_gain[None, :]
        )
        fast = state.fast
        if self.plastic_edge_indexes is not None:
            plastic = jnp.asarray(self.plastic_edge_indexes)
            # Plastic edge indexes are unique by construction (np.flatnonzero).
            recurrent = recurrent.at[:, plastic].multiply(1.0 + jnp.tanh(fast), unique_indices=True)
            fast = self._plastic_update(parameters, release, fast)
        drive = jnp.zeros_like(state.activity)
        drive = drive.at[:, self.target_indexes].add(recurrent)
        if (
            self.egocentric_source_indexes is not None
            and self.egocentric_target_indexes is not None
            and self.egocentric_target_offsets is not None
        ):
            vector = release[:, self.egocentric_source_indexes] @ parameters.egocentric_weights
            offsets = jnp.asarray(self.egocentric_target_offsets)[None, :]
            drive = drive.at[:, self.egocentric_target_indexes].add(
                vector[:, :1] * jnp.cos(offsets) + vector[:, 1:] * jnp.sin(offsets)
            )
        clamped: list[tuple[jax.Array, jax.Array]] = []
        for index, targets in enumerate(self.port_target_indexes):
            start, stop = self.port_offsets[index], self.port_offsets[index + 1]
            port_values = values[:, start:stop]
            if self.port_rules[index] == InjectionRule.ADDITIVE:
                drive = drive.at[:, targets].add(port_values)
            else:
                clamped.append((jnp.asarray(targets), port_values))
        bias = parameters.neuron_bias
        if not self.parameter_policy.train_neuron_bias:
            bias = jax.lax.stop_gradient(bias)
        if self.neuron_type_index is not None and parameters.type_bias.shape[0] > 0:
            bias = bias + parameters.type_bias[jnp.asarray(self.neuron_type_index)]
            activity = self.dynamics.transition(
                state.activity, drive + bias, self.dt, self.time_constants(parameters)[None, :]
            )
        else:
            activity = self.dynamics.transition(state.activity, drive + bias, self.dt)
        if self.spike_gate is not None:
            # Neurons that spiked this transition reset to rest.
            fired = self.dynamics.spike(state.activity, self._threshold(parameters)[None, :])
            activity = jnp.where(
                jnp.asarray(self.spike_gate)[None, :], activity * (1.0 - fired), activity
            )
        for targets, port_values in clamped:
            activity = activity.at[:, targets].set(port_values)
        output = activity[:, self.readout_indexes] @ parameters.readout_weights
        output = output + parameters.readout_bias
        next_state = BrainState(activity, fast)
        return BrainStep(next_state, activity, output)

    def _plastic_update(
        self, parameters: BrainParameters, release: jax.Array, fast: jax.Array
    ) -> jax.Array:
        """Gated rule: u += rate · gate · (sign · pre · (post - threshold) - decay · u).

        ``sign`` is the synapse's sign, so activity strengthens excitatory synapses and weakens
        inhibitory ones onto active targets: either way the target gains net drive.
        """
        if (
            self.plastic_edge_indexes is None
            or self.plastic_rate_group is None
            or self.gate_source_indexes is None
        ):
            return fast
        plastic = jnp.asarray(self.plastic_edge_indexes)
        pre = release[:, jnp.asarray(self.source_indexes)[plastic]]
        post = release[:, jnp.asarray(self.target_indexes)[plastic]]
        gate = (
            jnp.ones((release.shape[0], 1), dtype=release.dtype)
            if self.gate_open
            else jax.nn.sigmoid(
                release[:, jnp.asarray(self.gate_source_indexes)] @ parameters.gate_weights
                + parameters.gate_bias
            )
        )
        rate = jnp.exp(parameters.plastic_log_rate)[jnp.asarray(self.plastic_rate_group)]
        decay = jnp.exp(parameters.plastic_log_decay)
        sign = 1.0 if self.plastic_sign is None else jnp.asarray(self.plastic_sign)[None, :]
        change = sign * pre * (post - parameters.plastic_threshold) - decay * fast
        return fast + rate[None, :] * gate * change

    def run(
        self, parameters: BrainParameters, state: BrainState, external_input: jax.Array
    ) -> BrainRun:
        values = jnp.asarray(external_input, dtype=jnp.float32)
        if values.ndim != 3 or values.shape[1:] != (state.activity.shape[0], self.input_width):
            raise ValueError(
                "external_input must have time-major shape "
                f"(T, {state.activity.shape[0]}, {self.input_width})"
            )

        def scan_step(current: BrainState, item: jax.Array):
            result = self.step(parameters, current, item)
            return result.state, (result.activity, result.output)

        final_state, (activity, output) = jax.lax.scan(scan_step, state, values)
        return BrainRun(final_state, activity, output)


@dataclass(frozen=True)
class BrainCompiler:
    spec: BrainModelSpec

    def plan(self) -> CompilationPlan:
        graph = self.spec.network.subgraph()
        self._validate_ids(graph.neurons.neuron_ids)
        connected = set(graph.synapses.source_ids.tolist()) | set(
            graph.synapses.target_ids.tolist()
        )
        disconnected = tuple(
            port.name
            for port in self.spec.input_ports
            if not connected.intersection(port.neuron_ids)
        )
        input_width = sum(port.neuron_ids.size for port in self.spec.input_ports)
        readout_count = self.spec.output_head.neuron_ids.size
        edge_gain_count = int(self._edge_groups(graph.neurons.cell_types).max(initial=-1) + 1)
        parameter_count = (
            edge_gain_count
            + (graph.neurons.rows if self.spec.parameter_policy.train_neuron_bias else 0)
            + (readout_count + 1) * self.spec.output_head.output_width
        )
        topology_bytes = graph.neurons.neuron_ids.nbytes + graph.synapses.memory_bytes
        return CompilationPlan(
            graph.neurons.rows,
            graph.synapses.rows,
            input_width,
            readout_count,
            self.spec.output_head.output_width,
            parameter_count,
            topology_bytes,
            disconnected,
        )

    def compile(self) -> CompiledBrain:
        graph = self.spec.network.subgraph()
        self._validate_ids(graph.neurons.neuron_ids)
        neuron_ids = graph.neurons.neuron_ids
        sources = np.searchsorted(neuron_ids, graph.synapses.source_ids).astype(np.int32)
        targets = np.searchsorted(neuron_ids, graph.synapses.target_ids).astype(np.int32)
        counts = graph.synapses.counts.astype(np.float32)
        incoming = np.zeros(neuron_ids.size, dtype=np.float32)
        np.add.at(incoming, targets, counts)
        if self.spec.parameter_policy.weight_normalization == "full":
            totals = graph.neurons.input_synapse_counts
            if totals is None:
                raise ValueError("full weight normalization needs input_synapse_counts")
            if np.any(totals < incoming):
                raise ValueError("input_synapse_counts are smaller than the loaded input")
            incoming = totals.astype(np.float32)
        weights = (
            counts
            if self.spec.parameter_policy.weight_normalization == "counts"
            else counts / np.maximum(incoming[targets], 1.0)
        )
        if self.spec.parameter_policy.use_neurotransmitter_signs:
            inhibitory = np.isin(
                np.char.lower(graph.neurons.neurotransmitters[sources]),
                ("gaba", "glutamate", "histamine", "his"),
            )
            weights = weights * np.where(inhibitory, -1.0, 1.0)
        edge_groups = self._edge_groups(graph.neurons.cell_types)
        type_names, type_inverse = np.unique(graph.neurons.cell_types, return_inverse=True)
        type_index = readonly(np.asarray(type_inverse, dtype=np.int32))
        port_indexes = tuple(
            readonly(np.searchsorted(neuron_ids, port.neuron_ids).astype(np.int32))
            for port in self.spec.input_ports
        )
        offsets = [0]
        for port in self.spec.input_ports:
            offsets.append(offsets[-1] + port.neuron_ids.size)
        gate, threshold = self._release_gate(graph.neurons.cell_types)
        group, group_initial = self._release_groups(graph.neurons.cell_types)
        source_ego, target_ego, offsets_ego = self._egocentric(neuron_ids)
        plastic, rate_group, rate_count, gate_sources = self._plastic(
            neuron_ids, sources, targets, graph.neurons.cell_types
        )
        return CompiledBrain(
            readonly(neuron_ids.astype(np.int64, copy=False)),
            readonly(sources),
            readonly(targets),
            readonly(weights.astype(np.float32)),
            readonly(edge_groups),
            int(edge_groups.max(initial=-1) + 1),
            port_indexes,
            tuple(offsets),
            tuple(port.rule for port in self.spec.input_ports),
            readonly(
                np.searchsorted(neuron_ids, self.spec.output_head.neuron_ids).astype(np.int32)
            ),
            self.spec.dynamics,
            self.spec.parameter_policy,
            self.spec.dt,
            self.spec.output_head.output_width,
            release_gate=gate,
            release_threshold=threshold,
            release_group=group,
            release_group_initial=group_initial,
            spike_gate=self._spike_gate(graph.neurons.cell_types),
            egocentric_source_indexes=source_ego,
            egocentric_target_indexes=target_ego,
            egocentric_target_offsets=offsets_ego,
            plastic_edge_indexes=plastic,
            plastic_rate_group=rate_group,
            plastic_rate_count=rate_count,
            gate_source_indexes=gate_sources,
            plastic_sign=None
            if plastic is None
            else readonly(np.sign(weights[plastic]).astype(np.float32)),
            gate_open=self.spec.plasticity is not None and self.spec.plasticity.gate == "open",
            neuron_type_index=type_index,
            type_count=int(type_names.size),
        )

    def _plastic(
        self,
        neuron_ids: NDArray[np.integer],
        sources: NDArray[np.int32],
        targets: NDArray[np.int32],
        cell_types: NDArray[np.str_],
    ) -> tuple[NDArray[np.int32] | None, NDArray[np.int32] | None, int, NDArray[np.int32] | None]:
        rule = self.spec.plasticity
        if rule is None:
            return None, None, 0, None
        if not np.isin(rule.gate_source_ids, neuron_ids).all():
            raise ValueError("plastic gate sources contain neurons outside the network")
        source_mask = np.isin(neuron_ids, rule.source_ids)
        target_mask = np.isin(neuron_ids, rule.target_ids)
        edges = np.flatnonzero(source_mask[sources] & target_mask[targets])
        if edges.size == 0:
            raise ValueError("plastic synapses select no edges")
        _, group = np.unique(cell_types[sources[edges]], return_inverse=True)
        return (
            readonly(edges.astype(np.int32)),
            readonly(group.astype(np.int32)),
            int(group.max() + 1),
            readonly(np.searchsorted(neuron_ids, rule.gate_source_ids).astype(np.int32)),
        )

    def _spike_gate(self, cell_types: NDArray[np.str_]) -> NDArray[np.bool_] | None:
        spiking = self.spec.dynamics.spiking_types
        if not spiking:
            return None
        gate = np.isin(cell_types, list(spiking))
        if not gate.any():
            raise ValueError("spiking types name no cell type in the network")
        return readonly(gate)

    def _release_groups(
        self, cell_types: NDArray[np.str_]
    ) -> tuple[NDArray[np.int32] | None, NDArray[np.float32] | None]:
        dynamics = self.spec.dynamics
        if not dynamics.learn_release_thresholds:
            return None, None
        thresholds = dict(dynamics.release_thresholds)
        names = sorted(name for name in thresholds if name in set(cell_types.tolist()))
        position = {name: index for index, name in enumerate(names)}
        group = np.array([position.get(str(name), -1) for name in cell_types], dtype=np.int32)
        initial = np.array([thresholds[name] for name in names], dtype=np.float32)
        return readonly(group), readonly(initial)

    def _egocentric(
        self, neuron_ids: NDArray[np.integer]
    ) -> tuple[NDArray[np.int32] | None, NDArray[np.int32] | None, NDArray[np.float32] | None]:
        projection = self.spec.egocentric
        if projection is None:
            return None, None, None
        for name, ids in (("sources", projection.source_ids), ("targets", projection.target_ids)):
            if not np.isin(ids, neuron_ids).all():
                raise ValueError(f"egocentric {name} contain neurons outside the network")
        return (
            readonly(np.searchsorted(neuron_ids, projection.source_ids).astype(np.int32)),
            readonly(np.searchsorted(neuron_ids, projection.target_ids).astype(np.int32)),
            readonly(projection.target_offsets.astype(np.float32)),
        )

    def _release_gate(
        self, cell_types: NDArray[np.str_]
    ) -> tuple[NDArray[np.bool_] | None, NDArray[np.float32] | None]:
        thresholds = dict(self.spec.dynamics.release_thresholds)
        if not thresholds:
            return None, None
        gate = np.isin(cell_types, list(thresholds))
        if not gate.any():
            raise ValueError("release thresholds name no cell type in the network")
        values = np.array([thresholds.get(str(name), 0.0) for name in cell_types], np.float32)
        return readonly(gate), readonly(values)

    def _edge_groups(self, cell_types: NDArray[np.str_]) -> NDArray[np.int32]:
        graph = self.spec.network.subgraph()
        mode = self.spec.parameter_policy.edge_gain_mode
        if mode == "global":
            return np.zeros(graph.synapses.rows, dtype=np.int32)
        if mode == "per_edge":
            return np.arange(graph.synapses.rows, dtype=np.int32)
        sources = np.searchsorted(graph.neurons.neuron_ids, graph.synapses.source_ids)
        targets = np.searchsorted(graph.neurons.neuron_ids, graph.synapses.target_ids)
        pairs = np.stack((cell_types[sources], cell_types[targets]), axis=1)
        _, inverse = np.unique(pairs, axis=0, return_inverse=True)
        return inverse.astype(np.int32)

    def _validate_ids(self, known_ids: NDArray[np.integer]) -> None:
        for name, ids in (
            *((port.name, port.neuron_ids) for port in self.spec.input_ports),
            (self.spec.output_head.name, self.spec.output_head.neuron_ids),
        ):
            if not np.isin(ids, known_ids).all():
                raise ValueError(f"port or head {name!r} contains neurons outside the network")
