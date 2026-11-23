# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportUnknownParameterType=false, reportUnknownVariableType=false
# pyright: reportMissingParameterType=false
import jax
import jax.numpy as jnp
import numpy as np

from fly_brain.connectome import (
    BiologicalStatus,
    BrainCompiler,
    BrainModelSpec,
    BrainNetwork,
    BrainParameters,
    BrainState,
    ComponentResolver,
    ComponentRole,
    ComponentSpec,
    ConnectomeGraph,
    ConnectomeRelease,
    ExplicitIds,
    InjectionRule,
    InputPort,
    LeakyRateDynamics,
    NeuronTable,
    OutputHead,
    SynapseCountPolicy,
    SynapseTable,
)
from fly_brain.connectome.dynamics import ActivationName


def graph() -> ConnectomeGraph:
    return ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "12" * 32, "fixture://compiler", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 5),
            cell_types=np.array(["R7", "R8", "relay", "output"]),
            classes=np.array(["sensory", "sensory", "relay", "visual_projection"]),
            neuropils=np.array(["retina", "retina", "optic", "optic"]),
            neurotransmitters=np.array(["His", "His", "ACh", "ACh"]),
            sides=np.array(["L", "R", "L", "L"]),
        ),
        SynapseTable(
            source_ids=np.array([1, 2, 3]),
            target_ids=np.array([3, 3, 4]),
            counts=np.array([2, 6, 4]),
        ),
    )


def network(source: ConnectomeGraph) -> BrainNetwork:
    resolver = ComponentResolver(source)
    result = BrainNetwork(source)
    for name, ids, role in (
        ("sensory", (1, 2), ComponentRole.SENSORY),
        ("relay", (3,), ComponentRole.PROCESSING),
        ("output", (4,), ComponentRole.OUTPUT),
    ):
        result = result.with_component(
            resolver.resolve(
                ComponentSpec(
                    name,
                    ExplicitIds(ids),
                    role,
                    f"Fixture {name}",
                    BiologicalStatus.ANATOMICAL,
                )
            )
        )
    return result


def compiled_brain():
    source = graph()
    spec = BrainModelSpec(
        network(source),
        (
            InputPort(
                "receptors",
                np.array([1, 2]),
                InjectionRule.CLAMPED,
                BiologicalStatus.APPROXIMATION,
            ),
        ),
        OutputHead("localisation", np.array([4]), 2),
        LeakyRateDynamics(time_constant=1.0, activation="relu"),
    )
    return BrainCompiler(spec)


def test_compiler_plans_sparse_normalized_anatomy() -> None:
    compiler = compiled_brain()

    plan = compiler.plan()
    model = compiler.compile()

    assert plan.neuron_count == 4
    assert plan.edge_count == 3
    assert plan.input_width == 2
    assert plan.trainable_parameter_count == 9
    assert plan.disconnected_ports == ()
    np.testing.assert_allclose(model.anatomical_weights, [0.25, 0.75, 1.0])


def test_run_matches_repeated_steps_and_reset_is_deterministic() -> None:
    model = compiled_brain().compile()
    parameters = model.initialize_parameters(seed=3)
    initial = model.initialize_state(batch_size=2)
    inputs = jnp.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ]
    )

    run = model.run(parameters, initial, inputs)
    state = initial
    activities: list[jax.Array] = []
    outputs: list[jax.Array] = []
    for frame in inputs:
        result = model.step(parameters, state, frame)
        state = result.state
        activities.append(result.activity)
        outputs.append(result.output)

    np.testing.assert_allclose(run.final_state.activity, state.activity)
    np.testing.assert_allclose(run.activity, jnp.stack(activities))
    np.testing.assert_allclose(run.output, jnp.stack(outputs))
    repeated = model.run(parameters, model.initialize_state(2), inputs)
    np.testing.assert_allclose(run.output, repeated.output)


def test_compiled_execution_has_finite_nonzero_gradients() -> None:
    model = compiled_brain().compile()
    parameters = model.initialize_parameters(seed=4)
    inputs = jnp.ones((4, 1, 2), dtype=jnp.float32)

    def loss(candidate: BrainParameters):
        return jnp.square(model.run(candidate, model.initialize_state(1), inputs).output[-1]).sum()

    gradients = jax.grad(loss)(parameters)

    assert all(np.isfinite(np.asarray(value)).all() for value in gradients)
    assert float(jnp.linalg.norm(gradients.edge_gain)) > 0
    assert float(jnp.linalg.norm(gradients.readout_weights)) > 0


def test_compiler_rejects_neurons_outside_network() -> None:
    source = graph()
    spec = BrainModelSpec(
        network(source),
        (
            InputPort(
                "unknown",
                np.array([99]),
                InjectionRule.ADDITIVE,
                BiologicalStatus.APPROXIMATION,
            ),
        ),
        OutputHead("output", np.array([4]), 1),
    )

    with np.testing.assert_raises_regex(ValueError, "outside the network"):
        BrainCompiler(spec).plan()


def test_compiler_groups_and_bounds_edge_gains() -> None:
    base = compiled_brain().spec
    policy = SynapseCountPolicy(
        initial_edge_gain=1.0,
        train_neuron_bias=False,
        edge_gain_mode="cell_type_pair",
        maximum_edge_gain=2.0,
        use_neurotransmitter_signs=True,
    )
    compiler = BrainCompiler(
        BrainModelSpec(
            base.network,
            base.input_ports,
            base.output_head,
            base.dynamics,
            policy,
            base.dt,
        )
    )

    plan = compiler.plan()
    model = compiler.compile()
    parameters = model.initialize_parameters(seed=0)

    assert plan.trainable_parameter_count == 7
    assert model.edge_gain_count == 3
    np.testing.assert_allclose(parameters.edge_gain, np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(model.anatomical_weights, [-0.25, -0.75, 1.0])


def _loop_graph() -> ConnectomeGraph:
    base = graph()
    return ConnectomeGraph(
        base.release,
        base.neurons,
        SynapseTable(
            source_ids=np.array([1, 2, 3, 4]),
            target_ids=np.array([3, 3, 4, 3]),
            # The 4 -> 3 edge carries 80% of relay input, so the loop gain is 0.8 * gain**2.
            counts=np.array([1, 1, 4, 8]),
        ),
    )


def _signed_compiler(
    source: ConnectomeGraph, activation: ActivationName, gain: float
) -> BrainCompiler:
    spec = BrainModelSpec(
        network(source),
        (
            InputPort(
                "receptors",
                np.array([1, 2]),
                InjectionRule.CLAMPED,
                BiologicalStatus.APPROXIMATION,
            ),
        ),
        OutputHead("localisation", np.array([4]), 2),
        LeakyRateDynamics(time_constant=2.0, activation=activation),
        SynapseCountPolicy(initial_edge_gain=gain, use_neurotransmitter_signs=True),
    )
    return BrainCompiler(spec)


def _settled_activity(compiler: BrainCompiler, receptor_value: float, steps: int) -> np.ndarray:
    model = compiler.compile()
    parameters = model.initialize_parameters(seed=0)
    inputs = jnp.full((steps, 1, 2), receptor_value, dtype=jnp.float32)
    return np.asarray(model.run(parameters, model.initialize_state(1), inputs).activity)


def test_graded_dynamics_carry_inhibition_that_zero_baseline_relu_loses() -> None:
    graded = _signed_compiler(graph(), "graded", 1.0)
    relu = _signed_compiler(graph(), "relu", 1.0)

    dim, bright = (_settled_activity(graded, value, 8)[-1, 0] for value in (0.5, 2.0))
    relu_dim, relu_bright = (_settled_activity(relu, value, 8)[-1, 0] for value in (0.5, 2.0))

    # Histaminergic receptors inhibit the relay: brighter input hyperpolarises it further.
    assert bright[2] < dim[2] < 0
    # The excitatory relay passes that difference on to the output neuron.
    assert bright[3] < dim[3]
    # Zero-baseline ReLU clips the inhibited relay to zero for both inputs.
    assert relu_dim[2] == relu_bright[2] == 0
    assert relu_dim[3] == relu_bright[3]


def test_graded_dynamics_stay_bounded_where_relu_loops_diverge() -> None:
    graded = _settled_activity(_signed_compiler(_loop_graph(), "graded", 1.59), 1.0, 400)
    relu_model = BrainCompiler(
        BrainModelSpec(
            network(_loop_graph()),
            (
                InputPort(
                    "receptors",
                    np.array([1, 2]),
                    InjectionRule.CLAMPED,
                    BiologicalStatus.APPROXIMATION,
                ),
            ),
            OutputHead("localisation", np.array([4]), 2),
            LeakyRateDynamics(time_constant=2.0, activation="relu"),
            SynapseCountPolicy(initial_edge_gain=1.59),
        )
    )
    relu = _settled_activity(relu_model, 1.0, 400)

    assert np.isfinite(graded).all()
    assert np.abs(graded[:, 0, 2:]).max() <= 0.5 * 1.59 + 1e-5
    assert relu[-1, 0, 2:].max() > 1e6


def _threshold_compiler(thresholds: tuple[tuple[str, float], ...]) -> BrainCompiler:
    source = graph()
    excitatory = ConnectomeGraph(
        source.release,
        NeuronTable(
            neuron_ids=source.neurons.neuron_ids,
            cell_types=source.neurons.cell_types,
            classes=source.neurons.classes,
            neuropils=source.neurons.neuropils,
            neurotransmitters=np.array(["ACh", "ACh", "ACh", "ACh"]),
            sides=source.neurons.sides,
        ),
        source.synapses,
    )
    spec = BrainModelSpec(
        network(excitatory),
        (
            InputPort(
                "receptors",
                np.array([1, 2]),
                InjectionRule.CLAMPED,
                BiologicalStatus.APPROXIMATION,
            ),
        ),
        OutputHead("localisation", np.array([4]), 2),
        LeakyRateDynamics(time_constant=2.0, activation="graded", release_thresholds=thresholds),
        SynapseCountPolicy(use_neurotransmitter_signs=True),
    )
    return BrainCompiler(spec)


def test_thresholded_release_is_zero_at_rest_and_gates_weak_drive() -> None:
    dynamics = LeakyRateDynamics(activation="graded", release_thresholds=(("relay", 0.3),))
    state = jnp.array([[-0.5, 0.0, 0.1, 0.3, 0.6, 3.0]])

    graded = np.asarray(dynamics.release(state))
    gated = np.asarray(dynamics.thresholded_release(state, jnp.full(state.shape, 0.3)))

    assert abs(gated[0, 1]) < 1e-6
    assert np.all(np.abs(gated[0, :3]) < 0.01)
    assert gated[0, 4] > gated[0, 3] > gated[0, 2]
    assert gated.max() <= 0.5
    assert np.all(np.diff(gated[0]) >= -1e-7)
    np.testing.assert_allclose(graded, 0.5 * np.tanh(2 * np.asarray(state)), atol=1e-6)


def test_compiled_brain_gates_release_of_thresholded_cell_types() -> None:
    plain = _settled_activity(_threshold_compiler(()), 0.2, 12)[-1, 0]
    gated = _settled_activity(_threshold_compiler((("relay", 0.5),)), 0.2, 12)[-1, 0]
    strong = _settled_activity(_threshold_compiler((("relay", 0.5),)), 3.0, 12)[-1, 0]

    model = _threshold_compiler((("relay", 0.5),)).compile()
    assert model.release_gate is not None
    assert model.release_gate.tolist() == [False, False, True, False]
    # The relay is driven below threshold: its target hears it ungated but not gated.
    assert plain[2] == gated[2] > 0
    assert plain[3] > 0.01
    assert abs(gated[3]) < 0.01
    # Drive above threshold passes.
    assert strong[3] > 0.01


def test_release_thresholds_need_graded_dynamics_and_valid_settings() -> None:
    import pytest

    with pytest.raises(ValueError, match="graded"):
        LeakyRateDynamics(activation="tanh", release_thresholds=(("relay", 0.1),))
    with pytest.raises(ValueError, match="sharpness"):
        LeakyRateDynamics(activation="graded", release_sharpness=0.0)
    with pytest.raises(ValueError, match="unique"):
        LeakyRateDynamics(activation="graded", release_thresholds=(("a", 0.1), ("a", 0.2)))


def _egocentric_compiler(projection) -> BrainCompiler:
    from fly_brain.connectome import BrainModelSpec as Spec

    source = graph()
    spec = Spec(
        network(source),
        (
            InputPort(
                "receptors", np.array([1, 2]), InjectionRule.CLAMPED, BiologicalStatus.APPROXIMATION
            ),
        ),
        OutputHead("localisation", np.array([4]), 2),
        LeakyRateDynamics(time_constant=2.0, activation="graded"),
        SynapseCountPolicy(),
        egocentric=projection,
    )
    return BrainCompiler(spec)


def test_egocentric_projection_adds_offset_weighted_drive() -> None:
    from fly_brain.connectome.ports import EgocentricProjection

    projection = EgocentricProjection(
        source_ids=np.array([3]),
        target_ids=np.array([3, 4]),
        target_offsets=np.array([0.0, np.pi / 2]),
    )
    model = _egocentric_compiler(projection).compile()
    parameters = model.initialize_parameters(seed=0)
    state = BrainState(jnp.array([[0.0, 0.0, 0.4, 0.0]]))
    inputs = jnp.zeros((1, 2))
    release = float(0.5 * np.tanh(2 * 0.4))

    def drive_on_targets(weights: list[list[float]]) -> np.ndarray:
        with_weights = parameters._replace(egocentric_weights=jnp.asarray(weights))
        without = parameters._replace(egocentric_weights=jnp.zeros((1, 2)))
        a = np.asarray(model.step(with_weights, state, inputs).activity)[0]
        b = np.asarray(model.step(without, state, inputs).activity)[0]
        return (a - b)[[2, 3]] / model.dt * model.dynamics.time_constant

    assert parameters.egocentric_weights.shape == (1, 2)
    np.testing.assert_allclose(drive_on_targets([[1.0, 0.0]]), [release, 0.0], atol=1e-6)
    np.testing.assert_allclose(drive_on_targets([[0.0, 1.0]]), [0.0, release], atol=1e-6)


def test_brains_without_egocentric_projection_ignore_the_parameter() -> None:
    model = compiled_brain().compile()
    parameters = model.initialize_parameters(seed=0)

    assert parameters.egocentric_weights.shape == (0, 2)
    assert model.egocentric_source_indexes is None


def _with_input_totals(totals) -> ConnectomeGraph:
    base = graph()
    neurons = base.neurons
    return ConnectomeGraph(
        base.release,
        NeuronTable(
            neuron_ids=neurons.neuron_ids,
            cell_types=neurons.cell_types,
            classes=neurons.classes,
            neuropils=neurons.neuropils,
            neurotransmitters=neurons.neurotransmitters,
            sides=neurons.sides,
            input_synapse_counts=totals,
        ),
        base.synapses,
    )


def _normalised_compiler(source: ConnectomeGraph, mode: str) -> BrainCompiler:
    spec = BrainModelSpec(
        network(source),
        (
            InputPort(
                "receptors", np.array([1, 2]), InjectionRule.CLAMPED, BiologicalStatus.APPROXIMATION
            ),
        ),
        OutputHead("localisation", np.array([4]), 2),
        LeakyRateDynamics(time_constant=1.0, activation="relu"),
        SynapseCountPolicy(weight_normalization=mode),  # pyright: ignore[reportArgumentType]
    )
    return BrainCompiler(spec)


def test_full_normalization_divides_by_whole_connectome_input() -> None:
    # Edges 1->3 (2), 2->3 (6), 3->4 (4). In the full connectome neuron 3 hears 16 synapses and
    # neuron 4 hears 10, so loaded inputs are only part of their input.
    source = _with_input_totals(np.array([0, 0, 16, 10]))

    loaded = _normalised_compiler(source, "loaded").compile().anatomical_weights
    full = _normalised_compiler(source, "full").compile().anatomical_weights

    np.testing.assert_allclose(loaded, [2 / 8, 6 / 8, 4 / 4])
    np.testing.assert_allclose(full, [2 / 16, 6 / 16, 4 / 10])


def test_full_normalization_needs_input_counts_covering_loaded_input() -> None:
    import pytest

    with pytest.raises(ValueError, match="input_synapse_counts"):
        _normalised_compiler(graph(), "full").compile()
    with pytest.raises(ValueError, match="smaller than"):
        _normalised_compiler(_with_input_totals(np.array([0, 0, 4, 10])), "full").compile()


def test_neuron_table_selection_keeps_input_counts() -> None:
    table = _with_input_totals(np.array([0, 0, 16, 10])).neurons

    chosen = table.select(np.array([False, True, True, False]))

    assert chosen.input_synapse_counts is not None
    assert chosen.input_synapse_counts.tolist() == [0, 16]


def test_plastic_synapses_store_a_pattern_while_the_gate_is_open(plastic_brain) -> None:  # pyright: ignore[reportMissingParameterType]
    model = plastic_brain()
    parameters = model.initialize_parameters(seed=0)._replace(
        plastic_log_rate=jnp.zeros(1),
        plastic_threshold=jnp.zeros(1),
        plastic_log_decay=jnp.asarray([-10.0]),
        gate_weights=jnp.asarray([[40.0]]),
        gate_bias=jnp.asarray([-12.0]),
    )
    # inputs: [T, V] clamped, then additive drive on G1. Write 20 steps (gate open, G1 driven),
    # then hold 20 steps (gate closed, no drive).
    write = jnp.tile(jnp.array([[0.8, 0.8, 1.0]]), (20, 1, 1))
    hold = jnp.tile(jnp.array([[0.8, 0.0, 0.0]]), (20, 1, 1))
    state = model.initialize_state(1)
    after_write = model.run(parameters, state, write).final_state
    # The gate reads the previous step's release, so the first hold step still writes once.
    after_lag = model.run(parameters, after_write, hold[:1]).final_state
    after_hold = model.run(parameters, after_lag, hold[1:]).final_state

    assert model.plastic_edge_indexes is not None
    assert after_write.fast.shape == (1, 2)
    fast_write = np.asarray(after_lag.fast)[0]
    fast_hold = np.asarray(after_hold.fast)[0]
    order = np.argsort(np.asarray(model.target_indexes)[np.asarray(model.plastic_edge_indexes)])
    g1_weight, g2_weight = fast_write[order]
    assert g1_weight > g2_weight + 0.05  # the driven goal neuron's synapse strengthened
    np.testing.assert_allclose(fast_hold, fast_write, atol=1e-3)  # gate closed: it persists
    activity = np.asarray(after_hold.activity)[0]
    assert activity[1] > activity[2]  # tonic T drive now favours G1 without any G1 input


def test_brains_without_plasticity_have_empty_fast_state() -> None:
    model = compiled_brain().compile()

    assert model.initialize_state(3).fast.shape == (3, 0)
    assert model.initialize_parameters(0).plastic_log_rate.shape == (0,)


def test_plastic_brain_has_finite_gradients(plastic_brain) -> None:  # pyright: ignore[reportMissingParameterType]
    model = plastic_brain()
    parameters = model.initialize_parameters(seed=0)
    inputs = jnp.tile(jnp.array([[0.8, 0.8, 1.0]]), (6, 1, 1))

    def loss(p: BrainParameters) -> jax.Array:
        return jnp.sum(model.run(p, model.initialize_state(1), inputs).output ** 2)

    gradients = jax.grad(loss)(parameters)

    assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(gradients))
    assert float(jnp.abs(gradients.gate_weights).sum()) > 0


def test_learned_release_thresholds_are_trainable_per_cell_type() -> None:
    import pytest

    learned = BrainCompiler(
        BrainModelSpec(
            network(graph()),
            (
                InputPort(
                    "receptors",
                    np.array([1, 2]),
                    InjectionRule.CLAMPED,
                    BiologicalStatus.APPROXIMATION,
                ),
            ),
            OutputHead("localisation", np.array([4]), 2),
            LeakyRateDynamics(
                time_constant=2.0,
                activation="graded",
                release_thresholds=(("relay", -0.1), ("output", 0.2)),
                learn_release_thresholds=True,
            ),
            SynapseCountPolicy(),
        )
    ).compile()
    parameters = learned.initialize_parameters(0)

    np.testing.assert_allclose(np.asarray(parameters.release_threshold), [0.2, -0.1])
    assert learned.release_group is not None
    assert learned.release_group.tolist() == [-1, -1, 1, 0]
    state = learned.initialize_state(1)._replace(activity=jnp.array([[0.0, 0.0, 0.3, 0.0]]))
    inputs = jnp.ones((1, 2))

    def loss(threshold: jax.Array) -> jax.Array:
        p = parameters._replace(release_threshold=threshold)
        return jnp.sum(learned.step(p, state, inputs).output ** 2)

    gradient = jax.grad(loss)(parameters.release_threshold)
    assert float(jnp.abs(gradient[1])) > 0  # the relay's threshold shapes its release
    fixed = compiled_brain().compile()
    assert fixed.initialize_parameters(0).release_threshold.shape == (0,)
    with pytest.raises(ValueError, match="learn"):
        LeakyRateDynamics(activation="graded", learn_release_thresholds=True)


def _spiking_brain() -> BrainCompiler:
    return BrainCompiler(
        BrainModelSpec(
            network(graph()),
            (
                InputPort(
                    "receptors",
                    np.array([1, 2]),
                    InjectionRule.CLAMPED,
                    BiologicalStatus.APPROXIMATION,
                ),
            ),
            OutputHead("localisation", np.array([4]), 2),
            LeakyRateDynamics(
                time_constant=2.0,
                activation="graded",
                release_thresholds=(("relay", 0.2),),
                spiking_types=("relay",),
            ),
            SynapseCountPolicy(use_neurotransmitter_signs=False),
        )
    )


def test_spiking_neurons_fire_intermittently_and_reset() -> None:
    model = _spiking_brain().compile()
    parameters = model.initialize_parameters(0)

    def relay_spikes(drive: float) -> np.ndarray:
        inputs = jnp.full((60, 1, 2), drive, dtype=jnp.float32)
        activity = np.asarray(model.run(parameters, model.initialize_state(1), inputs).activity)
        release = np.asarray(model.release(jnp.asarray(activity[:, 0])))
        return release[:, 2]

    weak, strong = relay_spikes(0.3), relay_spikes(1.0)

    assert model.spike_gate is not None
    assert model.spike_gate.tolist() == [False, False, True, False]
    assert set(np.round(strong, 6).tolist()) <= {0.0, 0.5}  # all-or-none
    assert 0 < (strong > 0).sum() < strong.size  # fires, then resets
    assert (strong > 0).sum() > (weak > 0).sum()  # stronger drive, more spikes


def test_spiking_neurons_pass_surrogate_gradients() -> None:
    model = _spiking_brain().compile()
    parameters = model.initialize_parameters(0)
    inputs = jnp.full((30, 1, 2), 0.8, dtype=jnp.float32)

    def loss(p: BrainParameters) -> jax.Array:
        return jnp.sum(model.run(p, model.initialize_state(1), inputs).output ** 2)

    gradients = jax.grad(loss)(parameters)

    assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(gradients))
    assert float(jnp.abs(gradients.edge_gain).sum()) > 0


def test_inhibitory_plastic_synapses_weaken_onto_active_targets(plastic_brain) -> None:  # pyright: ignore[reportMissingParameterType]
    # The same write as the excitatory test, with the tangential made glutamatergic
    # (inhibitory): the driven goal neuron should be released from inhibition, so its synapse's
    # fast weight falls below the undriven one's.
    model = plastic_brain(inhibitory=True)
    parameters = model.initialize_parameters(seed=0)._replace(
        plastic_log_rate=jnp.zeros(1),
        plastic_threshold=jnp.zeros(1),
        plastic_log_decay=jnp.asarray([-10.0]),
        gate_weights=jnp.asarray([[40.0]]),
        gate_bias=jnp.asarray([-12.0]),
    )
    write = jnp.tile(jnp.array([[0.8, 0.8, 1.0]]), (20, 1, 1))

    after = model.run(parameters, model.initialize_state(1), write).final_state

    assert model.plastic_sign is not None
    assert model.plastic_sign.tolist() == [-1.0, -1.0]
    order = np.argsort(np.asarray(model.target_indexes)[np.asarray(model.plastic_edge_indexes)])
    driven, undriven = np.asarray(after.fast)[0][order]
    assert driven < undriven - 0.05
