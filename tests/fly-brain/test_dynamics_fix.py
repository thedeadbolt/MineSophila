"""ADR 0037: count weights, free log gains and per-type resting potentials and time constants."""

# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from fly_brain.connectome import (
    BiologicalStatus,
    BrainCompiler,
    BrainModelSpec,
    BrainNetwork,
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


def compiler(policy: SynapseCountPolicy, dynamics: LeakyRateDynamics) -> BrainCompiler:
    # Two receptors feed two relays of one type, which feed one output.
    source = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "3d" * 32, "fixture://dynamics", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 6),
            cell_types=np.array(["R7", "R8", "relay", "relay", "output"]),
            classes=np.array(["sensory", "sensory", "relay", "relay", "visual_projection"]),
            neuropils=np.full(5, "optic"),
            neurotransmitters=np.array(["ACh", "ACh", "ACh", "GABA", "ACh"]),
            sides=np.full(5, "L"),
        ),
        SynapseTable(np.array([1, 2, 3, 4]), np.array([3, 4, 5, 5]), np.array([2, 6, 4, 8])),
    )
    resolver = ComponentResolver(source)
    network = BrainNetwork(source)
    for name, ids, role in (
        ("sensory", (1, 2), ComponentRole.SENSORY),
        ("relay", (3, 4), ComponentRole.PROCESSING),
        ("output", (5,), ComponentRole.OUTPUT),
    ):
        network = network.with_component(
            resolver.resolve(
                ComponentSpec(name, ExplicitIds(ids), role, name, BiologicalStatus.ANATOMICAL)
            )
        )
    spec = BrainModelSpec(
        network,
        (
            InputPort(
                "receptors", np.array([1, 2]), InjectionRule.CLAMPED, BiologicalStatus.APPROXIMATION
            ),
        ),
        OutputHead("out", np.array([5]), 1),
        dynamics,
        policy,
    )
    return BrainCompiler(spec)


def test_count_weights_keep_the_synapse_counts_with_their_signs() -> None:
    brain = compiler(
        SynapseCountPolicy(weight_normalization="counts", use_neurotransmitter_signs=True),
        LeakyRateDynamics(time_constant=2.0, activation="graded"),
    ).compile()

    # Not divided by each target's total input; GABA is inhibitory.
    np.testing.assert_allclose(brain.anatomical_weights, [2.0, 6.0, 4.0, -8.0])


def test_log_gains_are_positive_unbounded_and_start_at_the_initial_gain() -> None:
    brain = compiler(
        SynapseCountPolicy(initial_edge_gain=0.01, gain_parameterization="log"),
        LeakyRateDynamics(time_constant=2.0, activation="graded"),
    ).compile()
    parameters = brain.initialize_parameters(0)

    np.testing.assert_allclose(brain.effective_edge_gain(parameters), 0.01, rtol=1e-6)
    big = parameters._replace(edge_gain=jnp.full_like(parameters.edge_gain, np.log(50.0)))
    np.testing.assert_allclose(brain.effective_edge_gain(big), 50.0, rtol=1e-5)
    with pytest.raises(ValueError, match="gain_parameterization"):
        SynapseCountPolicy(gain_parameterization="cubic")  # pyright: ignore[reportArgumentType]


def test_each_cell_type_has_one_resting_potential_and_one_time_constant() -> None:
    brain = compiler(
        SynapseCountPolicy(),
        LeakyRateDynamics(time_constant=2.0, activation="graded", type_parameters=True),
    ).compile()
    parameters = brain.initialize_parameters(0)

    # Three types: output, relay, and the clamped receptors' R7 and R8.
    assert parameters.type_bias.shape == (brain.type_count,)
    assert brain.type_count == 4
    np.testing.assert_allclose(brain.time_constants(parameters), 2.0, rtol=1e-5)
    relay = int(np.unique(np.asarray(brain.neuron_type_index)[2:4]).size)
    assert relay == 1  # both relays share their type's parameters

    # A resting potential moves the relay type's state with no input.
    assert brain.neuron_type_index is not None
    relay_type = int(brain.neuron_type_index[2])
    biased = parameters._replace(type_bias=parameters.type_bias.at[relay_type].set(0.5))
    state = brain.initialize_state(1)
    rest = brain.step(parameters, state, jnp.zeros((1, 2))).activity
    shifted = brain.step(biased, state, jnp.zeros((1, 2))).activity
    assert float(shifted[0, 2]) > float(rest[0, 2])
    assert float(shifted[0, 3]) > float(rest[0, 3])
    assert float(shifted[0, 4]) == pytest.approx(float(rest[0, 4]))


def test_calibration_moves_each_type_toward_the_target_activity_within_bounds() -> None:
    from fly_brain.connectome.calibration import calibration_factors

    measured = {"quiet": 0.001, "loud": 0.4, "fine": 0.1, "dead": 0.0}

    factors = calibration_factors(measured, target=0.1, exponent=1.0, bounds=(0.25, 4.0))

    assert factors == {"quiet": 4.0, "loud": 0.25, "fine": 1.0, "dead": 4.0}
    assert calibration_factors({"x": 0.025}, target=0.1, exponent=0.5, bounds=(0.1, 10))["x"] == (
        pytest.approx(2.0)
    )


def test_type_input_scales_multiply_the_gains_of_a_target_types_inputs() -> None:
    from fly_brain.connectome.calibration import scale_type_inputs

    brain = compiler(
        SynapseCountPolicy(edge_gain_mode="cell_type_pair", gain_parameterization="log"),
        LeakyRateDynamics(time_constant=2.0, activation="graded"),
    ).compile()
    types = np.array(["R7", "R8", "relay", "relay", "output"])
    parameters = brain.initialize_parameters(0)

    scaled = scale_type_inputs(parameters, brain, types, {"output": 3.0})

    before = np.asarray(brain.effective_edge_gain(parameters))
    after = np.asarray(brain.effective_edge_gain(scaled))
    into_output = np.unique(brain.edge_group_indexes[types[brain.target_indexes] == "output"])
    others = np.setdiff1d(np.arange(before.size), into_output)
    np.testing.assert_allclose(after[into_output], 3.0 * before[into_output], rtol=1e-5)
    np.testing.assert_allclose(after[others], before[others], rtol=1e-6)


def test_calibration_can_leave_the_recurrent_edges_within_a_stage_alone() -> None:
    from fly_brain.connectome.calibration import scale_type_inputs

    brain = compiler(
        SynapseCountPolicy(edge_gain_mode="cell_type_pair", gain_parameterization="log"),
        LeakyRateDynamics(time_constant=2.0, activation="graded"),
    ).compile()
    types = np.array(["R7", "R8", "relay", "relay", "output"])
    parameters = brain.initialize_parameters(0)
    # relay and output in one stage: the relay -> output edges are within it.
    stage = {"R7": "eye", "R8": "eye", "relay": "deep", "output": "deep"}

    scaled = scale_type_inputs(parameters, brain, types, {"output": 3.0, "relay": 2.0}, stage)

    before = np.asarray(brain.effective_edge_gain(parameters))
    after = np.asarray(brain.effective_edge_gain(scaled))
    target, source = types[brain.target_indexes], types[brain.source_indexes]
    into_relay = np.unique(brain.edge_group_indexes[target == "relay"])  # from the eye
    within = np.unique(brain.edge_group_indexes[(target == "output") & (source == "relay")])
    np.testing.assert_allclose(after[into_relay], 2.0 * before[into_relay], rtol=1e-5)
    np.testing.assert_allclose(after[within], before[within], rtol=1e-6)


def test_activity_spread_separates_silent_working_and_saturated_neurons() -> None:
    from fly_brain.connectome.calibration import activity_spread

    # Per-neuron mean |activity| and the fraction of frames each spent saturated.
    level = np.array([0.0, 0.001, 0.1, 0.12, 0.49])
    saturated = np.array([0.0, 0.0, 0.0, 0.1, 0.9])

    spread = activity_spread(level, saturated, silent_below=0.01, saturated_above=0.5)

    assert spread["silent_fraction"] == pytest.approx(0.4)
    assert spread["mostly_saturated_fraction"] == pytest.approx(0.2)
    assert spread["median"] == pytest.approx(0.1)
    assert spread["p10"] < spread["median"] < spread["p90"]


def test_type_moments_give_each_types_mean_state_and_its_frame_to_frame_spread() -> None:
    from fly_brain.connectome.calibration import type_moments

    # Two neurons of type "a" over four frames; one constant, one varying.
    states = np.array([[0.5, 0.0], [0.5, 2.0], [0.5, 0.0], [0.5, 2.0]])
    total, squares = states.sum(axis=0), (states**2).sum(axis=0)

    moments = type_moments(total, squares, 4, {"a": np.array([0, 1])})

    mean, spread = moments["a"]
    assert mean == pytest.approx(0.75)  # mean of the neuron means 0.5 and 1.0
    assert spread == pytest.approx(0.5)  # mean of the neuron stds 0.0 and 1.0


def test_resting_potential_shifts_set_a_types_bias_by_name() -> None:
    from fly_brain.connectome.calibration import shift_type_bias

    brain = compiler(
        SynapseCountPolicy(),
        LeakyRateDynamics(time_constant=2.0, activation="graded", type_parameters=True),
    ).compile()
    types = np.array(["R7", "R8", "relay", "relay", "output"])
    parameters = brain.initialize_parameters(0)

    shifted = shift_type_bias(parameters, brain, types, {"relay": -0.3})

    assert brain.neuron_type_index is not None
    relay = int(brain.neuron_type_index[2])
    output = int(brain.neuron_type_index[4])
    assert float(shifted.type_bias[relay]) == pytest.approx(-0.3)
    assert float(shifted.type_bias[output]) == pytest.approx(0.0)
    plain = compiler(SynapseCountPolicy(), LeakyRateDynamics(activation="graded")).compile()
    plain_parameters = plain.initialize_parameters(0)
    with pytest.raises(ValueError, match="type_parameters"):
        shift_type_bias(plain_parameters, plain, types, {"relay": 0.1})


def test_saturated_types_are_scaled_down_whatever_their_spread() -> None:
    from fly_brain.connectome.calibration import limit_saturation

    factors = {"quiet": 3.0, "loud": 2.0, "fine": 0.9}
    saturated = {"quiet": 0.0, "loud": 0.3, "fine": 0.01}

    limited = limit_saturation(factors, saturated, maximum=0.05, shrink=0.8)

    assert limited == {"quiet": 3.0, "loud": 0.8, "fine": 0.9}


def test_centring_splits_into_a_type_part_and_each_neurons_remainder() -> None:
    from fly_brain.connectome.calibration import centring_shifts

    mean_state = np.array([0.0, 0.0, 0.6, 0.2, 0.5])
    centre = np.array([0.0, 0.0, 0.0, 0.0, 0.2])  # the output is gated at 0.2
    index_of = {"relay": np.array([2, 3]), "output": np.array([4])}

    type_shift, neuron_shift = centring_shifts(mean_state, centre, index_of, damping=1.0)

    assert type_shift == pytest.approx({"relay": -0.4, "output": -0.3})
    # Relay neurons sit at 0.6 and 0.2 around their type's 0.4: remainders -0.2 and +0.2.
    np.testing.assert_allclose(neuron_shift, [0.0, 0.0, -0.2, 0.2, 0.0], atol=1e-12)


def test_neuron_shifts_load_by_neuron_id_into_the_fixed_neuron_bias(tmp_path: Path) -> None:
    from fly_brain.connectome.calibration import load_neuron_shift, save_neuron_shift

    brain = compiler(
        SynapseCountPolicy(train_neuron_bias=False),
        LeakyRateDynamics(time_constant=2.0, activation="graded"),
    ).compile()
    shift = np.array([0.0, 0.0, -0.2, 0.2, 0.1])
    path = tmp_path / "rest.npz"
    save_neuron_shift(path, brain.neuron_ids[::-1], shift[::-1])  # any order, keyed by id

    parameters = load_neuron_shift(path, brain, brain.initialize_parameters(0))

    np.testing.assert_allclose(np.asarray(parameters.neuron_bias), shift, atol=1e-7)
