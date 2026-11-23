# pyright: reportUnknownMemberType=false
from collections.abc import Callable

import numpy as np
import pytest

from fly_brain.connectome import (
    BiologicalStatus,
    BrainCompiler,
    BrainModelSpec,
    BrainNetwork,
    CompiledBrain,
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
from fly_brain.models import (
    ConnectomeClipModel,
    ConnectomeClipTrainingConfig,
    ConnectomeModelConfig,
    TemporalBatch,
    self_motion_port_values,
    train_connectome_clips,
)


def compiled_brain():
    source = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "78" * 32, "fixture://clips", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 6),
            cell_types=np.array(["R7", "R8", "relay", "ring", "output"]),
            classes=np.array(["sensory", "sensory", "relay", "CX", "visual_projection"]),
            neuropils=np.array(["retina", "retina", "optic", "EB", "optic"]),
            neurotransmitters=np.array(["ACh", "ACh", "ACh", "ACh", "ACh"]),
            sides=np.array(["L", "R", "L", "L", "L"]),
        ),
        SynapseTable(
            source_ids=np.array([1, 2, 3, 4, 4]),
            target_ids=np.array([3, 3, 4, 4, 5]),
            counts=np.array([2, 6, 4, 6, 4]),
        ),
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
    return BrainCompiler(
        BrainModelSpec(
            network,
            (
                InputPort(
                    "receptors", np.array([1, 2]), InjectionRule.CLAMPED, BiologicalStatus.LEARNED
                ),
            ),
            OutputHead("localisation", np.array([4, 5]), 4),
            LeakyRateDynamics(time_constant=2.0, activation="graded"),
            SynapseCountPolicy(
                initial_edge_gain=1.0,
                train_neuron_bias=False,
                edge_gain_mode="cell_type_pair",
                maximum_edge_gain=4.0,
            ),
        )
    ).compile()


def clips(rows: int = 6, steps: int = 7) -> TemporalBatch:
    rng = np.random.default_rng(0)
    features = np.zeros((rows, steps, 2), dtype=np.float32)
    presence = np.zeros((rows, steps), dtype=np.float32)
    direction = np.zeros((rows, steps, 3), dtype=np.float32)
    for row in range(rows):
        if row % 2 == 0:
            features[row, :, 0] = rng.uniform(0.5, 1.0, steps)
            presence[row] = 1.0
            direction[row] = [1.0, 0.0, 0.0]
    mask = np.ones((rows, steps), dtype=np.bool_)
    mask[1, 5:] = False
    return TemporalBatch(features, mask, presence, direction)


def test_clip_model_truncation_changes_gradients_not_predictions() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    parameters = model.initialize(seed=1)
    batch = clips()

    whole = model.run(parameters, batch.features, batch.time_mask)
    chunked = model.run(parameters, batch.features, batch.time_mask, truncation_steps=3)

    assert whole.presence_probability.shape == batch.time_mask.shape
    np.testing.assert_allclose(chunked.presence_probability, whole.presence_probability, rtol=1e-6)
    np.testing.assert_allclose(chunked.direction, whole.direction, atol=1e-6)


def test_clip_model_carries_state_across_frames() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=1)
    parameters = model.initialize(seed=1)
    features = np.zeros((1, 4, 2), dtype=np.float32)
    features[0, 0, 0] = 1.0
    mask = np.ones((1, 4), dtype=np.bool_)

    pulse = model.run(parameters, features, mask)
    silent = model.run(parameters, np.zeros_like(features), mask)

    # A pulse on the first frame still changes the output three frames later.
    assert not np.allclose(pulse.direction[0, 3], silent.direction[0, 3])


def test_clip_readout_normalization_folds_into_plain_parameters() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    parameters = model.initialize(seed=2)
    batch = clips()

    normalized = model.with_readout_normalization(parameters, batch.features, batch.time_mask)
    expected = normalized.run(parameters, batch.features, batch.time_mask)
    actual = model.run(
        normalized.fold_readout_normalization(parameters), batch.features, batch.time_mask
    )

    np.testing.assert_allclose(
        actual.presence_probability, expected.presence_probability, rtol=1e-5
    )


def test_clip_training_reduces_loss_and_rejects_bad_settings() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    batch = clips()
    config = ConnectomeClipTrainingConfig(
        steps=60, batch_size=4, learning_rate=0.05, weight_decay=0.0, truncation_steps=4, seed=0
    )

    reports: list[tuple[int, float]] = []

    result = train_connectome_clips(
        model,
        batch,
        config,
        progress=lambda step, loss: reports.append((step, loss)),
        progress_interval=25,
    )

    assert [step for step, _ in reports] == [25, 50, 60]
    assert np.mean(result.losses[-10:]) < np.mean(result.losses[:10])
    assert np.isfinite(result.losses).all()
    with pytest.raises(ValueError, match="truncation"):
        ConnectomeClipTrainingConfig(truncation_steps=0)


def test_self_motion_port_values_sign_yaw_by_brain_side() -> None:
    context = np.zeros((1, 2, 4), dtype=np.float32)
    context[0, :, 3] = [10.0, -5.0]
    signs = np.array([1.0, -1.0, 1.0], dtype=np.float32)

    values = self_motion_port_values(context, yaw_index=3, signs=signs, scale=0.1)

    np.testing.assert_allclose(values[0], [[1.0, -1.0, 1.0], [-0.5, 0.5, -0.5]])
    with pytest.raises(ValueError, match="yaw"):
        self_motion_port_values(context, yaw_index=4, signs=signs, scale=0.1)


def test_self_motion_scale_is_configurable_and_positive() -> None:
    assert ConnectomeModelConfig().self_motion_scale == 0.1
    assert ConnectomeModelConfig(self_motion_scale=0.002).self_motion_scale == 0.002
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="self_motion_scale"):
            ConnectomeModelConfig(self_motion_scale=bad)


def test_clip_activity_returns_chosen_neurons_per_frame() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    parameters = model.initialize(seed=1)
    batch = clips()
    readout = model.brain.readout_indexes

    activity = model.activity(parameters, batch.features, batch.time_mask, readout)
    raw = activity @ np.asarray(parameters.readout_weights) + np.asarray(parameters.readout_bias)
    prediction = model.run(parameters, batch.features, batch.time_mask)

    assert activity.shape == (*batch.time_mask.shape, readout.size)
    np.testing.assert_allclose(
        1 / (1 + np.exp(-raw[..., 0])), prediction.presence_probability, rtol=1e-5
    )
    with pytest.raises(ValueError, match="neuron"):
        model.activity(parameters, batch.features, batch.time_mask, np.array([99]))


def test_existing_fixture_brain_output_is_pinned() -> None:
    model = ConnectomeClipModel(compiled_brain(), 2)
    batch = clips()

    prediction = model.run(model.initialize(0), batch.features[:2], batch.time_mask[:2])

    assert model.brain.edge_gain_count == 5
    np.testing.assert_allclose(
        prediction.presence_probability[0],
        [0.5, 0.507762, 0.515862, 0.5212, 0.524421, 0.527828, 0.530712],
        atol=2e-6,
    )
    np.testing.assert_allclose(
        prediction.direction[0, -1], [0.772278, -0.586732, 0.243581], atol=2e-6
    )


def test_clip_model_reports_fast_weights_per_frame() -> None:
    model = ConnectomeClipModel(compiled_brain(), 2)
    batch = clips()

    fast = model.fast_weights(model.initialize(0), batch.features[:2], batch.time_mask[:2])

    assert fast.shape == (2, batch.features.shape[1], 0)


def test_probe_run_erases_and_permutes_fast_weights_at_flagged_frames(
    plastic_brain: Callable[..., CompiledBrain],
) -> None:
    import jax.numpy as jnp

    model = ConnectomeClipModel(plastic_brain(output_width=4), 1)
    parameters = model.initialize(0)._replace(
        plastic_log_rate=jnp.zeros(1),
        plastic_threshold=jnp.zeros(1),
        plastic_log_decay=jnp.asarray([-10.0]),
        gate_weights=jnp.asarray([[40.0]]),
        gate_bias=jnp.asarray([-12.0]),
    )
    values = np.tile(np.array([0.8, 0.8, 1.0], dtype=np.float32), (1, 8, 1))
    mask = np.ones((1, 8), dtype=np.bool_)
    erase = np.zeros((1, 8), dtype=np.bool_)
    erase[0, 5] = True

    plain = model.probe(parameters, values, mask, np.array([1, 2]))
    erased = model.probe(parameters, values, mask, np.array([1, 2]), erase_fast=erase)
    swapped = model.probe(
        parameters, values, mask, np.array([1, 2]), permute_fast=erase, permutation=np.array([1, 0])
    )

    assert plain.fast.shape == (1, 8, 2)
    assert plain.readout.shape == (1, 8, 4)
    np.testing.assert_allclose(erased.fast[0, 4], plain.fast[0, 4])
    assert np.abs(erased.fast[0, 5]).max() < np.abs(plain.fast[0, 5]).max() / 2
    np.testing.assert_allclose(swapped.fast[0, 4], plain.fast[0, 4])
    assert not np.allclose(swapped.fast[0, 5], plain.fast[0, 5])


def test_release_readout_reads_presynaptic_release_of_readout_neurons() -> None:
    brain = compiled_brain()
    state_model = ConnectomeClipModel(brain, 2)
    release_model = ConnectomeClipModel(brain, 2, readout_signal="release")
    batch = clips()
    parameters = state_model.initialize(0)
    readout = np.asarray(brain.readout_indexes)

    states = state_model.activity(parameters, batch.features[:2], batch.time_mask[:2], readout)
    probe = release_model.probe(parameters, batch.features[:2], batch.time_mask[:2], readout)

    expected = (0.5 * np.tanh(2.0 * states)) @ np.asarray(parameters.readout_weights) + np.asarray(
        parameters.readout_bias
    )
    np.testing.assert_allclose(probe.readout, expected, atol=1e-5)
    with pytest.raises(ValueError, match="readout_signal"):
        ConnectomeClipModel(brain, 2, readout_signal="spikes")  # pyright: ignore[reportArgumentType]


def test_goal_auxiliary_adds_a_weighted_goal_phase_term() -> None:
    import jax.numpy as jnp

    from fly_brain.models.connectome_clips import GoalAuxiliary, _loss  # pyright: ignore[reportPrivateUsage]

    brain = compiled_brain()
    batch = clips()
    angles = np.array([0.0, np.pi / 2])
    auxiliary = GoalAuxiliary(
        heading_indexes=np.array([2, 3]),
        heading_angles=angles,
        goal_indexes=np.array([3, 4]),
        goal_angles=angles,
        bump_gain=0.5,
        weight=2.0,
    )
    plain = ConnectomeClipModel(brain, 2)
    with_goal = ConnectomeClipModel(brain, 2, goal_auxiliary=auxiliary)
    zero = ConnectomeClipModel(brain, 2, goal_auxiliary=auxiliary._replace(weight=0.0))
    parameters = plain.initialize(0)
    args = tuple(
        jnp.asarray(x) for x in (batch.features, batch.time_mask, batch.presence, batch.direction)
    )

    base = float(_loss(parameters, *args, model=plain, truncation_steps=4))
    unweighted = float(_loss(parameters, *args, model=zero, truncation_steps=4))
    weighted = float(_loss(parameters, *args, model=with_goal, truncation_steps=4))

    assert unweighted == pytest.approx(base, rel=1e-6)
    assert weighted > base
    assert weighted - base <= 2.0 * 2.0 + 1e-6  # the phase term lies in [0, 2]
