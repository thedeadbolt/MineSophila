# pyright: reportUnknownMemberType=false
from collections.abc import Callable
from pathlib import Path

import jax.numpy as jnp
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


def test_clip_model_runs_in_chunks_of_clips_with_the_same_prediction() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    parameters = model.initialize(seed=1)
    batch = clips()

    whole = model.run(parameters, batch.features, batch.time_mask, chunk=None)
    assert batch.features.shape[0] % 4 != 0  # chunks of 4 leave a padded last chunk
    for chunk in (1, 4):
        chunked = model.run(parameters, batch.features, batch.time_mask, chunk=chunk)
        np.testing.assert_allclose(
            chunked.presence_probability, whole.presence_probability, rtol=1e-6
        )
        np.testing.assert_allclose(chunked.direction, whole.direction, atol=1e-6)
        np.testing.assert_array_equal(chunked.time_mask, batch.time_mask)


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


def _action_head(weight: float = 1.0):
    from fly_brain.models.connectome_clips import ActionHead

    # Teacher columns 0 (forward) and 2 (turn rate, in degrees per tick, scaled by 9).
    return ActionHead(indexes=np.array([2, 3]), columns=(0, 2), scales=(1.0, 9.0), weight=weight)


def _action_targets(batch: TemporalBatch, turn: float = 4.5):
    from fly_brain.models.connectome_clips import ActionTargets

    actions = np.zeros((*batch.time_mask.shape, 6), dtype=np.float32)
    actions[..., 0] = 1.0
    actions[..., 2] = turn
    return ActionTargets(actions, batch.time_mask.copy())


def test_action_head_reads_release_of_its_neurons_in_teacher_units() -> None:
    brain = compiled_brain()
    head = _action_head()
    model = ConnectomeClipModel(brain, 2, action_head=head)
    batch = clips()
    parameters = model.initialize(0)

    assert parameters.action_weights.shape == (2, 2)
    assert parameters.action_bias.shape == (2,)
    states = model.activity(parameters, batch.features[:2], batch.time_mask[:2], head.indexes)
    actions = model.predict_actions(parameters, batch.features[:2], batch.time_mask[:2])

    expected = (0.5 * np.tanh(2.0 * states)) @ np.asarray(parameters.action_weights)
    expected = (expected + np.asarray(parameters.action_bias)) * np.array([1.0, 9.0])
    np.testing.assert_allclose(actions, expected, atol=1e-5)
    with pytest.raises(ValueError, match="action"):
        ConnectomeClipModel(brain, 2).predict_actions(
            parameters, batch.features[:2], batch.time_mask[:2]
        )


def test_action_head_validates_columns_scales_and_indexes() -> None:
    from fly_brain.models.connectome_clips import ActionHead

    brain = compiled_brain()
    for head in (
        ActionHead(np.array([2]), (0, 2), (1.0,), 1.0),
        ActionHead(np.array([2]), (0,), (0.0,), 1.0),
        ActionHead(np.array([99]), (0,), (1.0,), 1.0),
        ActionHead(np.array([2]), (0,), (1.0,), -1.0),
    ):
        with pytest.raises(ValueError, match="action"):
            ConnectomeClipModel(brain, 2, action_head=head)


def test_action_loss_is_weighted_and_ignores_unlabelled_frames() -> None:
    import jax.numpy as jnp

    from fly_brain.models.connectome_clips import _loss  # pyright: ignore[reportPrivateUsage]

    brain = compiled_brain()
    batch = clips()
    targets = _action_targets(batch)
    plain = ConnectomeClipModel(brain, 2)
    weighted = ConnectomeClipModel(brain, 2, action_head=_action_head(2.0))
    zero = ConnectomeClipModel(brain, 2, action_head=_action_head(0.0))
    parameters = weighted.initialize(0)
    args = tuple(
        jnp.asarray(x) for x in (batch.features, batch.time_mask, batch.presence, batch.direction)
    )

    def loss(model: ConnectomeClipModel, actions: np.ndarray, mask: np.ndarray) -> float:
        return float(
            _loss(
                parameters,
                *args,
                model=model,
                truncation_steps=4,
                actions=jnp.asarray(actions),
                action_mask=jnp.asarray(mask),
            )
        )

    base = float(_loss(plain.initialize(0), *args, model=plain, truncation_steps=4))
    assert loss(zero, targets.actions, targets.mask) == pytest.approx(base, rel=1e-6)
    with_actions = loss(weighted, targets.actions, targets.mask)
    assert with_actions > base
    changed = targets.actions.copy()
    unlabelled = targets.mask.copy()
    unlabelled[:, -1] = False
    changed[:, -1, 2] = -9.0
    assert loss(weighted, changed, unlabelled) == pytest.approx(
        loss(weighted, targets.actions, unlabelled), rel=1e-6
    )


def test_training_with_an_action_head_learns_the_teacher_command() -> None:
    brain = compiled_brain()
    model = ConnectomeClipModel(brain, 2, action_head=_action_head(1.0))
    batch = clips()
    targets = _action_targets(batch, turn=4.5)
    config = ConnectomeClipTrainingConfig(
        steps=150, batch_size=4, learning_rate=0.05, weight_decay=0.0, truncation_steps=4, seed=0
    )
    before = model.predict_actions(model.initialize(0), batch.features, batch.time_mask)

    result = train_connectome_clips(model, batch, config, actions=targets)
    after = model.predict_actions(result.parameters, batch.features, batch.time_mask)

    mask = batch.time_mask
    assert (
        np.abs(after[..., 1][mask] - 4.5).mean() < 0.5 * np.abs(before[..., 1][mask] - 4.5).mean()
    )
    with pytest.raises(ValueError, match="action"):
        train_connectome_clips(ConnectomeClipModel(brain, 2), batch, config, actions=targets)


def test_action_settings_are_validated() -> None:
    selected = ("photoreceptors", "lamina_relays", "medulla_relays", "visual_projection")
    config = ConnectomeModelConfig(
        components=selected,
        action_components=["visual_projection"],  # pyright: ignore[reportArgumentType]
    )
    assert config.action_components == ("visual_projection",)
    assert config.action_columns == (0, 2, 3)
    for bad in (
        {"action_components": ("steering_outputs",)},
        {"action_columns": (0, 2), "action_scales": (1.0,)},
        {"action_columns": (7,), "action_scales": (1.0,)},
        {"action_scales": (1.0, 0.0, 6.0)},
        {"action_weight": -1.0},
    ):
        with pytest.raises(ValueError, match="action"):
            ConnectomeModelConfig(components=selected, **bad)  # pyright: ignore[reportArgumentType]


def test_action_metrics_score_error_turn_direction_and_a_constant_baseline() -> None:
    from fly_brain.models.connectome_clips import action_metrics

    actions = np.zeros((1, 4, 6), dtype=np.float32)
    actions[0, :, 2] = [6.0, -6.0, 0.5, 6.0]  # turn rate
    actions[0, :, 0] = 1.0
    predicted = np.zeros((1, 4, 2), dtype=np.float32)
    predicted[0, :, 0] = 1.0
    predicted[0, :, 1] = [3.0, 3.0, 0.0, 6.0]
    mask = np.array([[True, True, True, False]])

    metrics = action_metrics(predicted, actions, mask, columns=(0, 2), names=("forward", "turn"))

    assert metrics["frames"] == 3
    assert metrics["mean_absolute_error"] == {"forward": 0.0, "turn": pytest.approx(12.5 / 3)}
    # Frames with |turn| > 1: one of two predicted in the right direction.
    assert metrics["turn_direction_agreement"] == pytest.approx(0.5)
    baseline = metrics["constant_baseline_mean_absolute_error"]
    assert isinstance(baseline, dict)
    assert baseline["turn"] > 0


def test_action_inputs_are_z_scored_and_fold_into_plain_parameters() -> None:
    from dataclasses import replace

    brain = compiled_brain()
    model = ConnectomeClipModel(brain, 2, action_head=_action_head())
    batch = clips()
    parameters = model.initialize(3)

    normalized = model.with_readout_normalization(parameters, batch.features, batch.time_mask)

    assert normalized.action_mean is not None
    assert normalized.action_scale is not None
    assert normalized.action_mean.shape == (2,)
    expected = normalized.predict_actions(parameters, batch.features, batch.time_mask)
    plain = replace(normalized, readout_mean=None, readout_scale=None).without_normalization()
    folded = normalized.fold_readout_normalization(parameters)
    actual = plain.predict_actions(folded, batch.features, batch.time_mask)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_fresh_action_bias_starts_at_the_mean_teacher_command() -> None:
    brain = compiled_brain()
    model = ConnectomeClipModel(brain, 2, action_head=_action_head())
    batch = clips()
    targets = _action_targets(batch, turn=4.5)

    parameters = model.with_action_parameters(brain.initialize_parameters(0), 0, targets)

    np.testing.assert_allclose(np.asarray(parameters.action_bias), [1.0, 0.5], rtol=1e-6)


def test_silenced_neurons_release_nothing_to_synapses_readout_or_actions() -> None:
    brain = compiled_brain()
    head = _action_head()
    batch = clips()
    intact = ConnectomeClipModel(brain, 2, action_head=head)
    parameters = intact.initialize(0)
    relay = np.array([2])  # neuron 3, the only route from receptors to the ring and output
    knocked = ConnectomeClipModel(brain.with_silenced(relay), 2, action_head=head)

    activity = np.asarray(brain.with_silenced(relay).release(jnp.ones((1, 5), jnp.float32)))
    assert activity[0, 2] == 0.0
    assert activity[0, 3] != 0.0
    driven = intact.run(parameters, batch.features, batch.time_mask)
    silent = knocked.run(parameters, batch.features, batch.time_mask)
    baseline = knocked.run(parameters, np.zeros_like(batch.features), batch.time_mask)
    # With the relay silenced, receptor input no longer reaches the readout.
    np.testing.assert_allclose(silent.direction, baseline.direction, atol=1e-6)
    assert not np.allclose(driven.direction, silent.direction)
    with pytest.raises(ValueError, match="silenced"):
        brain.with_silenced(np.array([99]))


def test_knockout_groups_parse_named_cell_type_sets() -> None:
    from fly_brain.cli.connectome_clips import _knockout_groups  # pyright: ignore[reportPrivateUsage]

    assert _knockout_groups(None)["PFL3"] == ("PFL3",)
    assert _knockout_groups(["both=PFL3, DNa02", "fc2=FC2A"]) == {
        "both": ("PFL3", "DNa02"),
        "fc2": ("FC2A",),
    }
    for bad in ("PFL3", "=PFL3", "x="):
        with pytest.raises(ValueError, match="knockout"):
            _knockout_groups([bad])


def test_knockout_summary_tolerates_a_split_without_occluded_frames() -> None:
    from fly_brain.cli.connectome_clips import _knockout_summary  # pyright: ignore[reportPrivateUsage]

    summary = _knockout_summary(
        {
            "intact": {
                "test_occluded": None,
                "test_visible": {"mean_bearing_error_deg": 9.0},
                "test_actions": None,
            }
        }
    )

    assert summary == {"intact": {"occluded_deg": None, "visible_deg": 9.0}}


def test_zero_weighted_action_frames_do_not_change_the_loss() -> None:
    import jax.numpy as jnp

    from fly_brain.models.connectome_clips import _loss  # pyright: ignore[reportPrivateUsage]

    brain = compiled_brain()
    batch = clips()
    targets = _action_targets(batch)
    model = ConnectomeClipModel(brain, 2, action_head=_action_head(1.0))
    parameters = model.initialize(0)
    args = tuple(
        jnp.asarray(x) for x in (batch.features, batch.time_mask, batch.presence, batch.direction)
    )
    weights = np.ones(batch.time_mask.shape, dtype=np.float32)
    weights[:, -1] = 0.0
    changed = targets.actions.copy()
    changed[:, -1, 2] = -9.0

    def loss(actions: np.ndarray) -> float:
        return float(
            _loss(
                parameters,
                *args,
                model=model,
                truncation_steps=4,
                actions=jnp.asarray(actions),
                action_mask=jnp.asarray(targets.mask),
                action_weights=jnp.asarray(weights),
            )
        )

    assert loss(changed) == pytest.approx(loss(targets.actions), rel=1e-6)


def _clearance_head(weight: float = 1.0):
    from fly_brain.models.connectome_clips import ClearanceHead

    return ClearanceHead(indexes=np.array([2, 3]), weight=weight)


def _clearance_targets(batch: TemporalBatch, nearness: float = 0.5):
    from fly_brain.models.connectome_clips import ClearanceTargets

    values = np.full((*batch.time_mask.shape, 18), nearness, dtype=np.float32)
    return ClearanceTargets(values, batch.time_mask.copy())


def test_clearance_loss_ignores_unlabelled_frames() -> None:
    import jax.numpy as jnp

    from fly_brain.models.connectome_clips import _loss  # pyright: ignore[reportPrivateUsage]

    brain = compiled_brain()
    batch = clips()
    targets = _clearance_targets(batch)
    model = ConnectomeClipModel(brain, 2, clearance_head=_clearance_head(1.0))
    zero = ConnectomeClipModel(brain, 2, clearance_head=_clearance_head(0.0))
    plain = ConnectomeClipModel(brain, 2)
    parameters = model.initialize(0)
    args = tuple(
        jnp.asarray(x) for x in (batch.features, batch.time_mask, batch.presence, batch.direction)
    )

    def loss(m: ConnectomeClipModel, values: np.ndarray, mask: np.ndarray) -> float:
        return float(
            _loss(
                parameters,
                *args,
                model=m,
                truncation_steps=4,
                clearance=jnp.asarray(values),
                clearance_mask=jnp.asarray(mask),
            )
        )

    base = float(_loss(plain.initialize(0), *args, model=plain, truncation_steps=4))
    assert loss(zero, targets.nearness, targets.mask) == pytest.approx(base, rel=1e-6)
    assert loss(model, targets.nearness, targets.mask) > base
    unlabelled = targets.mask.copy()
    unlabelled[:, -1] = False
    changed = targets.nearness.copy()
    changed[:, -1] = 1.0
    assert loss(model, changed, unlabelled) == pytest.approx(
        loss(model, targets.nearness, unlabelled), rel=1e-6
    )


def test_clearance_head_learns_a_linear_signal() -> None:
    brain = compiled_brain()
    model = ConnectomeClipModel(brain, 2, clearance_head=_clearance_head(1.0))
    batch = clips()
    targets = _clearance_targets(batch, nearness=0.7)
    config = ConnectomeClipTrainingConfig(
        steps=200, batch_size=4, learning_rate=0.05, weight_decay=0.0, truncation_steps=4, seed=0
    )

    result = train_connectome_clips(model, batch, config, clearance=targets)
    predicted = model.predict_clearance(result.parameters, batch.features, batch.time_mask)

    mask = batch.time_mask
    assert predicted.shape == (*mask.shape, 18)
    assert float(np.mean((predicted[mask] - 0.7) ** 2)) < 0.01


def test_old_checkpoint_loads_without_clearance_parameters() -> None:
    from fly_brain.connectome import BrainParameters

    brain = compiled_brain()
    model = ConnectomeClipModel(brain, 2, clearance_head=_clearance_head(1.0))
    old = brain.initialize_parameters(0)
    assert old.clearance_weights.shape == (0, 0)

    fresh = model.with_clearance_parameters(old, 0)

    assert isinstance(fresh, BrainParameters)
    assert fresh.clearance_weights.shape == (2, 18)
    assert fresh.clearance_bias.shape == (18,)


def test_config_rejects_weight_without_components() -> None:
    selected = ("photoreceptors", "lamina_relays", "medulla_relays", "visual_projection")
    with pytest.raises(ValueError, match="clearance"):
        ConnectomeModelConfig(components=selected, clearance_weight=1.0)
    with pytest.raises(ValueError, match="clearance"):
        ConnectomeModelConfig(
            components=selected,
            clearance_components=("steering_outputs",),  # pyright: ignore[reportArgumentType]
            clearance_weight=1.0,
        )
    config = ConnectomeModelConfig(
        components=selected,
        clearance_components=["visual_projection"],  # pyright: ignore[reportArgumentType]
        clearance_weight=1.0,
    )
    assert config.clearance_components == ("visual_projection",)


def test_clearance_metrics_report_block_errors_and_blocked_ahead_detection() -> None:
    from fly_brain.models.connectome_clips import clearance_metrics

    target = np.zeros((1, 2, 18), dtype=np.float32)
    target[0, 0, 4] = 1.0  # wall touching ahead in frame 0, open in frame 1
    predicted = target.copy()
    predicted[0, 1, 4] = 0.5  # predicts a wall 3 blocks ahead where there is none
    mask = np.array([[True, True]])

    metrics = clearance_metrics(predicted, target, mask)

    assert metrics["frames"] == 2
    assert metrics["wall_ahead_mae_blocks"] == pytest.approx(1.5)
    assert metrics["blocked_ahead_balanced_accuracy"] == pytest.approx(1.0)


def test_clearance_metrics_rank_blocked_frames_even_when_predictions_are_shrunk() -> None:
    from fly_brain.models.connectome_clips import clearance_metrics

    target = np.zeros((1, 4, 18), dtype=np.float32)
    target[0, :2, 4] = 1.0  # two blocked frames, two open
    predicted = np.zeros((1, 4, 18), dtype=np.float32)
    predicted[0, :, 4] = [0.4, 0.3, 0.1, 0.0]  # never past the 0.75 threshold, but ranked right
    metrics = clearance_metrics(predicted, target, np.ones((1, 4), dtype=np.bool_))

    assert metrics["blocked_ahead_balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["blocked_ahead_auc"] == pytest.approx(1.0)


def test_frozen_neurons_keep_every_parameter_that_feeds_them() -> None:
    from fly_brain.models.connectome_clips import freeze_mask

    brain = compiled_brain()
    model = ConnectomeClipModel(brain, transitions_per_frame=2)
    start = model.initialize(seed=0)
    # Freeze the relay neuron (index 2): its input gains (R7>relay, R8>relay) stay put.
    frozen = np.zeros(brain.neuron_ids.size, dtype=np.bool_)
    frozen[2] = True
    mask = freeze_mask(brain, start, frozen)

    result = train_connectome_clips(
        model,
        clips(),
        ConnectomeClipTrainingConfig(steps=20, batch_size=3, learning_rate=0.05, seed=0),
        start,
        frozen=mask,
    )

    gains = np.asarray(result.parameters.edge_gain)
    into_relay = np.unique(brain.edge_group_indexes[brain.target_indexes == 2])
    others = np.setdiff1d(np.arange(gains.size), into_relay)
    np.testing.assert_array_equal(gains[into_relay], np.asarray(start.edge_gain)[into_relay])
    assert np.any(gains[others] != np.asarray(start.edge_gain)[others])


def test_saturation_summary_reports_each_stages_level_and_saturated_share() -> None:
    from fly_brain.models.connectome_clips import saturation_summary

    # Four frames, three neurons: neuron 0 quiet, neuron 1 saturated, neuron 2 half the time.
    activity = np.array([[0.1, 3.0, 2.0], [0.1, -4.0, 0.2], [0.1, 3.0, 2.0], [0.1, 5.0, 0.2]])

    summary = saturation_summary(activity, {"quiet": np.array([0]), "mixed": np.array([1, 2])})

    assert summary["quiet"] == {"mean_abs": pytest.approx(0.1), "saturated": 0.0}
    assert summary["mixed"]["saturated"] == pytest.approx(0.75)  # 6 of 8 neuron-frames past 1
    assert summary["mixed"]["mean_abs"] == pytest.approx((15.0 + 4.4) / 8)


def test_training_calls_the_monitor_at_every_progress_step() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    seen: list[int] = []

    train_connectome_clips(
        model,
        clips(),
        ConnectomeClipTrainingConfig(steps=10, batch_size=2, seed=0),
        progress_interval=4,
        monitor=lambda step, parameters: seen.append(step),
    )

    assert seen == [4, 8, 10]


def test_partial_checkpoints_let_a_crashed_run_resume_where_it_stopped(tmp_path: Path) -> None:
    from fly_brain.models.connectome_clips import load_partial, save_partial

    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    parameters = model.initialize(seed=3)
    path = tmp_path / "checkpoint-partial.npz"

    assert load_partial(path) is None
    save_partial(path, 150, parameters)
    partial = load_partial(path)
    assert partial is not None
    step, loaded = partial

    assert step == 150
    np.testing.assert_array_equal(np.asarray(loaded.edge_gain), np.asarray(parameters.edge_gain))
    np.testing.assert_array_equal(np.asarray(loaded.type_bias), np.asarray(parameters.type_bias))


def test_training_can_start_at_a_later_step() -> None:
    model = ConnectomeClipModel(compiled_brain(), transitions_per_frame=2)
    seen: list[int] = []

    result = train_connectome_clips(
        model,
        clips(),
        ConnectomeClipTrainingConfig(steps=10, batch_size=2, seed=0),
        progress_interval=4,
        monitor=lambda step, parameters: seen.append(step),
        first_step=6,
    )

    assert seen == [8, 10]
    assert len(result.losses) == 5
