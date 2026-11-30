# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Endgame decision 19: the per-edge ablation frees one gain per synapse instead of one per
cell-type pair; with log gains, every synapse's gain is trainable and starts at 1."""

import jax
import jax.numpy as jnp
import numpy as np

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
from fly_brain.models import ConnectomeClipModel, TemporalBatch


def _brain(mode: str):
    source = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "78" * 32, "fixture://edges", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 6),
            cell_types=np.array(["R7", "R7", "relay", "relay", "output"]),
            classes=np.array(["sensory", "sensory", "relay", "relay", "visual_projection"]),
            neuropils=np.array(["retina", "retina", "optic", "optic", "optic"]),
            neurotransmitters=np.array(["ACh", "ACh", "ACh", "GABA", "ACh"]),
            sides=np.array(["L", "R", "L", "R", "L"]),
        ),
        # Two R7 -> relay synapses share one cell-type pair; per edge they get their own gains.
        SynapseTable(
            source_ids=np.array([1, 2, 3, 4]),
            target_ids=np.array([3, 4, 5, 5]),
            counts=np.array([2, 6, 4, 3]),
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
            OutputHead("localisation", np.array([3, 4, 5]), 4),
            LeakyRateDynamics(time_constant=2.0, activation="graded"),
            SynapseCountPolicy(
                initial_edge_gain=1.0,
                train_neuron_bias=False,
                edge_gain_mode=mode,  # type: ignore[arg-type]
                use_neurotransmitter_signs=True,
                gain_parameterization="log",
            ),
        )
    ).compile()


def test_per_edge_mode_gives_every_synapse_its_own_trainable_gain() -> None:
    pair = ConnectomeClipModel(_brain("cell_type_pair"), 2)
    edge = ConnectomeClipModel(_brain("per_edge"), 2)
    pair_parameters, edge_parameters = pair.initialize(0), edge.initialize(0)
    assert np.asarray(pair_parameters.edge_gain).size < np.asarray(edge_parameters.edge_gain).size
    assert np.asarray(edge_parameters.edge_gain).size == 4  # one per synapse

    rows, steps = 2, 5
    features = np.random.default_rng(0).uniform(0.2, 1.0, (rows, steps, 2)).astype(np.float32)
    batch = TemporalBatch(
        features,
        np.ones((rows, steps), bool),
        np.ones((rows, steps), np.float32),
        np.tile(np.array([1.0, 0.0, 0.0], np.float32), (rows, steps, 1)),
    )
    # Identical at the start (every gain 1), so the ablation starts from E4's initial model.
    np.testing.assert_allclose(
        pair.run(pair_parameters, batch.features, batch.time_mask).presence_probability,
        edge.run(edge_parameters, batch.features, batch.time_mask).presence_probability,
        rtol=1e-5,
    )

    def loss(gains: jax.Array) -> jax.Array:
        from fly_brain.models.connectome_clips import (
            _apply_truncated,  # pyright: ignore[reportPrivateUsage]
        )

        raw = _apply_truncated(
            edge_parameters._replace(edge_gain=gains),
            jnp.asarray(batch.features),
            jnp.asarray(batch.time_mask),
            model=edge,
            truncation_steps=steps,
        )
        return jnp.sum(raw[..., 0] ** 2)

    gradient = np.asarray(jax.grad(loss)(jnp.asarray(edge_parameters.edge_gain)))
    assert np.all(np.isfinite(gradient))
    assert np.count_nonzero(gradient) >= 3  # the synapses feeding the readout each get a gradient


def test_type_parameters_transfer_by_cell_type_name() -> None:
    """Decision 20: a checkpoint moved onto a bigger graph keeps each cell type's resting
    potential and time constant (ADR 0037 calibration); new types keep their fresh values."""
    from fly_brain.cli.build import transfer_by_name

    old_names = np.array(["L1", "Mi1", "R7"])
    old_values = np.array([0.5, -0.2, 1.5], np.float32)
    new_names = np.array(["DNa02", "L1", "Mi1", "R7", "ring"])
    default = np.array([9.0, 9.0, 9.0, 9.0, 9.0], np.float32)

    values, matched = transfer_by_name(old_names, old_values, new_names, default)

    np.testing.assert_allclose(values, [9.0, 0.5, -0.2, 1.5, 9.0])
    assert matched == 3
