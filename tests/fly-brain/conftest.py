from collections.abc import Callable

import numpy as np
import pytest

from fly_brain import Eye, SensorLayout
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


@pytest.fixture
def sensor_layout() -> SensorLayout:
    return SensorLayout(
        layout_id="fixture-eye-v1",
        site_ids=np.array([10, 11, 20, 21]),
        eyes=(Eye.LEFT, Eye.LEFT, Eye.RIGHT, Eye.RIGHT),
        directions=np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        ommatidium_subtypes=("pale", "yellow", "pale", "yellow"),
        channel_names=("R1_6", "R7", "R8"),
        model_version="fixture-1",
        geometry_hash="fixture-geometry-hash",
        config_hash="fixture-config-hash",
    )


def _make_plastic_brain(output_width: int = 2, inhibitory: bool = False) -> CompiledBrain:
    from fly_brain.connectome.ports import PlasticSynapses

    # 1 tangential (T), 2 goal neurons (G1, G2), 1 gate source (V). T -> G1 and T -> G2 are
    # plastic. T and V are clamped by a port; G1 can be driven additively.
    source = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "9a" * 32, "fixture://plastic", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 5),
            cell_types=np.array(["FB5A", "FC2A", "FC2A", "LC10a"]),
            classes=np.array(["CX", "CX", "CX", "visual_projection"]),
            neuropils=np.array(["FB", "FB", "FB", "LO"]),
            neurotransmitters=np.array(["glutamate" if inhibitory else "ACh", "ACh", "ACh", "ACh"]),
            sides=np.array(["L", "L", "R", "L"]),
        ),
        SynapseTable(
            source_ids=np.array([1, 1, 4]),
            target_ids=np.array([2, 3, 1]),
            counts=np.array([10, 10, 1]),
        ),
    )
    resolver = ComponentResolver(source)
    network = BrainNetwork(source).with_component(
        resolver.resolve(
            ComponentSpec(
                "all",
                ExplicitIds((1, 2, 3, 4)),
                ComponentRole.PROCESSING,
                "all",
                BiologicalStatus.ANATOMICAL,
            )
        )
    )
    spec = BrainModelSpec(
        network,
        (
            InputPort(
                "clamped", np.array([1, 4]), InjectionRule.CLAMPED, BiologicalStatus.APPROXIMATION
            ),
            InputPort(
                "drive", np.array([2]), InjectionRule.ADDITIVE, BiologicalStatus.APPROXIMATION
            ),
        ),
        OutputHead("out", np.array([2, 3]), output_width),
        LeakyRateDynamics(time_constant=2.0, activation="graded"),
        SynapseCountPolicy(use_neurotransmitter_signs=inhibitory),
        plasticity=PlasticSynapses(
            source_ids=np.array([1]), target_ids=np.array([2, 3]), gate_source_ids=np.array([4])
        ),
    )
    return BrainCompiler(spec).compile()


@pytest.fixture
def plastic_brain() -> Callable[..., CompiledBrain]:
    """Tangential -> two goal neurons, plastic, gated by one visual neuron (ADR 0032)."""
    return _make_plastic_brain


class ClipParts:
    """A five-neuron clip brain, a batch of clips and an action head, for live-agent tests."""

    def __init__(self) -> None:
        from fly_brain.models import ActionHead, TemporalBatch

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
        self.brain = BrainCompiler(
            BrainModelSpec(
                network,
                (
                    InputPort(
                        "receptors",
                        np.array([1, 2]),
                        InjectionRule.CLAMPED,
                        BiologicalStatus.LEARNED,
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
        rng = np.random.default_rng(0)
        rows, steps = 3, 6
        features = np.zeros((rows, steps, 2), dtype=np.float32)
        features[:, :, 0] = rng.uniform(0.5, 1.0, (rows, steps))
        mask = np.ones((rows, steps), dtype=np.bool_)
        presence = np.ones((rows, steps), dtype=np.float32)
        direction = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (rows, steps, 1))
        self.batch = TemporalBatch(features, mask, presence, direction)
        self.head = ActionHead(np.array([2, 3]), (0, 2, 3), (1.0, 9.0, 6.0), 1.0)


@pytest.fixture
def clip_parts() -> ClipParts:
    return ClipParts()
