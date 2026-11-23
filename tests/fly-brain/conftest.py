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
