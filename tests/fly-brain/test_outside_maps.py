"""Audit 5: the learned maps outside the connectome, as arms, knockouts and a parameter split."""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from collections.abc import Callable
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from fly_brain.cli.build import routed_visual_sources
from fly_brain.connectome import (
    CompiledBrain,
    ConnectomeGraph,
    ConnectomeRelease,
    NeuronTable,
    SynapseTable,
)
from fly_brain.models import ConnectomeModelConfig
from fly_brain.models.connectome_clips import parameter_split, without_egocentric


def test_an_open_gate_writes_whatever_the_gate_readout_says(
    plastic_brain: Callable[..., CompiledBrain],
) -> None:
    brain = plastic_brain()
    parameters = brain.initialize_parameters(0)._replace(
        gate_bias=jnp.array([-50.0])
    )  # learned gate shut
    release = jnp.ones((1, 4))
    fast = jnp.zeros((1, 2))

    shut = brain._plastic_update(parameters, release, fast)  # pyright: ignore[reportPrivateUsage]
    opened = replace(brain, gate_open=True)._plastic_update(  # pyright: ignore[reportPrivateUsage]
        parameters, release, fast
    )

    assert float(jnp.abs(shut).max()) < 1e-12
    assert float(jnp.abs(opened).max()) > 1e-6


def test_parameters_are_split_into_the_connectome_and_the_maps_outside_it(
    plastic_brain: Callable[..., CompiledBrain],
) -> None:
    brain = plastic_brain()
    parameters = brain.initialize_parameters(0)

    split = parameter_split(parameters)

    assert split["inside"]["edge_gain"] == int(np.size(parameters.edge_gain))
    assert split["outside"]["gate"] == int(
        np.size(parameters.gate_weights) + np.size(parameters.gate_bias)
    )
    assert split["inside_total"] + split["outside_total"] == sum(
        int(np.size(value)) for value in parameters
    )
    untrained = parameter_split(parameters, train_neuron_bias=False)
    assert untrained["fixed"]["neuron_bias"] == int(np.size(parameters.neuron_bias))
    assert "neuron_bias" not in untrained["inside"]


def test_the_egocentric_knockout_zeroes_the_projection_only(
    plastic_brain: Callable[..., CompiledBrain],
) -> None:
    parameters = (
        plastic_brain().initialize_parameters(0)._replace(egocentric_weights=jnp.ones((3, 2)))
    )

    knocked = without_egocentric(parameters)

    assert float(jnp.abs(knocked.egocentric_weights).sum()) == 0.0
    np.testing.assert_array_equal(knocked.edge_gain, parameters.edge_gain)


def test_routed_sources_are_the_visual_neurons_reaching_the_compass_or_noduli() -> None:
    graph = ConnectomeGraph(
        ConnectomeRelease("fixture", "1", "5c" * 32, "fixture://routes", "CC0"),
        NeuronTable(
            neuron_ids=np.arange(1, 6),
            cell_types=np.array(["MeTu1", "LC10a", "TuBu01", "LNO1", "LC4"]),
            classes=np.array(["visual_projection"] * 2 + ["CX"] * 2 + ["visual_projection"]),
            neuropils=np.array(["AOTU", "AOTU", "AOTU", "NO", "LO"]),
            neurotransmitters=np.full(5, "ACh"),
            sides=np.full(5, "R"),
        ),
        SynapseTable(np.array([1, 2, 5]), np.array([3, 4, 3]), np.array([30, 20, 2])),
    )

    routed = routed_visual_sources(graph, np.array([1, 2, 5]), minimum_count=5)

    assert routed.tolist() == [1, 2]


def test_the_arm_settings_are_validated() -> None:
    selected = ("photoreceptors", "visual_projection")
    assert ConnectomeModelConfig(components=selected).egocentric_sources == "all"
    assert ConnectomeModelConfig(components=selected).goal_plasticity_gate == "learned"
    with pytest.raises(ValueError, match="egocentric_sources"):
        ConnectomeModelConfig(components=selected, egocentric_sources="some")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="goal_plasticity_gate"):
        ConnectomeModelConfig(components=selected, goal_plasticity_gate="half")  # pyright: ignore[reportArgumentType]


def test_the_blind_arm_feeds_the_photoreceptors_nothing() -> None:
    from fly_brain.cli.build import blind_port_values

    selected = ("photoreceptors", "visual_projection")
    ports = np.ones((2, 3, 5), np.float32)

    assert ConnectomeModelConfig(components=selected).blind is False
    blind = blind_port_values(ports, ConnectomeModelConfig(components=selected, blind=True))
    seeing = blind_port_values(ports, ConnectomeModelConfig(components=selected))

    assert float(np.abs(blind).sum()) == 0.0
    np.testing.assert_array_equal(seeing, ports)
