"""Building the connectome model a config describes: graph, ports, operating points, heads."""

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.connectome import (
    CENTRAL_COMPLEX_COMPONENTS,
    FAN_SHAPED_BODY_COMPONENTS,
    BiologicalStatus,
    BrainCompiler,
    BrainModelSpec,
    BrainNetwork,
    BrainParameters,
    CompiledBrain,
    ConnectomeGraph,
    InjectionRule,
    InputPort,
    LeakyRateDynamics,
    MaleCNSLoader,
    NetworkComponent,
    OutputHead,
    ReceptorInputMap,
    SynapseCountPolicy,
    build_first_visual_network,
    build_receptor_input_map,
    central_complex_cell_types,
    fan_shaped_body_cell_types,
)
from fly_brain.connectome.calibration import (
    load_neuron_shift,
    scale_type_inputs,
    scale_type_pairs,
    shift_type_bias,
)
from fly_brain.connectome.central_complex import (
    COMPASS_TYPES,
    FAN_SHAPED_BODY_COLUMN_TYPES,
    GOAL_CIRCUIT_COMPONENT,
    GOAL_CIRCUIT_INPUT_SHARE,
    GOAL_CIRCUIT_TARGETS,
    GOAL_MEMORY_TYPES,
    GOAL_TANGENTIAL_TYPES,
    STEERING_OUTPUT_COMPONENT,
    STEERING_OUTPUT_SHARE,
    STEERING_TYPES,
    VECTOR_INPUT_TYPES,
    data_driven_component_specs,
)
from fly_brain.connectome.column_inputs import (
    TemplatedGraph,
    add_template_photoreceptors,
    assign_columns,
    covering_template,
    photoreceptor_template,
)
from fly_brain.connectome.compass import (
    CompassOperatingPoint,
    connectivity_angles,
    pb_glomerulus_angle,
    projection_offsets,
    ring_attractor_gains,
    type_pair_raw_gains,
)
from fly_brain.connectome.pathways import (
    TOUCH_COMPONENT,
    PathwaySelection,
    pathway_component_specs,
    select_pathways,
    touch_port_values,
)
from fly_brain.connectome.ports import EgocentricProjection, PlasticSynapses
from fly_brain.connectome.retinotopy import (
    DORSAL_RIM_TYPES,
    ColumnMatch,
    build_column_input_map,
    build_retinotopic_input_map,
    match_column_grid,
)
from fly_brain.connectome.visual import (
    LAMINA_RELAY_TYPES,
    MEDULLA_RELAY_TYPES,
    OPTIC_LOBE_COMPONENT,
    PHOTORECEPTOR_TYPES,
    R7_PATHWAY_COMPONENT,
    R7_PATHWAY_TYPES,
    VISUAL_KENYON_COMPONENT,
    VISUAL_KENYON_INPUT_COMPONENT,
    optic_lobe_component_spec,
    optic_lobe_types,
)
from fly_brain.contracts import SensorLayout
from fly_brain.datasets import (
    CachedClipDataset,
)
from fly_brain.models import (
    ActionHead,
    ConnectomeClipModel,
    ConnectomeClipTrainingConfig,
    ConnectomeModelConfig,
    ConnectomeTrainingConfig,
    TemporalBatch,
    self_motion_port_values,
)
from fly_brain.models.connectome_clips import (
    ClearanceHead,
    GoalAuxiliary,
)


def load_connectome_clip_config(
    path: Path,
) -> tuple[ConnectomeModelConfig, int, ConnectomeClipTrainingConfig]:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("connectome clip config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-connectome-clip-experiment-v1":
        raise ValueError("unsupported connectome clip config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("connectome clip config requires model and training objects")
    model = dict(cast(dict[str, Any], model_values))
    transitions = int(model.pop("transitions_per_frame", 2))
    try:
        return (
            ConnectomeModelConfig(**model),
            transitions,
            ConnectomeClipTrainingConfig(**cast(dict[str, Any], training_values)),
        )
    except TypeError as error:
        raise ValueError(f"invalid connectome clip setting: {error}") from error


def optional_action_head(
    brain: CompiledBrain,
    components: dict[str, NetworkComponent],
    config: ConnectomeModelConfig,
    graph: ConnectomeGraph | None = None,
) -> ActionHead | None:
    """The action head, or None for a run trained without one (a perception-only run, endgame
    E3), as its training built it."""
    if not config.action_components and not config.action_cell_types:
        return None
    return clip_action_head(brain, components, config, graph)


def clip_action_head(
    brain: CompiledBrain,
    components: dict[str, NetworkComponent],
    config: ConnectomeModelConfig,
    graph: ConnectomeGraph | None = None,
) -> ActionHead:
    """The action head reads the release of every neuron in ``config.action_components`` and,
    with ``graph``, of every compiled neuron of ``config.action_cell_types``."""
    parts = [np.asarray(components[name].neuron_ids) for name in config.action_components]
    if config.action_cell_types:
        if graph is None:
            raise ValueError("action_cell_types need the connectome graph")
        neurons = graph.neurons
        types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
        chosen = brain.neuron_ids[np.isin(types, config.action_cell_types)]
        missing = set(config.action_cell_types) - set(
            types[np.isin(types, config.action_cell_types)]
        )
        if missing:
            raise ValueError(f"action cell types not in the compiled brain: {sorted(missing)}")
        parts.append(np.asarray(chosen))
    ids = np.unique(np.concatenate(parts))
    indexes = np.searchsorted(brain.neuron_ids, ids)
    if np.any(indexes >= brain.neuron_ids.size) or not np.array_equal(
        brain.neuron_ids[indexes], ids
    ):
        raise ValueError("action components name neurons outside the compiled brain")
    return ActionHead(
        indexes.astype(np.int32),
        config.action_columns,
        config.action_scales,
        config.action_weight,
    )


def clip_clearance_head(
    brain: CompiledBrain,
    components: dict[str, NetworkComponent],
    config: ConnectomeModelConfig,
) -> ClearanceHead | None:
    """The clearance readout (ADR 0034) over ``config.clearance_components``, or None."""
    if not config.clearance_components:
        return None
    ids = np.unique(
        np.concatenate([np.asarray(components[n].neuron_ids) for n in config.clearance_components])
    )
    indexes = np.searchsorted(brain.neuron_ids, ids)
    if np.any(indexes >= brain.neuron_ids.size) or not np.array_equal(
        brain.neuron_ids[indexes], ids
    ):
        raise ValueError("clearance components name neurons outside the compiled brain")
    return ClearanceHead(indexes.astype(np.int32), config.clearance_weight)


def load_any_connectome_model(path: Path) -> ConnectomeModelConfig:
    """The model of a connectome config in either the clip or the stills experiment format."""
    format_name = json.loads(path.read_text()).get("format")
    if format_name == "fly-brain-connectome-clip-experiment-v1":
        return load_connectome_clip_config(path)[0]
    return load_connectome_config(path)[0]


def load_connectome_config(
    path: Path,
) -> tuple[ConnectomeModelConfig, ConnectomeTrainingConfig]:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("connectome experiment config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-connectome-experiment-v1":
        raise ValueError("unsupported connectome experiment config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("connectome experiment config requires model and training objects")
    try:
        return ConnectomeModelConfig(
            **cast(dict[str, Any], model_values)
        ), ConnectomeTrainingConfig(**cast(dict[str, Any], training_values))
    except TypeError as error:
        raise ValueError(f"invalid connectome experiment setting: {error}") from error


def _connectome_cell_types(
    config: ConnectomeModelConfig, data_driven: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """Named cell types to load; central-complex and fan-shaped-body types only when selected."""
    cell_types = PHOTORECEPTOR_TYPES + LAMINA_RELAY_TYPES + MEDULLA_RELAY_TYPES
    if R7_PATHWAY_COMPONENT in config.components:
        cell_types += R7_PATHWAY_TYPES
    if set(CENTRAL_COMPLEX_COMPONENTS).intersection(config.components):
        cell_types += central_complex_cell_types()
    if set(FAN_SHAPED_BODY_COMPONENTS).intersection(config.components):
        cell_types += fan_shaped_body_cell_types()
    return cell_types + data_driven


def _data_driven_types(
    connectome_root: Path, config: ConnectomeModelConfig
) -> tuple[tuple[str, ...], tuple[str, ...], PathwaySelection]:
    """Goal-circuit and steering-output cell types (ADR 0032) and the collision, descending and
    touch pathways (ADR 0034), when those components are used."""
    loader = MaleCNSLoader(
        connectome_root,
        minimum_synapse_count=config.minimum_synapse_count,
        verify_checksums=False,
    )
    goal: tuple[str, ...] = ()
    steering: tuple[str, ...] = ()
    if GOAL_CIRCUIT_COMPONENT in config.components:
        found = loader.input_share_types(
            GOAL_CIRCUIT_TARGETS, minimum_share=GOAL_CIRCUIT_INPUT_SHARE
        )
        goal = tuple(sorted(set(found) | {t for group in GOAL_CIRCUIT_TARGETS for t in group}))
    if STEERING_OUTPUT_COMPONENT in config.components:
        steering = loader.output_share_types(("PFL3",), minimum_share=STEERING_OUTPUT_SHARE)
    pathways = select_pathways(loader, tuple(config.components), steering_output_types=steering)
    return goal, steering, pathways


def _optic_lobe_types(connectome_root: Path, config: ConnectomeModelConfig) -> tuple[str, ...]:
    if OPTIC_LOBE_COMPONENT not in config.components:
        return ()
    loader = MaleCNSLoader(
        connectome_root,
        minimum_synapse_count=config.minimum_synapse_count,
        verify_checksums=False,
    )
    return optic_lobe_types(loader, minimum_share=config.optic_lobe_input_share)


def compass_heading_angles(
    brain: CompiledBrain, graph: ConnectomeGraph, connectome_root: Path
) -> NDArray[np.float64]:
    """Heading (radians) per compiled neuron: bridge glomerulus where the instance names one,
    then connectivity for FC2, hDelta and FB5A (two passes); NaN elsewhere.

    ``_compass_layout`` stays EPG-only because the ring-attractor search scores EPG angles.
    """
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    named = np.isin(types, (*COMPASS_TYPES, *STEERING_TYPES, *VECTOR_INPUT_TYPES))
    angles = np.full(types.size, np.nan)
    if named.any():
        instances = MaleCNSLoader(connectome_root, verify_checksums=False).instances(
            brain.neuron_ids[named]
        )
        for index in np.flatnonzero(named):
            try:
                angles[index] = pb_glomerulus_angle(instances[int(brain.neuron_ids[index])])
            except ValueError:
                continue
    columnar = np.isin(
        types, (*GOAL_MEMORY_TYPES, *FAN_SHAPED_BODY_COLUMN_TYPES, *GOAL_TANGENTIAL_TYPES)
    )
    if columnar.any():
        angles, _ = connectivity_angles(
            brain.source_indexes,
            brain.target_indexes,
            brain.anatomical_weights,
            angles,
            columnar,
            passes=2,
        )
    return angles


def _release_settings(
    config: ConnectomeModelConfig, component_types: dict[str, set[str]]
) -> tuple[tuple[tuple[str, float], ...], tuple[str, ...]]:
    """Release thresholds per cell type and the spiking types, from ``neuron_models``.

    Explicit ``release_thresholds`` win; every cell type of a threshold or spiking component
    otherwise starts at ``release_threshold_initial``.
    """
    thresholds = dict(config.release_thresholds)
    spiking: set[str] = set()
    for component, kind in config.neuron_models.items():
        if kind == "graded":
            continue
        for cell_type in component_types.get(component, set()):
            thresholds.setdefault(cell_type, config.release_threshold_initial)
            if kind == "spiking":
                spiking.add(cell_type)
    return tuple(sorted(thresholds.items())), tuple(sorted(spiking))


def _goal_plasticity(
    graph: ConnectomeGraph,
    components: dict[str, NetworkComponent],
    config: ConnectomeModelConfig,
) -> PlasticSynapses | None:
    """FB-tangential -> FC2 plastic synapses gated by visual projection (ADR 0032)."""
    if config.goal_plasticity == "none":
        return None
    neurons = graph.neurons
    circuit = components["goal_circuit"].neuron_ids
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, circuit)]
    tangentials = circuit[np.char.startswith(types.astype(str), "FB")]
    goal = circuit[np.isin(types, GOAL_MEMORY_TYPES)]
    return PlasticSynapses(
        source_ids=tangentials,
        target_ids=goal,
        gate_source_ids=components["visual_projection"].neuron_ids,
        gate=config.goal_plasticity_gate,
    )


#: Cell-type prefixes on the routes from vision into the compass and fan-shaped body: the
#: anterior visual pathway (TuBu), the noduli inputs (LNO, GLNO, LCNO) and FB tangentials.
ROUTE_TYPE_PREFIXES = ("TuBu", "LNO", "GLNO", "LCNO", "FB")


def routed_visual_sources(
    graph: ConnectomeGraph, visual_ids: NDArray[np.int64], *, minimum_count: int = 5
) -> NDArray[np.int64]:
    """The visual projection neurons with at least ``minimum_count`` synapses onto a neuron
    whose type starts with one of ``ROUTE_TYPE_PREFIXES`` (audit 5, routed arm)."""
    neurons = graph.neurons
    targets = np.searchsorted(neurons.neuron_ids, graph.synapses.target_ids)
    target_types = neurons.cell_types[targets].astype(str)
    on_route = np.zeros(target_types.size, dtype=np.bool_)
    for prefix in ROUTE_TYPE_PREFIXES:
        on_route |= np.char.startswith(target_types, prefix)
    strong = graph.synapses.counts >= minimum_count
    sources = graph.synapses.source_ids[on_route & strong]
    routed = np.intersect1d(np.asarray(visual_ids, dtype=np.int64), sources).astype(np.int64)
    if routed.size == 0:
        raise ValueError("no visual projection neuron reaches the compass or noduli routes")
    return routed


def transfer_checkpoint(
    loaded: BrainParameters,
    old_config_path: Path,
    layout: SensorLayout,
    connectome_root: Path,
    model: ConnectomeClipModel,
    graph: ConnectomeGraph,
) -> tuple[BrainParameters, dict[str, object]]:
    """Map a checkpoint from another graph onto ``model``: gains by pair name, biases by body."""
    old_config, _, _ = load_connectome_clip_config(old_config_path)
    old_graph, _, _, _, old_compiler = build_connectome(layout, connectome_root, old_config)
    old_brain = old_compiler.compile()
    if np.asarray(loaded.edge_gain).shape != (old_brain.edge_gain_count,):
        raise ValueError("the initial checkpoint does not match its stated config")
    old_types = old_graph.neurons.cell_types[
        np.searchsorted(old_graph.neurons.neuron_ids, old_brain.neuron_ids)
    ]
    brain = model.brain
    types = graph.neurons.cell_types[np.searchsorted(graph.neurons.neuron_ids, brain.neuron_ids)]
    new_pairs = type_pair_names(brain, types)
    default = np.asarray(model.initialize(0).edge_gain)
    raw, matched = _transfer_gains(
        type_pair_names(old_brain, old_types), np.asarray(loaded.edge_gain), new_pairs, default
    )
    bias = np.zeros(brain.neuron_ids.size, dtype=np.float32)
    old_bias = dict(
        zip(old_brain.neuron_ids.tolist(), np.asarray(loaded.neuron_bias).tolist(), strict=True)
    )
    for index, body in enumerate(brain.neuron_ids.tolist()):
        bias[index] = old_bias.get(body, 0.0)
    report: dict[str, object] = {
        "config": str(old_config_path),
        "matched_pairs": matched,
        "pairs": len(new_pairs),
        "matched_neurons": int(np.isin(brain.neuron_ids, old_brain.neuron_ids).sum()),
    }
    moved = loaded._replace(
        edge_gain=jnp.asarray(raw),  # pyright: ignore[reportUnknownMemberType]
        neuron_bias=jnp.asarray(bias),  # pyright: ignore[reportUnknownMemberType]
    )
    # ADR 0037 per-type parameters, indexed by sorted unique cell-type name: move them by name
    # (decision 20), so a calibrated circuit keeps its resting potentials and time constants.
    fresh = model.initialize(0)
    old_type_names = np.unique(old_types)  # the compiled neurons' types, as the compiler
    new_type_names = np.unique(types)  # indexes them (sorted unique names)
    for name in ("type_bias", "type_time_constant"):
        old_values = np.asarray(getattr(loaded, name))
        default = np.asarray(getattr(fresh, name))
        if old_values.size == old_type_names.size and default.size == new_type_names.size:
            values, type_matches = transfer_by_name(
                old_type_names, old_values, new_type_names, default
            )
            moved = moved._replace(**{name: jnp.asarray(values)})  # pyright: ignore[reportUnknownMemberType]
            report[f"{name}_matched"] = type_matches
    return moved, report


def transfer_by_name(
    old_names: NDArray[np.str_],
    old_values: NDArray[np.floating],
    new_names: NDArray[np.str_],
    default: NDArray[np.floating],
) -> tuple[NDArray[np.float32], int]:
    """Per-name values (e.g. each cell type's resting potential) moved onto a new name list;
    names the old list lacks keep ``default``. Returns the values and how many matched."""
    lookup = dict(zip(np.asarray(old_names).tolist(), np.asarray(old_values).tolist(), strict=True))
    values = np.asarray(default, dtype=np.float32).copy()
    matched = 0
    for index, name in enumerate(np.asarray(new_names).tolist()):
        if name in lookup:
            values[index] = lookup[name]
            matched += 1
    return values, matched


def _transfer_gains(
    old_pairs: list[str],
    old_raw: NDArray[np.floating],
    new_pairs: list[str],
    default_raw: NDArray[np.floating],
) -> tuple[NDArray[np.float32], int]:
    """Raw gains for ``new_pairs`` from an older brain's ``SOURCE>TARGET`` gains, else default."""
    by_name = dict(zip(old_pairs, np.asarray(old_raw, dtype=np.float64).tolist(), strict=True))
    raw = np.array(
        [
            by_name.get(pair, float(default))
            for pair, default in zip(new_pairs, default_raw, strict=True)
        ],
        dtype=np.float32,
    )
    return raw, sum(pair in by_name for pair in new_pairs)


def egocentric_projection(
    graph: ConnectomeGraph,
    components: dict[str, NetworkComponent],
    connectome_root: Path,
    config: ConnectomeModelConfig,
) -> EgocentricProjection | None:
    """PFN vector input (ADR 0030): visual-projection sources, PFN targets at their FB shifts."""
    if config.egocentric_input == "none":
        return None
    neurons = graph.neurons
    ids = neurons.neuron_ids.astype(np.int64)
    counts = graph.synapses.counts.astype(np.float64)
    source = np.searchsorted(ids, graph.synapses.source_ids)
    target = np.searchsorted(ids, graph.synapses.target_ids)
    pfn = np.isin(ids, components["vector_inputs"].neuron_ids)
    angles = np.full(ids.size, np.nan)
    instances = MaleCNSLoader(connectome_root, verify_checksums=False).instances(ids[pfn])
    for index in np.flatnonzero(pfn):
        try:
            angles[index] = pb_glomerulus_angle(instances[int(ids[index])])
        except ValueError:
            continue
    columnar = np.isin(neurons.cell_types, (*GOAL_MEMORY_TYPES, *FAN_SHAPED_BODY_COLUMN_TYPES))
    angles, _ = connectivity_angles(source, target, counts, angles, columnar, passes=2)
    offsets = projection_offsets(source, target, counts, angles, pfn, columnar)
    usable = pfn & np.isfinite(offsets)
    if not usable.any():
        raise ValueError("no PFN neuron has a measurable fan-shaped-body offset")
    sources = np.asarray(components["visual_projection"].neuron_ids, dtype=np.int64)
    if config.egocentric_sources == "routed":
        sources = routed_visual_sources(graph, sources)
    return EgocentricProjection(
        source_ids=sources,
        target_ids=ids[usable],
        target_offsets=offsets[usable],
    )


def build_connectome(
    layout: SensorLayout,
    connectome_root: Path,
    config: ConnectomeModelConfig,
) -> tuple[
    ConnectomeGraph,
    BrainNetwork,
    dict[str, NetworkComponent],
    ReceptorInputMap,
    BrainCompiler,
]:
    goal_types, steering_types, pathways = _data_driven_types(connectome_root, config)
    optic_types = _optic_lobe_types(connectome_root, config)
    cell_types = _connectome_cell_types(
        config, goal_types + steering_types + pathways.all_types() + optic_types
    )
    selector_loader = MaleCNSLoader(
        connectome_root,
        minimum_synapse_count=config.minimum_synapse_count,
    )
    selected_ids = selector_loader.annotation_ids(
        cell_types=cell_types,
        classes=(
            ("Kenyon_Cell",)
            if {VISUAL_KENYON_COMPONENT, VISUAL_KENYON_INPUT_COMPONENT}.intersection(
                config.components
            )
            else ()
        ),
        superclasses=("visual_projection",),
    )
    graph = MaleCNSLoader(
        connectome_root,
        minimum_synapse_count=config.minimum_synapse_count,
        neuron_ids=selected_ids,
        input_totals=config.weight_normalization == "full",
    ).load()
    templated: TemplatedGraph | None = None
    column_match: ColumnMatch | None = None
    if config.receptor_map == "column_template":
        # Endgame E1/E1b: real photoreceptors take the column most of their synapses go to
        # (capped at the fly's 6/1/1), the column grid is matched one to one to the eye, and
        # matched columns are filled with template photoreceptors of their ommatidium's subtype.
        cell_columns, grid = selector_loader.cell_columns()
        photoreceptor_ids = np.asarray(
            graph.neurons.neuron_ids[np.isin(graph.neurons.cell_types, PHOTORECEPTOR_TYPES)],
            dtype=np.int64,
        )
        types = dict(
            zip(graph.neurons.neuron_ids.tolist(), graph.neurons.cell_types.tolist(), strict=True)
        )
        sides = dict(
            zip(graph.neurons.neuron_ids.tolist(), graph.neurons.sides.tolist(), strict=True)
        )
        real_columns, over_capacity = assign_columns(
            selector_loader.photoreceptor_column_support(photoreceptor_ids), types, sides
        )
        rim_columns: dict[str, set[tuple[float, float]]] = {"L": set(), "R": set()}
        for body, column in real_columns.items():
            if types[body] in DORSAL_RIM_TYPES and sides[body] in rim_columns:
                rim_columns[sides[body]].add(column)
        column_match = match_column_grid(layout, grid, rim_columns)
        template = photoreceptor_template(
            graph, real_columns, cell_columns, minimum_count=config.minimum_synapse_count
        )
        covering = covering_template(
            graph, real_columns, cell_columns, minimum_count=config.minimum_synapse_count
        )
        templated = add_template_photoreceptors(
            graph,
            column_match.subtypes(layout),
            real_columns,
            cell_columns,
            template,
            covering=covering,
        )
        graph = templated.graph
        templated = replace(
            templated,
            summary={
                **templated.summary,
                "template": template,
                "covering": covering[0],
                "over_capacity": len(over_capacity),
            },
        )
    network = build_first_visual_network(
        graph,
        minimum_synapse_count=config.minimum_synapse_count,
        component_names=config.components,
        extra_specs=data_driven_component_specs(goal_types, steering_types)
        + pathway_component_specs(pathways)
        + ((optic_lobe_component_spec(optic_types),) if optic_types else ()),
    )
    components = {component.spec.name: component for component in network.components}
    component_types = {
        name: set(
            graph.neurons.cell_types[
                np.isin(graph.neurons.neuron_ids, component.neuron_ids)
            ].tolist()
        )
        for name, component in components.items()
        if name in config.neuron_models
    }
    release_thresholds, spiking_types = _release_settings(config, component_types)
    photoreceptors = components["photoreceptors"]
    if templated is not None:
        assert column_match is not None
        input_map = build_column_input_map(
            layout, graph, photoreceptors, templated.columns, column_match
        )
        input_map = replace(
            input_map,
            details={**input_map.details, "template_photoreceptors": templated.summary},
        )
    elif config.receptor_map == "retinotopic":
        input_map = build_retinotopic_input_map(
            layout,
            graph,
            photoreceptors,
            selector_loader.photoreceptor_columns(np.asarray(photoreceptors.neuron_ids)),
        )
    else:
        input_map = build_receptor_input_map(layout, graph, photoreceptors)
    readout_neuron_ids = np.unique(
        np.concatenate([components[name].neuron_ids for name in config.readout_components])
    )
    ports = [input_map.input_port()]
    if config.self_motion_input == "pen_yaw":
        ports.append(
            InputPort(
                SELF_MOTION_PORT,
                self_motion_neurons(graph),
                InjectionRule.ADDITIVE,
                BiologicalStatus.APPROXIMATION,
            )
        )
    if config.touch_input == "ascending":
        ports.append(
            InputPort(
                TOUCH_PORT,
                touch_neurons(components),
                InjectionRule.ADDITIVE,
                BiologicalStatus.APPROXIMATION,
            )
        )
    spec = BrainModelSpec(
        network,
        tuple(ports),
        OutputHead(
            "honey_localisation",
            readout_neuron_ids,
            4,
            BiologicalStatus.LEARNED,
        ),
        LeakyRateDynamics(
            config.time_constant,
            config.activation,
            release_thresholds,
            config.release_threshold_sharpness,
            learn_release_thresholds=config.learn_release_thresholds,
            spiking_types=spiking_types,
            type_parameters=config.type_parameters,
        ),
        SynapseCountPolicy(
            config.initial_edge_gain,
            config.train_neuron_bias,
            config.edge_gain_mode,
            None if config.gain_parameterization == "log" else config.maximum_edge_gain,
            config.use_neurotransmitter_signs,
            config.weight_normalization,
            config.gain_parameterization,
        ),
        config.dt,
        egocentric_projection(graph, components, connectome_root, config),
        _goal_plasticity(graph, components, config),
    )
    return graph, network, components, input_map, BrainCompiler(spec)


SELF_MOTION_PORT = "angular_velocity"


TOUCH_PORT = "touch"


PEN_TYPES = ("PEN_a(PEN1)", "PEN_b(PEN2)")


YAW_CONTEXT_INDEX = 3  # yaw_rate in EGOCENTRIC_MOTION_SCHEMA


def compass_layout(
    brain: CompiledBrain, graph: ConnectomeGraph, connectome_root: Path
) -> tuple[NDArray[np.str_], NDArray[np.float64]]:
    """Cell type per compiled neuron, and the PB glomerulus angle of each EPG (NaN elsewhere)."""
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    epg = np.flatnonzero(types == "EPG")
    if epg.size == 0:
        raise ValueError("the compiled brain has no EPG neurons")
    instances = MaleCNSLoader(connectome_root, verify_checksums=False).instances(
        brain.neuron_ids[epg]
    )
    angles = np.full(types.size, np.nan)
    angles[epg] = [pb_glomerulus_angle(instances[int(brain.neuron_ids[i])]) for i in epg]
    return types, angles


def ring_compass_operating_point(
    parameters: BrainParameters,
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    connectome_root: Path,
    config: ConnectomeModelConfig,
) -> tuple[BrainParameters, dict[str, object]]:
    """Set compass type-pair gains to a ring attractor and add tonic bias to compass neurons."""
    maximum = brain.parameter_policy.maximum_edge_gain
    if maximum is None or brain.parameter_policy.edge_gain_mode != "cell_type_pair":
        raise ValueError("the compass operating point needs bounded cell-type-pair gains")
    types, angles = compass_layout(brain, graph, connectome_root)
    members = np.isin(types, COMPASS_TYPES)
    raw = np.asarray(parameters.edge_gain, dtype=np.float64)
    point = CompassOperatingPoint(tonic_bias=config.compass_tonic_bias)
    result = ring_attractor_gains(
        brain.source_indexes,
        brain.target_indexes,
        brain.anatomical_weights,
        brain.edge_group_indexes,
        maximum / (1.0 + np.exp(-raw)),
        members,
        angles,
        maximum_gain=maximum,
        point=point,
    )
    gains = raw.copy()
    chosen = result.gains[result.changed_groups]
    gains[result.changed_groups] = np.log(chosen / (maximum - chosen))
    bias = np.asarray(parameters.neuron_bias, dtype=np.float32).copy()
    bias[members] += point.tonic_bias
    report: dict[str, object] = {
        "mode": "ring_attractor",
        "biological_status": "approximation",
        "groups": int(result.changed_groups.size),
        "harmonic_eigenvalue": result.harmonic_eigenvalue,
        "other_eigenvalue": result.other_eigenvalue,
        "tonic_bias": point.tonic_bias,
        "tonic_neurons": int(members.sum()),
        "search": {"iterations": point.iterations, "seed": point.seed},
    }
    return (
        parameters._replace(
            edge_gain=jnp.asarray(gains, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
            neuron_bias=jnp.asarray(bias, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
        ),
        report,
    )


def type_pair_names(brain: CompiledBrain, types: NDArray[np.str_]) -> list[str]:
    """``SOURCE>TARGET`` per edge group, for cell-type-pair gains (one name per gain)."""
    names = [""] * brain.edge_gain_count
    for group, source, target in zip(
        brain.edge_group_indexes, brain.source_indexes, brain.target_indexes, strict=True
    ):
        if not names[group]:
            names[group] = f"{types[source]}>{types[target]}"
    return names


def build_goal_auxiliary(
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    connectome_root: Path,
    config: ConnectomeModelConfig,
) -> GoalAuxiliary:
    """EPG heading and FC2 goal neurons with their headings, for the goal target (ADR 0032)."""
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    angles = compass_heading_angles(brain, graph, connectome_root)
    heading = np.flatnonzero((types == "EPG") & np.isfinite(angles))
    goal = np.flatnonzero(np.isin(types, GOAL_MEMORY_TYPES) & np.isfinite(angles))
    if heading.size == 0 or goal.size == 0:
        raise ValueError("the goal auxiliary needs EPG and FC2 neurons with headings")
    return GoalAuxiliary(
        heading_indexes=heading,
        heading_angles=angles[heading],
        goal_indexes=goal,
        goal_angles=angles[goal],
        bump_gain=config.goal_bump_gain,
        weight=config.goal_auxiliary_weight,
    )


def fitted_compass(
    parameters: BrainParameters,
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    config: ConnectomeModelConfig,
) -> tuple[BrainParameters, dict[str, object]]:
    """Apply a fitted compass integrator: named type-pair gains and per-type biases (9i)."""
    parameters = _apply_type_pair_fit(
        parameters, brain, graph, config.compass_gains, config.compass_type_bias
    )
    report: dict[str, object] = {
        "mode": "fitted",
        "biological_status": "learned",
        "groups": len(config.compass_gains),
        "type_bias": dict(config.compass_type_bias),
        "release_thresholds": dict(config.release_thresholds),
    }
    return parameters, report


def fitted_goal(
    parameters: BrainParameters,
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    config: ConnectomeModelConfig,
) -> tuple[BrainParameters, dict[str, object]]:
    """Apply a fitted fan-shaped-body goal memory (ADR 0030)."""
    parameters = _apply_type_pair_fit(
        parameters, brain, graph, config.goal_gains, config.goal_type_bias
    )
    report: dict[str, object] = {
        "mode": "fitted",
        "biological_status": "learned",
        "groups": len(config.goal_gains),
        "type_bias": dict(config.goal_type_bias),
    }
    return parameters, report


def _apply_type_pair_fit(
    parameters: BrainParameters,
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    gains_by_pair: dict[str, float],
    type_bias: dict[str, float],
) -> BrainParameters:
    """Set named SOURCE>TARGET effective gains and add per-type biases."""
    maximum = brain.parameter_policy.maximum_edge_gain
    log_gains = brain.parameter_policy.gain_parameterization == "log"
    if (maximum is None and not log_gains) or brain.parameter_policy.edge_gain_mode != (
        "cell_type_pair"
    ):
        raise ValueError("fitted gains need bounded or log cell-type-pair gains")
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    gains = type_pair_raw_gains(
        np.asarray(parameters.edge_gain),
        brain.edge_group_indexes,
        types[brain.source_indexes],
        types[brain.target_indexes],
        gains_by_pair,
        maximum,
        log_gains=log_gains,
    )
    bias = np.asarray(parameters.neuron_bias, dtype=np.float32).copy()
    for cell_type, value in type_bias.items():
        selected = types == cell_type
        if not selected.any():
            raise ValueError(f"type bias names unknown cell type {cell_type!r}")
        bias[selected] += value
    return parameters._replace(
        edge_gain=jnp.asarray(gains, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
        neuron_bias=jnp.asarray(bias, dtype=jnp.float32),  # pyright: ignore[reportUnknownMemberType]
    )


def self_motion_neurons(graph: ConnectomeGraph) -> NDArray[np.int64]:
    """PEN neurons, which carry angular velocity from the noduli into the compass."""
    neurons = graph.neurons
    ids = np.sort(neurons.neuron_ids[np.isin(neurons.cell_types, PEN_TYPES)]).astype(np.int64)
    if ids.size == 0:
        raise ValueError("the graph has no PEN neurons for the self-motion port")
    return ids


def pen_self_motion_signs(graph: ConnectomeGraph) -> NDArray[np.float32]:
    """+1 for left and -1 for right PEN neurons; turning drives the two sides oppositely."""
    ids = self_motion_neurons(graph)
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, ids)]
    if not np.all(np.isin(sides, ("L", "R"))):
        raise ValueError("every PEN neuron needs a left or right side for the self-motion port")
    return np.where(sides == "L", 1.0, -1.0).astype(np.float32)


def stage_of_type(
    graph: ConnectomeGraph, components: Mapping[str, NetworkComponent]
) -> dict[str, str]:
    """Each cell type's stage: the component its neurons belong to (later, more specific
    components such as ``anterior_visual_inputs`` win over the ones they are part of)."""
    neurons = graph.neurons
    stage: dict[str, str] = {}
    for name, component in components.items():
        index = np.searchsorted(neurons.neuron_ids, component.neuron_ids)
        for cell_type in np.unique(neurons.cell_types[index]):
            stage[str(cell_type)] = name
    return stage


def apply_calibration(
    parameters: BrainParameters,
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    components: Mapping[str, NetworkComponent],
    config: ConnectomeModelConfig,
) -> BrainParameters:
    """The calibrated starting point (ADR 0037): input scales on the inputs each type gets
    from other stages, resting-potential shifts per type, and fixed per-neuron shifts."""
    types = graph.neurons.cell_types[np.searchsorted(graph.neurons.neuron_ids, brain.neuron_ids)]
    if config.type_input_scale:
        parameters = scale_type_inputs(
            parameters, brain, types, config.type_input_scale, stage_of_type(graph, components)
        )
    if config.type_pair_scale:
        parameters = scale_type_pairs(parameters, brain, types, config.type_pair_scale)
    if config.type_resting_shift:
        parameters = shift_type_bias(parameters, brain, types, config.type_resting_shift)
    if config.neuron_resting_shift_file is not None:
        parameters = load_neuron_shift(Path(config.neuron_resting_shift_file), brain, parameters)
    return parameters


def initial_parameters(
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    config: ConnectomeModelConfig,
    components: Mapping[str, NetworkComponent],
    seed: int = 0,
) -> BrainParameters:
    """A model's starting parameters: fresh, the calibrated type input scales (ADR 0037),
    then the fitted compass, when the config has them."""
    parameters = brain.initialize_parameters(seed)
    if (
        config.type_input_scale
        or config.type_pair_scale
        or config.type_resting_shift
        or config.neuron_resting_shift_file
    ):
        parameters = apply_calibration(parameters, brain, graph, components, config)
    if config.compass_operating_point == "fitted":
        parameters, _ = fitted_compass(parameters, brain, graph, config)
    return parameters


def blind_port_values(
    ports: NDArray[np.float32], config: ConnectomeModelConfig
) -> NDArray[np.float32]:
    """The photoreceptor port values, zeroed for the blind control (approach issue 6)."""
    return np.zeros_like(ports) if config.blind else ports


def connectome_clip_batch(
    dataset: CachedClipDataset,
    split: str,
    config: ConnectomeModelConfig,
    graph: ConnectomeGraph,
    components: Mapping[str, NetworkComponent] | None = None,
) -> TemporalBatch:
    """Port values per frame, then self-motion and touch port values when configured."""
    pen = config.self_motion_input == "pen_yaw"
    touch = config.touch_input == "ascending"
    if not pen and not touch:
        plain = dataset.batch(split)
        return TemporalBatch(
            blind_port_values(plain.features, config),
            plain.time_mask,
            plain.presence,
            plain.direction,
        )
    batch = dataset.batch(split, include_context=True)
    width = batch.input_width - dataset.motion_context.shape[1]
    context = batch.features[:, :, width:]
    parts = [blind_port_values(batch.features[:, :, :width], config)]
    if pen:
        parts.append(
            self_motion_port_values(
                context,
                yaw_index=YAW_CONTEXT_INDEX,
                signs=pen_self_motion_signs(graph),
                scale=config.self_motion_scale,
            )
        )
    if touch:
        if components is None:
            raise ValueError("touch input needs the network components")
        parts.append(
            touch_port_values(
                context,
                sides=touch_port_sides(graph, touch_neurons(components)),
                scale=config.touch_scale,
            )
        )
    features = np.concatenate(parts, axis=2)
    return TemporalBatch(features, batch.time_mask, batch.presence, batch.direction)


def touch_neurons(components: Mapping[str, NetworkComponent]) -> NDArray[np.int64]:
    """The touch ascending neurons (ADR 0034), sorted."""
    if TOUCH_COMPONENT not in components:
        raise ValueError("touch input requires the touch_ascending component")
    return np.sort(components[TOUCH_COMPONENT].neuron_ids).astype(np.int64)


def touch_port_sides(graph: ConnectomeGraph, ids: NDArray[np.int64]) -> NDArray[np.str_]:
    """Each touch neuron's side, L or R; front touch drives both."""
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, ids)]
    if not np.all(np.isin(sides, ("L", "R"))):
        raise ValueError("every touch neuron needs a left or right side for the touch port")
    return sides
