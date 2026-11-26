"""Local preprocessing and baseline experiment commands."""

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import TEACHER_ACTION_SCHEMA, TOUCH_CONTEXT_NAMES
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
from fly_brain.connectome.central_complex import (
    ANTERIOR_VISUAL_INPUT_TYPES,
    COMPASS_TYPES,
    FAN_SHAPED_BODY_COLUMN_TYPES,
    GOAL_CIRCUIT_COMPONENT,
    GOAL_CIRCUIT_INPUT_SHARE,
    GOAL_CIRCUIT_TARGETS,
    GOAL_MEMORY_TYPES,
    GOAL_TANGENTIAL_TYPES,
    RING_NEURON_TYPES,
    STEERING_OUTPUT_COMPONENT,
    STEERING_OUTPUT_SHARE,
    STEERING_TYPES,
    TUBERCLE_BULB_TYPES,
    VECTOR_INPUT_TYPES,
    data_driven_component_specs,
)
from fly_brain.connectome.compass import (
    CompassOperatingPoint,
    bump_metrics,
    compass_modes,
    connectivity_angles,
    output_angles,
    pb_glomerulus_angle,
    projection_offsets,
    ring_attractor_gains,
    type_pair_raw_gains,
)
from fly_brain.connectome.goal import (
    GoalFit,
    GoalHoldConfig,
    GoalWriteConfig,
    GoalWriteFit,
    fit_goal_hold,
    fit_goal_write,
    probe_goal_heading,
)
from fly_brain.connectome.goal_probe import (
    error_by_time_since_occlusion,
    goal_hold_metrics,
    onset_frames,
    stored_pattern_phase,
)
from fly_brain.connectome.integrator import (
    CompassCircuit,
    IntegratorFitConfig,
    IntegratorStage,
    constant_turn_response,
    fit_compass_integrator,
)
from fly_brain.connectome.pathways import (
    PATHWAY_COMPONENTS,
    TOUCH_COMPONENT,
    PathwaySelection,
    pathway_component_specs,
    select_pathways,
    touch_port_values,
)
from fly_brain.connectome.ports import EgocentricProjection, PlasticSynapses
from fly_brain.connectome.subcircuit import extract_subcircuit
from fly_brain.connectome.trace import (
    bump_phase_strength,
    component_flow,
    goal_phase_strength,
    primary_components,
    readout_decoding,
)
from fly_brain.connectome.visual import (
    LAMINA_RELAY_TYPES,
    MEDULLA_RELAY_TYPES,
    PHOTORECEPTOR_TYPES,
    VISUAL_KENYON_COMPONENT,
    VISUAL_KENYON_INPUT_COMPONENT,
)
from fly_brain.contracts import BrainTargets, Eye, SensorLayout
from fly_brain.datasets import (
    CachedClipDataset,
    CachedStillDataset,
    StillLabelAuditConfig,
    audit_still_labels,
    combine_batches,
    combine_clip_features,
    convert_honey_factory_clips,
    convert_honey_factory_dataset,
    load_image_localization_batches,
)
from fly_brain.experiments import load_checkpoint, save_checkpoint
from fly_brain.experiments.runs import finish_run, list_runs, start_run
from fly_brain.live import ActionMapper, AgentStep, BrainAgent, FrameEncoder, run_episode
from fly_brain.live.agent import ConstantAgent
from fly_brain.live.dagger import DaggerRecorder, merge_clip_caches
from fly_brain.live.inputs import EpisodeInputs, trace_columns
from fly_brain.live.launch import GameSession, live_control_command
from fly_brain.live.reflex import AvoidanceReflex
from fly_brain.live.student import answer_student
from fly_brain.live.video import EpisodeVideo
from fly_brain.models import (
    ActionHead,
    ActionPrediction,
    ActionTemporalBatch,
    CNNLocalizationModel,
    ConnectomeActivityEncoder,
    ConnectomeBatch,
    ConnectomeClipActivityTransform,
    ConnectomeClipModel,
    ConnectomeClipTrainingConfig,
    ConnectomeInputTransform,
    ConnectomeLocalizationModel,
    ConnectomeModelConfig,
    ConnectomeTrainingConfig,
    LinearLocalizationModel,
    LocalizationBatch,
    MLPLocalizationModel,
    MLPParameters,
    ReceptorPoolingInputTransform,
    RecurrentActionModel,
    RecurrentLocalizationModel,
    RecurrentTrainingConfig,
    SpatialBatch,
    SpatialCoverageInputTransform,
    SpatialLocalizationModel,
    SpatialModelConfig,
    SpatialParameters,
    SpatialTopology,
    SpatialTrainingConfig,
    TemporalBatch,
    TemporalPrediction,
    build_angular_topology,
    self_motion_port_values,
    train_cnn,
    train_connectome,
    train_connectome_clips,
    train_linear,
    train_mlp,
    train_recurrent,
    train_recurrent_actions,
    train_spatial,
)
from fly_brain.models.connectome_clips import (
    ClearanceHead,
    ClearanceTargets,
    GoalAuxiliary,
    action_metrics,
    clearance_metrics,
)
from fly_brain.tasks import HoneyLocalizationPrediction, evaluate_localization
from fly_brain.tasks.breakdown import by_distance, scene_intervals
from fly_vision.config import FlyVisionConfig
from fly_vision.eye import FlyEye
from fly_vision.lattice import default_lattice
from fly_vision.projection import honey_factory_panorama, to_unit
from honey_factory_tools.clips import iter_clips
from honey_factory_tools.control import ControlClient
from honey_factory_tools.student import StudentClient


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fly-brain")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-stills")
    prepare.add_argument("datasets", nargs="+", type=Path)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--matrix-cache", required=True, type=Path)
    prepare.add_argument("--workers", type=int, default=1)
    prepare_clips = commands.add_parser("prepare-clips")
    prepare_clips.add_argument("dataset", type=Path)
    prepare_clips.add_argument("--out", required=True, type=Path)
    prepare_clips.add_argument("--matrix-cache", required=True, type=Path)
    prepare_clips.add_argument("--frontend-checkpoint", required=True, type=Path)
    prepare_clips.add_argument("--prediction-batch-size", type=int, default=64)
    prepare_clips.add_argument("--frame-selection", choices=("all", "tick"), default="tick")
    prepare_connectome_clips = commands.add_parser("prepare-connectome-clips")
    prepare_connectome_clips.add_argument("dataset", type=Path)
    prepare_connectome_clips.add_argument("--out", required=True, type=Path)
    prepare_connectome_clips.add_argument("--matrix-cache", required=True, type=Path)
    prepare_connectome_clips.add_argument("--layout-cache", required=True, type=Path)
    prepare_connectome_clips.add_argument("--connectome-root", required=True, type=Path)
    prepare_connectome_clips.add_argument("--config", required=True, type=Path)
    prepare_connectome_clips.add_argument("--connectome-checkpoint", required=True, type=Path)
    prepare_connectome_clips.add_argument("--frontend-checkpoint", required=True, type=Path)
    prepare_connectome_clips.add_argument(
        "--activity-components", nargs="+", default=[VISUAL_KENYON_COMPONENT]
    )
    prepare_connectome_clips.add_argument("--transitions-per-frame", type=int, default=1)
    prepare_connectome_clips.add_argument(
        "--state-mode",
        choices=("carry", "reset"),
        default="carry",
        help="carry connectome state across frames or settle each frame from rest",
    )
    prepare_connectome_clips.add_argument("--prediction-batch-size", type=int, default=64)
    prepare_connectome_clips.add_argument(
        "--frame-selection", choices=("all", "tick"), default="tick"
    )
    combine_clips = commands.add_parser("combine-clip-features")
    combine_clips.add_argument(
        "--part", action="append", required=True, metavar="NAME=CACHE", help="named clip cache"
    )
    combine_clips.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="NAME=GROUP[,GROUP...]",
        help="composite feature group concatenating existing groups",
    )
    combine_clips.add_argument("--out", required=True, type=Path)
    probe = commands.add_parser(
        "probe-clip-features",
        help="decode presence and bearing from each feature group with the same framewise MLP",
    )
    probe.add_argument("cache", type=Path)
    probe.add_argument("--groups", nargs="+", required=True)
    probe.add_argument("--steps", type=int, default=3_000)
    probe.add_argument("--batch-size", type=int, default=128)
    probe.add_argument("--hidden-width", type=int, default=64)
    probe.add_argument("--learning-rate", type=float, default=1e-3)
    probe.add_argument("--seeds", type=int, nargs="+", default=[0])
    probe.add_argument("--evaluation-split", default="test")
    probe.add_argument("--report", required=True, type=Path)
    port_clips = commands.add_parser(
        "prepare-port-clips", help="cache each clip frame's connectome input port values"
    )
    port_clips.add_argument("dataset", type=Path)
    port_clips.add_argument("--out", required=True, type=Path)
    port_clips.add_argument("--matrix-cache", required=True, type=Path)
    port_clips.add_argument("--layout-cache", required=True, type=Path)
    port_clips.add_argument("--connectome-root", required=True, type=Path)
    port_clips.add_argument("--config", required=True, type=Path)
    port_clips.add_argument("--frontend-checkpoint", required=True, type=Path)
    port_clips.add_argument("--prediction-batch-size", type=int, default=64)
    port_clips.add_argument("--frame-selection", choices=("all", "tick"), default="tick")
    clip_connectome = commands.add_parser(
        "train-connectome-clips", help="train a connectome on clips with state carried over frames"
    )
    clip_connectome.add_argument("cache", type=Path)
    clip_connectome.add_argument("--layout-cache", required=True, type=Path)
    clip_connectome.add_argument("--connectome-root", required=True, type=Path)
    clip_connectome.add_argument("--config", required=True, type=Path)
    clip_connectome.add_argument("--initial-checkpoint", type=Path)
    clip_connectome.add_argument(
        "--initial-checkpoint-config",
        type=Path,
        help="config of a checkpoint from a different graph: transfer gains by cell-type pair",
    )
    clip_connectome.add_argument("--report", type=Path)
    clip_connectome.add_argument("--checkpoint", type=Path)
    clip_connectome.add_argument(
        "--run-dir",
        type=Path,
        help="save state: write config copy, manifest, report and checkpoint into this folder",
    )
    runs = commands.add_parser("list-runs", help="compare the run folders under a directory")
    runs.add_argument("root", type=Path)
    compass_probe = commands.add_parser(
        "probe-compass",
        help="measure compass activity, eigenmodes and EPG bump tracking of a clip checkpoint",
    )
    compass_probe.add_argument("cache", type=Path)
    compass_probe.add_argument("--layout-cache", required=True, type=Path)
    compass_probe.add_argument("--connectome-root", required=True, type=Path)
    compass_probe.add_argument("--config", required=True, type=Path)
    compass_probe.add_argument("--checkpoint", required=True, type=Path)
    compass_probe.add_argument("--split", default="test")
    compass_probe.add_argument("--report", required=True, type=Path)
    store = commands.add_parser(
        "probe-goal-store",
        help="measure whether the fan-shaped-body goal store writes, holds and causes memory",
    )
    store.add_argument("cache", type=Path)
    store.add_argument("--layout-cache", required=True, type=Path)
    store.add_argument("--connectome-root", required=True, type=Path)
    store.add_argument("--config", required=True, type=Path)
    store.add_argument("--checkpoint", required=True, type=Path)
    store.add_argument("--split", default="test")
    store.add_argument("--rotation-deg", type=float, default=90.0)
    store.add_argument("--report", required=True, type=Path)
    knockout = commands.add_parser(
        "knockout-actions",
        help="silence chosen cell types in a trained model and score localisation and actions",
    )
    knockout.add_argument("cache", type=Path, help="port-value clip cache")
    knockout.add_argument("--layout-cache", required=True, type=Path)
    knockout.add_argument("--connectome-root", required=True, type=Path)
    knockout.add_argument("--run-dir", required=True, type=Path, help="a trained run folder")
    knockout.add_argument(
        "--knockout",
        action="append",
        default=None,
        metavar="NAME=TYPE[,TYPE...]",
        help="cell types to silence together (repeatable); default: PFL3, PFL, FC2, EPG, DNa02",
    )
    knockout.add_argument("--report", type=Path, help="default: RUN_DIR/knockouts.json")
    replay = commands.add_parser(
        "replay-clip",
        help="replay a recorded clip through the live encoder and agent; compare with offline",
    )
    replay.add_argument("dataset", type=Path, help="Honey Factory clip dataset directory")
    replay.add_argument("--clip-id", required=True)
    replay.add_argument("--port-cache", required=True, type=Path, help="its port-value cache")
    _add_live_arguments(replay)
    replay.add_argument("--report", required=True, type=Path)
    live = commands.add_parser(
        "run-live",
        help="drive Honey Factory with a trained brain through the control protocol",
    )
    live.add_argument("--connection-file", type=Path, help="honey-factory-control.json")
    live.add_argument(
        "--launch",
        action="store_true",
        help="start the game (LiveControl game test) and stop it afterwards",
    )
    live.add_argument("--student", action="store_true", help="launch a student server")
    live.add_argument(
        "--control-policy",
        choices=("brain", "mean-command", "teacher"),
        default="brain",
        help="mean-command: a blind control that sends the teacher's mean command every tick;"
        " teacher: the live teacher (--teacher-kind) drives, to watch it",
    )
    live.add_argument(
        "--port-cache", type=Path, help="training clips, for --control-policy mean-command"
    )
    live.add_argument(
        "--record-dagger",
        type=Path,
        help="write the brain's inputs and the teacher's labels as a clip cache (privileged)",
    )
    live.add_argument("--dagger-round", type=int, default=1, help="round number in clip ids")
    live.add_argument(
        "--target-height",
        default="0",
        help="honey height above the floor in blocks, a number or a MIN-MAX range drawn per"
        " scene (for example 1-3); default 0, on the floor",
    )
    live.add_argument(
        "--inputs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep each episode's port values and agent outputs in OUT_DIR/inputs/ for"
        " trace-live (default on)",
    )
    live.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write each episode's camera frames, with a status strip, to"
        " OUT_DIR/videos/s<seed>-scene<index>.mp4 (default on)",
    )
    live.add_argument(
        "--teacher-kind",
        choices=("realizable", "reactive", "hybrid"),
        default=None,
        help="the teacher labelling privileged episodes (match the training data's teacher)",
    )
    live.add_argument(
        "--avoidance-reflex",
        action="store_true",
        help="adjust commands by the brain's predicted clearance (ADR 0034; needs the readout)",
    )
    live.add_argument(
        "--pitch-limits",
        default=None,
        help="neck limit LOW,HIGH in degrees (positive down), e.g. 0,45; default: none",
    )
    live.add_argument(
        "--turn-before-deg",
        type=float,
        default=90.0,
        help="turn the body this far, left or right at random per episode (fixed by seed and"
        " scene), before the brain drives; the standard is 90, so honey ahead of the viewpoint"
        " gives a blind walker no free run; 0 starts at the scene's viewpoint",
    )
    live.add_argument("--mod-dir", type=Path, default=Path("packages/honey-factory"))
    live.add_argument(
        "--game-run-dir", type=Path, default=Path("packages/honey-factory/build/run/liveControl")
    )
    live.add_argument("--scene", default='{"preset": "level1"}', help="scene recipe as JSON")
    live.add_argument("--seed", type=int, required=True)
    live.add_argument("--scene-indexes", default="0", help="comma-separated, or FIRST-LAST")
    live.add_argument("--max-steps", type=int, default=200)
    live.add_argument("--reach-distance", type=float, default=1.5)
    live.add_argument("--cube-face-size", type=int, default=1024)
    live.add_argument("--out-dir", required=True, type=Path, help="episodes and summary go here")
    _add_live_arguments(live)
    drive = commands.add_parser(
        "drive-student",
        help="generate a student clip dataset (ADR 0033) with the trained brain driving",
    )
    drive.add_argument("dataset_config", type=Path, help="clip dataset config with clips.student")
    drive.add_argument("--root", required=True, type=Path, help="output folder for the dataset")
    drive.add_argument("--instances", type=int, default=1, help="game instances at once")
    drive.add_argument("--mod-dir", type=Path, default=Path("packages/honey-factory"))
    drive.add_argument("--pitch-limits", default=None, help="neck limit LOW,HIGH, e.g. 0,45")
    drive.add_argument("--start-timeout", type=float, default=900.0)
    _add_live_arguments(drive)
    circuits = commands.add_parser(
        "trace-circuits",
        help="resolve the collision, descending and touch pathways (ADR 0034) from MaleCNS",
    )
    circuits.add_argument("--connectome-root", required=True, type=Path)
    circuits.add_argument("--minimum-synapse-count", type=int, default=5)
    circuits.add_argument("--out", required=True, type=Path)
    merge = commands.add_parser(
        "merge-clip-caches", help="concatenate clip caches built for the same brain inputs"
    )
    merge.add_argument("caches", type=Path, nargs="+")
    merge.add_argument("--out", required=True, type=Path)
    trace = commands.add_parser(
        "trace-clip",
        help="write per-frame activity, decoded outputs and circuit flow for one clip",
    )
    trace.add_argument("cache", type=Path, help="port-value clip cache")
    trace.add_argument("--layout-cache", required=True, type=Path)
    trace.add_argument("--connectome-root", required=True, type=Path)
    trace.add_argument("--config", required=True, type=Path)
    trace.add_argument("--checkpoint", required=True, type=Path)
    trace.add_argument("--clip-id", required=True)
    trace.add_argument("--out", required=True, type=Path)
    trace_live = commands.add_parser(
        "trace-live",
        help="replay a live run's recorded inputs into per-episode brain traces for the viewer",
    )
    trace_live.add_argument("out_dir", type=Path, help="a run-live --out-dir with inputs/")
    trace_live.add_argument(
        "--layout-cache", type=Path, help="default: the one the run recorded with its inputs"
    )
    trace_live.add_argument(
        "--connectome-root", type=Path, help="default: the one the run recorded with its inputs"
    )
    trace_live.add_argument(
        "--episodes", nargs="*", default=None, help="input names such as s778-scene3; default all"
    )
    goal = commands.add_parser(
        "fit-goal-memory",
        help="fit the fan-shaped-body goal memory in stages (ADR 0030)",
    )
    goal.add_argument("yaw_cache", type=Path, help="clip cache whose train split gives turns")
    goal.add_argument("--layout-cache", required=True, type=Path)
    goal.add_argument("--connectome-root", required=True, type=Path)
    goal.add_argument("--config", required=True, type=Path, help="connectome clip config")
    goal.add_argument("--initial-checkpoint", required=True, type=Path)
    goal.add_argument("--compass-fit", required=True, type=Path)
    goal.add_argument("--fit-config", required=True, type=Path)
    goal.add_argument("--out", required=True, type=Path)
    integrator = commands.add_parser(
        "fit-compass-integrator",
        help="fit the compass as an angular integrator on recorded yaw (ADR 0028)",
    )
    integrator.add_argument("yaw_cache", type=Path, help="clip cache whose train split gives yaw")
    integrator.add_argument("--layout-cache", required=True, type=Path)
    integrator.add_argument("--connectome-root", required=True, type=Path)
    integrator.add_argument("--config", required=True, type=Path, help="connectome clip config")
    integrator.add_argument("--initial-checkpoint", required=True, type=Path)
    integrator.add_argument("--fit-config", required=True, type=Path)
    integrator.add_argument("--out", required=True, type=Path)
    temporal = commands.add_parser("train-recurrent")
    temporal.add_argument("cache", type=Path)
    temporal.add_argument("--config", required=True, type=Path)
    temporal.add_argument("--report", required=True, type=Path)
    temporal.add_argument("--checkpoint", required=True, type=Path)
    actions = commands.add_parser("train-recurrent-actions")
    actions.add_argument("cache", type=Path)
    actions.add_argument("--config", required=True, type=Path)
    actions.add_argument("--report", required=True, type=Path)
    actions.add_argument("--checkpoint", required=True, type=Path)
    audit = commands.add_parser("audit-stills")
    audit.add_argument("dataset", type=Path)
    audit.add_argument("cache", type=Path)
    audit.add_argument("--config", required=True, type=Path)
    audit.add_argument("--matrix-cache", required=True, type=Path)
    audit.add_argument("--report", required=True, type=Path)
    train = commands.add_parser("train-linear")
    train.add_argument("caches", nargs="+", type=Path)
    train.add_argument("--steps", type=int, default=300)
    train.add_argument("--learning-rate", type=float, default=0.05)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--report", required=True, type=Path)
    deep = commands.add_parser("train-mlp")
    deep.add_argument("caches", nargs="+", type=Path)
    deep.add_argument("--steps", type=int, default=1_000)
    deep.add_argument("--batch-size", type=int, default=128)
    deep.add_argument("--hidden-width", type=int, default=64)
    deep.add_argument("--learning-rate", type=float, default=1e-3)
    deep.add_argument("--seed", type=int, default=0)
    deep.add_argument("--report", required=True, type=Path)
    deep.add_argument("--checkpoint", required=True, type=Path)
    image = commands.add_parser("train-image-mlp")
    image.add_argument("dataset", type=Path)
    image.add_argument("labels", type=Path)
    image.add_argument("--config", required=True, type=Path)
    image.add_argument("--report", required=True, type=Path)
    image.add_argument("--checkpoint", required=True, type=Path)
    image_cnn = commands.add_parser("train-image-cnn")
    image_cnn.add_argument("dataset", type=Path)
    image_cnn.add_argument("labels", type=Path)
    image_cnn.add_argument("--config", required=True, type=Path)
    image_cnn.add_argument("--report", required=True, type=Path)
    image_cnn.add_argument("--checkpoint", required=True, type=Path)
    spatial = commands.add_parser("train-spatial")
    spatial.add_argument("caches", nargs="+", type=Path)
    spatial.add_argument("--config", required=True, type=Path)
    spatial.add_argument("--report", required=True, type=Path)
    spatial.add_argument("--checkpoint", required=True, type=Path)
    connectome = commands.add_parser("train-connectome")
    connectome.add_argument("caches", nargs="+", type=Path)
    connectome.add_argument("--connectome-root", required=True, type=Path)
    connectome.add_argument("--config", required=True, type=Path)
    connectome.add_argument("--input-map", required=True, type=Path)
    connectome.add_argument("--report", required=True, type=Path)
    connectome.add_argument("--checkpoint", required=True, type=Path)
    connectome.add_argument("--frontend-checkpoint", type=Path)
    frames = commands.add_parser(
        "prepare-frames",
        help="cache strided clip frames and visible masks, downsampled, for vision models",
    )
    frames.add_argument("datasets", nargs="+", type=Path, help="clip dataset or slice folders")
    frames.add_argument("--out", required=True, type=Path)
    frames.add_argument("--factor", type=int, default=8)
    frames.add_argument("--tick-stride", type=int, default=10)
    frames.add_argument("--max-per-clip", type=int, default=24)
    frames.add_argument("--workers", type=int, default=8)
    coarsen = commands.add_parser(
        "coarsen-frames", help="area-average a frame cache to a coarser resolution"
    )
    coarsen.add_argument("cache", type=Path)
    coarsen.add_argument("--out", required=True, type=Path)
    coarsen.add_argument("--extra-factor", required=True, type=int)
    eye_check = commands.add_parser(
        "eye-check",
        help="check A: sample a frame cache through the fly eye; train the spatial model on it",
    )
    eye_check.add_argument("cache", type=Path)
    eye_check.add_argument("--config", required=True, type=Path, help="a spatial experiment config")
    eye_check.add_argument("--run-dir", required=True, type=Path)
    eye_check.add_argument("--bootstrap", type=int, default=1000)
    eye_check.add_argument("--channels", choices=("receptors", "rgb"), default="receptors")
    heatmap = commands.add_parser(
        "train-heatmap",
        help="train and evaluate the non-fly honey heatmap (U-Net) on a frame cache",
    )
    heatmap.add_argument("cache", type=Path)
    heatmap.add_argument("--config", required=True, type=Path)
    heatmap.add_argument("--run-dir", required=True, type=Path)
    heatmap.add_argument("--bootstrap", type=int, default=1000)
    return parser


def _prepare(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        manifest = json.loads((dataset / "dataset.json").read_text())
        output = args.out / f"{manifest['dataset_id']}.fly-brain.npz"
        print(f"preparing {manifest['dataset_id']} -> {output}", flush=True)

        def progress(done: int, total: int) -> None:
            if done == total or done % 50 == 0:
                print(f"  {done}/{total}", flush=True)

        converted = convert_honey_factory_dataset(
            dataset,
            output,
            matrix_cache=args.matrix_cache,
            workers=args.workers,
            progress=progress,
        )
        print(f"  wrote {converted.rows} samples", flush=True)
    return 0


def _prepare_clips(args: argparse.Namespace) -> int:
    model, parameters, topology = _load_spatial_frontend(args.frontend_checkpoint)
    print(f"preparing clips from {args.dataset} -> {args.out}", flush=True)

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} clips", flush=True)

    converted = convert_honey_factory_clips(
        args.dataset,
        args.out,
        matrix_cache=args.matrix_cache,
        spatial_model=model,
        spatial_parameters=parameters,
        spatial_topology=topology,
        frontend_checkpoint_sha256=_file_sha256(args.frontend_checkpoint),
        prediction_batch_size=args.prediction_batch_size,
        frame_selection=args.frame_selection,
        progress=progress,
    )
    print(f"  wrote {converted.clip_count} clips and {converted.frame_count} frames", flush=True)
    return 0


def _prepare_connectome_clips(args: argparse.Namespace) -> int:
    model_config, training_config = _load_connectome_config(args.config)
    layout_dataset = CachedStillDataset.load(args.layout_cache)
    layout = _cached_sensor_layout([layout_dataset])
    graph, _, components, input_map, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    unknown = set(args.activity_components) - set(components)
    if unknown:
        raise ValueError(f"unknown activity components: {sorted(unknown)}")
    parameter_values, checkpoint_manifest = load_checkpoint(args.connectome_checkpoint)
    checkpoint_connectome = checkpoint_manifest.get("connectome")
    if not isinstance(checkpoint_connectome, dict):
        raise ValueError("connectome checkpoint lacks its graph manifest")
    checkpoint_graph = cast(dict[str, Any], checkpoint_connectome).get("graph_sha256")
    if checkpoint_graph != graph.graph_sha256:
        raise ValueError("connectome checkpoint graph does not match the compiled graph")
    parameters = BrainParameters(**cast(Any, parameter_values))
    frontend, frontend_manifest = _connectome_frontend(
        model_config,
        args.frontend_checkpoint,
        [layout_dataset],
        input_map,
        training_config.batch_size,
    )
    if frontend is None:
        raise ValueError("connectome clip activity requires an explicit input transform")
    selected = tuple(args.activity_components)
    neuron_ids = np.unique(np.concatenate([components[name].neuron_ids for name in selected]))
    feature_groups = {
        name: np.searchsorted(neuron_ids, components[name].neuron_ids).tolist() for name in selected
    }
    encoder = ConnectomeActivityEncoder(
        compiler.compile(),
        neuron_ids,
        args.transitions_per_frame,
        reset_each_frame=args.state_mode == "reset",
    )
    transform = ConnectomeClipActivityTransform(frontend, encoder, parameters)
    spatial_model, spatial_parameters, spatial_topology = _load_spatial_frontend(
        args.frontend_checkpoint
    )
    print(f"preparing connectome clips from {args.dataset} -> {args.out}", flush=True)

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} clips", flush=True)

    converted = convert_honey_factory_clips(
        args.dataset,
        args.out,
        matrix_cache=args.matrix_cache,
        spatial_model=spatial_model,
        spatial_parameters=spatial_parameters,
        spatial_topology=spatial_topology,
        frontend_checkpoint_sha256=_file_sha256(args.frontend_checkpoint),
        prediction_batch_size=args.prediction_batch_size,
        frame_selection=args.frame_selection,
        sensory_transform=transform.transform,
        sensory_feature_manifest={
            "kind": (
                "framewise_connectome_activity"
                if encoder.reset_each_frame
                else "stateful_connectome_activity"
            ),
            "components": {name: int(components[name].neuron_ids.size) for name in selected},
            "groups": feature_groups,
            "neuron_ids": neuron_ids.tolist(),
            "width": encoder.output_width,
            "transitions_per_frame": encoder.transitions_per_frame,
            "state_mode": "reset" if encoder.reset_each_frame else "carry",
            "connectome_checkpoint_sha256": _file_sha256(args.connectome_checkpoint),
            "graph_sha256": graph.graph_sha256,
            "frontend": frontend_manifest,
        },
        progress=progress,
    )
    print(f"  wrote {converted.clip_count} clips and {converted.frame_count} frames", flush=True)
    return 0


def _named_option(value: str, option: str) -> tuple[str, str]:
    name, separator, rest = value.partition("=")
    if not separator or not name or not rest:
        raise ValueError(f"{option} must have the form NAME=VALUE, got {value!r}")
    return name, rest


def _combine_clip_features(args: argparse.Namespace) -> int:
    parts: list[tuple[str, CachedClipDataset]] = []
    for value in args.part:
        name, path = _named_option(value, "--part")
        parts.append((name, CachedClipDataset.load(Path(path))))
    composites: dict[str, tuple[str, ...]] = {}
    for value in args.group:
        name, members = _named_option(value, "--group")
        composites[name] = tuple(member for member in members.split(",") if member)
    combined = combine_clip_features(parts, composites)
    combined.metadata["sensory_features"]["source_paths"] = {
        name: str(Path(path).resolve())
        for name, path in (_named_option(value, "--part") for value in args.part)
    }
    combined.save(args.out)
    groups = combined.metadata["sensory_features"]["groups"]
    print(
        f"wrote {combined.frame_count} frames x {combined.sensory_features.shape[1]} features "
        f"with groups {sorted(groups)} -> {args.out}",
        flush=True,
    )
    return 0


def _balanced_threshold(probabilities: np.ndarray, truth: np.ndarray) -> float:
    best_threshold, best_score = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = probabilities >= threshold
        recall = float(np.mean(predicted[truth])) if truth.any() else 0.0
        specificity = float(np.mean(~predicted[~truth])) if (~truth).any() else 0.0
        score = (recall + specificity) / 2.0
        if score > best_score:
            best_threshold, best_score = float(threshold), score
    return best_threshold


def _probe_clip_features(args: argparse.Namespace) -> int:
    dataset = CachedClipDataset.load(args.cache)
    entries: list[dict[str, Any]] = []
    for group in args.groups:
        train = dataset.frame_batch("train", feature_group=group)
        validation = dataset.frame_batch("validation", feature_group=group)
        evaluation = dataset.frame_batch(args.evaluation_split, feature_group=group)
        model = MLPLocalizationModel(train.input_width, hidden_width=args.hidden_width)
        seeds: list[dict[str, Any]] = []
        for seed in args.seeds:
            started = time.perf_counter()
            result = train_mlp(
                model,
                train,
                steps=args.steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                seed=seed,
            )
            validation_prediction = model.predict_features(result.parameters, validation.features)
            threshold = _balanced_threshold(
                validation_prediction.presence_probability, validation.presence > 0.5
            )
            metrics = evaluate_localization(
                model.predict_features(result.parameters, evaluation.features),
                _targets(evaluation),
                presence_threshold=threshold,
            )
            seeds.append(
                {
                    "seed": seed,
                    "selected_presence_threshold": threshold,
                    "initial_loss": result.losses[0],
                    "final_loss": result.losses[-1],
                    "wall_seconds": time.perf_counter() - started,
                    args.evaluation_split: asdict(metrics),
                }
            )
        balanced = [entry[args.evaluation_split]["presence_balanced_accuracy"] for entry in seeds]
        bearing = [entry[args.evaluation_split]["mean_bearing_error_deg"] for entry in seeds]
        entries.append(
            {
                "group": group,
                "input_width": train.input_width,
                "train_frames": train.features.shape[0],
                "evaluation_frames": evaluation.features.shape[0],
                "mean_presence_balanced_accuracy": float(np.mean(balanced)),
                "std_presence_balanced_accuracy": float(np.std(balanced)),
                "mean_bearing_error_deg": float(np.mean(bearing)),
                "std_bearing_error_deg": float(np.std(bearing)),
                "seeds": seeds,
            }
        )
        print(
            f"{group}: width {train.input_width}, balanced "
            f"{100 * np.mean(balanced):.2f}%, bearing {np.mean(bearing):.2f} deg",
            flush=True,
        )
    report = {
        "format": "fly-brain-clip-feature-probe-v1",
        "git_revision": _git_revision(),
        "dataset": dataset.metadata,
        "cache_sha256": _file_sha256(args.cache),
        "decoder": {
            "kind": "framewise_mlp_localisation",
            "hidden_width": args.hidden_width,
            "hidden_layers": 2,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "threshold": "validation balanced accuracy",
        },
        "evaluation_split": args.evaluation_split,
        "groups": entries,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


def _prepare_port_clips(args: argparse.Namespace) -> int:
    model_config, training_config = _load_connectome_config(args.config)
    layout_dataset = CachedStillDataset.load(args.layout_cache)
    layout = _cached_sensor_layout([layout_dataset])
    graph, _, _, input_map, _ = _build_connectome(layout, args.connectome_root, model_config)
    frontend, frontend_manifest = _connectome_frontend(
        model_config,
        args.frontend_checkpoint,
        [layout_dataset],
        input_map,
        training_config.batch_size,
    )
    if frontend is None:
        raise ValueError("port clips require an explicit input transform")
    spatial_model, spatial_parameters, spatial_topology = _load_spatial_frontend(
        args.frontend_checkpoint
    )
    print(f"preparing port clips from {args.dataset} -> {args.out}", flush=True)

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} clips", flush=True)

    converted = convert_honey_factory_clips(
        args.dataset,
        args.out,
        matrix_cache=args.matrix_cache,
        spatial_model=spatial_model,
        spatial_parameters=spatial_parameters,
        spatial_topology=spatial_topology,
        frontend_checkpoint_sha256=_file_sha256(args.frontend_checkpoint),
        prediction_batch_size=args.prediction_batch_size,
        frame_selection=args.frame_selection,
        sensory_transform=frontend.transform,
        sensory_feature_manifest={
            "kind": "connectome_port_values",
            "width": int(input_map.target_neuron_ids.size),
            "input_map_sha256": _input_map_sha256(input_map),
            "photoreceptor_release": graph.release.release_id,
            "frontend": frontend_manifest,
        },
        progress=progress,
    )
    print(f"  wrote {converted.clip_count} clips and {converted.frame_count} frames", flush=True)
    return 0


def _input_map_sha256(input_map: ReceptorInputMap) -> str:
    """Hash the receptor-to-port assignment, independent of the rest of the graph."""
    manifest = {
        key: value for key, value in input_map.to_manifest().items() if key != "graph_sha256"
    }
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_connectome_clip_config(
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


def _train_connectome_clips(args: argparse.Namespace) -> int:
    """Train, optionally inside a run folder that records everything needed to reproduce it."""
    if args.run_dir is None:
        if args.report is None or args.checkpoint is None:
            raise ValueError("give --report and --checkpoint, or --run-dir")
        return _train_connectome_clips_into(args)
    args.report = args.report or args.run_dir / "report.json"
    args.checkpoint = args.checkpoint or args.run_dir / "checkpoint.npz"
    inputs = {
        "cache": args.cache,
        "layout_cache": args.layout_cache,
        **({"initial_checkpoint": args.initial_checkpoint} if args.initial_checkpoint else {}),
    }
    manifest = start_run(args.run_dir, sys.argv, args.config, inputs)
    code = 1
    try:
        code = _train_connectome_clips_into(args)
    finally:
        finish_run(args.run_dir, manifest, exit_code=code)
    return code


def _list_runs(args: argparse.Namespace) -> int:
    rows = list_runs(args.root)
    columns = ("name", "started", "git", "occluded_deg", "visible_deg", "presence", "devices")
    print("\t".join(columns))
    for row in rows:
        print(
            "\t".join(
                f"{row[c]:.3f}" if isinstance(row.get(c), float) else str(row.get(c, ""))
                for c in columns
            )
        )
    return 0


_ACTION_NAMES = ("forward", "strafe", "turn_rate", "pitch_rate", "jump", "delay_ticks")


def _clip_action_head(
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


def _clip_clearance_head(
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


def _clearance_targets(dataset: CachedClipDataset, split: str) -> ClearanceTargets:
    nearness, mask = dataset.clearance_targets(split)
    if not mask.any():
        raise ValueError(
            "this cache has no clearance labels; rebuild it from clips recorded with them"
        )
    return ClearanceTargets(nearness, mask)


def _clip_clearance_report(
    model: ConnectomeClipModel,
    parameters: BrainParameters,
    dataset: CachedClipDataset,
    test: TemporalBatch,
    config: ConnectomeModelConfig,
) -> dict[str, object] | None:
    """Clearance readout scores on test, where the cache has clearance labels."""
    head = model.clearance_head
    if head is None:
        return None
    nearness, mask = dataset.clearance_targets("test")
    predicted = model.predict_clearance(parameters, test.features, test.time_mask)
    return {
        "components": list(config.clearance_components),
        "neurons": int(np.asarray(head.indexes).size),
        "weight": head.weight,
        **clearance_metrics(predicted, nearness, mask & test.time_mask),
    }


def _clip_action_report(
    model: ConnectomeClipModel,
    parameters: BrainParameters,
    dataset: CachedClipDataset,
    test: TemporalBatch,
    config: ConnectomeModelConfig,
) -> dict[str, object] | None:
    """Teacher-imitation scores on test: every labelled frame, visible and hidden ones."""
    head = model.action_head
    if head is None:
        return None
    predicted = model.predict_actions(parameters, test.features, test.time_mask)
    targets = dataset.action_targets("test", include_hidden=True)
    visible = dataset.interval_mask("test", "visible")
    names = tuple(_ACTION_NAMES[column] for column in head.columns)
    labelled = targets.mask & test.time_mask

    def score(mask: NDArray[np.bool_]) -> dict[str, object]:
        return action_metrics(predicted, targets.actions, mask, columns=head.columns, names=names)

    return {
        "components": list(config.action_components),
        "neurons": int(np.asarray(head.indexes).size),
        "columns": list(names),
        "scales": list(head.scales),
        "trained_on_hidden_frames": config.action_include_hidden,
        "all": score(labelled),
        "visible": score(labelled & visible),
        "hidden": score(labelled & ~visible),
    }


def _train_connectome_clips_into(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    model_config, transitions, training_config = _load_connectome_clip_config(args.config)
    layout_dataset = CachedStillDataset.load(args.layout_cache)
    layout = _cached_sensor_layout([layout_dataset])
    graph, network, components, input_map, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    dataset = CachedClipDataset.load(args.cache)
    raw_manifest = dataset.metadata.get("sensory_features")
    manifest = cast(dict[str, Any], raw_manifest) if isinstance(raw_manifest, dict) else {}
    if manifest.get("kind") != "connectome_port_values":
        raise ValueError("connectome clip training needs a port-value clip cache")
    if manifest.get("input_map_sha256") != _input_map_sha256(input_map):
        raise ValueError("port-value cache was built with a different receptor input map")
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    if model_config.goal_auxiliary_weight > 0:
        model = replace(
            model,
            goal_auxiliary=_goal_auxiliary(model.brain, graph, args.connectome_root, model_config),
        )
    if model_config.action_components:
        model = replace(
            model, action_head=_clip_action_head(model.brain, components, model_config, graph)
        )
    model = replace(
        model, clearance_head=_clip_clearance_head(model.brain, components, model_config)
    )
    initial: BrainParameters | None = None
    initial_manifest: dict[str, object] | None = None
    if args.initial_checkpoint is not None:
        values, checkpoint_manifest = load_checkpoint(args.initial_checkpoint)
        checkpoint_connectome = checkpoint_manifest.get("connectome")
        graph_sha = (
            cast(dict[str, Any], checkpoint_connectome).get("graph_sha256")
            if isinstance(checkpoint_connectome, dict)
            else None
        )
        loaded = BrainParameters(**cast(Any, values))
        fresh = model.initialize(training_config.seed)
        transfer: dict[str, object] | None = None
        if graph_sha != graph.graph_sha256:
            if args.initial_checkpoint_config is None:
                raise ValueError(
                    "initial checkpoint graph does not match the compiled graph; pass "
                    "--initial-checkpoint-config to transfer gains by cell-type pair"
                )
            loaded, transfer = _transfer_checkpoint(
                loaded, args.initial_checkpoint_config, layout, args.connectome_root, model, graph
            )
        elif loaded.edge_gain.shape != fresh.edge_gain.shape:
            raise ValueError("initial checkpoint gains do not match the parameter policy")
        # Keep the circuit; the readout is re-learned because the readout neurons may differ.
        initial = fresh._replace(edge_gain=loaded.edge_gain, neuron_bias=loaded.neuron_bias)
        initial_manifest = {
            "path": str(args.initial_checkpoint),
            "sha256": _file_sha256(args.initial_checkpoint),
            "reused": ["edge_gain", "neuron_bias"],
            "transfer": transfer,
        }
    operating_point: dict[str, object] | None = None
    if model_config.compass_operating_point == "fitted":
        initial, operating_point = _fitted_compass(
            initial if initial is not None else model.initialize(training_config.seed),
            model.brain,
            graph,
            model_config,
        )
    goal_point: dict[str, object] | None = None
    if model_config.goal_operating_point == "fitted":
        initial, goal_point = _fitted_goal(
            initial if initial is not None else model.initialize(training_config.seed),
            model.brain,
            graph,
            model_config,
        )
    if model_config.compass_operating_point == "ring_attractor":
        initial, operating_point = _compass_operating_point(
            initial if initial is not None else model.initialize(training_config.seed),
            model.brain,
            graph,
            args.connectome_root,
            model_config,
        )
    train = _connectome_clip_batch(dataset, "train", model_config, graph, components)
    validation = _connectome_clip_batch(dataset, "validation", model_config, graph, components)
    test = _connectome_clip_batch(dataset, "test", model_config, graph, components)
    readout_statistics: dict[str, object] = {"mode": model_config.readout_normalization}
    if model_config.readout_normalization == "initial":
        rows = np.random.default_rng(training_config.seed).permutation(train.sequences)[:32]
        model = model.with_readout_normalization(
            initial if initial is not None else model.initialize(training_config.seed),
            train.features[np.sort(rows)],
            train.time_mask[np.sort(rows)],
        )
        assert model.readout_scale is not None
        readout_statistics.update(
            {
                "clips": int(rows.size),
                "scale_min": float(np.min(model.readout_scale)),
                "scale_median": float(np.median(model.readout_scale)),
                "scale_max": float(np.max(model.readout_scale)),
            }
        )
    print(
        f"training connectome on {train.sequences} clips: {model.brain.neuron_ids.size} neurons, "
        f"{transitions} transitions per frame",
        flush=True,
    )
    clip_started = time.perf_counter()

    def progress(step: int, loss: float) -> None:
        elapsed = time.perf_counter() - clip_started
        remaining = elapsed / step * (training_config.steps - step)
        print(
            f"  step {step}/{training_config.steps} loss {loss:.4f} "
            f"({elapsed / step:.1f} s/step, about {remaining / 60:.0f} min left)",
            flush=True,
        )

    train_actions = (
        None
        if model.action_head is None
        else dataset.action_targets(
            "train",
            include_hidden=model_config.action_include_hidden,
            still_weight=model_config.action_still_weight,
            mask_final_linger=model_config.action_mask_final_linger,
        )
    )
    train_clearance = (
        _clearance_targets(dataset, "train")
        if model.clearance_head is not None and model.clearance_head.weight > 0
        else None
    )
    result = train_connectome_clips(
        model,
        train,
        training_config,
        initial,
        progress=progress,
        actions=train_actions,
        clearance=train_clearance,
    )
    parameters = model.fold_readout_normalization(result.parameters)
    model = model.without_normalization()
    validation_prediction = model.run(parameters, validation.features, validation.time_mask)
    threshold = _select_temporal_threshold(validation_prediction, validation)
    test_prediction = model.run(parameters, test.features, test.time_mask)
    visible = dataset.interval_mask("test", "visible") & test.time_mask
    occluded = dataset.interval_mask("test", "occluded") & test.time_mask & (test.presence > 0.5)
    test_clip_types = sorted(
        {
            value
            for value, split in zip(dataset.clip_types, dataset.splits, strict=True)
            if split == "test"
        }
    )
    description = network.describe()
    report: dict[str, object] = {
        "format": "fly-brain-connectome-clip-report-v1",
        "git_revision": _git_revision(),
        "dataset": dataset.metadata,
        "connectome": {
            "release_id": graph.release.release_id,
            "graph_sha256": graph.graph_sha256,
            "components": dict(description.component_sizes),
            **network.component_summary(),
        },
        "model": {
            **asdict(model_config),
            "transitions_per_frame": transitions,
            "compilation": asdict(compiler.plan()),
            "readout_statistics": readout_statistics,
            "initial_checkpoint": initial_manifest,
            "compass_operating_point": operating_point,
            "goal_operating_point": goal_point,
            "self_motion": (
                None
                if model_config.self_motion_input == "none"
                else {
                    "port": SELF_MOTION_PORT,
                    "cell_types": list(PEN_TYPES),
                    "neurons": int(_self_motion_neurons(graph).size),
                    "context_feature": "yaw_rate",
                    "scale": model_config.self_motion_scale,
                    "sign": "+1 left, -1 right",
                    "biological_status": "approximation",
                }
            ),
            "touch": (
                None
                if model_config.touch_input == "none"
                else {
                    "port": TOUCH_PORT,
                    "neurons": int(_touch_neurons(components).size),
                    "context_features": list(TOUCH_CONTEXT_NAMES),
                    "scale": model_config.touch_scale,
                    "sides": "left touch to L neurons, right to R, front to both",
                    "biological_status": "approximation",
                }
            ),
        },
        "training": {
            **asdict(training_config),
            "clips": train.sequences,
            "frames": int(np.count_nonzero(train.time_mask)),
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "loss_curve": [
                float(np.mean(result.losses[start : start + 50]))
                for start in range(0, len(result.losses), 50)
            ],
            "selected_presence_threshold": threshold,
        },
        "validation": _evaluate_temporal(validation_prediction, validation, threshold),
        "test": _evaluate_temporal(test_prediction, test, threshold),
        "test_visible": _evaluate_temporal(test_prediction, test, threshold, visible),
        "test_occluded": _evaluate_temporal(test_prediction, test, threshold, occluded),
        "test_by_clip_type": {
            clip_type: _evaluate_temporal(
                test_prediction, test, threshold, dataset.clip_type_mask("test", clip_type)
            )
            for clip_type in test_clip_types
        },
        # Dataset bias 6 and 12: by the honey's distance, and intervals over scenes.
        "test_by_distance": by_distance(
            test_prediction,
            test,
            threshold,
            lambda low, high: dataset.distance_band_mask("test", low, high),
            visible,
        ),
        "test_scene_intervals": scene_intervals(
            test_prediction, test, threshold, _split_scenes(dataset, "test")
        ),
        "temporal_diagnostics": _temporal_diagnostics(test_prediction, test, visible),
        "test_actions": _clip_action_report(model, parameters, dataset, test, model_config),
        "test_clearance": _clip_clearance_report(model, parameters, dataset, test, model_config),
        "runtime": {
            "backend": jax.default_backend(),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        f"test balanced {report['test']}\nvisible {report['test_visible']}\n"
        f"occluded {report['test_occluded']}",
        flush=True,
    )
    return 0


def _load_spatial_frontend(
    checkpoint: Path,
) -> tuple[SpatialLocalizationModel, SpatialParameters, SpatialTopology]:
    values, manifest = load_checkpoint(checkpoint)
    raw_model = manifest.get("model")
    if not isinstance(raw_model, dict):
        raise ValueError("frontend checkpoint is not a spatial coverage model")
    model_values = cast(dict[str, Any], raw_model)
    if model_values.get("kind") != "spatial_coverage_localisation":
        raise ValueError("frontend checkpoint is not a spatial coverage model")
    config_fields = SpatialModelConfig.__dataclass_fields__
    config = SpatialModelConfig(
        **{name: value for name, value in model_values.items() if name in config_fields}
    )
    model = SpatialLocalizationModel(
        int(model_values["channel_count"]), int(model_values["site_count"]), config
    )
    parameters = SpatialParameters(**cast(Any, values))
    lattice = default_lattice()
    directions = to_unit(lattice.direction_deg[:, 0], lattice.direction_deg[:, 1]).astype(
        np.float32
    )
    topology = build_angular_topology(
        directions,
        lattice.eye,
        neighbor_count=config.neighbor_count,
        radius_deg=config.neighbor_radius_deg,
    )
    return model, parameters, topology


def _train_recurrent(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    include_context, feature_group, hidden_width, training_config = _load_recurrent_config(
        args.config
    )
    dataset = CachedClipDataset.load(args.cache)
    train = dataset.batch("train", include_context=include_context, feature_group=feature_group)
    validation = dataset.batch(
        "validation", include_context=include_context, feature_group=feature_group
    )
    test = dataset.batch("test", include_context=include_context, feature_group=feature_group)
    model = RecurrentLocalizationModel(train.input_width, hidden_width)
    result = train_recurrent(model, train, training_config)
    validation_prediction, _ = model.run(
        result.parameters, validation.features, validation.time_mask
    )
    threshold = _select_temporal_threshold(validation_prediction, validation)
    test_prediction, _ = model.run(result.parameters, test.features, test.time_mask)
    visible = dataset.interval_mask("test", "visible") & test.time_mask
    occluded = dataset.interval_mask("test", "occluded") & test.time_mask & (test.presence > 0.5)
    test_clip_types = sorted(
        {
            value
            for value, split in zip(dataset.clip_types, dataset.splits, strict=True)
            if split == "test"
        }
    )
    static_report: dict[str, object] | None = None
    if feature_group is None:
        static_validation = _static_temporal_prediction(validation)
        static_threshold = _select_temporal_threshold(static_validation, validation)
        static_test = _static_temporal_prediction(test)
        static_report = {
            "validation": _evaluate_temporal(static_validation, validation, static_threshold),
            "test": _evaluate_temporal(static_test, test, static_threshold),
            "test_visible": _evaluate_temporal(static_test, test, static_threshold, visible),
            "test_occluded": _evaluate_temporal(static_test, test, static_threshold, occluded),
            "test_by_clip_type": {
                clip_type: _evaluate_temporal(
                    static_test,
                    test,
                    static_threshold,
                    dataset.clip_type_mask("test", clip_type),
                )
                for clip_type in test_clip_types
            },
            "temporal_diagnostics": _temporal_diagnostics(static_test, test, visible),
            "selected_presence_threshold": static_threshold,
        }
    report: dict[str, object] = {
        "format": "fly-brain-recurrent-report-v1",
        "git_revision": _git_revision(),
        "dataset": dataset.metadata,
        "model": {
            "kind": "gru_localisation",
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "include_context": include_context,
            "feature_group": feature_group,
            "parameter_count": sum(int(value.size) for value in result.parameters),
        },
        "training": {
            **asdict(training_config),
            "clips": train.sequences,
            "frames": int(np.count_nonzero(train.time_mask)),
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "selected_presence_threshold": threshold,
        },
        "validation": _evaluate_temporal(validation_prediction, validation, threshold),
        "test": _evaluate_temporal(test_prediction, test, threshold),
        "test_visible": _evaluate_temporal(test_prediction, test, threshold, visible),
        "test_occluded": _evaluate_temporal(test_prediction, test, threshold, occluded),
        "test_by_clip_type": {
            clip_type: _evaluate_temporal(
                test_prediction,
                test,
                threshold,
                dataset.clip_type_mask("test", clip_type),
            )
            for clip_type in test_clip_types
        },
        "temporal_diagnostics": _temporal_diagnostics(test_prediction, test, visible),
        "static_frontend": static_report,
        "runtime": {
            "backend": jax.default_backend(),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _load_recurrent_config(
    path: Path,
) -> tuple[bool, str | None, int, RecurrentTrainingConfig]:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("recurrent experiment config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-recurrent-experiment-v1":
        raise ValueError("unsupported recurrent experiment config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("recurrent experiment config requires model and training objects")
    model_config = cast(dict[str, Any], model_values)
    try:
        include_context = bool(model_config["include_context"])
        raw_feature_group = model_config.get("feature_group")
        feature_group = None if raw_feature_group is None else str(raw_feature_group)
        hidden_width = int(model_config["hidden_width"])
        training = RecurrentTrainingConfig(**cast(dict[str, Any], training_values))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid recurrent experiment setting: {error}") from error
    if hidden_width < 1:
        raise ValueError("recurrent hidden_width must be positive")
    return include_context, feature_group, hidden_width, training


def _train_recurrent_actions(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    include_context, hidden_width, action_scales, training_config, include_hidden = (
        _load_action_config(args.config)
    )
    dataset = CachedClipDataset.load(args.cache)
    train, validation, test = (
        dataset.action_batch(split, include_context=include_context, include_hidden=include_hidden)
        for split in ("train", "validation", "test")
    )
    model = RecurrentActionModel(train.input_width, action_scales, hidden_width)
    result = train_recurrent_actions(model, train, training_config)
    validation_prediction, _ = model.run(
        result.parameters, validation.features, validation.sequence_mask
    )
    test_prediction, _ = model.run(result.parameters, test.features, test.sequence_mask)
    report: dict[str, object] = {
        "format": "fly-brain-recurrent-action-report-v1",
        "git_revision": _git_revision(),
        "dataset": dataset.metadata,
        "model": {
            "kind": "gru_teacher_action_imitation",
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "action_scales": action_scales,
            "include_context": include_context,
            "parameter_count": sum(int(value.size) for value in result.parameters),
        },
        "training": {
            **asdict(training_config),
            "clips": train.sequences,
            "supervised_frames": int(np.count_nonzero(train.action_mask)),
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": _evaluate_actions(validation_prediction, validation),
        "test": _evaluate_actions(test_prediction, test),
        "test_actions": _recurrent_action_report(dataset, test, test_prediction, include_hidden),
        "runtime": {
            "backend": jax.default_backend(),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


_COMPARED_ACTION_COLUMNS = (0, 2, 3)


def _recurrent_action_report(
    dataset: CachedClipDataset,
    test: ActionTemporalBatch,
    prediction: ActionPrediction,
    include_hidden: bool,
) -> dict[str, object]:
    """The same imitation scores as the connectome action head, for comparison."""
    visible = dataset.action_visible("test", include_hidden=include_hidden)
    predicted = prediction.values[..., list(_COMPARED_ACTION_COLUMNS)]
    names = tuple(_ACTION_NAMES[column] for column in _COMPARED_ACTION_COLUMNS)
    labelled = test.action_mask & test.sequence_mask

    def score(mask: NDArray[np.bool_]) -> dict[str, object]:
        return action_metrics(
            predicted, test.actions, mask, columns=_COMPARED_ACTION_COLUMNS, names=names
        )

    return {
        "trained_on_hidden_frames": include_hidden,
        "all": score(labelled),
        "visible": score(labelled & visible),
        "hidden": score(labelled & ~visible),
    }


def _load_action_config(
    path: Path,
) -> tuple[bool, int, tuple[float, ...], RecurrentTrainingConfig, bool]:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("recurrent action config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-recurrent-action-experiment-v1":
        raise ValueError("unsupported recurrent action config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("recurrent action config requires model and training objects")
    model_config = cast(dict[str, Any], model_values)
    try:
        include_context = bool(model_config["include_context"])
        hidden_width = int(model_config["hidden_width"])
        action_scales = tuple(float(value) for value in model_config["action_scales"])
        include_hidden = bool(model_config.get("include_hidden", False))
        training = RecurrentTrainingConfig(**cast(dict[str, Any], training_values))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid recurrent action setting: {error}") from error
    if hidden_width < 1 or len(action_scales) != 6:
        raise ValueError("action model requires positive hidden width and six action scales")
    return include_context, hidden_width, action_scales, training, include_hidden


def _evaluate_actions(
    prediction: ActionPrediction, batch: ActionTemporalBatch
) -> dict[str, object]:
    predicted = prediction.values[batch.action_mask]
    expected = batch.actions[batch.action_mask]
    error = predicted - expected
    return {
        "sample_count": int(predicted.shape[0]),
        "mean_absolute_error": np.mean(np.abs(error), axis=0).tolist(),
        "root_mean_square_error": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
    }


def _static_temporal_prediction(batch: TemporalBatch) -> TemporalPrediction:
    if batch.input_width < 4:
        raise ValueError("temporal cache lacks the four spatial frontend features")
    directions = batch.features[:, :, 1:4]
    norms = np.linalg.norm(directions, axis=2, keepdims=True)
    directions = np.divide(
        directions,
        np.maximum(norms, 1e-6),
        out=np.zeros_like(directions),
    )
    return TemporalPrediction(batch.features[:, :, 0], directions, batch.time_mask)


def _select_temporal_threshold(prediction: TemporalPrediction, batch: TemporalBatch) -> float:
    mask = batch.time_mask
    probabilities = prediction.presence_probability[mask]
    truth = batch.presence[mask] > 0.5
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = probabilities >= threshold
        positive = truth
        negative = ~truth
        recall = float(np.mean(predicted[positive])) if positive.any() else 0.0
        specificity = float(np.mean(~predicted[negative])) if negative.any() else 0.0
        score = (recall + specificity) / 2.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def _split_scenes(dataset: CachedClipDataset, split: str) -> list[str]:
    """The scene of each batch row of ``split``, in batch order."""
    return [
        scene
        for scene, name in zip(dataset.scene_ids, dataset.splits, strict=True)
        if name == split
    ]


def _evaluate_temporal(
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    threshold: float,
    interval_mask: np.ndarray | None = None,
) -> dict[str, object] | None:
    mask = batch.time_mask if interval_mask is None else batch.time_mask & interval_mask
    if not mask.any():
        return None
    flat_prediction = HoneyLocalizationPrediction(
        prediction.presence_probability.reshape(-1),
        prediction.direction.reshape(-1, 3),
    )
    targets = BrainTargets(
        time_mask=mask.reshape(-1),
        honey_present=(batch.presence > 0.5).reshape(-1),
        honey_direction=batch.direction.reshape(-1, 3),
    )
    return asdict(evaluate_localization(flat_prediction, targets, presence_threshold=threshold))


def _temporal_diagnostics(
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    visible: np.ndarray,
) -> dict[str, object]:
    consecutive = (
        batch.time_mask[:, 1:] & batch.time_mask[:, :-1] & visible[:, 1:] & visible[:, :-1]
    )
    predicted_change = _angular_change(prediction.direction[:, :-1], prediction.direction[:, 1:])
    target_change = _angular_change(batch.direction[:, :-1], batch.direction[:, 1:])
    stability_error = (
        float(np.mean(np.abs(predicted_change[consecutive] - target_change[consecutive])))
        if consecutive.any()
        else None
    )
    recovery_errors: list[list[float]] = [[] for _ in range(5)]
    recovery_count = 0
    for row in range(batch.sequences):
        transitions = (
            np.flatnonzero(
                batch.time_mask[row, 1:]
                & visible[row, 1:]
                & ~visible[row, :-1]
                & (batch.presence[row, 1:] > 0.5)
            )
            + 1
        )
        recovery_count += int(transitions.size)
        for start in transitions:
            for horizon in range(5):
                index = start + horizon
                if index >= batch.time_steps or not batch.time_mask[row, index]:
                    break
                error = _angular_change(
                    prediction.direction[row, index][None, :],
                    batch.direction[row, index][None, :],
                )[0]
                if np.isfinite(error):
                    recovery_errors[horizon].append(float(error))
    return {
        "visible_motion_stability_error_deg": stability_error,
        "recovery_event_count": recovery_count,
        "recovery_bearing_error_deg": [
            float(np.mean(values)) if values else None for values in recovery_errors
        ],
    }


def _angular_change(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_norm = np.linalg.norm(first, axis=-1)
    second_norm = np.linalg.norm(second, axis=-1)
    usable = (first_norm > 1e-6) & (second_norm > 1e-6)
    result = np.full(first_norm.shape, np.nan, dtype=np.float32)
    cosine = np.sum(first * second, axis=-1) / np.maximum(first_norm * second_norm, 1e-12)
    result[usable] = np.degrees(np.arccos(np.clip(cosine[usable], -1.0, 1.0)))
    return result


def _audit_stills(args: argparse.Namespace) -> int:
    raw_values: Any = json.loads(args.config.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("still-label audit config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.pop("format", None) != ("fly-brain-still-label-audit-config-v1"):
        raise ValueError("unsupported still-label audit config format")
    try:
        config = StillLabelAuditConfig(**values)
    except TypeError as error:
        raise ValueError(f"invalid still-label audit setting: {error}") from error
    report = audit_still_labels(
        args.dataset,
        CachedStillDataset.load(args.cache),
        matrix_cache=args.matrix_cache,
        config=config,
    )
    payload = report.as_dict()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


def _targets(batch: LocalizationBatch) -> BrainTargets:
    return BrainTargets(
        time_mask=batch.time_mask,
        honey_present=batch.presence.astype(np.bool_),
        honey_direction=batch.direction,
    )


def _train(args: argparse.Namespace) -> int:
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    train = combine_batches([dataset.batch("train") for dataset in datasets])
    validation = combine_batches([dataset.batch("validation") for dataset in datasets])
    test = combine_batches([dataset.batch("test") for dataset in datasets])
    model = LinearLocalizationModel(train.input_width, train.site_count, predict_coverage=False)
    result = train_linear(
        model,
        train,
        steps=args.steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    report = {
        "format": "fly-brain-linear-report-v1",
        "datasets": [dataset.metadata for dataset in datasets],
        "model": {
            "kind": "linear_localisation",
            "input_width": model.input_width,
            "site_count": model.site_count,
            "predict_coverage": model.predict_coverage,
        },
        "training": {
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, validation.features),
                _targets(validation),
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features), _targets(test)
            )
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_deep(args: argparse.Namespace) -> int:
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    train = combine_batches([dataset.batch("train") for dataset in datasets])
    validation = combine_batches([dataset.batch("validation") for dataset in datasets])
    test = combine_batches([dataset.batch("test") for dataset in datasets])
    model = MLPLocalizationModel(train.input_width, hidden_width=args.hidden_width)
    result = train_mlp(
        model,
        train,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    report = {
        "format": "fly-brain-mlp-report-v1",
        "git_revision": _git_revision(),
        "datasets": [dataset.metadata for dataset in datasets],
        "model": {
            "kind": "mlp_localisation",
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "hidden_layers": 2,
        },
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, validation.features),
                _targets(validation),
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features), _targets(test)
            )
        ),
        "per_dataset": {
            str(dataset.metadata["source_dataset_id"]): {
                split: _evaluate_mlp(model, result.parameters, dataset.batch(split))
                for split in ("validation", "test")
            }
            for dataset in datasets
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_image(args: argparse.Namespace) -> int:
    values = cast(dict[str, Any], json.loads(args.config.read_text()))
    if values.pop("format", None) != "fly-brain-image-mlp-experiment-v1":
        raise ValueError("unsupported image MLP experiment config format")
    downsample_factor = int(values.pop("downsample_factor"))
    workers = int(values.pop("workers"))
    hidden_width = int(values.pop("hidden_width"))
    steps = int(values.pop("steps"))
    batch_size = int(values.pop("batch_size"))
    learning_rate = float(values.pop("learning_rate"))
    seed = int(values.pop("seed"))
    if values:
        raise ValueError(f"unknown image MLP settings: {sorted(values)}")
    labels = CachedStillDataset.load(args.labels)
    batches = load_image_localization_batches(
        args.dataset,
        labels,
        downsample_factor=downsample_factor,
        workers=workers,
    )
    train, validation, test = (batches[name] for name in ("train", "validation", "test"))
    model = MLPLocalizationModel(train.input_width, hidden_width=hidden_width)
    result = train_mlp(
        model,
        train,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    validation_prediction = model.predict_features(result.parameters, validation.features)
    threshold_config = SpatialTrainingConfig()
    threshold = _select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        threshold_config,
    )
    report: dict[str, object] = {
        "format": "fly-brain-image-mlp-report-v1",
        "git_revision": _git_revision(),
        "dataset": labels.metadata,
        "model": {
            "kind": "raw_image_mlp",
            "input_width": model.input_width,
            "hidden_width": hidden_width,
            "downsample_factor": downsample_factor,
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction, _targets(validation), presence_threshold=threshold
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features),
                _targets(test),
                presence_threshold=threshold,
            )
        ),
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_image_cnn(args: argparse.Namespace) -> int:
    values = cast(dict[str, Any], json.loads(args.config.read_text()))
    if values.pop("format", None) != "fly-brain-image-cnn-experiment-v1":
        raise ValueError("unsupported image CNN experiment config format")
    downsample_factor = int(values.pop("downsample_factor"))
    workers = int(values.pop("workers"))
    channel_widths = tuple(int(value) for value in values.pop("channel_widths"))
    kernel_sizes = tuple(int(value) for value in values.pop("kernel_sizes"))
    strides = tuple(int(value) for value in values.pop("strides"))
    include_directions = bool(values.pop("include_directions", False))
    steps = int(values.pop("steps"))
    batch_size = int(values.pop("batch_size"))
    learning_rate = float(values.pop("learning_rate"))
    seed = int(values.pop("seed"))
    if values:
        raise ValueError(f"unknown image CNN settings: {sorted(values)}")
    labels = CachedStillDataset.load(args.labels)
    batches = load_image_localization_batches(
        args.dataset,
        labels,
        downsample_factor=downsample_factor,
        workers=workers,
    )
    manifest = cast(dict[str, Any], json.loads((args.dataset / "dataset.json").read_text()))
    capture = cast(dict[str, Any], manifest["capture"])
    model = CNNLocalizationModel(
        image_height=int(capture["height"]) // downsample_factor,
        image_width=int(capture["width"]) // downsample_factor,
        channel_widths=channel_widths,
        kernel_sizes=kernel_sizes,
        strides=strides,
        include_directions=include_directions,
    )
    train, validation, test = (batches[name] for name in ("train", "validation", "test"))
    result = train_cnn(
        model,
        train,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    validation_prediction = model.predict_features(result.parameters, validation.features)
    threshold = _select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        SpatialTrainingConfig(),
    )
    report: dict[str, object] = {
        "format": "fly-brain-image-cnn-report-v1",
        "git_revision": _git_revision(),
        "dataset": labels.metadata,
        "model": {
            "kind": "raw_image_cnn",
            "input_shape": [model.image_height, model.image_width, 3],
            "channel_widths": list(channel_widths),
            "kernel_sizes": list(kernel_sizes),
            "strides": list(strides),
            "include_directions": include_directions,
            "trainable_parameters": model.trainable_parameter_count,
            "downsample_factor": downsample_factor,
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction, _targets(validation), presence_threshold=threshold
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features),
                _targets(test),
                presence_threshold=threshold,
            )
        ),
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters.checkpoint_arrays(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_connectome(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    model_config, training_config = _load_connectome_config(args.config)
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    layout = _cached_sensor_layout(datasets)
    graph, network, _, input_map, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    input_manifest = input_map.to_manifest()
    input_payload = json.dumps(input_manifest, indent=2, sort_keys=True) + "\n"
    args.input_map.parent.mkdir(parents=True, exist_ok=True)
    args.input_map.write_text(input_payload)
    input_sha256 = hashlib.sha256(input_payload.encode()).hexdigest()
    plan = compiler.plan()
    model = ConnectomeLocalizationModel(compiler.compile(), model_config.settling_steps)
    frontend, frontend_manifest = _connectome_frontend(
        model_config, args.frontend_checkpoint, datasets, input_map, training_config.batch_size
    )
    train = _connectome_batch(datasets, "train", input_map, frontend)
    validation = _connectome_batch(datasets, "validation", input_map, frontend)
    test = _connectome_batch(datasets, "test", input_map, frontend)
    readout_statistics: dict[str, object] = {"mode": model_config.readout_normalization}
    if model_config.readout_normalization == "initial":
        sample = np.random.default_rng(training_config.seed).permutation(train.rows)[:2048]
        model = model.with_readout_normalization(
            model.initialize(training_config.seed),
            train.port_values[np.sort(sample)],
            batch_size=training_config.batch_size,
        )
        assert model.readout_scale is not None
        readout_statistics.update(
            {
                "samples": int(sample.size),
                "scale_min": float(np.min(model.readout_scale)),
                "scale_median": float(np.median(model.readout_scale)),
                "scale_max": float(np.max(model.readout_scale)),
            }
        )
    result = train_connectome(model, train, validation, training_config)
    # Fold any readout normalisation so the checkpoint holds plain parameters.
    result = result._replace(parameters=model.fold_readout_normalization(result.parameters))
    model = replace(model, readout_mean=None, readout_scale=None)
    validation_prediction = model.predict(
        result.parameters, validation, batch_size=training_config.batch_size
    )
    threshold = _select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        training_config,
    )
    description = network.describe()
    report: dict[str, object] = {
        "format": "fly-brain-connectome-report-v1",
        "git_revision": _git_revision(),
        "datasets": [dataset.metadata for dataset in datasets],
        "connectome": {
            "release_id": graph.release.release_id,
            "graph_sha256": graph.graph_sha256,
            "components": dict(description.component_sizes),
            "anatomical_synapse_count": description.anatomical_synapse_count,
            **network.component_summary(),
        },
        "input_map": {
            "path": str(args.input_map),
            "sha256": input_sha256,
            "method": input_map.method,
            "biological_status": input_map.biological_status.value,
            "source_width": input_map.source_width,
            "target_neuron_count": input_map.target_neuron_ids.size,
            "assignment_count": input_map.assignment_source_indices.size,
        },
        "frontend": frontend_manifest,
        "model": {
            **asdict(model_config),
            "compilation": asdict(plan),
            "readout_statistics": readout_statistics,
        },
        "training": {
            **asdict(training_config),
            "samples": train.rows,
            "completed_steps": len(result.losses),
            "best_step": result.best_step,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "validation_losses": [list(item) for item in result.validation_losses],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction,
                _connectome_targets(validation),
                presence_threshold=threshold,
            )
        ),
        "test": _evaluate_connectome(
            model, result.parameters, test, training_config.batch_size, threshold
        ),
        "per_dataset": {
            str(dataset.metadata["source_dataset_id"]): {
                split: _evaluate_connectome(
                    model,
                    result.parameters,
                    _connectome_batch([dataset], split, input_map, frontend),
                    training_config.batch_size,
                    threshold,
                )
                for split in ("validation", "test")
            }
            for dataset in datasets
        },
    }
    report["runtime"] = {
        "backend": jax.default_backend(),
        "devices": [str(device) for device in cast(list[Any], cast(Any, jax).devices())],
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _load_connectome_config(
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


def _heading_angles(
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
    )


def _transfer_checkpoint(
    loaded: BrainParameters,
    old_config_path: Path,
    layout: SensorLayout,
    connectome_root: Path,
    model: ConnectomeClipModel,
    graph: ConnectomeGraph,
) -> tuple[BrainParameters, dict[str, object]]:
    """Map a checkpoint from another graph onto ``model``: gains by pair name, biases by body."""
    old_config, _, _ = _load_connectome_clip_config(old_config_path)
    old_graph, _, _, _, old_compiler = _build_connectome(layout, connectome_root, old_config)
    old_brain = old_compiler.compile()
    if np.asarray(loaded.edge_gain).shape != (old_brain.edge_gain_count,):
        raise ValueError("the initial checkpoint does not match its stated config")
    old_types = old_graph.neurons.cell_types[
        np.searchsorted(old_graph.neurons.neuron_ids, old_brain.neuron_ids)
    ]
    brain = model.brain
    types = graph.neurons.cell_types[np.searchsorted(graph.neurons.neuron_ids, brain.neuron_ids)]
    new_pairs = _type_pair_names(brain, types)
    default = np.asarray(model.initialize(0).edge_gain)
    raw, matched = _transfer_gains(
        _type_pair_names(old_brain, old_types), np.asarray(loaded.edge_gain), new_pairs, default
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
    return (
        loaded._replace(
            edge_gain=jnp.asarray(raw),  # pyright: ignore[reportUnknownMemberType]
            neuron_bias=jnp.asarray(bias),  # pyright: ignore[reportUnknownMemberType]
        ),
        report,
    )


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


def _egocentric_projection(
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
    return EgocentricProjection(
        source_ids=components["visual_projection"].neuron_ids,
        target_ids=ids[usable],
        target_offsets=offsets[usable],
    )


def _build_connectome(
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
    cell_types = _connectome_cell_types(config, goal_types + steering_types + pathways.all_types())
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
    network = build_first_visual_network(
        graph,
        minimum_synapse_count=config.minimum_synapse_count,
        component_names=config.components,
        extra_specs=data_driven_component_specs(goal_types, steering_types)
        + pathway_component_specs(pathways),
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
    input_map = build_receptor_input_map(layout, graph, components["photoreceptors"])
    readout_neuron_ids = np.unique(
        np.concatenate([components[name].neuron_ids for name in config.readout_components])
    )
    ports = [input_map.input_port()]
    if config.self_motion_input == "pen_yaw":
        ports.append(
            InputPort(
                SELF_MOTION_PORT,
                _self_motion_neurons(graph),
                InjectionRule.ADDITIVE,
                BiologicalStatus.APPROXIMATION,
            )
        )
    if config.touch_input == "ascending":
        ports.append(
            InputPort(
                TOUCH_PORT,
                _touch_neurons(components),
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
        ),
        SynapseCountPolicy(
            config.initial_edge_gain,
            config.train_neuron_bias,
            config.edge_gain_mode,
            config.maximum_edge_gain,
            config.use_neurotransmitter_signs,
            config.weight_normalization,
        ),
        config.dt,
        _egocentric_projection(graph, components, connectome_root, config),
        _goal_plasticity(graph, components, config),
    )
    return graph, network, components, input_map, BrainCompiler(spec)


SELF_MOTION_PORT = "angular_velocity"
TOUCH_PORT = "touch"
PEN_TYPES = ("PEN_a(PEN1)", "PEN_b(PEN2)")
YAW_CONTEXT_INDEX = 3  # yaw_rate in EGOCENTRIC_MOTION_SCHEMA


def _compass_layout(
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


def _probe_compass(args: argparse.Namespace) -> int:
    model_config, transitions, _ = _load_connectome_clip_config(args.config)
    layout = _cached_sensor_layout([CachedStillDataset.load(args.layout_cache)])
    graph, _, components, _, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    brain = model.brain
    values, _ = load_checkpoint(args.checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    types, angles = _compass_layout(brain, graph, args.connectome_root)
    dataset = CachedClipDataset.load(args.cache)
    batch = _connectome_clip_batch(dataset, args.split, model_config, graph, components)
    context = dataset.batch(args.split, include_context=True).features
    yaw = context[:, :, context.shape[2] - dataset.motion_context.shape[1] + YAW_CONTEXT_INDEX]
    stages = {
        "anterior_visual_inputs": ANTERIOR_VISUAL_INPUT_TYPES,
        "tubercle_bulb": TUBERCLE_BULB_TYPES,
        "ring_neurons": RING_NEURON_TYPES,
        **{cell_type: (cell_type,) for cell_type in COMPASS_TYPES},
        "steering": STEERING_TYPES,
    }
    groups = {name: np.flatnonzero(np.isin(types, members)) for name, members in stages.items()}
    watched = np.concatenate(list(groups.values()))
    activity = model.activity(parameters, batch.features, batch.time_mask, watched)
    mask = batch.time_mask
    stage_activity: dict[str, object] = {}
    start = 0
    for name, indexes in groups.items():
        part = activity[:, :, start : start + indexes.size][mask]
        start += indexes.size
        stage_activity[name] = {
            "neurons": int(indexes.size),
            "mean_abs": float(np.abs(part).mean()) if part.size else None,
        }
    epg = np.flatnonzero(types[watched] == "EPG")
    epg_activity = activity[:, :, epg]
    epg_angles = angles[watched[epg]]
    occluded = dataset.interval_mask(args.split, "occluded") & mask
    maximum = brain.parameter_policy.maximum_edge_gain
    raw = np.asarray(parameters.edge_gain, dtype=np.float64)
    gains = maximum / (1.0 + np.exp(-raw)) if maximum is not None else raw
    modes = compass_modes(
        brain.source_indexes,
        brain.target_indexes,
        brain.anatomical_weights * gains[brain.edge_group_indexes],
        np.isin(types, COMPASS_TYPES),
        angles,
        count=6,
    )
    report = {
        "format": "fly-brain-compass-probe-v1",
        "git_revision": _git_revision(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _file_sha256(args.checkpoint),
        "config": str(args.config),
        "split": args.split,
        "stage_activity": stage_activity,
        "compass_modes": [asdict(mode) for mode in modes],
        "bump": bump_metrics(epg_activity, epg_angles, yaw, mask),
        "bump_occluded": bump_metrics(epg_activity, epg_angles, yaw, occluded),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"bump": report["bump"], "bump_occluded": report["bump_occluded"]}))
    return 0


def _compass_operating_point(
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
    types, angles = _compass_layout(brain, graph, connectome_root)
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


def _brain_trace(
    model: ConnectomeClipModel,
    model_config: ConnectomeModelConfig,
    graph: ConnectomeGraph,
    components: dict[str, NetworkComponent],
    parameters: BrainParameters,
    port_values: NDArray[np.float32],
    mask: NDArray[np.bool_],
    connectome_root: Path,
) -> tuple[dict[str, NDArray[Any]], list[str]]:
    """One clip's (``port_values`` (1, T, W)) per-frame brain arrays for a
    fly-brain-clip-trace-v1 file, and the component names; shared by trace-clip and
    trace-live."""
    brain = model.brain
    length = int(mask.sum())
    every = np.arange(brain.neuron_ids.size)
    # The model's own probe gives the trained readout (state or release, as configured) and the
    # plastic weights; release uses the learned thresholds.
    probed = model.probe(parameters, port_values, mask, every)
    activity = probed.activity[0]
    readout = probed.readout[0]
    release = np.asarray(brain.release(jnp.asarray(activity), parameters))  # pyright: ignore[reportUnknownMemberType]
    presence_prob, azimuth, elevation = readout_decoding(readout)
    neurons = graph.neurons
    order = np.searchsorted(neurons.neuron_ids, brain.neuron_ids)
    types = neurons.cell_types[order]
    names, component_index = primary_components(
        brain.neuron_ids,
        {name: component.neuron_ids for name, component in components.items()},
        tuple(model_config.components),
    )
    maximum = brain.parameter_policy.maximum_edge_gain
    raw = np.asarray(parameters.edge_gain, dtype=np.float64)
    gains = maximum / (1.0 + np.exp(-raw)) if maximum is not None else raw
    effective = brain.anatomical_weights * gains[brain.edge_group_indexes]
    flow = component_flow(
        release,
        brain.source_indexes,
        brain.target_indexes,
        effective,
        component_index,
        len(names),
    )
    component_activity = np.zeros((length, len(names)), dtype=np.float32)
    component_release = np.zeros((length, len(names)), dtype=np.float32)
    for position in range(len(names)):
        selected = component_index == position
        if selected.any():
            component_activity[:, position] = activity[:, selected].mean(axis=1)
            component_release[:, position] = release[:, selected].mean(axis=1)
    angles = _heading_angles(brain, graph, connectome_root)
    outputs = output_angles(
        brain.source_indexes,
        brain.target_indexes,
        brain.anatomical_weights,
        angles,
        np.isfinite(angles),
    )
    bump_phase = np.full(length, np.nan)
    bump_strength = np.full(length, np.nan)
    goal: dict[str, NDArray[Any]] = {}
    if brain.plastic_edge_indexes is not None:
        plastic = np.asarray(brain.plastic_edge_indexes)
        fast = probed.fast[0]
        goal["plastic_weight"] = np.tanh(fast).astype(np.float16)
        goal["plastic_source_id"] = brain.neuron_ids[brain.source_indexes[plastic]]
        goal["plastic_target_id"] = brain.neuron_ids[brain.target_indexes[plastic]]
    if "compass" in model_config.components:
        epg = np.flatnonzero(types == "EPG")
        bump_phase, bump_strength = bump_phase_strength(activity[:, epg], angles[epg])
    fc2 = np.flatnonzero(np.isin(types, GOAL_MEMORY_TYPES))
    if fc2.size:
        goal_phase, goal_strength = goal_phase_strength(activity[:, fc2], angles[fc2])
        goal["goal_phase"] = goal_phase.astype(np.float32)
        goal["goal_strength"] = goal_strength.astype(np.float32)
    arrays: dict[str, NDArray[Any]] = {
        "activity": activity.astype(np.float16),
        "body_id": brain.neuron_ids,
        "cell_type": types.astype(str),
        "side": neurons.sides[order].astype(str),
        "pb_angle": angles.astype(np.float32),
        "output_angle": outputs.astype(np.float32),
        "stage": np.array([names[i] if i >= 0 else "" for i in component_index]),
        "readout": readout.astype(np.float32),
        "presence_prob": presence_prob.astype(np.float32),
        "bearing_azimuth_deg": azimuth.astype(np.float32),
        "bearing_elevation_deg": elevation.astype(np.float32),
        "bump_phase": bump_phase.astype(np.float32),
        "bump_strength": bump_strength.astype(np.float32),
        **goal,
        "component_activity": component_activity,
        "component_release": component_release,
        "component_flow": flow,
        "edge_gain_pairs": np.array(_type_pair_names(brain, types)),
        "edge_gain": gains.astype(np.float32),
    }
    return arrays, list(names)


def _trace_clip(args: argparse.Namespace) -> int:
    """Write a fly-brain-clip-trace-v1 npz for one clip (see the plan's trace-clip section)."""
    model_config, transitions, _ = _load_connectome_clip_config(args.config)
    layout = _cached_sensor_layout([CachedStillDataset.load(args.layout_cache)])
    graph, _, components, _, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    brain = compiler.compile()
    model = ConnectomeClipModel(brain, transitions, readout_signal=model_config.readout_signal)
    values, _ = load_checkpoint(args.checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    dataset = CachedClipDataset.load(args.cache)
    if args.clip_id not in dataset.clip_ids:
        raise ValueError(f"clip {args.clip_id!r} is not in the cache")
    clip_index = dataset.clip_ids.index(args.clip_id)
    split = dataset.splits[clip_index]
    row = [i for i, name in enumerate(dataset.splits) if name == split].index(clip_index)
    batch = _connectome_clip_batch(dataset, split, model_config, graph, components)
    context = dataset.batch(split, include_context=True)
    length = int(batch.time_mask[row].sum())
    port_values = batch.features[row : row + 1, :length]
    mask = batch.time_mask[row : row + 1, :length]
    arrays, names = _brain_trace(
        model,
        model_config,
        graph,
        components,
        parameters,
        port_values,
        mask,
        args.connectome_root,
    )
    length = int(mask.sum())
    start = int(dataset.offsets[clip_index])
    stop = start + length
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    header = {
        "format": "fly-brain-clip-trace-v1",
        "git_revision": _git_revision(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _file_sha256(args.checkpoint),
        "config": str(args.config),
        "model": {
            "transitions_per_frame": transitions,
            "compass_operating_point": model_config.compass_operating_point,
            "self_motion_scale": model_config.self_motion_scale,
            "readout_signal": model_config.readout_signal,
            "goal_bump_gain": model_config.goal_bump_gain,
        },
        "dataset": {"path": str(args.cache), "sha256": _file_sha256(args.cache)},
        "clip": {
            "clip_id": args.clip_id,
            "scene_id": dataset.scene_ids[clip_index],
            "clip_type": dataset.clip_types[clip_index],
            "split": split,
            "cache_frame_offset": start,
            "frame_count": length,
        },
        "components": list(names),
        "readout_columns": ["presence_logit", "forward", "right", "up"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        header=np.array(json.dumps(header)),
        frames=np.arange(length, dtype=np.int64),
        yaw=context.features[row, :length, width + YAW_CONTEXT_INDEX],
        presence=dataset.presence[start:stop],
        direction=dataset.direction[start:stop],
        visible=dataset.visible[start:stop],
        teacher_actions=dataset.teacher_actions[start:stop],
        teacher_action_mask=dataset.teacher_action_mask[start:stop],
        **arrays,  # pyright: ignore[reportArgumentType]
    )
    print(
        json.dumps(
            {"out": str(args.out), "frames": length, "neurons": int(arrays["cell_type"].size)}
        )
    )
    return 0


def _trace_live_sources(
    args: argparse.Namespace, header: Mapping[str, Any]
) -> tuple[Path, Path, Path]:
    """The model run, layout cache and connectome root for trace-live: given on the command
    line, or as recorded in a live episode's inputs header."""
    episode = cast(Mapping[str, Any], header.get("episode") or {})
    found: list[Path] = []
    for name, given in (
        ("run_dir", None),
        ("layout_cache", args.layout_cache),
        ("connectome_root", args.connectome_root),
    ):
        value = given or episode.get(name)
        if not value:
            label = name.replace("_", " ")
            raise ValueError(f"no {label}: pass --{name.replace('_', '-')} (older live runs)")
        found.append(Path(value))
    return found[0], found[1], found[2]


def _trace_live(args: argparse.Namespace) -> int:
    """Write OUT_DIR/traces/<episode>.trace.npz (fly-brain-clip-trace-v1, ``source`` "live") for
    each recorded episode: the run's brain replayed on the recorded port values, the episode's
    trace rows as ``live_*`` columns, and its video's path."""
    out_dir = cast(Path, args.out_dir)
    names = args.episodes or sorted(path.stem for path in (out_dir / "inputs").glob("*.npz"))
    if not names:
        raise ValueError(f"{out_dir} has no recorded inputs (run-live --inputs)")
    # The run's model and caches, from the first episode's inputs: a run still going has no
    # summary yet.
    first = np.load(out_dir / "inputs" / f"{names[0]}.npz")
    run_dir, layout_cache, connectome_root = _trace_live_sources(
        args, json.loads(str(first["header"]))
    )
    args.connectome_root = connectome_root
    model_config, transitions, _ = _load_connectome_clip_config(run_dir / "config.json")
    layout = _cached_sensor_layout([CachedStillDataset.load(layout_cache)])
    graph, _, components, _, compiler = _build_connectome(layout, connectome_root, model_config)
    model = ConnectomeClipModel(
        compiler.compile(), transitions, readout_signal=model_config.readout_signal
    )
    checkpoint = run_dir / "checkpoint.npz"
    values, _ = load_checkpoint(checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    rows = {
        f"s{episode['seed']}-scene{episode['scene_index']}": episode
        for episode in map(json.loads, (out_dir / "episodes.jsonl").read_text().splitlines())
    }
    for name in names:
        recorded = np.load(out_dir / "inputs" / f"{name}.npz")
        episode = rows[name]
        port_values = recorded["port_values"][None].astype(np.float32)
        mask = np.ones(port_values.shape[:2], dtype=np.bool_)
        arrays, component_names = _brain_trace(
            model,
            model_config,
            graph,
            components,
            parameters,
            port_values,
            mask,
            args.connectome_root,
        )
        live_presence = recorded["presence_prob"]
        replay_error = float(np.max(np.abs(arrays["presence_prob"] - live_presence)))
        steps = port_values.shape[1]
        columns = trace_columns(episode["trace"][:steps])
        extra: dict[str, NDArray[Any]] = {
            "live_actions": recorded["actions"],
            "live_presence_prob": live_presence,
        }
        if "clearance" in recorded.files:
            extra["live_clearance"] = recorded["clearance"]
        if "live_yaw" in columns:
            columns["yaw"] = columns["live_yaw"]
        video = out_dir / "videos" / f"{name}.mp4"
        header = {
            "format": "fly-brain-clip-trace-v1",
            "source": "live",
            "git_revision": _git_revision(),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _file_sha256(checkpoint),
            "config": str(run_dir / "config.json"),
            "model": {
                "transitions_per_frame": transitions,
                "readout_signal": model_config.readout_signal,
            },
            "dataset_id": f"live:{out_dir.name}",
            "clip_id": name,
            "episode": {key: value for key, value in episode.items() if key != "trace"},
            "video": f"videos/{name}.mp4" if video.is_file() else None,
            "replay_max_presence_error": replay_error,
            "action_columns": [
                TEACHER_ACTION_SCHEMA.names[column] for column in model_config.action_columns
            ],
            "components": component_names,
            "readout_columns": ["presence_logit", "forward", "right", "up"],
        }
        out = out_dir / "traces" / f"{name}.trace.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            header=np.array(json.dumps(header)),
            frames=np.arange(steps, dtype=np.int64),
            **arrays,  # pyright: ignore[reportArgumentType]
            **columns,  # pyright: ignore[reportArgumentType]
            **extra,  # pyright: ignore[reportArgumentType]
        )
        print(json.dumps({"out": str(out), "steps": steps, "replay_error": replay_error}))
    return 0


def _add_live_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", required=True, type=Path, help="a trained action run")
    parser.add_argument("--layout-cache", required=True, type=Path)
    parser.add_argument("--connectome-root", required=True, type=Path)
    parser.add_argument("--frontend-checkpoint", required=True, type=Path)
    parser.add_argument("--matrix-cache", required=True, type=Path)
    parser.add_argument("--width", type=int, default=2480, help="PANORAMA_310 frame width")
    parser.add_argument("--height", type=int, default=1280, help="PANORAMA_310 frame height")


@dataclass(frozen=True)
class _LiveSession:
    model: ConnectomeClipModel
    parameters: BrainParameters
    encoder: FrameEncoder
    model_config: ConnectomeModelConfig
    graph: ConnectomeGraph
    components: dict[str, NetworkComponent]


def _live_session(args: argparse.Namespace) -> _LiveSession:
    """The trained run's model and the frame encoder its port-value cache was built with."""
    model_config, transitions, _ = _load_connectome_clip_config(args.run_dir / "config.json")
    if not model_config.action_components:
        raise ValueError("live control needs a run trained with an action head")
    layout_dataset = CachedStillDataset.load(args.layout_cache)
    layout = _cached_sensor_layout([layout_dataset])
    graph, _, components, input_map, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    brain = compiler.compile()
    model = ConnectomeClipModel(
        brain,
        transitions,
        readout_signal=model_config.readout_signal,
        action_head=_clip_action_head(brain, components, model_config, graph),
        clearance_head=_clip_clearance_head(brain, components, model_config),
    )
    values, _ = load_checkpoint(args.run_dir / "checkpoint.npz")
    frontend, _ = _connectome_frontend(
        model_config, args.frontend_checkpoint, [layout_dataset], input_map, 64
    )
    if frontend is None:
        raise ValueError("live control needs the frozen frontend the port caches were built with")
    lattice = default_lattice()
    eye = FlyEye(
        lattice,
        honey_factory_panorama(args.width, args.height),
        FlyVisionConfig(),
        cache_dir=args.matrix_cache,
    )
    pen = model_config.self_motion_input == "pen_yaw"
    encoder = FrameEncoder(
        eye,
        frontend.transform,
        valid=np.asarray(eye.sm.valid, dtype=np.bool_),
        directions=to_unit(lattice.direction_deg[:, 0], lattice.direction_deg[:, 1]),
        self_motion_signs=_self_motion_signs(graph) if pen else None,
        self_motion_scale=model_config.self_motion_scale if pen else 0.0,
        touch_sides=(
            _touch_sides(graph, _touch_neurons(components))
            if model_config.touch_input == "ascending"
            else None
        ),
        touch_scale=model_config.touch_scale,
    )
    return _LiveSession(
        model, BrainParameters(**cast(Any, values)), encoder, model_config, graph, components
    )


def _replay_clip(args: argparse.Namespace) -> int:
    """Deterministic replay: recorded frames through the live path, against the offline path."""
    session = _live_session(args)
    cache = CachedClipDataset.load(args.port_cache)
    if args.clip_id not in cache.clip_ids:
        raise ValueError(f"clip {args.clip_id!r} is not in the port cache")
    index = cache.clip_ids.index(args.clip_id)
    split = cache.splits[index]
    row = [i for i, name in enumerate(cache.splits) if name == split].index(index)
    batch = _connectome_clip_batch(
        cache, split, session.model_config, session.graph, session.components
    )
    length = int(batch.time_mask[row].sum())
    cached = batch.features[row, :length]
    offline = session.model.run(
        session.parameters, cached[None], batch.time_mask[row : row + 1, :length]
    )
    offline_actions = session.model.predict_actions(
        session.parameters, cached[None], batch.time_mask[row : row + 1, :length]
    )[0]
    clip = next(
        (c for c in iter_clips(args.dataset) if str(c.record["clip_id"]) == args.clip_id), None
    )
    if clip is None:
        raise ValueError(f"clip {args.clip_id!r} is not in {args.dataset}")
    agent = BrainAgent(session.model, session.parameters)
    ports: list[NDArray[np.float32]] = []
    steps: list[AgentStep] = []
    encode_seconds: list[float] = []
    step_seconds: list[float] = []
    for frame in clip.frames():
        labels = frame.labels.get("tick_labels")
        if labels is None:
            continue
        started = time.perf_counter()
        values = session.encoder.encode(np.asarray(frame.rgb, dtype=np.uint8), labels["senses"])
        encoded = time.perf_counter()
        steps.append(agent.step(values))
        encode_seconds.append(encoded - started)
        step_seconds.append(time.perf_counter() - encoded)
        ports.append(values)
    if len(ports) != length:
        raise ValueError(f"replayed {len(ports)} tick frames, the cache holds {length}")
    live_ports = np.stack(ports)
    report = {
        "format": "fly-brain-replay-report-v1",
        "git_revision": _git_revision(),
        "run_dir": str(args.run_dir),
        "clip_id": args.clip_id,
        "frames": length,
        "max_abs_port_difference": float(np.max(np.abs(live_ports - cached))),
        "max_abs_action_difference": float(
            np.max(np.abs(np.stack([s.actions for s in steps]) - offline_actions))
        ),
        "max_abs_presence_difference": float(
            np.max(
                np.abs(
                    np.array([s.presence_probability for s in steps])
                    - offline.presence_probability[0]
                )
            )
        ),
        "max_abs_direction_difference": float(
            np.max(np.abs(np.stack([s.direction for s in steps]) - offline.direction[0]))
        ),
        "latency_ms": {
            "encode_median": 1000 * float(np.median(encode_seconds)),
            "agent_step_median": 1000 * float(np.median(step_seconds[1:] or step_seconds)),
            "agent_first_step": 1000 * step_seconds[0],
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


def _scene_indexes(value: str) -> list[int]:
    first, separator, last = value.partition("-")
    if separator:
        return list(range(int(first), int(last) + 1))
    return [int(item) for item in value.split(",") if item.strip()]


def _pitch_limits(value: str | None) -> tuple[float, float] | None:
    if value is None:
        return None
    low, separator, high = value.partition(",")
    if not separator:
        raise ValueError(f"--pitch-limits must be LOW,HIGH, got {value!r}")
    return float(low), float(high)


def _mean_or_none(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


class _LockedEncoder:
    """One frame encoder shared by several student threads, one frame at a time."""

    def __init__(self, encoder: FrameEncoder) -> None:
        self.encoder = encoder
        self.lock = threading.Lock()

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        with self.lock:
            return self.encoder.encode(rgb, senses)


def _student_motor(dataset_config: Path) -> dict[str, float]:
    """The dataset's motor limits: its clips.motor over the mod's defaults."""
    motor = {
        "max_turn_rate": 9.0,
        "max_turn_accel": 1.8,
        "max_pitch_rate": 6.0,
        "max_pitch_accel": 1.2,
    }
    values = cast(dict[str, Any], json.loads(dataset_config.read_text()))
    clips = cast(dict[str, Any], values.get("clips") or {})
    if clips.get("student") is not True:
        raise ValueError("drive-student needs a dataset config with clips.student: true")
    motor.update({k: float(v) for k, v in cast(dict[str, Any], clips.get("motor") or {}).items()})
    return motor


def _drive_student(args: argparse.Namespace) -> int:
    """Run honey-factory-tools generate on a student config and answer every student link."""
    motor = _student_motor(args.dataset_config)
    session = _live_session(args)
    head = session.model.action_head
    assert head is not None
    mapper = ActionMapper(head.columns, motor, pitch_limits=_pitch_limits(args.pitch_limits))
    encoder = _LockedEncoder(session.encoder)
    mod = args.mod_dir.resolve()
    files = [
        mod / "build" / "run" / f"instance-{i}" / "honey-factory-student.json"
        for i in range(args.instances)
    ]
    for file in files:
        file.unlink(missing_ok=True)
    args.root.mkdir(parents=True, exist_ok=True)
    log = (args.root / "generate.log").open("w")
    command = [
        "uv",
        "run",
        "honey-factory-tools",
        "generate",
        "--instances",
        str(args.instances),
        "--root",
        str(args.root.resolve()),
        "--project",
        str(mod),
        str(args.dataset_config.resolve()),
    ]
    generator = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    summaries: list[dict[str, int]] = []
    errors: list[BaseException] = []

    def drive(file: Path) -> None:
        try:
            deadline = time.monotonic() + args.start_timeout
            while not file.exists():
                if generator.poll() is not None:
                    raise RuntimeError(f"generation ended before {file} appeared")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no {file} within {args.start_timeout:.0f} s")
                time.sleep(1.0)
            time.sleep(0.5)
            with StudentClient.connect(file) as client:
                agent = BrainAgent(session.model, session.parameters)
                summary = answer_student(client, encoder, agent, mapper)
            print(json.dumps({"instance": file.parent.name, **summary}), flush=True)
            summaries.append(summary)
        except BaseException as error:  # reported after the run
            errors.append(error)

    threads = [threading.Thread(target=drive, args=(file,), daemon=True) for file in files]
    for thread in threads:
        thread.start()
    code = generator.wait()
    for thread in threads:
        thread.join(timeout=30)
    log.close()
    total = {key: sum(s[key] for s in summaries) for key in ("clips", "reached", "ticks")}
    print(
        json.dumps({"generate_exit": code, **total, "errors": [str(e) for e in errors]}), flush=True
    )
    return 0 if code == 0 and not errors else 1


def _merge_clip_caches(args: argparse.Namespace) -> int:
    merged = merge_clip_caches([CachedClipDataset.load(path) for path in args.caches])
    merged.save(args.out)
    splits = {name: merged.splits.count(name) for name in sorted(set(merged.splits))}
    print(json.dumps({"out": str(args.out), "clips": len(merged.clip_ids), "splits": splits}))
    return 0


def _trace_circuits(args: argparse.Namespace) -> int:
    """Every ADR 0034 pathway selection, with the neurons each adds."""
    loader = MaleCNSLoader(
        args.connectome_root,
        minimum_synapse_count=args.minimum_synapse_count,
        verify_checksums=False,
    )
    steering = loader.output_share_types(("PFL3",), minimum_share=STEERING_OUTPUT_SHARE)
    selection = select_pathways(loader, PATHWAY_COMPONENTS, steering_output_types=steering)
    counts = Counter(loader.annotation_cell_types())
    report: dict[str, Any] = {
        "connectome_root": str(args.connectome_root),
        "minimum_synapse_count": args.minimum_synapse_count,
        "steering_outputs": list(steering),
        "components": {
            name: {
                "cell_types": list(types),
                "neurons": int(sum(counts[t] for t in types)),
                "skipped": list(selection.skipped.get(name, ())),
            }
            for name, types in selection.types.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    neurons = {name: int(sum(counts[t] for t in types)) for name, types in selection.types.items()}
    print(json.dumps(neurons))
    return 0


def _target_height(text: str) -> dict[str, Any] | None:
    """``--target-height``: "1-3" raises the honey 1 to 3 blocks (drawn per scene), "2" two
    blocks; "0" leaves it on the floor (no ``target`` in the reset)."""
    low, _, high = text.partition("-")
    bounds = [int(low), int(high or low)]
    if bounds == [0, 0]:
        return None
    return {"height_blocks": bounds if bounds[0] != bounds[1] else bounds[0]}


def _turn_sign(seed: int, scene_index: int) -> float:
    """Left (-1) or right (+1) for an episode's turned start, fixed by seed and scene."""
    return float(np.random.default_rng([seed, scene_index]).choice([-1.0, 1.0]))


def _run_live(args: argparse.Namespace) -> int:
    """Closed-loop episodes; truth (privileged connections) only scores them."""
    session = _live_session(args)
    scene = json.loads(args.scene)
    capture = {
        "mode": "PANORAMA_310",
        "width": args.width,
        "height": args.height,
        "cube_face_size": args.cube_face_size,
    }
    head = session.model.action_head
    assert head is not None
    agent: BrainAgent | ConstantAgent = BrainAgent(session.model, session.parameters)
    if args.control_policy == "mean-command":
        if args.port_cache is None:
            raise ValueError("--control-policy mean-command needs --port-cache")
        targets = CachedClipDataset.load(args.port_cache).action_targets("train")
        labelled = targets.actions[targets.mask][:, list(head.columns)]
        agent = ConstantAgent(labelled.mean(axis=0).astype(np.float32))
        print(f"control policy: mean teacher command {agent.actions.tolist()}", flush=True)
    if args.control_policy == "teacher":
        # The teacher drives; the brain is not run.
        agent = ConstantAgent(np.zeros(len(head.columns), dtype=np.float32))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = args.out_dir / "episodes.jsonl"
    recorder: DaggerRecorder | None = None
    if args.record_dagger is not None:
        if args.port_cache is None:
            raise ValueError("--record-dagger needs --port-cache (its sensory manifest)")
        manifest = CachedClipDataset.load(args.port_cache).metadata["sensory_features"]
        recorder = DaggerRecorder(
            sensory_manifest=cast(dict[str, Any], manifest),
            source=f"{args.run_dir.name}-r{args.dagger_round}-s{args.seed}",
        )
    results: list[dict[str, Any]] = []
    with ExitStack() as stack:
        if args.launch:
            run_dir = args.game_run_dir.resolve()
            game = stack.enter_context(
                GameSession(
                    live_control_command(
                        args.mod_dir.resolve(), run_dir, privileged=not args.student
                    ),
                    run_dir,
                    cwd=args.mod_dir.resolve(),
                    log=args.out_dir / "game.log",
                )
            )
            connection_file = game.connection_file
        elif args.connection_file is not None:
            connection_file = args.connection_file
        else:
            raise ValueError("give --connection-file, or --launch to start the game")
        connection = stack.enter_context(ControlClient.connect(connection_file))
        connection_privileged = connection.privileged
        if not connection.privileged:
            print("student connection: episodes cannot be scored for success", flush=True)
        mapper = ActionMapper(
            head.columns,
            cast(dict[str, float], connection.settings["motor"]),
            pitch_limits=_pitch_limits(args.pitch_limits),
        )
        reflex = None
        if args.avoidance_reflex:
            if 0 not in head.columns or 2 not in head.columns:
                raise ValueError("the avoidance reflex needs forward and turn-rate action columns")
            reflex = AvoidanceReflex(
                mapper.max_turn_rate,
                forward_index=head.columns.index(0),
                turn_index=head.columns.index(2),
            )
        for scene_index in _scene_indexes(args.scene_indexes):
            if recorder is not None and recorder.frames:
                # Keep what is recorded so far, beside the final file, in case the run fails.
                partial = cast(Path, args.record_dagger)
                recorder.save(partial.with_name(partial.name + ".partial.npz"))
            inputs = EpisodeInputs() if args.inputs and args.control_policy == "brain" else None
            video = (
                EpisodeVideo(
                    args.out_dir / "videos" / f"s{args.seed}-scene{scene_index}.mp4",
                    max_turn_rate=float(connection.settings["motor"]["max_turn_rate"]),
                )
                if args.video
                else None
            )
            result = run_episode(
                connection,
                session.encoder,
                agent,
                mapper,
                scene=scene,
                seed=args.seed,
                scene_index=scene_index,
                capture=capture,
                max_steps=args.max_steps,
                reach_distance=args.reach_distance,
                turn_before_deg=_turn_sign(args.seed, scene_index) * args.turn_before_deg,
                recorder=recorder,
                episode_id=f"dagger-r{args.dagger_round}-s{args.seed}-{scene_index}",
                reflex=reflex,
                teacher=args.teacher_kind,
                video=video,
                target=_target_height(args.target_height),
                inputs=inputs,
                follow_teacher=args.control_policy == "teacher",
            )
            if video is not None:
                video.close()
            summary = result.summary()
            if inputs is not None:
                inputs.save(
                    args.out_dir / "inputs" / f"s{args.seed}-scene{scene_index}.npz",
                    {
                        **summary,
                        "run_dir": str(args.run_dir),
                        "layout_cache": str(args.layout_cache),
                        "connectome_root": str(args.connectome_root),
                    },
                )
            results.append(summary)
            with episodes_path.open("a") as stream:
                stream.write(json.dumps({**summary, "trace": result.trace}) + "\n")
            print(json.dumps(summary), flush=True)
    if recorder is not None:
        if not connection_privileged:
            raise ValueError("DAgger needs a privileged connection for the teacher's labels")
        final = cast(Path, args.record_dagger)
        recorder.save(final)
        final.with_name(final.name + ".partial.npz").unlink(missing_ok=True)
        print(f"DAgger: {recorder.frames} frames -> {final}", flush=True)
    scored = [r for r in results if r["min_distance"] is not None]
    report = {
        "format": "fly-brain-live-report-v1",
        "git_revision": _git_revision(),
        "run_dir": str(args.run_dir),
        "policy": args.control_policy,
        "turn_before_deg": args.turn_before_deg,
        "target_height": args.target_height,
        "capture": {"width": args.width, "height": args.height},
        "pitch_limits": _pitch_limits(args.pitch_limits),
        "turn_toward_fraction": _mean_or_none([r["turn_toward_fraction"] for r in results]),
        "scene": scene,
        "seed": args.seed,
        "episodes": len(results),
        "privileged_scoring": bool(scored),
        "success_rate": (sum(r["reached"] for r in scored) / len(scored)) if scored else None,
        "failures": sum(r["failure"] is not None for r in results),
        "median_reach_step": (
            float(np.median([r["reach_step"] for r in results if r["reached"]]))
            if any(r["reached"] for r in results)
            else None
        ),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


_DEFAULT_KNOCKOUTS: dict[str, tuple[str, ...]] = {
    "PFL3": ("PFL3",),
    "PFL": ("PFL1", "PFL2", "PFL3"),
    "FC2": GOAL_MEMORY_TYPES,
    "EPG": ("EPG",),
    "DNa02": ("DNa02",),
}


def _knockout_groups(values: list[str] | None) -> dict[str, tuple[str, ...]]:
    if not values:
        return dict(_DEFAULT_KNOCKOUTS)
    groups: dict[str, tuple[str, ...]] = {}
    for value in values:
        name, separator, types = value.partition("=")
        cell_types = tuple(item.strip() for item in types.split(",") if item.strip())
        if not separator or not name.strip() or not cell_types:
            raise ValueError(f"--knockout must look like NAME=TYPE[,TYPE...], got {value!r}")
        groups[name.strip()] = cell_types
    return groups


def _knockout_actions(args: argparse.Namespace) -> int:
    """Evaluation-time knockouts: silence cell types in a trained model, score the damage."""
    config_path = args.run_dir / "config.json"
    model_config, transitions, _ = _load_connectome_clip_config(config_path)
    layout = _cached_sensor_layout([CachedStillDataset.load(args.layout_cache)])
    graph, _, components, _, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    brain = compiler.compile()
    model = ConnectomeClipModel(brain, transitions, readout_signal=model_config.readout_signal)
    if model_config.action_components:
        model = replace(
            model, action_head=_clip_action_head(brain, components, model_config, graph)
        )
    model = replace(model, clearance_head=_clip_clearance_head(brain, components, model_config))
    checkpoint = args.run_dir / "checkpoint.npz"
    values, _ = load_checkpoint(checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    trained = cast(dict[str, Any], json.loads((args.run_dir / "report.json").read_text()))
    threshold = float(trained["training"]["selected_presence_threshold"])
    dataset = CachedClipDataset.load(args.cache)
    test = _connectome_clip_batch(dataset, "test", model_config, graph, components)
    visible = dataset.interval_mask("test", "visible") & test.time_mask
    occluded = dataset.interval_mask("test", "occluded") & test.time_mask & (test.presence > 0.5)
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]

    def score(candidate: ConnectomeClipModel) -> dict[str, object]:
        prediction = candidate.run(parameters, test.features, test.time_mask)
        return {
            "test": _evaluate_temporal(prediction, test, threshold),
            "test_visible": _evaluate_temporal(prediction, test, threshold, visible),
            "test_occluded": _evaluate_temporal(prediction, test, threshold, occluded),
            "test_actions": _clip_action_report(candidate, parameters, dataset, test, model_config),
            "test_clearance": _clip_clearance_report(
                candidate, parameters, dataset, test, model_config
            ),
        }

    results: dict[str, object] = {"intact": score(model)}
    silenced: dict[str, object] = {}
    for name, cell_types in _knockout_groups(args.knockout).items():
        indexes = np.flatnonzero(np.isin(types, cell_types))
        silenced[name] = {"cell_types": list(cell_types), "neurons": int(indexes.size)}
        if indexes.size == 0:
            print(f"{name}: no compiled neurons of {cell_types}; skipped", flush=True)
            continue
        print(f"{name}: silencing {indexes.size} neurons", flush=True)
        results[name] = score(replace(model, brain=brain.with_silenced(indexes)))
    report = {
        "format": "fly-brain-knockout-report-v1",
        "git_revision": _git_revision(),
        "run_dir": str(args.run_dir),
        "checkpoint_sha256": _file_sha256(checkpoint),
        "presence_threshold": threshold,
        "knockouts": silenced,
        "results": results,
    }
    out = args.report or args.run_dir / "knockouts.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(_knockout_summary(results), indent=2), flush=True)
    return 0


def _knockout_summary(results: dict[str, object]) -> dict[str, dict[str, float | None]]:
    summary: dict[str, dict[str, float | None]] = {}
    for name, raw in results.items():
        result = cast(dict[str, Any], raw)
        occluded = cast(dict[str, Any], result["test_occluded"] or {})
        visible = cast(dict[str, Any], result["test_visible"] or {})
        row: dict[str, float | None] = {
            "occluded_deg": occluded.get("mean_bearing_error_deg"),
            "visible_deg": visible.get("mean_bearing_error_deg"),
        }
        actions = cast(dict[str, Any] | None, result["test_actions"])
        if actions is not None:
            for part in ("visible", "hidden"):
                row[f"{part}_turn_agreement"] = actions[part].get("turn_direction_agreement")
                row[f"{part}_turn_mae"] = actions[part]["mean_absolute_error"]["turn_rate"]
        summary[name] = row
    return summary


def _probe_goal_store(args: argparse.Namespace) -> int:
    """Levels 1-3 of 'is the goal stored?' on a trained goal-store checkpoint (ADR 0032)."""
    model_config, transitions, _ = _load_connectome_clip_config(args.config)
    layout = _cached_sensor_layout([CachedStillDataset.load(args.layout_cache)])
    graph, _, components, _, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    brain = compiler.compile()
    if brain.plastic_edge_indexes is None or brain.gate_source_indexes is None:
        raise ValueError("probe-goal-store needs a brain with plastic synapses")
    model = ConnectomeClipModel(brain, transitions, readout_signal=model_config.readout_signal)
    values, _ = load_checkpoint(args.checkpoint)
    parameters = BrainParameters(**cast(Any, values))
    dataset = CachedClipDataset.load(args.cache)
    batch = _connectome_clip_batch(dataset, args.split, model_config, graph, components)
    context = dataset.batch(args.split, include_context=True)
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    yaw = context.features[:, :, width + YAW_CONTEXT_INDEX]
    mask = batch.time_mask
    present = (context.presence > 0.5) & mask
    visible = dataset.interval_mask(args.split, "visible") & present
    direction = context.direction
    bearing = np.arctan2(direction[..., 1], direction[..., 0])
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    angles = _heading_angles(brain, graph, args.connectome_root)
    epg = np.flatnonzero(types == "EPG")
    fc2 = np.flatnonzero(np.isin(types, GOAL_MEMORY_TYPES))
    gate_sources = np.asarray(brain.gate_source_indexes)
    chosen = np.concatenate([epg, fc2, gate_sources])
    plastic = np.asarray(brain.plastic_edge_indexes)
    plastic_target = np.asarray(brain.target_indexes)[plastic]
    onsets = onset_frames(visible, present, mask)

    def run(params: BrainParameters, **interventions: Any) -> dict[str, NDArray[np.float64]]:
        parts: dict[str, list[NDArray[np.float64]]] = {
            k: [] for k in ("bump", "goal", "gate", "readout", "stored")
        }
        for start in range(0, mask.shape[0], 8):
            rows = slice(start, start + 8)
            extra = {k: v[rows] for k, v in interventions.items() if k != "permutation"}
            if "permutation" in interventions:
                extra["permutation"] = interventions["permutation"]
            result = model.probe(params, batch.features[rows], mask[rows], chosen, **extra)
            act = result.activity
            parts["bump"].append(
                np.stack([bump_phase_strength(a[:, : epg.size], angles[epg])[0] for a in act])
            )
            fc2_act = act[:, :, epg.size : epg.size + fc2.size]
            parts["goal"].append(
                np.stack([goal_phase_strength(a, angles[fc2])[0] for a in fc2_act])
            )
            # Gate sources are visual-projection neurons: graded, never thresholded.
            release = 0.5 * np.tanh(2.0 * act[:, :, epg.size + fc2.size :])
            gate_logit = release @ np.asarray(params.gate_weights)[:, 0] + float(
                params.gate_bias[0]
            )
            parts["gate"].append(0.5 * (1.0 + np.tanh(0.5 * gate_logit)))  # sigmoid
            parts["readout"].append(result.readout.astype(np.float64))
            parts["stored"].append(
                stored_pattern_phase(np.tanh(result.fast), plastic_target, angles)
            )
        out = {k: np.concatenate(v) for k, v in parts.items()}
        out["bump"] = np.radians(out["bump"])
        out["goal"] = np.radians(out["goal"])
        return out

    def bearing_error(readout: NDArray[np.float64]) -> NDArray[np.float64]:
        flat = readout.reshape(-1, 4)
        _, azimuth, elevation = readout_decoding(flat)
        a, e = np.radians(azimuth), np.radians(elevation)
        guess = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=1)
        cos = np.clip((guess * direction.reshape(-1, 3)).sum(1), -1.0, 1.0)
        return np.degrees(np.arccos(cos)).reshape(readout.shape[:2])

    base = run(parameters)
    step = np.zeros_like(base["bump"])
    step[:, 1:] = np.angle(np.exp(1j * np.diff(base["bump"], axis=1)))
    turning = mask & (np.abs(yaw) > 0.5)
    turning[:, 0] = False
    yaw_rad = np.radians(yaw[turning])
    gain = float(np.dot(yaw_rad, step[turning]) / max(np.dot(yaw_rad, yaw_rad), 1e-12))
    gain = gain if gain > 0.05 else 0.05
    error = bearing_error(base["readout"])
    hidden = present & ~visible

    def occluded(readout: NDArray[np.float64]) -> float:
        return float(bearing_error(readout)[hidden].mean())

    hold = goal_hold_metrics(base["goal"], base["bump"], bearing, visible, present, gain)
    gate_corr = float(np.corrcoef(base["gate"][mask], visible[mask].astype(float))[0, 1])
    stored_vs_goal = float(
        np.degrees(np.abs(np.angle(np.exp(1j * (base["stored"] - base["goal"])))))[hidden].mean()
    )
    knockouts: dict[str, object] = {}
    frozen = parameters._replace(plastic_log_rate=jnp.full_like(parameters.plastic_log_rate, -30.0))  # pyright: ignore[reportUnknownMemberType]
    knockouts["freeze_plasticity"] = occluded(run(frozen)["readout"])
    knockouts["erase_at_occlusion"] = occluded(run(parameters, erase_fast=onsets)["readout"])
    shut = parameters._replace(gate_bias=jnp.full_like(parameters.gate_bias, -1e3))  # pyright: ignore[reportUnknownMemberType]
    knockouts["gate_shut"] = occluded(run(shut)["readout"])
    permutation = _rotation_permutation(brain, angles, np.radians(args.rotation_deg) * gain)
    rotated = run(parameters, permute_fast=onsets, permutation=permutation)
    _, base_az, _ = readout_decoding(base["readout"].reshape(-1, 4))
    _, rot_az, _ = readout_decoding(rotated["readout"].reshape(-1, 4))
    shift = np.angle(np.exp(1j * np.radians(rot_az - base_az))).reshape(mask.shape)
    knockouts["rotate_store"] = {
        "requested_world_deg": args.rotation_deg,
        "mean_shift_deg": float(np.degrees(np.angle(np.exp(1j * shift[hidden]).mean()))),
        "occluded_error_deg": occluded(rotated["readout"]),
    }
    report = {
        "format": "fly-brain-goal-store-probe-v1",
        "git_revision": _git_revision(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _file_sha256(args.checkpoint),
        "config": str(args.config),
        "split": args.split,
        "bump_gain": gain,
        "behaviour": {
            "visible_error_deg": float(error[visible].mean()),
            "occluded_error_deg": float(error[hidden].mean()),
            "by_time_since_occlusion": error_by_time_since_occlusion(error, visible, present),
        },
        "mechanism": {
            **hold,
            "gate_visible_correlation": gate_corr,
            "gate_mean_visible": float(base["gate"][visible].mean()),
            "gate_mean_hidden": float(base["gate"][hidden].mean()),
            "stored_pattern_vs_goal_deg": stored_vs_goal,
        },
        "knockouts_occluded_error_deg": knockouts,
        "components": {name: int(c.neuron_ids.size) for name, c in components.items()},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("behaviour", "mechanism", "knockouts_occluded_error_deg")}
        )
    )
    return 0


def _rotation_permutation(
    brain: CompiledBrain, angles: NDArray[np.float64], rotation: float
) -> NDArray[np.int64]:
    """Plastic-edge reordering that rotates each tangential's stored pattern by ``rotation``.

    New edge (s -> t) takes the weight of edge (s -> t*), where t* is s's plastic target whose
    heading is nearest to angle(t) - rotation. Edges without angled targets keep their weight.
    """
    plastic = np.asarray(brain.plastic_edge_indexes)
    sources = np.asarray(brain.source_indexes)[plastic]
    targets = np.asarray(brain.target_indexes)[plastic]
    order = np.arange(plastic.size)
    for source in np.unique(sources):
        own = np.flatnonzero((sources == source) & np.isfinite(angles[targets]))
        if own.size < 2:
            continue
        theta = angles[targets[own]]
        for position, edge in enumerate(own):
            wanted = theta[position] - rotation
            nearest = int(np.argmin(np.abs(np.angle(np.exp(1j * (theta - wanted))))))
            order[edge] = own[nearest]
    return order


def _type_pair_names(brain: CompiledBrain, types: NDArray[np.str_]) -> list[str]:
    """``SOURCE>TARGET`` per edge group, for cell-type-pair gains (one name per gain)."""
    names = [""] * brain.edge_gain_count
    for group, source, target in zip(
        brain.edge_group_indexes, brain.source_indexes, brain.target_indexes, strict=True
    ):
        if not names[group]:
            names[group] = f"{types[source]}>{types[target]}"
    return names


GOAL_HOLD_TYPES = (*GOAL_MEMORY_TYPES, *GOAL_TANGENTIAL_TYPES, *FAN_SHAPED_BODY_COLUMN_TYPES)


def _load_goal_fit_config(path: Path) -> tuple[GoalHoldConfig, float | None]:
    raw: Any = json.loads(path.read_text())
    values = dict(cast(dict[str, Any], raw)) if isinstance(raw, dict) else {}
    if values.get("format") != "fly-brain-goal-memory-fit-v1" or "hold" not in values:
        raise ValueError("unsupported goal memory fit config")
    try:
        hold = GoalHoldConfig(**cast(dict[str, Any], values["hold"]))
    except TypeError as error:
        raise ValueError(f"invalid goal memory setting: {error}") from error
    harmonic = values.get("initial_harmonic_eigenvalue")
    return hold, None if harmonic is None else float(harmonic)


def _fit_goal_memory(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    model_config, _, _ = _load_connectome_clip_config(args.config)
    if "goal_memory" not in model_config.components:
        raise ValueError("fit-goal-memory needs a config with the goal_memory component")
    hold_config, harmonic = _load_goal_fit_config(args.fit_config)
    layout = _cached_sensor_layout([CachedStillDataset.load(args.layout_cache)])
    graph, _, components, _, compiler = _build_connectome(
        layout, args.connectome_root, model_config
    )
    brain = compiler.compile()
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    angles = _heading_angles(brain, graph, args.connectome_root)
    maximum = brain.parameter_policy.maximum_edge_gain
    if maximum is None:
        raise ValueError("fit-goal-memory needs bounded edge gains")
    start = maximum / (1.0 + np.exp(-np.asarray(brain.initialize_parameters(0).edge_gain)))
    initial = start.astype(np.float64)
    ring_report: dict[str, object] | None = None
    if harmonic is not None:
        ring = ring_attractor_gains(
            brain.source_indexes,
            brain.target_indexes,
            brain.anatomical_weights,
            brain.edge_group_indexes,
            initial,
            np.isin(types, GOAL_HOLD_TYPES),
            angles,
            maximum_gain=maximum,
            point=CompassOperatingPoint(harmonic_eigenvalue=harmonic),
        )
        initial = ring.gains
        ring_report = {
            "harmonic_eigenvalue": ring.harmonic_eigenvalue,
            "other_eigenvalue": ring.other_eigenvalue,
        }
    circuit = extract_subcircuit(brain, types, GOAL_HOLD_TYPES)
    circuit_angles = angles[circuit.neuron_index]
    hold = fit_goal_hold(circuit, circuit_angles, initial[circuit.global_groups], hold_config)
    print(json.dumps({"hold_error_deg": hold.hold_error_deg}), flush=True)
    compass_fit = cast(dict[str, Any], json.loads(args.compass_fit.read_text())["model_overrides"])
    pfl3 = _probe_pfl3(brain, types, angles, initial, compass_fit, hold, args.fit_config)
    print(json.dumps({"pfl3": pfl3}), flush=True)
    write = _fit_goal_write_stage(
        args, model_config, graph, components, brain, types, angles, initial, compass_fit, hold
    )
    print(json.dumps({"write_error_deg": write.write_error_deg}), flush=True)
    output = {
        "format": "fly-brain-goal-memory-v1",
        "git_revision": _git_revision(),
        "config": str(args.config),
        "compass_fit": str(args.compass_fit),
        "fit_config": json.loads(args.fit_config.read_text()),
        "initial_ring": ring_report,
        "model_overrides": {
            "goal_operating_point": "fitted",
            "goal_gains": {
                pair: value
                for pair, value in write.gains.items()
                if pair not in compass_fit["compass_gains"]
            },
            "goal_type_bias": {
                name: value
                for name, value in write.type_bias.items()
                if name not in compass_fit["compass_type_bias"]
            },
            "release_thresholds": {
                **compass_fit["release_thresholds"],
                **dict.fromkeys(VECTOR_INPUT_TYPES, write.vector_threshold),
            },
        },
        "write": {
            "write_error_deg": write.write_error_deg,
            "egocentric_scale": write.egocentric_scale,
            "vector_threshold": write.vector_threshold,
            "history": list(write.history),
        },
        "hold": {"hold_error_deg": hold.hold_error_deg, "history": list(hold.history)},
        "pfl3": pfl3,
        "runtime_seconds": time.perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    return 0


def _bump_gain(compass_fit_path: Path) -> float:
    """Degrees of bump rotation per degree of yaw: slope of the constant-turn response."""
    response = cast(dict[str, Any], json.loads(compass_fit_path.read_text())["constant_turn"])
    velocity = cast(dict[str, float], response["velocity_deg_per_frame"])
    rates = np.array([float(rate) for rate in velocity if abs(float(rate)) <= 4.0])
    speeds = np.array([velocity[str(rate)] for rate in rates])
    return float(np.dot(rates, speeds) / np.dot(rates, rates))


def _fit_goal_write_stage(
    args: argparse.Namespace,
    model_config: ConnectomeModelConfig,
    graph: ConnectomeGraph,
    components: dict[str, NetworkComponent],
    brain: CompiledBrain,
    types: NDArray[np.str_],
    angles: NDArray[np.float64],
    start_gains: NDArray[np.float64],
    compass_fit: dict[str, Any],
    hold: GoalFit,
) -> GoalWriteFit:
    """Stage 3 (ADR 0030): fit the PFN -> hDelta -> FC2 write path on recorded clips."""
    settings = cast(dict[str, Any] | None, json.loads(args.fit_config.read_text()).get("write"))
    if settings is None:
        raise ValueError("the goal memory fit config needs a write stage")
    config = GoalWriteConfig(bump_gain=_bump_gain(args.compass_fit), **settings)
    projection = _egocentric_projection(
        graph,
        components,
        args.connectome_root,
        replace(model_config, egocentric_input="pfn_vector"),
    )
    if projection is None:
        raise ValueError("the write stage needs PFN offsets")
    member_types = (*COMPASS_TYPES, *GOAL_HOLD_TYPES, *VECTOR_INPUT_TYPES)
    circuit = extract_subcircuit(brain, types, member_types, (*PEN_TYPES, *VECTOR_INPUT_TYPES))
    ids = brain.neuron_ids[circuit.neuron_index]
    offset_by_id = dict(
        zip(projection.target_ids.tolist(), projection.target_offsets.tolist(), strict=True)
    )
    offsets = np.array([offset_by_id.get(int(i), 0.0) for i in ids])
    vector_targets = np.isin(ids, projection.target_ids)
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, ids)]
    pen = np.isin(circuit.cell_types, PEN_TYPES)
    yaw_drive = np.where(pen, np.where(sides == "L", 1.0, -1.0), 0.0) * float(
        compass_fit["self_motion_scale"]
    )
    named = {**cast(dict[str, float], compass_fit["compass_gains"]), **hold.gains}
    initial = np.array(
        [
            named.get(pair, float(start_gains[group]))
            for pair, group in zip(circuit.group_pairs, circuit.global_groups, strict=True)
        ]
    )
    frozen = np.array([pair in compass_fit["compass_gains"] for pair in circuit.group_pairs])
    biases = {**cast(dict[str, float], compass_fit["compass_type_bias"]), **hold.type_bias}
    base_bias = np.array([biases.get(str(name), 0.0) for name in circuit.cell_types])
    thresholds = cast(dict[str, float], compass_fit["release_thresholds"])
    base_threshold = np.array([thresholds.get(str(name), 0.0) for name in circuit.cell_types])
    dataset = CachedClipDataset.load(args.yaw_cache)
    context = dataset.batch("train", include_context=True)
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    direction = context.direction
    present = context.presence > 0.5
    clips: dict[str, NDArray[Any]] = {
        "yaw": context.features[:, :, width + YAW_CONTEXT_INDEX],
        "bearing": np.where(present, np.arctan2(direction[..., 1], direction[..., 0]), 0.0),
        "visible": dataset.interval_mask("train", "visible") & present & context.time_mask,
        "mask": context.time_mask,
    }
    fit = fit_goal_write(
        circuit,
        angles[circuit.neuron_index],
        offsets=offsets,
        vector_targets=vector_targets,
        heading=circuit.cell_types == "EPG",
        goal=np.isin(circuit.cell_types, GOAL_MEMORY_TYPES),
        yaw_drive=yaw_drive,
        initial_gains=initial,
        frozen=frozen,
        base_bias=base_bias,
        base_threshold=base_threshold,
        clips=clips,
        config=config,
    )
    learned = {
        name: base + fit.type_bias.get(name, 0.0)
        for name, base in {**hold.type_bias, **dict.fromkeys(VECTOR_INPUT_TYPES, 0.0)}.items()
    }
    return replace(fit, type_bias={**fit.type_bias, **learned})


def _probe_pfl3(
    brain: CompiledBrain,
    types: NDArray[np.str_],
    angles: NDArray[np.float64],
    start_gains: NDArray[np.float64],
    compass_fit: dict[str, Any],
    hold: GoalFit,
    fit_config_path: Path,
) -> dict[str, float]:
    """Stage 2 (ADR 0030): decode goal - heading from PFL3 with fitted compass and goal."""
    settings = cast(dict[str, Any], json.loads(fit_config_path.read_text()).get("pfl3", {}))
    pfl3_threshold = float(settings.get("threshold", 0.2))
    member_types = (*COMPASS_TYPES, *GOAL_HOLD_TYPES, "PFL3")
    circuit = extract_subcircuit(brain, types, member_types, (*PEN_TYPES, "PFL3"))
    named = {**cast(dict[str, float], compass_fit["compass_gains"]), **hold.gains}
    maximum = circuit.maximum_gain
    effective = np.array(
        [
            named.get(pair, float(start_gains[group]))
            for pair, group in zip(circuit.group_pairs, circuit.global_groups, strict=True)
        ]
    )
    raw = np.log(effective / (maximum - effective))
    biases = {**cast(dict[str, float], compass_fit["compass_type_bias"]), **hold.type_bias}
    bias = np.array([biases.get(str(name), 0.0) for name in circuit.cell_types])
    thresholds = {
        **cast(dict[str, float], compass_fit["release_thresholds"]),
        "PFL3": pfl3_threshold,
    }
    threshold = np.array([thresholds.get(str(name), 0.0) for name in circuit.cell_types])
    result = probe_goal_heading(
        circuit,
        angles[circuit.neuron_index],
        raw,
        bias,
        threshold,
        heading=circuit.cell_types == "EPG",
        goal=np.isin(circuit.cell_types, GOAL_MEMORY_TYPES),
        readout=circuit.cell_types == "PFL3",
        transitions=int(compass_fit["transitions_per_frame"]),
        trials=int(settings.get("trials", 128)),
    )
    return {**result, "pfl3_threshold": pfl3_threshold}


def _load_integrator_fit_config(path: Path) -> tuple[IntegratorFitConfig, float]:
    raw: Any = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("unsupported compass integrator fit config")
    values = dict(cast(dict[str, Any], raw))
    if values.get("format") != "fly-brain-compass-integrator-fit-v1":
        raise ValueError("unsupported compass integrator fit config")
    values.pop("format")
    harmonic = float(values.pop("initial_harmonic_eigenvalue", 1.5))
    stages = tuple(IntegratorStage(**stage) for stage in values.pop("stages"))
    try:
        return IntegratorFitConfig(stages=stages, **values), harmonic
    except TypeError as error:
        raise ValueError(f"invalid compass integrator setting: {error}") from error


def _compass_circuit(
    brain: CompiledBrain, graph: ConnectomeGraph, connectome_root: Path
) -> tuple[CompassCircuit, NDArray[np.int64], NDArray[np.bool_], NDArray[np.str_]]:
    """The compass sub-circuit of a compiled brain, its global group ids, members and types."""
    types, angles = _compass_layout(brain, graph, connectome_root)
    members = np.isin(types, COMPASS_TYPES)
    part = extract_subcircuit(brain, types, COMPASS_TYPES, PEN_TYPES)
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, brain.neuron_ids)]
    circuit = CompassCircuit(
        cell_types=part.cell_types,
        angles=angles[part.neuron_index],
        sides=sides[part.neuron_index],
        source=part.source,
        target=part.target,
        weight=part.weight,
        group=part.group,
        group_pairs=part.group_pairs,
        compass_types=COMPASS_TYPES,
        leak=part.leak,
        maximum_gain=part.maximum_gain,
    )
    return circuit, part.global_groups, members, types


def _fit_compass_integrator(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    model_config, _, _ = _load_connectome_clip_config(args.config)
    fit_config, harmonic = _load_integrator_fit_config(args.fit_config)
    layout = _cached_sensor_layout([CachedStillDataset.load(args.layout_cache)])
    graph, _, _, _, compiler = _build_connectome(layout, args.connectome_root, model_config)
    brain = compiler.compile()
    circuit, groups, members, _ = _compass_circuit(brain, graph, args.connectome_root)
    values, _ = load_checkpoint(args.initial_checkpoint)
    maximum = circuit.maximum_gain
    start = maximum / (1.0 + np.exp(-np.asarray(values["edge_gain"], dtype=np.float64)))
    _, angles = _compass_layout(brain, graph, args.connectome_root)
    ring = ring_attractor_gains(
        brain.source_indexes,
        brain.target_indexes,
        brain.anatomical_weights,
        brain.edge_group_indexes,
        start,
        members,
        angles,
        maximum_gain=maximum,
        point=CompassOperatingPoint(harmonic_eigenvalue=harmonic),
    )
    dataset = CachedClipDataset.load(args.yaw_cache)
    context = dataset.batch("train", include_context=True)
    width = context.features.shape[2] - dataset.motion_context.shape[1]
    yaw = [
        context.features[row, : int(context.time_mask[row].sum()), width + YAW_CONTEXT_INDEX]
        for row in range(context.features.shape[0])
    ]
    fit = fit_compass_integrator(
        circuit,
        ring.gains[groups],
        yaw,
        fit_config,
        progress=lambda record: print(json.dumps(record), flush=True),
    )
    response = constant_turn_response(circuit, fit, fit_config)
    output = {
        "format": "fly-brain-compass-integrator-v1",
        "git_revision": _git_revision(),
        "initial_checkpoint": {
            "path": str(args.initial_checkpoint),
            "sha256": _file_sha256(args.initial_checkpoint),
        },
        "yaw_cache": str(args.yaw_cache),
        "fit_config": json.loads(args.fit_config.read_text()),
        "initial_ring": {
            "harmonic_eigenvalue": ring.harmonic_eigenvalue,
            "other_eigenvalue": ring.other_eigenvalue,
        },
        "model_overrides": {
            "compass_operating_point": "fitted",
            "compass_gains": fit.gains,
            "compass_type_bias": fit.type_bias,
            "release_thresholds": fit.release_thresholds,
            "release_threshold_sharpness": fit_config.release_sharpness,
            "self_motion_scale": fit.self_motion_scale,
            "transitions_per_frame": fit_config.transitions_per_frame,
        },
        "constant_turn": response,
        "history": list(fit.history),
        "runtime_seconds": time.perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"constant_turn": response}))
    return 0


def _goal_auxiliary(
    brain: CompiledBrain,
    graph: ConnectomeGraph,
    connectome_root: Path,
    config: ConnectomeModelConfig,
) -> GoalAuxiliary:
    """EPG heading and FC2 goal neurons with their headings, for the goal target (ADR 0032)."""
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    angles = _heading_angles(brain, graph, connectome_root)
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


def _fitted_compass(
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


def _fitted_goal(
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
    if maximum is None or brain.parameter_policy.edge_gain_mode != "cell_type_pair":
        raise ValueError("fitted gains need bounded cell-type-pair gains")
    neurons = graph.neurons
    types = neurons.cell_types[np.searchsorted(neurons.neuron_ids, brain.neuron_ids)]
    gains = type_pair_raw_gains(
        np.asarray(parameters.edge_gain),
        brain.edge_group_indexes,
        types[brain.source_indexes],
        types[brain.target_indexes],
        gains_by_pair,
        maximum,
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


def _self_motion_neurons(graph: ConnectomeGraph) -> NDArray[np.int64]:
    """PEN neurons, which carry angular velocity from the noduli into the compass."""
    neurons = graph.neurons
    ids = np.sort(neurons.neuron_ids[np.isin(neurons.cell_types, PEN_TYPES)]).astype(np.int64)
    if ids.size == 0:
        raise ValueError("the graph has no PEN neurons for the self-motion port")
    return ids


def _self_motion_signs(graph: ConnectomeGraph) -> NDArray[np.float32]:
    """+1 for left and -1 for right PEN neurons; turning drives the two sides oppositely."""
    ids = _self_motion_neurons(graph)
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, ids)]
    if not np.all(np.isin(sides, ("L", "R"))):
        raise ValueError("every PEN neuron needs a left or right side for the self-motion port")
    return np.where(sides == "L", 1.0, -1.0).astype(np.float32)


def _connectome_clip_batch(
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
        return dataset.batch(split)
    batch = dataset.batch(split, include_context=True)
    width = batch.input_width - dataset.motion_context.shape[1]
    context = batch.features[:, :, width:]
    parts = [batch.features[:, :, :width]]
    if pen:
        parts.append(
            self_motion_port_values(
                context,
                yaw_index=YAW_CONTEXT_INDEX,
                signs=_self_motion_signs(graph),
                scale=config.self_motion_scale,
            )
        )
    if touch:
        if components is None:
            raise ValueError("touch input needs the network components")
        parts.append(
            touch_port_values(
                context,
                sides=_touch_sides(graph, _touch_neurons(components)),
                scale=config.touch_scale,
            )
        )
    features = np.concatenate(parts, axis=2)
    return TemporalBatch(features, batch.time_mask, batch.presence, batch.direction)


def _touch_neurons(components: Mapping[str, NetworkComponent]) -> NDArray[np.int64]:
    """The touch ascending neurons (ADR 0034), sorted."""
    if TOUCH_COMPONENT not in components:
        raise ValueError("touch input requires the touch_ascending component")
    return np.sort(components[TOUCH_COMPONENT].neuron_ids).astype(np.int64)


def _touch_sides(graph: ConnectomeGraph, ids: NDArray[np.int64]) -> NDArray[np.str_]:
    """Each touch neuron's side, L or R; front touch drives both."""
    sides = graph.neurons.sides[np.searchsorted(graph.neurons.neuron_ids, ids)]
    if not np.all(np.isin(sides, ("L", "R"))):
        raise ValueError("every touch neuron needs a left or right side for the touch port")
    return sides


def _cached_sensor_layout(datasets: list[CachedStillDataset]) -> SensorLayout:
    if not datasets:
        raise ValueError("at least one cached dataset is required")
    first = datasets[0]
    lattice = default_lattice()
    if first.activations.shape[1] != lattice.ommatidium_id.size:
        raise ValueError("cached sensor sites do not match the default fly-vision lattice")
    return SensorLayout(
        str(first.metadata["layout_id"]),
        lattice.ommatidium_id.astype(np.int64),
        tuple(Eye.LEFT if value == "L" else Eye.RIGHT for value in lattice.eye),
        first.directions,
        tuple(str(value) for value in lattice.subtype),
        ("R1_6", "R7", "R8"),
        "fly-vision-cache-v1",
        str(first.metadata["layout_id"]),
        str(first.metadata["sensor_config_hash"]),
    )


def _connectome_batch(
    datasets: list[CachedStillDataset],
    split: str,
    input_map: ReceptorInputMap,
    frontend: ConnectomeInputTransform | None = None,
) -> ConnectomeBatch:
    spatial = _spatial_batch(datasets, split)
    weighted = spatial.coverage @ spatial.directions
    norms = np.linalg.norm(weighted, axis=1)
    direction = np.zeros_like(weighted, dtype=np.float32)
    nonzero = norms > 0
    direction[nonzero] = weighted[nonzero] / norms[nonzero, None]
    return ConnectomeBatch(
        (
            input_map.transform(spatial.signals, valid=spatial.valid)
            if frontend is None
            else frontend.transform(spatial)
        ),
        spatial.presence,
        direction,
    )


def _connectome_frontend(
    config: ConnectomeModelConfig,
    checkpoint: Path | None,
    datasets: list[CachedStillDataset],
    input_map: ReceptorInputMap,
    batch_size: int,
) -> tuple[ConnectomeInputTransform | None, dict[str, object]]:
    if config.input_transform == "receptor":
        if checkpoint is not None:
            raise ValueError("frontend checkpoint requires a learned input transform")
        return None, {"kind": "direct_receptor", "biological_status": "approximation"}
    if config.input_transform in {"per_eye_mean", "regional_mean"}:
        if checkpoint is not None:
            raise ValueError("pooling input transforms do not use a frontend checkpoint")
        layout = _cached_sensor_layout(datasets)
        transform = ReceptorPoolingInputTransform(
            cast(Literal["per_eye_mean", "regional_mean"], config.input_transform),
            layout.eyes,
            input_map,
            config.regional_azimuth_bins,
            config.regional_elevation_bins,
        )
        return transform, {
            "kind": config.input_transform,
            "biological_status": transform.biological_status.value,
            "azimuth_bins": config.regional_azimuth_bins,
            "elevation_bins": config.regional_elevation_bins,
            "frozen_parameter_count": 0,
        }
    if checkpoint is None:
        raise ValueError("spatial_coverage input requires --frontend-checkpoint")
    values, manifest = load_checkpoint(checkpoint)
    raw_model_values = manifest.get("model")
    if not isinstance(raw_model_values, dict):
        raise ValueError("frontend checkpoint is not a spatial coverage model")
    model_values = cast(dict[str, Any], raw_model_values)
    if model_values.get("kind") != ("spatial_coverage_localisation"):
        raise ValueError("frontend checkpoint is not a spatial coverage model")
    spatial = _spatial_batch(datasets, "train")
    config_fields = SpatialModelConfig.__dataclass_fields__
    spatial_config = SpatialModelConfig(
        **{name: value for name, value in model_values.items() if name in config_fields}
    )
    spatial_model = SpatialLocalizationModel(
        int(model_values["channel_count"]),
        int(model_values["site_count"]),
        spatial_config,
    )
    parameters = SpatialParameters(**cast(Any, values))
    lattice = default_lattice()
    topology = build_angular_topology(
        spatial.directions,
        lattice.eye,
        neighbor_count=spatial_config.neighbor_count,
        radius_deg=spatial_config.neighbor_radius_deg,
    )
    transform = SpatialCoverageInputTransform(
        spatial_model, parameters, topology, input_map, batch_size
    )
    return transform, {
        "kind": "frozen_spatial_coverage",
        "biological_status": transform.biological_status.value,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _file_sha256(checkpoint),
        "frozen_parameter_count": transform.parameter_count,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _connectome_targets(batch: ConnectomeBatch) -> BrainTargets:
    return BrainTargets(
        time_mask=np.ones(batch.rows, dtype=np.bool_),
        honey_present=batch.presence.astype(np.bool_),
        honey_direction=batch.direction,
    )


def _evaluate_connectome(
    model: ConnectomeLocalizationModel,
    parameters: BrainParameters,
    batch: ConnectomeBatch,
    batch_size: int,
    threshold: float,
) -> dict[str, object]:
    return asdict(
        evaluate_localization(
            model.predict(parameters, batch, batch_size=batch_size),
            _connectome_targets(batch),
            presence_threshold=threshold,
        )
    )


def _train_spatial(args: argparse.Namespace) -> int:
    model_config, training_config = _load_spatial_config(args.config)
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    train = _spatial_batch(datasets, "train")
    validation = _spatial_batch(datasets, "validation")
    test = _spatial_batch(datasets, "test")
    lattice = default_lattice()
    if lattice.ommatidium_id.size != train.site_count:
        raise ValueError("cached sensor sites do not match the default fly-vision lattice")
    topology = build_angular_topology(
        train.directions,
        lattice.eye,
        neighbor_count=model_config.neighbor_count,
        radius_deg=model_config.neighbor_radius_deg,
    )
    model = SpatialLocalizationModel(train.channel_count, train.site_count, model_config)
    result = train_spatial(model, train, validation, topology, training_config)
    validation_prediction = model.predict(
        result.parameters, validation, topology, batch_size=training_config.batch_size
    )
    threshold = _select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        training_config,
    )
    report: dict[str, object] = {
        "format": "fly-brain-spatial-report-v1",
        "git_revision": _git_revision(),
        "datasets": [dataset.metadata for dataset in datasets],
        "model": {
            "kind": "spatial_coverage_localisation",
            "channel_count": model.channel_count,
            "site_count": model.site_count,
            **asdict(model_config),
        },
        "topology": {
            "valid_edges": int(np.count_nonzero(topology.neighbor_valid)),
            "possible_edges": int(topology.neighbor_valid.size),
        },
        "training": {
            **asdict(training_config),
            "samples": train.rows,
            "completed_steps": len(result.losses),
            "best_step": result.best_step,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "validation_losses": [list(item) for item in result.validation_losses],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction,
                _spatial_targets(validation),
                presence_threshold=threshold,
            )
        ),
        "test": _evaluate_spatial(
            model, result.parameters, test, topology, training_config.batch_size, threshold
        ),
        "per_dataset": {
            str(dataset.metadata["source_dataset_id"]): {
                split: _evaluate_spatial(
                    model,
                    result.parameters,
                    _spatial_batch([dataset], split),
                    topology,
                    training_config.batch_size,
                    threshold,
                )
                for split in ("validation", "test")
            }
            for dataset in datasets
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _load_spatial_config(path: Path) -> tuple[SpatialModelConfig, SpatialTrainingConfig]:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("spatial experiment config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-spatial-experiment-v1":
        raise ValueError("unsupported spatial experiment config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("spatial experiment config requires model and training objects")
    try:
        return SpatialModelConfig(**cast(dict[str, Any], model_values)), SpatialTrainingConfig(
            **cast(dict[str, Any], training_values)
        )
    except TypeError as error:
        raise ValueError(f"invalid spatial experiment setting: {error}") from error


def _spatial_batch(datasets: list[CachedStillDataset], split: str) -> SpatialBatch:
    if not datasets:
        raise ValueError("at least one cached dataset is required")
    first = datasets[0]
    if any(
        not np.array_equal(dataset.valid, first.valid)
        or not np.allclose(dataset.directions, first.directions)
        or dataset.activations.shape[1:] != first.activations.shape[1:]
        for dataset in datasets[1:]
    ):
        raise ValueError("spatial datasets must use the same sensor layout")
    selected = [np.asarray(dataset.splits) == split for dataset in datasets]
    if any(not mask.any() for mask in selected):
        raise ValueError(f"every spatial dataset must contain {split!r} samples")
    return SpatialBatch(
        signals=np.concatenate(
            [dataset.activations[mask] for dataset, mask in zip(datasets, selected, strict=True)]
        ),
        valid=first.valid,
        coverage=np.concatenate(
            [dataset.coverage[mask] for dataset, mask in zip(datasets, selected, strict=True)]
        ),
        directions=first.directions,
    )


def _spatial_targets(batch: SpatialBatch) -> BrainTargets:
    weighted = batch.coverage @ batch.directions
    norms = np.linalg.norm(weighted, axis=1)
    direction = np.zeros_like(weighted, dtype=np.float32)
    nonzero = norms > 0
    direction[nonzero] = weighted[nonzero] / norms[nonzero, None]
    return BrainTargets(
        time_mask=np.ones(batch.rows, dtype=np.bool_),
        honey_present=batch.presence.astype(np.bool_),
        honey_direction=direction,
        honey_coverage=batch.coverage,
    )


def _select_presence_threshold(
    probabilities: np.ndarray,
    truth: np.ndarray,
    config: SpatialTrainingConfig | ConnectomeTrainingConfig,
) -> float:
    thresholds = np.linspace(
        config.threshold_search_min,
        config.threshold_search_max,
        config.threshold_search_steps,
    )
    positive = truth
    negative = ~truth
    best_threshold = float(thresholds[0])
    best_score = -1.0
    for threshold in thresholds:
        predicted = probabilities >= threshold
        recall = float(np.mean(predicted[positive])) if positive.any() else 0.0
        specificity = float(np.mean(~predicted[negative])) if negative.any() else 0.0
        score = (recall + specificity) / 2.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def _evaluate_spatial(
    model: SpatialLocalizationModel,
    parameters: SpatialParameters,
    batch: SpatialBatch,
    topology: SpatialTopology,
    batch_size: int,
    threshold: float,
) -> dict[str, object]:
    return asdict(
        evaluate_localization(
            model.predict(parameters, batch, topology, batch_size=batch_size),
            _spatial_targets(batch),
            presence_threshold=threshold,
        )
    )


def _evaluate_mlp(
    model: MLPLocalizationModel, parameters: MLPParameters, batch: LocalizationBatch
) -> dict[str, object]:
    return asdict(
        evaluate_localization(
            model.predict_features(parameters, batch.features),
            _targets(batch),
        )
    )


def _git_revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "prepare-stills":
            return _prepare(args)
        if args.command == "prepare-clips":
            return _prepare_clips(args)
        if args.command == "prepare-connectome-clips":
            return _prepare_connectome_clips(args)
        if args.command == "combine-clip-features":
            return _combine_clip_features(args)
        if args.command == "probe-clip-features":
            return _probe_clip_features(args)
        if args.command == "prepare-port-clips":
            return _prepare_port_clips(args)
        if args.command == "train-connectome-clips":
            return _train_connectome_clips(args)
        if args.command == "probe-compass":
            return _probe_compass(args)
        if args.command == "fit-compass-integrator":
            return _fit_compass_integrator(args)
        if args.command == "trace-clip":
            return _trace_clip(args)
        if args.command == "trace-live":
            return _trace_live(args)
        if args.command == "knockout-actions":
            return _knockout_actions(args)
        if args.command == "replay-clip":
            return _replay_clip(args)
        if args.command == "run-live":
            return _run_live(args)
        if args.command == "merge-clip-caches":
            return _merge_clip_caches(args)
        if args.command == "trace-circuits":
            return _trace_circuits(args)
        if args.command == "drive-student":
            return _drive_student(args)
        if args.command == "list-runs":
            return _list_runs(args)
        if args.command == "probe-goal-store":
            return _probe_goal_store(args)
        if args.command == "fit-goal-memory":
            return _fit_goal_memory(args)
        if args.command == "train-recurrent":
            return _train_recurrent(args)
        if args.command == "train-recurrent-actions":
            return _train_recurrent_actions(args)
        if args.command == "audit-stills":
            return _audit_stills(args)
        if args.command == "train-linear":
            return _train(args)
        if args.command == "train-mlp":
            return _train_deep(args)
        if args.command == "train-image-mlp":
            return _train_image(args)
        if args.command == "train-image-cnn":
            return _train_image_cnn(args)
        if args.command == "prepare-frames":
            from fly_brain.datasets.frames import FrameCacheSpec, build_frame_cache

            spec = FrameCacheSpec(args.factor, args.tick_stride, args.max_per_clip)
            print(
                json.dumps(build_frame_cache(args.datasets, args.out, spec, args.workers), indent=2)
            )
            return 0
        if args.command == "coarsen-frames":
            from fly_brain.datasets.frames import coarsen_frame_cache

            metadata = coarsen_frame_cache(args.cache, args.out, args.extra_factor)
            print(json.dumps(metadata, indent=2))
            return 0
        if args.command == "eye-check":
            from fly_brain.experiments.eye_check import run as eye_check_run

            model_config, training_config = _load_spatial_config(args.config)
            eye_check_run(
                args.cache,
                model_config,
                training_config,
                args.run_dir,
                bootstrap=args.bootstrap,
                channels=args.channels,
            )
            return 0
        if args.command == "train-heatmap":
            from fly_brain.experiments.heatmap import load_config, run

            run(args.cache, load_config(args.config), args.run_dir, bootstrap=args.bootstrap)
            return 0
        if args.command == "train-spatial":
            return _train_spatial(args)
        if args.command == "train-connectome":
            return _train_connectome(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"fly-brain: error: {error}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
