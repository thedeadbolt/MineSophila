"""The fly-brain command-line parser."""

import argparse
from pathlib import Path

from fly_brain.connectome.visual import (
    VISUAL_KENYON_COMPONENT,
)

SEED_HELP = "override the config's training seed (run each arm with at least three)"
LAYOUT_CACHE_HELP = (
    "optional: a stills cache whose eye layout must match fly-vision's default layout, which "
    "is used without one"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fly-brain")
    parser.add_argument(
        "--allow-archived",
        action="store_true",
        help="allow paths under the archive (FLY_BRAIN_ARCHIVE_ROOT), refused by default",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-stills")
    prepare.add_argument("datasets", nargs="+", type=Path)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--matrix-cache", required=True, type=Path)
    prepare.add_argument("--workers", type=int, default=1)
    prepare_connectome_clips = commands.add_parser("prepare-connectome-clips")
    prepare_connectome_clips.add_argument("dataset", type=Path)
    prepare_connectome_clips.add_argument("--out", required=True, type=Path)
    prepare_connectome_clips.add_argument("--matrix-cache", required=True, type=Path)
    prepare_connectome_clips.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    prepare_connectome_clips.add_argument("--connectome-root", required=True, type=Path)
    prepare_connectome_clips.add_argument("--config", required=True, type=Path)
    prepare_connectome_clips.add_argument("--connectome-checkpoint", required=True, type=Path)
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
    port_clips.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    port_clips.add_argument("--connectome-root", required=True, type=Path)
    port_clips.add_argument("--config", required=True, type=Path)
    port_clips.add_argument("--frame-selection", choices=("all", "tick"), default="tick")
    port_clips.add_argument(
        "--partial", action="store_true", help="accept a stopped run's finished clips"
    )
    perception = commands.add_parser(
        "train-perception", help="navigation A: the perception CNN on a fly-eye image cache"
    )
    perception.add_argument("cache", type=Path, help="a derive-eye-image cache")
    perception.add_argument("--config", required=True, type=Path)
    perception.add_argument("--run-dir", required=True, type=Path)
    perception.add_argument("--seed", type=int)
    perception.add_argument(
        "--train-scenes",
        type=int,
        help="learning curve (endgame E2): train on this many whole train scenes, nested",
    )
    perception.add_argument("--subset-seed", type=int, default=0)
    gate = commands.add_parser(
        "perception-gate", help="endgame E5: the offline gate, connectome against CNN"
    )
    gate.add_argument("--connectome", required=True, type=Path, help="a connectome run")
    gate.add_argument("--cnn", required=True, type=Path, help="a train-perception run")
    gate.add_argument("--out", required=True, type=Path, help="markdown report (.json beside)")
    hold = commands.add_parser(
        "hold-test", help="endgame E5: hold test clips' last frame live; detection must hold"
    )
    _add_live_arguments(hold)
    hold.add_argument("datasets", type=Path, nargs="+", help="dataset slices with clips.jsonl")
    hold.add_argument("--clips", type=int, default=20)
    hold.add_argument("--hold", type=int, default=140)
    hold.add_argument("--out", required=True, type=Path)
    saliency = commands.add_parser(
        "saliency",
        help="TP13: gradient saliency and Grad-CAM of the CNN, the connectome's gradient",
    )
    saliency.add_argument("--cnn", required=True, type=Path, help="a train-perception run")
    saliency.add_argument("--connectome", required=True, type=Path, help="a connectome run")
    saliency.add_argument("--eye-cache", required=True, type=Path, help="the CNN's eye-image cache")
    saliency.add_argument("--port-cache", required=True, type=Path, help="the connectome's ports")
    saliency.add_argument("--connectome-root", required=True, type=Path)
    saliency.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    saliency.add_argument("--clips", type=int, default=24)
    saliency.add_argument("--figure-rows", type=int, default=6)
    saliency.add_argument("--near-deg", type=float, default=10.0)
    saliency.add_argument("--out", required=True, type=Path)
    curve = commands.add_parser(
        "learning-curve", help="endgame E2: scenes needed per level from train-perception runs"
    )
    curve.add_argument("runs", type=Path, help="folder of <level>-n<scenes>-s<seed> runs")
    curve.add_argument("--out", required=True, type=Path)
    eye_subtypes = commands.add_parser(
        "derive-eye-subtypes",
        help="the eye's pale/yellow map from the connectome's reconstructed R7 and R8 (E1c)",
    )
    eye_subtypes.add_argument("--connectome-root", required=True, type=Path)
    eye_subtypes.add_argument("--out", required=True, type=Path)
    diagnose = commands.add_parser(
        "diagnose-perception", help="why the fly does not see the honey, for one live run"
    )
    diagnose.add_argument("live_run", type=Path, help="a run-live --out-dir")
    diagnose.add_argument(
        "--perception", type=Path, help="a train-perception run to replay on the video"
    )
    diagnose.add_argument(
        "--training-cache", type=Path, help="default: the --perception run's training cache"
    )
    diagnose.add_argument("--out-dir", type=Path, help="default: LIVE_RUN/diagnosis")
    diagnose.add_argument("--matrix-cache", required=True, type=Path)
    diagnose.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    diagnose.add_argument("--width", type=int, default=2480, help="PANORAMA_310 frame width")
    diagnose.add_argument("--height", type=int, default=1280, help="PANORAMA_310 frame height")
    eye_image = commands.add_parser(
        "derive-eye-image", help="a raw-receptor cache whose panorama is the fly-eye image"
    )
    eye_image.add_argument("receptor_cache", type=Path)
    eye_image.add_argument("--out", required=True, type=Path)
    eye_image.add_argument("--rows", type=int, default=64)
    eye_image.add_argument("--columns", type=int, default=128)
    derive = commands.add_parser(
        "derive-port-clips",
        help="compute a receptor config's port-value cache from a raw-receptor cache",
    )
    derive.add_argument("receptor_cache", type=Path)
    derive.add_argument("--out", required=True, type=Path)
    derive.add_argument("--matrix-cache", required=True, type=Path)
    derive.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    derive.add_argument("--connectome-root", required=True, type=Path)
    derive.add_argument("--config", required=True, type=Path)
    derive.add_argument("--width", type=int, default=2480, help="PANORAMA_310 frame width")
    derive.add_argument("--height", type=int, default=1280, help="PANORAMA_310 frame height")
    label_clips = commands.add_parser(
        "prepare-label-clips",
        help="cache clip labels and senses only (no video, no eye): compass fits, senses-only",
    )
    label_clips.add_argument("dataset", type=Path)
    label_clips.add_argument("--out", required=True, type=Path)
    label_clips.add_argument("--frame-selection", choices=("all", "tick"), default="tick")
    label_clips.add_argument(
        "--partial", action="store_true", help="accept a stopped run's finished clips"
    )
    receptor_clips = commands.add_parser(
        "prepare-receptor-clips",
        help="cache raw receptor values (and downscaled panoramas) per clip frame, no frontend",
    )
    receptor_clips.add_argument("dataset", type=Path)
    receptor_clips.add_argument("--out", required=True, type=Path)
    receptor_clips.add_argument("--matrix-cache", required=True, type=Path)
    receptor_clips.add_argument(
        "--panorama-factor",
        type=int,
        default=20,
        help="also store each panorama downscaled by this factor for the CNN + GRU; 0: none",
    )
    receptor_clips.add_argument("--frame-selection", choices=("all", "tick"), default="tick")
    receptor_clips.add_argument(
        "--partial", action="store_true", help="accept a stopped run's finished clips"
    )
    clip_connectome = commands.add_parser(
        "train-connectome-clips", help="train a connectome on clips with state carried over frames"
    )
    clip_connectome.add_argument("cache", type=Path)
    clip_connectome.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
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
    clip_connectome.add_argument("--seed", type=int, help=SEED_HELP)
    seeds = commands.add_parser(
        "summarize-seeds", help="an arm's test imitation scores over three or more seeds"
    )
    seeds.add_argument("runs", type=Path, nargs="+", help="run folders of one arm, one per seed")
    seeds.add_argument("--out", required=True, type=Path)
    runs = commands.add_parser("list-runs", help="compare the run folders under a directory")
    runs.add_argument("root", type=Path)
    compass_probe = commands.add_parser(
        "probe-compass",
        help="measure compass activity, eigenmodes and EPG bump tracking of a clip checkpoint",
    )
    compass_probe.add_argument("cache", type=Path)
    compass_probe.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    compass_probe.add_argument("--connectome-root", required=True, type=Path)
    compass_probe.add_argument("--config", required=True, type=Path)
    compass_probe.add_argument(
        "--checkpoint", type=Path, help="a trained run's checkpoint (default: the fitted compass)"
    )
    compass_probe.add_argument("--split", default="test")
    compass_probe.add_argument("--report", required=True, type=Path)
    store = commands.add_parser(
        "probe-goal-store",
        help="measure whether the fan-shaped-body goal store writes, holds and causes memory",
    )
    store.add_argument("cache", type=Path)
    store.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    store.add_argument("--connectome-root", required=True, type=Path)
    store.add_argument("--config", required=True, type=Path)
    store.add_argument("--checkpoint", required=True, type=Path)
    store.add_argument("--split", default="test")
    store.add_argument("--rotation-deg", type=float, default=90.0)
    store.add_argument("--report", required=True, type=Path)
    calibrate = commands.add_parser(
        "calibrate-dynamics",
        help="per-type input scales bringing each cell type's activity to a target (ADR 0037)",
    )
    calibrate.add_argument("cache", type=Path, help="port-value clip cache")
    calibrate.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    calibrate.add_argument("--connectome-root", required=True, type=Path)
    calibrate.add_argument("--config", required=True, type=Path)
    calibrate.add_argument("--split", default="train")
    calibrate.add_argument("--clips", type=int, default=8)
    calibrate.add_argument("--passes", type=int, default=6)
    calibrate.add_argument(
        "--target", type=float, default=0.1, help="frame-to-frame std of each type's state"
    )
    calibrate.add_argument("--exponent", type=float, default=0.7)
    calibrate.add_argument(
        "--max-saturated", type=float, default=0.05, help="per type, share of saturated frames"
    )
    calibrate.add_argument("--max-scale", type=float, default=20.0, help="per type, total scale")
    calibrate.add_argument(
        "--max-radius", type=float, default=0.98, help="leading eigenvalue of one transition"
    )
    calibrate.add_argument("--out", required=True, type=Path)
    calibrate.add_argument("--write-config", type=Path, help="also write the config with them")
    signal = commands.add_parser(
        "probe-stage-signal",
        help="how much of the honey's signal reaches each component (visible against absent)",
    )
    signal.add_argument("cache", type=Path, help="port-value clip cache")
    signal.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    signal.add_argument("--connectome-root", required=True, type=Path)
    signal.add_argument("--config", required=True, type=Path)
    signal.add_argument("--run-dir", type=Path, help="a trained run (default: untrained)")
    signal.add_argument("--split", default="test")
    signal.add_argument("--clips", type=int, default=96)
    signal.add_argument(
        "--components", type=int, default=128, help="principal components per stage"
    )
    signal.add_argument("--bootstrap", type=int, default=500, help="clip resamples per interval")
    signal.add_argument("--out", required=True, type=Path)
    bias = commands.add_parser(
        "probe-turn-bias", help="a trained brain's turn for left-right symmetric stimuli"
    )
    bias.add_argument("cache", type=Path, help="the run's port-value clip cache")
    bias.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    bias.add_argument("--connectome-root", required=True, type=Path)
    bias.add_argument("--run-dir", required=True, type=Path, help="a trained run folder")
    bias.add_argument("--stimuli", type=int, default=20)
    bias.add_argument("--frames", type=int, default=32)
    bias.add_argument("--seed", type=int, default=0)
    bias.add_argument("--out", required=True, type=Path)
    memory = commands.add_parser(
        "probe-state-memory",
        help="how long a trained brain's state carries history, to choose the truncation length",
    )
    memory.add_argument("cache", type=Path, help="port-value clip cache")
    memory.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    memory.add_argument("--connectome-root", required=True, type=Path)
    memory.add_argument("--run-dir", required=True, type=Path, help="a trained run folder")
    memory.add_argument("--split", default="test")
    memory.add_argument("--starts", type=int, nargs="+", default=[32, 64, 128, 256])
    memory.add_argument("--lags", type=int, default=128)
    memory.add_argument("--out", required=True, type=Path)
    knockout = commands.add_parser(
        "knockout-actions",
        help="silence chosen cell types in a trained model and score localisation and actions",
    )
    knockout.add_argument("cache", type=Path, help="port-value clip cache")
    knockout.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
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
        "--knockout-egocentric",
        action="store_true",
        help="zero the learned egocentric projection (audit 5: how much of the result it carries)",
    )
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
        default="0-2",
        help="honey height above the floor in blocks, a number or a MIN-MAX range drawn per"
        " scene; default 0-2, as level-1 data draws it",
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
    live.add_argument(
        "--policy",
        type=Path,
        help="ADR 0038: a policy config (configs/policies/*.json); end_to_end configs name a"
        " trained run, modular ones a perception and a controller. Default: --run-dir end to end",
    )
    live.add_argument("--scene", default='{"preset": "level1"}', help="scene recipe as JSON")
    live.add_argument("--seed", type=int, required=True)
    live.add_argument("--scene-indexes", default="0", help="comma-separated, or FIRST-LAST")
    live.add_argument(
        "--start-mode",
        choices=("turned", "random", "behind", "no_honey"),
        default="turned",
        help="turned (90° to a side, the standard), random heading, behind (honey in the blind"
        " sector) or no_honey (the scene without honey)",
    )
    live.add_argument(
        "--max-steps", type=int, help="default: the start mode's clip length (200, or 400)"
    )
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
    trace.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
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
    goal.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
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
    integrator.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    integrator.add_argument("--connectome-root", required=True, type=Path)
    integrator.add_argument("--config", required=True, type=Path, help="connectome clip config")
    integrator.add_argument(
        "--initial-checkpoint", type=Path, help="start gains (default: fresh, audit 10)"
    )
    integrator.add_argument(
        "--maximum-edge-gain", type=float, help="override the config's gain cap for the fit"
    )
    integrator.add_argument("--fit-config", required=True, type=Path)
    integrator.add_argument("--out", required=True, type=Path)
    temporal = commands.add_parser("train-recurrent")
    temporal.add_argument("cache", type=Path)
    temporal.add_argument("--config", required=True, type=Path)
    temporal.add_argument("--report", required=True, type=Path)
    temporal.add_argument("--checkpoint", required=True, type=Path)
    for name in ("train-recurrent-actions", "train-cnn-gru-actions"):
        actions = commands.add_parser(name)
        actions.add_argument("cache", type=Path)
        actions.add_argument("--config", required=True, type=Path)
        actions.add_argument("--report", type=Path)
        actions.add_argument("--checkpoint", type=Path)
        actions.add_argument(
            "--run-dir", type=Path, help="write config, manifest, report and checkpoint here"
        )
        actions.add_argument("--seed", type=int, help=SEED_HELP)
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


def _add_live_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="a trained action run (not needed for --navigator oracle-rules)",
    )
    parser.add_argument("--layout-cache", type=Path, help=LAYOUT_CACHE_HELP)
    parser.add_argument("--connectome-root", type=Path, help="needed for connectome runs")
    parser.add_argument("--matrix-cache", required=True, type=Path)
    parser.add_argument("--width", type=int, default=2480, help="PANORAMA_310 frame width")
    parser.add_argument("--height", type=int, default=1280, help="PANORAMA_310 frame height")
