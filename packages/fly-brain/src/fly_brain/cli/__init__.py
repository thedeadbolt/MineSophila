"""Local preprocessing and baseline experiment commands (``fly-brain``)."""

import json
import sys

from fly_brain.cli.actions import train_cnn_gru_actions_command, train_recurrent_actions_command
from fly_brain.cli.clips import (
    combine_clip_features_command,
    derive_eye_image_command,
    derive_port_clips_command,
    merge_clip_caches_command,
    prepare_connectome_clips_command,
    prepare_label_clips_command,
    prepare_port_clips_command,
    prepare_receptor_clips_command,
    probe_clip_features_command,
)
from fly_brain.cli.common import refuse_archived_paths
from fly_brain.cli.connectome_clips import (
    calibrate_dynamics_command,
    knockout_actions_command,
    list_runs_command,
    probe_stage_signal_command,
    probe_state_memory_command,
    probe_turn_bias_command,
    summarize_seeds_command,
    train_connectome_clips_command,
)
from fly_brain.cli.diagnose import diagnose_perception_command
from fly_brain.cli.eye_subtypes import derive_eye_subtypes_command
from fly_brain.cli.fits import (
    fit_compass_integrator_command,
    fit_goal_memory_command,
    probe_compass_command,
    probe_goal_store_command,
)
from fly_brain.cli.gate import hold_test_command, perception_gate_command
from fly_brain.cli.inputs import load_spatial_config
from fly_brain.cli.learning_curve import learning_curve_command
from fly_brain.cli.live import drive_student_command, replay_clip_command, run_live_command
from fly_brain.cli.parser import build_parser
from fly_brain.cli.perception import train_perception_command
from fly_brain.cli.recurrent import train_recurrent_command
from fly_brain.cli.stills import (
    audit_stills_command,
    prepare_stills_command,
    train_connectome_command,
    train_image_cnn_command,
    train_image_mlp_command,
    train_linear_command,
    train_mlp_command,
    train_spatial_command,
)
from fly_brain.cli.traces import trace_circuits_command, trace_clip_command, trace_live_command


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        refuse_archived_paths(args)
        if args.command == "prepare-stills":
            return prepare_stills_command(args)
        if args.command == "prepare-connectome-clips":
            return prepare_connectome_clips_command(args)
        if args.command == "combine-clip-features":
            return combine_clip_features_command(args)
        if args.command == "probe-clip-features":
            return probe_clip_features_command(args)
        if args.command == "perception-gate":
            return perception_gate_command(args)
        if args.command == "saliency":
            from fly_brain.cli.saliency import saliency_command

            return saliency_command(args)
        if args.command == "hold-test":
            return hold_test_command(args)
        if args.command == "learning-curve":
            return learning_curve_command(args)
        if args.command == "derive-eye-subtypes":
            return derive_eye_subtypes_command(args)
        if args.command == "diagnose-perception":
            return diagnose_perception_command(args)
        if args.command == "train-perception":
            return train_perception_command(args)
        if args.command == "derive-eye-image":
            return derive_eye_image_command(args)
        if args.command == "derive-port-clips":
            return derive_port_clips_command(args)
        if args.command == "prepare-label-clips":
            return prepare_label_clips_command(args)
        if args.command == "prepare-receptor-clips":
            return prepare_receptor_clips_command(args)
        if args.command == "prepare-port-clips":
            return prepare_port_clips_command(args)
        if args.command == "train-connectome-clips":
            return train_connectome_clips_command(args)
        if args.command == "probe-compass":
            return probe_compass_command(args)
        if args.command == "fit-compass-integrator":
            return fit_compass_integrator_command(args)
        if args.command == "trace-clip":
            return trace_clip_command(args)
        if args.command == "trace-live":
            return trace_live_command(args)
        if args.command == "calibrate-dynamics":
            return calibrate_dynamics_command(args)
        if args.command == "probe-stage-signal":
            return probe_stage_signal_command(args)
        if args.command == "probe-turn-bias":
            return probe_turn_bias_command(args)
        if args.command == "summarize-seeds":
            return summarize_seeds_command(args)
        if args.command == "probe-state-memory":
            return probe_state_memory_command(args)
        if args.command == "knockout-actions":
            return knockout_actions_command(args)
        if args.command == "replay-clip":
            return replay_clip_command(args)
        if args.command == "run-live":
            return run_live_command(args)
        if args.command == "merge-clip-caches":
            return merge_clip_caches_command(args)
        if args.command == "trace-circuits":
            return trace_circuits_command(args)
        if args.command == "drive-student":
            return drive_student_command(args)
        if args.command == "list-runs":
            return list_runs_command(args)
        if args.command == "probe-goal-store":
            return probe_goal_store_command(args)
        if args.command == "fit-goal-memory":
            return fit_goal_memory_command(args)
        if args.command == "train-recurrent":
            return train_recurrent_command(args)
        if args.command == "train-cnn-gru-actions":
            return train_cnn_gru_actions_command(args)
        if args.command == "train-recurrent-actions":
            return train_recurrent_actions_command(args)
        if args.command == "audit-stills":
            return audit_stills_command(args)
        if args.command == "train-linear":
            return train_linear_command(args)
        if args.command == "train-mlp":
            return train_mlp_command(args)
        if args.command == "train-image-mlp":
            return train_image_mlp_command(args)
        if args.command == "train-image-cnn":
            return train_image_cnn_command(args)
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

            model_config, training_config = load_spatial_config(args.config)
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
            return train_spatial_command(args)
        if args.command == "train-connectome":
            return train_connectome_command(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"fly-brain: error: {error}", file=sys.stderr)
        return 1
    return 2
