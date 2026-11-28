"""perception-gate and hold-test (endgame E5): the offline gate, set before results.

``perception-gate`` puts a connectome perception run and a CNN perception run side by side
on their standard test metrics (ADR 0040) and applies the gate (``tasks.perception_gate``).
Each model is gated at the threshold it runs with live: the connectome at its selected
presence threshold (chosen on validation), the CNN at 0.5.

``hold-test`` plays test approach clips through the live code path (``BrainAgent`` on the
encoder's port values, as ``run-live``) and then holds each clip's last frame, with the honey in
view, for ``--hold`` more ticks. The detection rate on the held ticks must not collapse (the
gate asks for 0.95): the staged-vision readout fell to 0% on scene s000060 this way."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, cast

import numpy as np

from fly_brain.tasks.perception_gate import GATE, gate
from fly_brain.tasks.perception_score import IN_VIEW_MIN_DEGREES

HOLD_GATE = 0.95


def _row(name: str, check: dict[str, Any]) -> str:
    value = check["value"]
    shown = "—" if value is None else f"{value:.3f}"
    return f"| {name} | {shown} | {check['limit']} | {'pass' if check['pass'] else 'FAIL'} |"


def perception_gate_command(args: argparse.Namespace) -> int:
    connectome = cast(dict[str, Any], json.loads((args.connectome / "report.json").read_text()))
    cnn = cast(dict[str, Any], json.loads((args.cnn / "report.json").read_text()))
    scores = {
        "connectome": cast(dict[str, Any], connectome["test_standard"]["at_selected_threshold"]),
        "cnn": cast(dict[str, Any], cnn["test"]["standard"]),
    }
    thresholds = {
        "connectome": float(connectome["test_standard"]["selected_threshold"]),
        "cnn": 0.5,
    }
    results = {name: gate(score) for name, score in scores.items()}
    lines = [
        "# Perception gate (endgame E5)",
        "",
        f"Gate, set before results: detection ≥ {GATE['detection_rate_min_per_band']} in each "
        f"band {', '.join(GATE['bands'])} blocks; false alarms ≤ {GATE['false_alarm_rate_max']}; "
        f"median azimuth error ≤ {GATE['azimuth_error_deg_median_max']}° on every in-view "
        f"frame (in view: visible, at least {IN_VIEW_MIN_DEGREES}°). Standard metrics, ADR 0040.",
        "",
    ]
    for name, result in results.items():
        lines += [
            f"## {name}: {'PASS' if result['pass'] else 'FAIL'} (threshold {thresholds[name]:.3f})",
            "",
            "| Check | Value | Limit | |",
            "|---|---|---|---|",
            *[_row(check, value) for check, value in result["checks"].items()],
            "",
        ]
    lines += [
        "## Side by side",
        "",
        "| | Connectome | CNN |",
        "|---|---|---|",
    ]
    for key in (
        "detection_rate",
        "false_alarm_rate",
        "balanced_accuracy",
        "azimuth_error_deg_median",
        "elevation_error_deg_median",
        "angular_error_deg_median",
        "angular_error_deg_p90",
    ):
        values = [scores[name].get(key) for name in ("connectome", "cnn")]
        lines.append(
            f"| {key} | " + " | ".join("—" if v is None else f"{v:.3f}" for v in values) + " |"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(
        json.dumps({"results": results, "thresholds": thresholds}, indent=1) + "\n"
    )
    print(out)
    return 0 if results["connectome"]["pass"] else 1


def _clip_frames(folder: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(folder / "rgb.mkv"), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, 1280, 2480, 3)


def hold_test_command(args: argparse.Namespace) -> int:
    from fly_brain.cli.live import _live_session  # pyright: ignore[reportPrivateUsage]
    from fly_brain.live import BrainAgent

    session = _live_session(args, perception=True)
    report = cast(dict[str, Any], json.loads((args.run_dir / "report.json").read_text()))
    threshold = float(report["training"]["selected_presence_threshold"])
    agent = BrainAgent(session.model, session.parameters)
    results: list[dict[str, Any]] = []
    for dataset in args.datasets:
        for line in (Path(dataset) / "clips.jsonl").read_text().splitlines():
            if len(results) >= args.clips:
                break
            clip = cast(dict[str, Any], json.loads(line))
            if clip["split"] != "test" or clip["clip_type"] != "approach":
                continue
            folder = Path(dataset) / Path(str(clip["files"]["rgb"]["path"])).parent
            labels = [json.loads(x) for x in (folder / "frames.jsonl").read_text().splitlines()]
            last = labels[-1]["target"]
            if int(last["visible_pixels"]) < 400:  # the honey must be clearly in view
                continue
            frames = _clip_frames(folder)
            agent.reset()
            seen: list[float] = []
            for k in range(len(frames) + args.hold):
                i = min(k, len(frames) - 1)
                senses = dict(labels[i]["tick_labels"]["senses"])
                if k >= len(frames):
                    senses |= {"forward_speed": 0.0, "yaw_rate": 0.0}
                seen.append(
                    agent.step(session.encoder.encode(frames[i], senses)).presence_probability
                )
            held = np.asarray(seen[len(frames) :]) >= threshold
            results.append(
                {
                    "clip": clip["clip_id"],
                    "frames": len(frames),
                    "detected_in_clip": float(
                        np.mean(np.asarray(seen[: len(frames)]) >= threshold)
                    ),
                    "detected_while_held": float(held.mean()),
                }
            )
            print(json.dumps(results[-1]), flush=True)
    held_rate = float(np.mean([r["detected_while_held"] for r in results])) if results else 0.0
    out = {
        "threshold": threshold,
        "hold_ticks": args.hold,
        "clips": results,
        "detected_while_held": held_rate,
        "gate": HOLD_GATE,
        "pass": bool(results) and held_rate >= HOLD_GATE,
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("detected_while_held", "pass")}))
    return 0 if out["pass"] else 1
