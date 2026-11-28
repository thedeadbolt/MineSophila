# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""learning-curve (endgame E2): per level, detection error against train scenes, the fit and
the stopping decision (``tasks.learning_curve``), from ``train-perception`` runs named
``<level>-n<scenes>-s<seed>``."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, cast

import numpy as np

from fly_brain.tasks.learning_curve import fit_power_law, stopping_decision

RUN_NAME = re.compile(r"^(?P<level>[a-z0-9]+)-n(?P<n>\d+)-s(?P<seed>\d+)$")


def learning_curve_command(args: argparse.Namespace) -> int:
    rows: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for run in sorted(Path(args.runs).iterdir()):
        match = RUN_NAME.match(run.name)
        report = run / "report.json"
        if match is None or not report.is_file():
            continue
        standard = cast(dict[str, Any], json.loads(report.read_text())["test"]["standard"])
        level, n = match["level"], int(match["n"])
        rows.setdefault(level, {}).setdefault(n, []).append(standard)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}
    lines = [
        "# Learning curve (endgame E2)",
        "",
        "Standard metrics (ADR 0040) on each level's fixed test scenes; mean ± sd over seeds. "
        "Detection error = 1 - detection rate. Fit: error(n) = a·n^(-b) + c. Stopping rule: "
        "doubling the scenes gains less than max(1 point, the test interval's half-width).",
        "",
    ]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for level, sizes in sorted(rows.items()):
        n = np.asarray(sorted(sizes), np.float64)
        error = np.asarray(
            [[1.0 - float(s["detection_rate"]) for s in sizes[int(k)]] for k in n], dtype=object
        )
        means = np.asarray([np.mean(e) for e in error], np.float64)
        sds = np.asarray([np.std(e) for e in error], np.float64)
        largest = sizes[int(n[-1])]
        widths = [
            (
                float(s["detection_rate_scene_interval"][1])
                - float(s["detection_rate_scene_interval"][0])
            )
            / 2
            for s in largest
            if s.get("detection_rate_scene_interval")
        ]
        half_width = float(np.mean(widths)) if widths else 0.0
        decision = stopping_decision(fit_power_law(n, means), float(n[-1]), half_width=half_width)
        seeds = min(len(v) for v in sizes.values())
        result[level] = {
            "sizes": [int(k) for k in n],
            "seeds": seeds,
            "detection_error_mean": means.tolist(),
            "detection_error_sd": sds.tolist(),
            "test_half_width": half_width,
            "decision": decision,
        }
        lines += [
            f"## {level}",
            "",
            "| Train scenes | Detection | False alarms | Azimuth error (median) |",
            "|---|---|---|---|",
        ]
        for k in n:
            runs = sizes[int(k)]
            det = [float(s["detection_rate"]) for s in runs]
            fa = [float(s["false_alarm_rate"]) for s in runs]
            az = [
                float(s["azimuth_error_deg_median"])
                for s in runs
                if s.get("azimuth_error_deg_median") is not None
            ]
            lines.append(
                f"| {int(k)} | {100 * np.mean(det):.1f} ± {100 * np.std(det):.1f}% "
                f"| {100 * np.mean(fa):.1f} ± {100 * np.std(fa):.1f}% "
                f"| {np.mean(az):.1f} ± {np.std(az):.1f}° |"
            )
        verdict = (
            "enough"
            if decision["stop"]
            else f"more: about {decision['scenes_needed']} train scenes"
        )
        lines += [
            "",
            f"Fit a={decision['fit']['a']:.3f}, b={decision['fit']['b']:.3f}, "
            f"floor={decision['fit']['floor']:.3f}. Doubling from {int(n[-1])} gains "
            f"{100 * decision['gain_from_doubling']:.2f} points (threshold "
            f"{100 * decision['threshold']:.2f}). **Decision: {verdict}.**",
            "",
        ]
        axis.errorbar(n, means, yerr=sds, marker="o", capsize=3, label=level)
        grid = np.geomspace(n[0], n[-1] * 4, 50)
        fit = fit_power_law(n, means)
        axis.plot(grid, [fit.predict(float(g)) for g in grid], "--", alpha=0.6)
    axis.set_xscale("log")
    axis.set_xlabel("train scenes")
    axis.set_ylabel("detection error (1 - detection rate)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(out / "learning-curve.png", dpi=110)  # pyright: ignore[reportUnknownMemberType]
    plt.close(figure)
    lines.append("![curve](learning-curve.png)")
    (out / "learning-curve.md").write_text("\n".join(lines) + "\n")
    (out / "learning-curve.json").write_text(json.dumps(result, indent=1) + "\n")
    print(out / "learning-curve.md")
    return 0
