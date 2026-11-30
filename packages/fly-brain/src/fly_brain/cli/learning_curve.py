# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""learning-curve (endgame E2): per level, perception error against train scenes, the fit and
the stopping decision (``tasks.learning_curve``), from ``train-perception`` runs named
``<level>-n<scenes>-s<seed>``.

The stopping rule holds for two metrics: detection error (1 - detection rate) and balanced
error (1 - balanced accuracy), so false alarms count too (ruling, 2026-11-28, made before the
curve's results: the E5 gate bounds false alarms as well). A level stops only when both stop;
the scenes needed is the larger of the two."""

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.tasks.learning_curve import fit_power_law, stopping_decision

RUN_NAME = re.compile(r"^(?P<level>[a-z0-9]+)-n(?P<n>\d+)-s(?P<seed>\d+)$")
METRICS: dict[str, Callable[[dict[str, Any]], float]] = {
    "detection_error": lambda s: 1.0 - float(s["detection_rate"]),
    "balanced_error": lambda s: 1.0 - float(s["balanced_accuracy"]),
}


def _runs(folder: Path) -> dict[str, dict[int, list[dict[str, Any]]]]:
    rows: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for run in sorted(folder.iterdir()):
        match = RUN_NAME.match(run.name)
        report = run / "report.json"
        if match is None or not report.is_file():
            continue
        standard = cast(dict[str, Any], json.loads(report.read_text())["test"]["standard"])
        rows.setdefault(match["level"], {}).setdefault(int(match["n"]), []).append(standard)
    return rows


def _half_width(runs: list[dict[str, Any]]) -> float:
    widths = [
        (
            float(s["detection_rate_scene_interval"][1])
            - float(s["detection_rate_scene_interval"][0])
        )
        / 2
        for s in runs
        if s.get("detection_rate_scene_interval")
    ]
    return float(np.mean(widths)) if widths else 0.0


def _level(sizes: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    n = np.asarray(sorted(sizes), np.float64)
    half_width = _half_width(sizes[int(n[-1])])
    by_metric: dict[str, Any] = {}
    for name, value in METRICS.items():
        values = [[value(s) for s in sizes[int(k)]] for k in n]
        means = np.asarray([np.mean(v) for v in values], np.float64)
        by_metric[name] = {
            "mean": means.tolist(),
            "sd": [float(np.std(v)) for v in values],
            **stopping_decision(fit_power_law(n, means), float(n[-1]), half_width=half_width),
        }
    return {
        "sizes": [int(k) for k in n],
        "seeds": min(len(v) for v in sizes.values()),
        "test_half_width": half_width,
        "by_metric": by_metric,
        "decision": {
            "stop": all(d["stop"] for d in by_metric.values()),
            "scenes_needed": max(int(d["scenes_needed"]) for d in by_metric.values()),
        },
    }


def _table(sizes: dict[int, list[dict[str, Any]]]) -> list[str]:
    def stat(values: list[float], scale: float, unit: str) -> str:
        return f"{scale * np.mean(values):.1f} ± {scale * np.std(values):.1f}{unit}"

    lines = [
        "| Train scenes | Detection | False alarms | Balanced accuracy | Azimuth error (median) |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(sizes):
        runs = sizes[k]
        azimuth = [
            float(s["azimuth_error_deg_median"])
            for s in runs
            if s.get("azimuth_error_deg_median") is not None
        ]
        lines.append(
            f"| {k} | {stat([float(s['detection_rate']) for s in runs], 100, '%')} "
            f"| {stat([float(s['false_alarm_rate']) for s in runs], 100, '%')} "
            f"| {stat([float(s['balanced_accuracy']) for s in runs], 100, '%')} "
            f"| {stat(azimuth, 1, '°') if azimuth else '—'} |"
        )
    return lines


def learning_curve_command(args: argparse.Namespace) -> int:
    rows = _runs(Path(args.runs))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    result: dict[str, Any] = {}
    lines = [
        "# Learning curve (endgame E2)",
        "",
        "Standard metrics (ADR 0040) on each level's fixed test scenes; mean ± sd over seeds. "
        "Fit per metric: error(n) = a·n^(-b) + c. Stopping rule, for detection error and for "
        "balanced error: doubling the scenes gains less than max(1 point, the half-width of "
        "the test set's scene-bootstrapped detection interval).",
        "",
    ]
    for level, sizes in sorted(rows.items()):
        summary = _level(sizes)
        result[level] = summary
        decision = summary["decision"]
        verdict = (
            "enough"
            if decision["stop"]
            else f"more: about {decision['scenes_needed']} train scenes"
        )
        lines += [f"## {level}", "", *_table(sizes), ""]
        for name, d in summary["by_metric"].items():
            lines.append(
                f"- {name}: fit a={d['fit']['a']:.3f}, b={d['fit']['b']:.3f}, "
                f"floor={d['fit']['floor']:.3f}; doubling from {summary['sizes'][-1]} gains "
                f"{100 * d['gain_from_doubling']:.2f} points (threshold "
                f"{100 * d['threshold']:.2f}): {'stop' if d['stop'] else 'more'}."
            )
        lines += ["", f"**Decision: {verdict}.**", ""]
        n = np.asarray(summary["sizes"], np.float64)
        balanced = summary["by_metric"]["balanced_error"]
        means: NDArray[np.float64] = np.asarray(balanced["mean"], np.float64)
        drawn = axis.errorbar(n, means, yerr=balanced["sd"], marker="o", capsize=3, label=level)
        fit = fit_power_law(n, means)
        grid = np.geomspace(n[0], n[-1] * 4, 50)
        colour = drawn.lines[0].get_color()  # the fit in its level's colour
        axis.plot(grid, [fit.predict(float(g)) for g in grid], "--", color=colour, alpha=0.6)
    axis.set_xscale("log")
    axis.set_xlabel("train scenes")
    axis.set_ylabel("balanced error (1 - balanced accuracy)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(out / "learning-curve.png", dpi=110)
    plt.close(figure)
    lines.append("![curve](learning-curve.png)")
    (out / "learning-curve.md").write_text("\n".join(lines) + "\n")
    (out / "learning-curve.json").write_text(json.dumps(result, indent=1) + "\n")
    print(out / "learning-curve.md")
    return 0
