#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["matplotlib"]
# ///
"""Render the reported offline, live, and floor-diagnosis figures for Slidev."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

DECK = Path(__file__).resolve().parents[1] / "deck"
INK = "#dce3d8"
BACKGROUND = "#111612"
RGB = "#a3d9f2"
EYE = "#ffc769"
BRAIN = "#d3b7ff"
ORACLE = "#91c9eb"
GRU = "#a7d6ba"
BLIND = "#8f9a91"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
    }
)


def percentage_axis(axis, direction):
    """Use a common percentage scale across the panels."""
    scaler = axis.yaxis if direction == "y" else axis.xaxis
    scaler.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.grid(axis=direction, color="#344139", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=6, labelsize=10)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#63736a")
    for side in ("right", "top"):
        axis.spines[side].set_visible(False)


def offline_chart(data, direction):
    """Left: detection against false alarms (the gap is what the model really sees).
    Right: 3D direction skill against the blind "always ahead" guess."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9.5, 3.65), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.17, wspace=0.28)
    levels = sorted(data["levels"], key=int)
    colours = {"RGB CNN": RGB, "Fly-eye CNN": EYE, "MaleCNS": BRAIN}
    offsets = {"RGB CNN": -0.22, "Fly-eye CNN": 0.0, "MaleCNS": 0.22}
    for x, level in enumerate(levels):
        for row in data["levels"][level]["rows"]:
            colour, at = colours[row["model"]], x + offsets[row["model"]]
            left.vlines(
                at, row["falseAlarms"], row["detection"], color=colour, linewidth=5, alpha=0.45
            )
            left.plot(at, row["detection"], "o", color=colour, markersize=7)
            left.plot(
                at,
                row["falseAlarms"],
                "o",
                markerfacecolor=BACKGROUND,
                markeredgecolor=colour,
                markeredgewidth=1.6,
                markersize=7,
            )
            if row["detection"] - row["falseAlarms"] < 3:
                left.annotate(
                    "no gap",
                    (at, row["detection"]),
                    (0, 11),
                    textcoords="offset points",
                    ha="center",
                    color=colour,
                    fontsize=9,
                    weight="bold",
                )
    left.set_xticks(range(len(levels)), [f"Level {lv}" for lv in levels])
    left.set_xlim(-0.5, len(levels) - 0.5)
    left.set_ylim(-3, 104)
    percentage_axis(left, "y")
    left.set_title(
        "Detection ●  vs  false alarms ○", loc="left", fontsize=12, weight="bold", pad=14
    )
    for x, level in enumerate(levels):
        rows = direction[level]["rows"]
        for row in rows:
            right.plot(
                x + offsets[row["model"]] * 0.6,
                row["skill"],
                "o",
                color=colours[row["model"]],
                markersize=7,
            )
    for model, colour in colours.items():
        skills = [
            next(r["skill"] for r in direction[lv]["rows"] if r["model"] == model) for lv in levels
        ]
        right.plot(
            [x + offsets[model] * 0.6 for x in range(len(levels))],
            skills,
            color=colour,
            linewidth=1.4,
            alpha=0.8,
        )
        right.annotate(
            model,
            (len(levels) - 1 + offsets[model] * 0.6, skills[-1]),
            (8, 0),
            textcoords="offset points",
            va="center",
            color=colour,
            fontsize=9.5,
            weight="bold",
        )
    right.axhline(0, color=BLIND, linewidth=1.2, linestyle=(0, (4, 3)))
    right.annotate(
        "blind guess",
        (len(levels) - 1, 0),
        (8, -11),
        textcoords="offset points",
        color=BLIND,
        fontsize=9,
    )
    right.set_xticks(range(len(levels)), [f"L{lv}" for lv in levels])
    right.set_xlim(-0.4, len(levels) + 0.35)
    right.set_ylim(-0.25, 1.05)
    right.grid(axis="y", color="#344139", linewidth=0.65)
    right.set_axisbelow(True)
    right.tick_params(length=0, pad=6, labelsize=10)
    for side in ("left", "bottom"):
        right.spines[side].set_color("#63736a")
    for side in ("right", "top"):
        right.spines[side].set_visible(False)
    right.set_title("3D direction skill vs blind", loc="left", fontsize=12, weight="bold", pad=14)
    return fig


def live_chart(data):
    """Reach rate by level, one line per policy, between the oracle ceiling and the blind floor."""
    fig, axis = plt.subplots(figsize=(9.5, 3.65))
    fig.subplots_adjust(left=0.075, right=0.80, top=0.93, bottom=0.2)
    levels = sorted(data["levels"], key=int)
    styles = [(ORACLE, "o"), (EYE, "D"), (BRAIN, "s"), (GRU, "^"), (BLIND, "v")]
    offsets = [-0.12, -0.06, 0.0, 0.06, 0.12]
    xs = range(len(levels))
    ends: list[tuple[float, float, str, str]] = []
    for p, (policy, (colour, marker)) in enumerate(zip(data["policies"], styles, strict=True)):
        points, lows, highs = [], [], []
        for level in levels:
            results = data["levels"][level]
            row = results["rows"][p]
            points.append(100 * row["reached"] / results["episodes"])
            lows.append(row["interval"][0])
            highs.append(row["interval"][1])
        positions = [x + offsets[p] for x in xs]
        dashed = policy.startswith("Blind")
        axis.plot(
            positions, points, color=colour, linewidth=1.6, linestyle=(0, (4, 3)) if dashed else "-"
        )
        axis.vlines(positions, lows, highs, color=colour, linewidth=1.1, alpha=0.75)
        axis.plot(positions, points, marker, color=colour, markersize=6.5)
        ends.append((points[-1], positions[-1], policy, colour))
    # Labels at the right edge, nudged apart so none overlap, with a thin leader to each point.
    placed: list[float] = []
    for y, x, policy, colour in sorted(ends, reverse=True):
        label_y = min([y, *[p - 8.5 for p in placed]]) if placed else y
        placed.append(label_y)
        axis.annotate(
            policy,
            (x, y),
            (len(levels) - 0.62, label_y),
            textcoords="data",
            va="center",
            color=colour,
            fontsize=10.5,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.7, "alpha": 0.6},
        )
    axis.set_xlim(-0.35, len(levels) - 0.6)
    axis.set_ylim(-3, 104)
    axis.set_xticks(
        list(xs), [f"Level {lv}\n{data['levels'][lv]['episodes']} scenes" for lv in levels]
    )
    percentage_axis(axis, "y")
    axis.set_ylabel("Episodes that reached the honey", fontsize=11)
    return fig


def floor_chart(rows):
    fig, axis = plt.subplots(figsize=(8, 3.65))
    fig.subplots_adjust(left=0.13, right=0.973, top=0.815, bottom=0.24)
    axis.set_ylim(0, 112)
    axis.set_xlim(-0.5, len(rows) - 0.5)
    axis.set_yticks(range(0, 101, 25))
    percentage_axis(axis, "y")
    for index, row in enumerate(rows):
        for offset, key, colour, label in [
            (-0.17, "detection", BRAIN, "Detection · honey in view"),
            (0.17, "falseAlarms", EYE, "False alarms · honey out of view"),
        ]:
            value = row[key]
            if value is None:
                axis.text(index + offset, 2, "—", color=colour, ha="center", va="bottom")
                continue
            axis.bar(
                index + offset, value, width=0.29, color=colour, label=label if index == 0 else None
            )
            if value == 0:
                axis.plot(index + offset, 0, "_", color=colour, markersize=11, clip_on=False)
        axis.plot(
            index,
            -0.235,
            marker="s",
            markersize=9,
            clip_on=False,
            transform=axis.get_xaxis_transform(),
            color=[value / 255 for value in row["centroid"]],
            markeredgecolor="#a4aca5",
        )
    axis.set_xticks(range(len(rows)), [f"{row['name']}\nn={row['inView']}" for row in rows])
    axis.set_ylabel("Ticks called ‘honey’")  # noqa: RUF001 (typographic quotes on purpose)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        fontsize=10.4,
        labelcolor=INK,
        frameon=False,
    )
    return fig


def floor_shortcut_chart(by_level):
    """MaleCNS, per floor colour cluster (dark to bright): ticks called 'honey' with honey in view
    and without. Lines that sit together mean the floor, not the honey, sets the answer."""
    levels = sorted(by_level, key=int)
    fig, axes = plt.subplots(1, len(levels), sharey=True, figsize=(9.5, 3.4))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.8, bottom=0.2, wspace=0.12)
    for axis, level in zip(axes, levels, strict=True):
        rows = [r for r in by_level[level]["connectome"] if r["detection"] is not None]
        xs = list(range(len(rows)))
        axis.plot(
            xs,
            [r["detection"] for r in rows],
            "-o",
            color=BRAIN,
            markersize=5,
            linewidth=1.8,
            label="honey in view",
        )
        alarms = [
            (x, r["falseAlarms"])
            for x, r in zip(xs, rows, strict=True)
            if r["falseAlarms"] is not None
        ]
        axis.plot(
            [a for a, _ in alarms],
            [b for _, b in alarms],
            "--o",
            color=EYE,
            markersize=5,
            linewidth=1.5,
            markerfacecolor=BACKGROUND,
            label="honey out of view",
        )
        for x, r in zip(xs, rows, strict=True):
            axis.plot(
                x,
                -0.12,
                marker="s",
                markersize=8,
                clip_on=False,
                transform=axis.get_xaxis_transform(),
                color=[v / 255 for v in r["centroid"]],
                markeredgecolor="#a4aca5",
            )
        axis.set_xticks([])
        axis.set_xlim(-0.5, len(rows) - 0.5)
        axis.set_ylim(-3, 104)
        percentage_axis(axis, "y")
        axis.set_title(f"Level {level}", loc="left", fontsize=11.5, weight="bold", pad=8)
    axes[0].set_ylabel("Ticks MaleCNS vision calls ‘honey’", fontsize=10)  # noqa: RUF001
    fig.supxlabel(
        "Floor colour clusters, darkest → brightest", y=0.015, fontsize=10, color="#b7c3b4"
    )
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(2.2, 1.12),
        ncol=2,
        fontsize=10,
        labelcolor=INK,
        frameon=False,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="Also write vector PDFs to this directory.")
    args = parser.parse_args()
    if args.pdf_dir:
        args.pdf_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((DECK / "figure-data/benchmarks.json").read_text())
    for name, figure in [
        ("offline-detection-distance", offline_chart(data["offline"], data["direction3d"])),
        ("live-navigation-results", live_chart(data["live"])),
        ("floor-diagnosis", floor_chart(data["floors"])),
        ("floor-shortcut", floor_shortcut_chart(data["floorsByLevel"])),
    ]:
        path = DECK / "public/assets" / f"{name}.svg"
        figure.savefig(path, metadata={"Date": None, "Title": name})
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        if args.pdf_dir:
            figure.savefig(args.pdf_dir / f"{name}.pdf", metadata={"Title": name})
        plt.close(figure)


if __name__ == "__main__":
    main()
