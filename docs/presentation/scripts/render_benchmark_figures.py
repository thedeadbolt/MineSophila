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


def offline_chart(data):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.5, 3.65))
    fig.subplots_adjust(left=0.085, right=0.979, top=0.765, bottom=0.22, wspace=0.12)
    model_styles = [(RGB, "o"), (EYE, "D"), (BRAIN, "s")]
    models = data["models"]
    bands = data["distanceBands"]
    legend_handles = []
    for axis, level in zip(axes, ("1", "3"), strict=True):
        results = data["levels"][level]
        axis.set_title(f"Level {level}", loc="left", fontsize=13, weight="bold", pad=10)
        axis.set_ylim(0, 110)
        axis.set_xlim(-0.18, 2.18)
        axis.set_yticks(range(0, 101, 25))
        labels = [
            f"{band}\nn={count:,}"
            for band, count in zip(bands, results["inViewByBand"], strict=True)
        ]
        axis.set_xticks(range(len(bands)), labels)
        percentage_axis(axis, "y")
        for model, (colour, marker), row in zip(models, model_styles, results["rows"], strict=True):
            assert model == row["model"]
            (line,) = axis.plot(
                range(len(bands)),
                row["byDistance"],
                label=model,
                color=colour,
                marker=marker,
                linewidth=1.8,
                markersize=6.4,
                markerfacecolor=BACKGROUND if model == "RGB CNN" else colour,
            )
            if level == "1":
                legend_handles.append(line)
    axes[0].set_ylabel("In-view frames detected")
    fig.supxlabel("Distance to honey (blocks)", y=0.04, fontsize=11, color=INK)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=3,
        labelcolor=INK,
        fontsize=11,
        frameon=False,
        handlelength=1.6,
    )
    return fig


def live_chart(data):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.5, 3.65))
    fig.subplots_adjust(left=0.225, right=0.982, top=0.87, bottom=0.19, wspace=0.11)
    styles = [(ORACLE, "o"), (EYE, "D"), (BRAIN, "s"), (GRU, "^")]
    for axis, level in zip(axes, ("1", "3"), strict=True):
        results = data["levels"][level]
        episodes = results["episodes"]
        axis.set_title(
            f"Level {level} · {episodes} scenes", loc="left", fontsize=12, weight="bold", pad=11
        )
        axis.set_xlim(0, 122)
        axis.set_ylim(3.55, -0.55)
        axis.set_xticks(range(0, 101, 25))
        axis.set_yticks(range(4), data["policies"])
        percentage_axis(axis, "x")
        for index, (row, (colour, marker)) in enumerate(zip(results["rows"], styles, strict=True)):
            reached = row["reached"]
            percentage = 100 * reached / episodes
            lower, upper = row["interval"]
            axis.hlines(index, lower, upper, color=colour, linewidth=2)
            axis.vlines([lower, upper], index - 0.09, index + 0.09, color=colour, linewidth=1)
            axis.plot(percentage, index, marker, color=colour, markersize=7)
            axis.annotate(
                f"{reached}/{episodes}",
                (upper, index),
                (6, 0),
                textcoords="offset points",
                va="center",
                color=colour,
                fontsize=10,
                weight="bold",
            )
    fig.supxlabel("Episodes that reached the honey", y=0.038, fontsize=11, color=INK)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="Also write vector PDFs to this directory.")
    args = parser.parse_args()
    if args.pdf_dir:
        args.pdf_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((DECK / "figure-data/benchmarks.json").read_text())
    for name, figure in [
        ("offline-detection-distance", offline_chart(data["offline"])),
        ("live-navigation-results", live_chart(data["live"])),
        ("floor-diagnosis", floor_chart(data["floors"])),
    ]:
        path = DECK / "public/assets" / f"{name}.svg"
        figure.savefig(path, metadata={"Date": None, "Title": name})
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        if args.pdf_dir:
            figure.savefig(args.pdf_dir / f"{name}.pdf", metadata={"Title": name})
        plt.close(figure)


if __name__ == "__main__":
    main()
