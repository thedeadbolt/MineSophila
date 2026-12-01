# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""saliency (TP13, explainable AI): where the perception CNN and the connectome look.

On test approach clips that end with the honey in view, for the last in-view frame:
- the CNN's gradient saliency and Grad-CAM on its fly-eye image;
- the connectome's presence gradient over the clip, carried back through the input map to the
  ommatidia and drawn on the same raster.

The figure shows the eye image, the three maps and the honey's true direction. The report
gives, per map, the share of saliency within ``--near-deg`` of the honey (``on_target_share``),
per clip and on average. The CNN and the connectome are the frozen, trained models; nothing is
changed."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import load_panorama
from fly_brain.datasets.eye_image import fly_eye_grid
from fly_brain.tasks.perception_score import IN_VIEW_MIN_DEGREES, angles_deg
from fly_brain.tasks.saliency import (
    cnn_saliency,
    connectome_input_gradient,
    on_target_share,
    sites_from_ports,
)


def _near_mask(grid_shape: tuple[int, int], az_range: tuple[float, float],
               el_range: tuple[float, float], azimuth_left: float, elevation: float,
               near_deg: float) -> NDArray[np.bool_]:  # fmt: skip
    rows, columns = grid_shape
    az_step = (az_range[1] - az_range[0]) / columns
    el_step = (el_range[1] - el_range[0]) / rows
    az = az_range[1] - az_step * (np.arange(columns) + 0.5)
    el = el_range[1] - el_step * (np.arange(rows) + 0.5)
    a, e = np.meshgrid(np.radians(az), np.radians(el))
    centre = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)
    ar, er = np.radians(azimuth_left), np.radians(elevation)
    honey = np.array([np.cos(er) * np.cos(ar), np.cos(er) * np.sin(ar), np.sin(er)])
    angle = np.degrees(np.arccos(np.clip(centre @ honey, -1.0, 1.0)))
    return angle <= near_deg


def split_rows(clip_ids: Sequence[str], splits: Sequence[str], split: str) -> dict[str, int]:
    """Each clip of ``split`` and its row in that split's batch (cache order)."""
    selected = [str(c) for c, s in zip(clip_ids, splits, strict=True) if s == split]
    return {clip: row for row, clip in enumerate(selected)}


def _pick_clips(dataset: CachedClipDataset, count: int) -> list[tuple[int, int]]:
    """(clip index, last in-view frame within the clip) for test approach clips ending in
    view, spread evenly over the eligible clips."""
    eligible: list[tuple[int, int]] = []
    for i, (split, kind) in enumerate(zip(dataset.splits, dataset.clip_types, strict=True)):
        if split != "test" or kind != "approach":
            continue
        start, stop = int(dataset.offsets[i]), int(dataset.offsets[i + 1])
        view = np.asarray(dataset.visible[start:stop], bool) & (
            np.asarray(dataset.visible_degrees[start:stop], np.float64) >= IN_VIEW_MIN_DEGREES
        )
        if view.any():
            eligible.append((i, int(np.flatnonzero(view)[-1])))
    if len(eligible) <= count:
        return eligible
    picks = np.linspace(0, len(eligible) - 1, count).round().astype(int)
    return [eligible[k] for k in picks]


def saliency_command(args: argparse.Namespace) -> int:
    from fly_brain.cli.build import connectome_clip_batch
    from fly_brain.cli.connectome_clips import _trained_run  # pyright: ignore[reportPrivateUsage]
    from fly_brain.cli.inputs import sensor_layout
    from fly_brain.cli.live import load_perception_run

    eye_data = CachedClipDataset.load(args.eye_cache)
    images = load_panorama(args.eye_cache, eye_data)
    cnn, cnn_parameters = load_perception_run(args.cnn)
    run = _trained_run(
        argparse.Namespace(
            run_dir=args.connectome, layout_cache=args.layout_cache,
            connectome_root=args.connectome_root, cache=args.port_cache,
        )
    )  # fmt: skip
    if run.input_map is None:
        raise ValueError("the connectome run has no input map")
    ports = run.dataset
    # The inputs as in training: the eye ports, then self-motion and touch ports when the model
    # reads them (the full brain). Saliency is drawn from the eye ports only.
    test_batch = connectome_clip_batch(ports, "test", run.config, run.graph, run.components)
    port_row = split_rows(ports.clip_ids, ports.splits, "test")
    eye_port_width = int(ports.sensory_features.shape[1])
    rows, columns = images.shape[1:3]
    grid = fly_eye_grid(sensor_layout(args.layout_cache).directions, rows, columns)
    site_of_source = np.asarray(run.input_map.source_site_ids)
    layout_sites = np.asarray(sensor_layout(args.layout_cache).site_ids)
    layout_index = {int(s): k for k, s in enumerate(layout_sites)}
    channels = len(run.input_map.source_channel_names)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    panels: list[tuple[NDArray[Any], ...]] = []
    for clip_index, frame in _pick_clips(eye_data, args.clips):
        clip_id = eye_data.clip_ids[clip_index]
        if clip_id not in port_row:
            continue
        start = int(eye_data.offsets[clip_index])
        image = images[start + frame][None]
        gradient, cam = cnn_saliency(cnn_parameters, image)
        cnn_map = np.abs(gradient[0]).sum(axis=-1)
        values = np.asarray(test_batch.features[port_row[clip_id], : frame + 1], np.float32)
        port_gradient = connectome_input_gradient(run.model, run.parameters, values, frame)[
            :, :eye_port_width
        ]
        per_source = sites_from_ports(
            port_gradient, run.input_map.assignment_target_indices,
            run.input_map.assignment_source_indices, run.input_map.assignment_weights,
            channels=channels, source_width=run.input_map.source_width,
        )  # fmt: skip
        per_site = np.abs(per_source).sum(axis=(0, 2))  # over time and channels
        by_layout = np.zeros(layout_sites.size)
        for k, site in enumerate(site_of_source):
            if int(site) in layout_index:
                by_layout[layout_index[int(site)]] += per_site[k]
        connectome_map = np.where(grid.site >= 0, by_layout[np.maximum(grid.site, 0)], 0.0)
        azimuth, elevation = angles_deg(np.asarray(eye_data.direction[start + frame])[None])
        near = _near_mask(
            grid.site.shape, grid.azimuth_range, grid.elevation_range,
            -float(azimuth[0]), float(elevation[0]), args.near_deg,
        )  # fmt: skip
        records.append(
            {
                "clip": clip_id,
                "frame": frame,
                "honey_azimuth_deg": float(azimuth[0]),
                "honey_elevation_deg": float(elevation[0]),
                "visible_degrees": float(eye_data.visible_degrees[start + frame]),
                "distance_blocks": float(eye_data.distance[start + frame]),
                "cnn_presence": float(cnn.predict(cnn_parameters, image).seen_probability[0]),
                "on_target": {
                    "cnn_gradient": on_target_share(cnn_map, near),
                    "cnn_grad_cam": on_target_share(cam[0], near),
                    "connectome_gradient": on_target_share(connectome_map, near),
                },
                "near_share_of_image": float(near.mean()),
            }
        )
        panels.append((image[0], cnn_map, cam[0], connectome_map, near))
        print(json.dumps(records[-1]), flush=True)
    summary = {
        name: float(np.mean([r["on_target"][name] for r in records])) if records else None
        for name in ("cnn_gradient", "cnn_grad_cam", "connectome_gradient")
    }
    chance = float(np.mean([r["near_share_of_image"] for r in records])) if records else None
    (out / "saliency.json").write_text(
        json.dumps(
            {"near_deg": args.near_deg, "mean_on_target": summary,
             "chance_on_target": chance, "clips": records}, indent=1
        ) + "\n"
    )  # fmt: skip
    _figure(panels[: args.figure_rows], out / "saliency.png")
    lines = [
        "# Saliency (TP13, explainable AI)",
        "",
        f"Share of saliency within {args.near_deg}° of the honey, mean over {len(records)} test "
        f"approach clips (last in-view frame). Chance (the area within {args.near_deg}°): "
        f"{chance:.3f}."
        if chance is not None
        else "No clips.",
        "",
        "| Map | On target |",
        "|---|---|",
        *[f"| {k} | {v:.3f} |" for k, v in summary.items() if v is not None],
        "",
        "![saliency](saliency.png)",
    ]
    (out / "saliency.md").write_text("\n".join(lines) + "\n")
    print(out / "saliency.md")
    return 0


def _figure(panels: list[tuple[NDArray[Any], ...]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not panels:
        return
    titles = ("fly-eye image (R1-6, R7, R8)", "CNN gradient", "CNN Grad-CAM", "connectome gradient")
    figure, axes = plt.subplots(len(panels), 4, figsize=(14, 2.2 * len(panels)), squeeze=False)
    for row, (image, cnn_map, cam, connectome_map, near) in enumerate(panels):
        for col, data in enumerate((image, cnn_map, cam, connectome_map)):
            ax = axes[row][col]
            if col == 0:
                ax.imshow(data)
            else:
                ax.imshow(data / max(float(np.max(data)), 1e-12), cmap="inferno")
            ax.contour(near, levels=[0.5], colors="cyan", linewidths=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
