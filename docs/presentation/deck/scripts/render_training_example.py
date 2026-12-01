"""Render the training slide's worked example: one held-out frame, before and after training.

Loads the final Level 1 fly-eye CNN run and rebuilds the same network at its initial weights
(seed 0, the run's seed). For one held-out test frame with the honey in view it writes the
fly-eye input image and both networks' outputs and losses. It also writes four consecutive
frames of one clip, for the unrolled recurrent network.

Usage (from the repository root):
    dataset_dir=/mnt/fastvault/minesophila/derived/hybrid-l1-all-eye-image-fly
    uv run python docs/presentation/deck/scripts/render_training_example.py \\
        /mnt/fastvault/minesophila/runs/perception-benchmark/l1-eye-s0 \\
        "$dataset_dir/receptors-eye-image.fly-brain.npz" \\
        docs/presentation/deck/public/assets/training
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from fly_brain.cli.live import load_perception_run
from fly_brain.datasets.clips import CachedClipDataset, load_panorama


def save_image(frame: np.ndarray, path: Path, scale: int = 6) -> None:
    image = Image.fromarray(np.asarray(frame, np.uint8))
    image.resize((image.width * scale, image.height * scale), Image.NEAREST).save(path)


def outputs(model, parameters, image: np.ndarray) -> dict:
    out = model.predict(parameters, image[None])
    return {
        "seen_probability": float(out.seen_probability[0]),
        "bearing_deg": float(out.bearing_deg[0]),
        "elevation_deg": float(out.elevation_deg[0]),
        "direction": [float(v) for v in out.direction[0]],
    }


def main() -> None:
    run, cache, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    dataset = CachedClipDataset.load(cache)
    frames = load_panorama(cache, dataset)
    offsets = np.asarray(dataset.offsets, np.int64)
    visible = np.asarray(dataset.visible, bool)
    degrees = np.asarray(dataset.visible_degrees, float)
    distance = np.asarray(dataset.distance, float)
    direction = np.asarray(dataset.direction, float)

    # A held-out test frame: honey in view, ahead of the fly, 6 to 8 blocks away.
    test_clips = [i for i, split in enumerate(dataset.splits) if split == "test"]
    chosen = None
    for clip in test_clips:
        for row in range(int(offsets[clip]), int(offsets[clip + 1])):
            d = direction[row]
            bearing = np.degrees(np.arctan2(d[1], d[0]))
            if (
                visible[row]
                and degrees[row] >= 2.5
                and 6 <= distance[row] <= 8
                and abs(bearing) < 25
            ):
                chosen = (clip, row)
                break
        if chosen:
            break
    assert chosen, "no suitable test frame"
    clip, row = chosen

    model, trained = load_perception_run(run)
    initial = model.initialize(0)
    image = np.asarray(frames[row], np.uint8)
    save_image(image, out / "frame.png")

    truth = direction[row] / np.linalg.norm(direction[row])
    result = {
        "run": str(run),
        "cache": str(cache),
        "clip_index": int(clip),
        "row": int(row),
        "scene": str(dataset.scene_ids[clip]),
        "distance_blocks": float(distance[row]),
        "true_bearing_deg": float(np.degrees(np.arctan2(truth[1], truth[0]))),
        "true_elevation_deg": float(np.degrees(np.arcsin(truth[2]))),
    }
    for name, parameters in (("before", initial), ("after", trained)):
        o = outputs(model, parameters, image)
        p = min(max(o["seen_probability"], 1e-7), 1 - 1e-7)
        v = np.asarray(o["direction"]) / (np.linalg.norm(o["direction"]) + 1e-9)
        o["seen_loss"] = float(-np.log(p))  # binary cross-entropy with label 1 (honey visible)
        o["direction_loss"] = float(1 - v @ truth)
        result[name] = o

    # Four consecutive frames of the same clip, ending at the chosen frame, for the unrolled RNN.
    start = max(int(offsets[clip]), row - 3 * 4)
    for k, r in enumerate(range(start, start + 4 * 4, 4)):
        save_image(np.asarray(frames[r], np.uint8), out / f"clip-{k}.png", scale=3)
    (out / "example.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
