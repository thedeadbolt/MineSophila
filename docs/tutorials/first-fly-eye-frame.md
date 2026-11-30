# Tutorial: see a scene through the fly's eye

In this tutorial you set up the repository, run its checks, and turn a picture into what the
fly's compound eye receives: 1,726 ommatidia, each with three photoreceptor signals (R1_6, R7,
R8). This is the first step of every experiment in the project. It needs neither Minecraft
nor the project's data drive, and takes a few minutes.

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/) (or run each
`just` recipe's command from the [justfile](../../justfile)).

## 1. Set up and check

From the repository root:

```sh
just setup            # install the Python workspace
just test fly-vision  # the eye model's tests
```

The tests end with a line such as `... passed`. If they fail, stop here: the rest depends on
the eye model.

## 2. Draw a scene

The game's panoramic capture is a 310 × 160 equirectangular image: 360° around, 180° from
straight down to straight up. Make one by hand: sky, grass, and an orange "honey" block just
ahead and below the horizon, with a mask that marks the honey. Save this as `make_scene.py` in
an empty folder outside the repository:

```python
"""Draw a 310 x 160 panorama: sky, grass and one honey-coloured block, plus its mask."""

import numpy as np
from PIL import Image

height, width = 160, 310
image = np.zeros((height, width, 3), dtype=np.uint8)
image[: height // 2] = (135, 180, 235)  # sky
image[height // 2 :] = (90, 150, 60)  # grass
mask = np.zeros((height, width), dtype=np.uint8)
mask[70:95, 140:170] = 255  # the honey block
image[mask > 0] = (235, 160, 30)
Image.fromarray(image).save("panorama.png")
Image.fromarray(mask).save("mask.png")
```

Run it in that folder with the repository's environment (replace the path):

```sh
uv run --project /path/to/MineSophila python make_scene.py
```

You now have `panorama.png` and `mask.png`.

## 3. Look through the eye

```sh
uv run --project /path/to/MineSophila fly-vision convert \
    --image panorama.png --mask mask.png \
    --scene-id tutorial --frame-id frame-0001 --out out/ --plot
```

`out/` now holds:

- `frame-0001.fly.npz`: the eye's signals, `activations` of shape 1,726 × 3;
- `frame-0001.labels.npz`: `honey_coverage`, how much of each ommatidium sees honey;
- `frame-0001.R1_6.png`, `.R7.png`, `.R8.png`: one plot per receptor type.

Open `frame-0001.R8.png`. Each hexagon is one ommatidium, the left and right eyes side by side.
The sky is bright, the grass dark, and the honey block is a small patch near 0° azimuth, seen
by both eyes where their fields overlap. That patch, about a hundred of the 1,726
ommatidia, is all the fly gets to find the honey with.

## 4. Count what the fly sees

```sh
uv run --project /path/to/MineSophila python -c "
import numpy as np
frame = np.load('out/frame-0001.fly.npz')
labels = np.load('out/frame-0001.labels.npz')
print(frame['activations'].shape)
print(int((labels['honey_coverage'] > 0).sum()), 'ommatidia see some honey')
"
```

It prints `(1726, 3)` and `110 ommatidia see some honey`.

## What you did

You made the input the perception models in this project see. In the experiments, the
pictures come from Minecraft instead ([honey-factory](../../packages/honey-factory/README.md)),
fly-brain samples every frame of every clip this way, and two perceptions (a CNN and the
connectome's visual system) learn to say from these 1,726 × 3 values whether honey is in view
and where.

## Next

- Generate a real dataset in the game: the
  [honey-factory operator guide](../../packages/honey-factory/docs/operating.md).
- How the eye works and why: [the *Drosophila* visual system](../science/fly-vision.md) and
  [ADR 0019](../adr/0019-fly-vision-v0-eye-model.md).
- Every `fly-vision convert` option: the [fly-vision README](../../packages/fly-vision/README.md).
