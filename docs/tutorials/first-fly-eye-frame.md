# See a scene through the fly's eye

Draw a simple panorama, then see how the eye turns its pixels into signals for the
perception models. You need Python 3.13 or later and [uv](https://docs.astral.sh/uv/).
You can do this exercise without Minecraft or the experiment datasets.

## Draw a panorama

From the repository root, save its path and create a temporary working directory.
The first `uv run` installs the eye package and its dependencies in the repository's
Python environment.

```sh
repo="$PWD"
demo="$(mktemp -d)"
cd "$demo"
```

Save the following as `make_scene.py` in that directory. The image has 310 columns
and 160 rows, representing a field of view of 310° by 160°. The game projection
spans from 70° below the horizon to 90° above it, so the horizon is at row 90.
The mask marks the orange block just below it.

```python
import numpy as np
from PIL import Image

height, width = 160, 310
image = np.zeros((height, width, 3), dtype=np.uint8)
image[:90] = (135, 180, 235)
image[90:] = (90, 150, 60)

mask = np.zeros((height, width), dtype=np.uint8)
mask[94:109, 140:170] = 255
image[mask > 0] = (235, 160, 30)

Image.fromarray(image).save("panorama.png")
Image.fromarray(mask).save("mask.png")
```

```sh
uv run --locked --project "$repo" --package fly-vision python make_scene.py
```

## Convert the image

```sh
uv run --locked --project "$repo" --package fly-vision fly-vision convert \
    --image panorama.png --mask mask.png \
    --scene-id tutorial --frame-id frame-0001 --out out/ --plot
```

Open `out/frame-0001.R8.png`. Each hexagon is one facet of the compound eye, with
the two eyes plotted side by side. Look near the centre of each eye plot for the
patch where the block is visible to both eyes. The three plots show the R1–6, R7
and R8 receptor responses separately.

## Check the signals

`out/frame-0001.fly.npz` holds the receptor responses. The separate
`out/frame-0001.labels.npz` holds the weighted coverage of the marked block
for each facet. Count the facets that sampled any of the marked area.

```sh
uv run --locked --project "$repo" --package fly-vision python - <<'PY'
import numpy as np

with np.load("out/frame-0001.fly.npz") as frame:
    print(frame["activations"].shape)
with np.load("out/frame-0001.labels.npz") as labels:
    print(int(np.count_nonzero(labels["honey_coverage"] > 0)), "facets sampled the block")
PY
```

The first line prints `(1726, 3)`, one row per facet and one column per receptor
channel. With this image, the second line prints `74 facets sampled the block`. The
perception models receive the receptor responses. The mask gives you a reference
for interpreting the output.

See the [code walkthrough](../explanation/code-walkthrough.md) to follow these signals
into the two models. The [fly-vision usage guide](../../packages/fly-vision/README.md#usage)
also shows how to convert a normal perspective photograph.
