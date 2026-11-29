# Presentation figure scripts

These scripts generate the presentation's actual MaleCNS cells, measured pathway
chains, neuropil context and combined circuit overview. They declare their Python
dependencies inline and can be run with `uv run` from the repository root.

## Regenerate

Choose a cache outside the repository. `/tmp/minesophila-malecns` matches the
current laptop session; a directory under `~/.cache/` can retain sources longer.

```sh
uv run docs/presentation/scripts/download_connectome_sources.py \
  --cache /tmp/minesophila-malecns

uv run docs/presentation/scripts/render_connectome_context.py \
  --cache /tmp/minesophila-malecns/surfaces

uv run docs/presentation/scripts/render_connectome_pathways.py \
  --data /tmp/minesophila-malecns \
  --batches /tmp/minesophila-malecns/batches \
  --schema /tmp/minesophila-malecns/schema.arrow \
  --cache /tmp/minesophila-malecns/skeletons \
  --visual-side paired \
  --decision-pairing paired

uv run docs/presentation/scripts/render_connectome_overview.py \
  --data /tmp/minesophila-malecns \
  --skeletons /tmp/minesophila-malecns/skeletons
```

`render_connectome_context.py --skeletons <SWC cache>` can also redraw existing
pathway anatomy after changing the backdrop. The overview is regenerated separately.
Use `npm run build` in `docs/presentation/deck` to validate the deck afterwards.

## What the figures mean

- Both eyes and both optic lobes remain in the model. `--visual-side` changes only
  the three visual example chains. Its default is `paired`: choose an actual R chain, then a measured L chain
  through the same cell-type sequence. `R` or `L` shows only that side; `both`
  allows one unrestricted chain. It never mirrors anatomy. Colours identify circuit stages and repeat on both sides; R/L are labels only.
- Left/right is the fly's anatomical side. In this frontal EM x-z projection,
  **R is on the image's left** and L on its right, verified against the ME(L/R)
  neuropil meshes. The panels display R/L orientation labels.
- A neuron's side comes from `somaSide`, falling back to `rootSide`, matching the
  project's loader. It identifies the cell's annotation, not the extent of its
  arbor. Bilateral and crossing paths can contain cells with different side labels.
- In visual paired mode, every stage of each lane is constrained to that lane’s annotated
  side, so the same cell types can be compared on both sides. These are independently
  selected cells, not matched retinotopic columns or an asymmetry measurement. Decision
  examples retain measured connections across side annotations. Decision pairing
  matches the same cell-type sequence with the opposite soma/root-side sequence;
  crossing routes stay crossed. `--decision-pairing single` keeps one example.
  Node labels and
  provenance include each cell's side; no edge is invented to keep a row on one side.
- The virtual eyes have separate retinotopic maps. The encoder mirrors its eye
  geometry and the column alignment couples orientations by mirror symmetry. These
  are modelling approximations, not proof that the two reconstructed circuits are
  identical. The released cell IDs, counts and wiring remain distinct.
- Pathways maximize the product of measured synapse counts along the specified
  cell-group sequence. They illustrate connectivity, not trained causal routes or
  performance. The source includes all edges with at least five synapses.
- Release labels follow the actual configuration's cell-type memberships, including
  overlaps. Receptors clamp state and use graded release. The shown action config
  adds smooth thresholds; hard threshold-and-reset spiking is implemented but off.
- The overview combines selections across the perception and earlier action configs.
  Every selected cell with a soma coordinate contributes a dot. Representative
  real skeletons cover every component; not every selected cable is drawn.

## Outputs and provenance

Finished PNG/SVG figures and evidence JSON go to `deck/public/assets`. The small
build-time overview summary goes to `deck/figure-data`, which is tracked source;
it must not be put in a directory named `data`, which the repository ignores.
The JSON records contain body IDs, actual edge counts, source hashes, component
membership, release modes and figure coverage. Keep those alongside the figures.

Raw annotations, Arrow batches, meshes and SWCs stay in the chosen cache. The
source is the [official MaleCNS release](https://male-cns.janelia.org/download/),
licensed CC BY 4.0 (FlyEM and collaborators).


## Fly Eye capability figures

```sh
uv run docs/presentation/scripts/render_eye_capabilities.py \
  --cache /tmp/minesophila-eye-sampling
```

The script uses the local `fly-vision` package through its inline uv source. It
processes two committed 2,480 × 1,280 Minecraft panoramas and 640 × 400 perspective
views reprojected from them in linear light. Perspective uses a 100° horizontal
field of view. Each camera format has one FlyEye instance and the script asserts
that the same SamplingMatrix object processes both captures. These captures come
from different scenes; they are not presented as consecutive video frames.

Generated `eye-cap-*` inputs and channel plots go into `deck/public/assets`.
`deck/figure-data/eye-capabilities.json` records source hashes, projections, matrix
keys and shapes, actual nonzero counts, binned CSR structure, activation hashes,
encoder/configuration/spectral provenance and valid receptor counts. The plots use
one fixed scale per channel across all four camera/frame combinations. Grey
outlines mark invalid directions. Matrices remain in the cache outside Git.

Slide 14 offers camera switching first and geometry reuse on its first click,
then the local architecture and the system overview. The browser displays actual
precomputed encoder results; it does not run a replacement encoder.


## Process capability layers

```sh
uv run docs/presentation/scripts/render_process_capabilities.py \
  --data /tmp/minesophila-malecns \
  --skeletons /tmp/minesophila-malecns-skeletons \
  --batches /tmp/minesophila-malecns-batches
```

This reuses the committed component selection and existing MaleCNS figure sources.
It produces a registered brain-context image and six transparent anatomy layers,
retaining original circuit-family colours. Layers use actual soma positions and
representative reconstructed skeletons. Shared cells can appear in multiple layers.

`process-capabilities.json` evaluates all 63 nonempty family unions. Node counts
use unique reconstructed IDs; edge counts use the complete measured connection
prefix at >=5 synapses with both ends selected, including cross-component links.
It records annotation, selection, skeleton and Arrow batch hashes. Template receptors
are outside these anatomical counters. The six-family union is 77,164 reconstructed
neurons and 1,252,994 retained directed edges. The vision group is 75,231 neurons
and 1,156,930 edges; this is a library selection, not a final trained-model total.

Slide 23 provides assembly, model configuration and JAX/GPU execution views before
the local architecture and system overview. Configuration controls illustrate
implemented APIs; the GPU view is an architecture illustration, not browser CUDA
execution or a speed benchmark.
