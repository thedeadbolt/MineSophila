# Command reference

Every command of the three Python command-line tools, with its one-line purpose. Run any
command with `uv run <tool> <command> --help` for its arguments; that help is the authority,
this page only lists. Development commands (`just …`) are in the [justfile](../../justfile) and
[contributing](../../CONTRIBUTING.md); the in-game `/honeyfactory` commands are in the
[operator guide](../../packages/honey-factory/docs/operating.md).

Listed from the parsers on 2026-11-30. Descriptions in *italics* are this page's, for commands
whose parser has no help text.

## `fly-vision`

| Command | Purpose |
|---|---|
| `convert` | Convert an image (and optional honey mask) into fly-space files: per-ommatidium activations, honey labels, optional plots. [Tutorial](../tutorials/first-fly-eye-frame.md) |

## `honey-factory-tools`

| Command | Purpose |
|---|---|
| `validate` | Validate records against the JSON Schemas |
| `validate-dataset` | Validate a dataset directory and its images |
| `inspect` | Browse a dataset in a local web page |
| `select` | Print a reproducible selection of samples |
| `reviews` | Summarize the sidecar reviews of a dataset |
| `acceptance-report` | Report on an acceptance folder of runs and datasets |
| `merge-slices` | Merge the slices of one dataset into the dataset a single run writes |
| `clip-report` | Report the metrics of clip datasets (M12-2 pilot) |
| `generate` | Generate a dataset on several game instances and merge their slices |
| `control-demo` | Drive the player through a running control server and log every step |

## `fly-brain`

Grouped by the stage of the project that uses them. The [config map](../../packages/fly-brain/configs/README.md)
links each command to its configs and results.

### Final experiment (endgame)

| Command | Purpose |
|---|---|
| `prepare-receptor-clips` | Cache raw receptor values (and downscaled panoramas) per clip frame, no frontend |
| `derive-eye-image` | A raw-receptor cache whose panorama is the fly-eye image |
| `derive-port-clips` | Compute a receptor config's port-value cache from a raw-receptor cache |
| `derive-eye-subtypes` | The eye's pale/yellow map from the connectome's reconstructed R7 and R8 (E1c) |
| `merge-clip-caches` | Concatenate clip caches built for the same brain inputs |
| `calibrate-dynamics` | Per-type input scales bringing each cell type's activity to a target (ADR 0037) |
| `train-perception` | Navigation A: the perception CNN on a fly-eye image cache |
| `learning-curve` | Endgame E2: scenes needed per level from `train-perception` runs |
| `train-connectome-clips` | Train a connectome on clips with state carried over frames |
| `perception-gate` | Endgame E5: the offline gate, connectome against CNN |
| `hold-test` | Endgame E5: hold test clips' last frame live; detection must hold |
| `saliency` | TP13: gradient saliency and Grad-CAM of the CNN, the connectome's gradient |
| `run-live` | Drive Honey Factory with a trained brain through the control protocol |
| `diagnose-perception` | Why the fly does not see the honey, for one live run |
| `replay-clip` | Replay a recorded clip through the live encoder and agent; compare with offline |
| `trace-live` | Replay a live run's recorded inputs into per-episode brain traces for the viewer |
| `summarize-seeds` | An arm's test imitation scores over three or more seeds |
| `list-runs` | Compare the run folders under a directory |

### Connectome analysis and probes

| Command | Purpose |
|---|---|
| `probe-stage-signal` | How much of the honey's signal reaches each component (visible against absent) |
| `probe-clip-features` | Decode presence and bearing from each feature group with the same framewise MLP |
| `probe-turn-bias` | A trained brain's turn for left-right symmetric stimuli |
| `probe-state-memory` | How long a trained brain's state carries history, to choose the truncation length |
| `knockout-actions` | Silence chosen cell types in a trained model and score localisation and actions |
| `trace-clip` | Write per-frame activity, decoded outputs and circuit flow for one clip |
| `trace-circuits` | Resolve the collision, descending and touch pathways (ADR 0034) from MaleCNS |
| `probe-compass` | Measure compass activity, eigenmodes and EPG bump tracking of a clip checkpoint |
| `probe-goal-store` | Measure whether the fan-shaped-body goal store writes, holds and causes memory |

### Earlier stages: temporal models, memory and actions

| Command | Purpose |
|---|---|
| `prepare-connectome-clips` | *Run a clip dataset through the eye and a connectome frontend into a feature cache* |
| `prepare-port-clips` | Cache each clip frame's connectome input port values |
| `prepare-label-clips` | Cache clip labels and senses only (no video, no eye): compass fits, senses-only |
| `combine-clip-features` | *Combine feature groups from several clip caches into one cache* |
| `train-recurrent` | *Temporal localisation with a recurrent model on a clip cache* |
| `train-recurrent-actions` | *Action imitation with a recurrent model on a clip cache* |
| `train-cnn-gru-actions` | *Action imitation with a CNN + GRU on a clip image cache* |
| `fit-compass-integrator` | Fit the compass as an angular integrator on recorded yaw (ADR 0028) |
| `fit-goal-memory` | Fit the fan-shaped-body goal memory in stages (ADR 0030) |
| `drive-student` | Generate a student clip dataset (ADR 0033) with the trained brain driving |

### Earlier stages: static localisation baselines

| Command | Purpose |
|---|---|
| `prepare-stills` | *Sample still datasets through the fly eye into a feature cache* |
| `audit-stills` | *Audit the labels of a still dataset and its cache* |
| `train-linear` | *Linear localisation baseline on still caches* |
| `train-mlp` | *MLP localisation baseline on still caches* |
| `train-spatial` | *Spatial-coverage localisation model on still caches* |
| `train-image-mlp` | *MLP baseline on the RGB images* |
| `train-image-cnn` | *CNN baseline on the RGB images* |
| `train-connectome` | *The first connectome-constrained localisation model on still caches* |
| `prepare-frames` | Cache strided clip frames and visible masks, downsampled, for vision models |
| `coarsen-frames` | Area-average a frame cache to a coarser resolution |
| `eye-check` | Check A: sample a frame cache through the fly eye; train the spatial model on it |
| `train-heatmap` | Train and evaluate the non-fly honey heatmap (U-Net) on a frame cache |
