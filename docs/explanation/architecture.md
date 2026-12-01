# Architecture

Four packages connect the Minecraft world to the agent. The Java mod captures and
labels the scene. The simulated eye samples the image. The perception model interprets
those samples, and the navigation controller chooses a movement. Python tools handle
dataset checks, inspection and the connection to the game.

| Package | Responsibility |
|---|---|
| [honey-factory](../../packages/honey-factory/README.md) | Builds scenes, records labelled motion clips and advances the game one tick per live command. |
| [fly-vision](../../packages/fly-vision/README.md) | Turns panoramic or perspective images into compound-eye signals. |
| [fly-brain](../../packages/fly-brain/README.md) | Trains and evaluates conventional and connectome-based perception models and runs the live agent. |
| [honey-factory-tools](../../packages/honey-factory-tools/README.md) | Generates, validates and inspects datasets and provides the Python control client. |

The [code walkthrough](code-walkthrough.md) follows these components in the order a
frame passes through them.

## Overview

```
                ┌─────────────────┐  datasets: RGB panorama, honey mask,  ┌──────────────────────┐
 Minecraft ───▶ │  honey-factory  │  scene/camera metadata, clips with    │ honey-factory-tools  │
   26.3         │  (Fabric mod)   │  teacher labels (JSON Schema contract)│ validate · inspect · │
                └────────┬────────┘ ─────────────────────────────────────▶│ generate · clips     │
                         │  ▲                                             └──────────┬───────────┘
          control server │  │ commands                                               │ clips, records
          (loopback TCP, │  │ (forward speed, turn, look)                            ▼
          one tick per   │  │                    ┌────────────┐   receptor   ┌──────────────────────┐
          command)       │  └────────────────────│  fly-brain │◀─────────────│      fly-vision      │
                         └──── frame + senses ──▶│ perception │   signals    │ compound eye, 1,726  │
                              (control client in │ → navigator│              │ ommatidia, R1_6/R7/R8│
                               honey-factory-    └────────────┘              └──────────────────────┘
                               tools)
```

Offline, fly-brain reads clip datasets through honey-factory-tools, samples every frame
through fly-vision's eye and caches the receptor values; models train on those caches. Live,
fly-brain connects to the mod's control server through `honey_factory_tools.control`, samples
each new frame through the same eye and sends back one command per tick.

### C4 views

The same structure as [C4](https://c4model.com/) diagrams, exported from the presentation's
architecture maps ([how they are made](c4/README.md)). The running system, as
containers:

![MineSophila running system: the Minecraft mod, the Python agent (fly eye, perception models, navigation policy) and the inspection tools, with the data each link carries](c4/system.svg)

The repository's four packages and their declared dependencies:

![The four packages: fly-brain depends on fly-vision and honey-factory-tools; honey-factory-tools controls the Java mod over local TCP](c4/packages.svg)

Each package section below opens with its component view.

## fly-vision

![fly-vision components: Projection, Lattice, SpectralModel, the FlyEye facade, the cached SamplingMatrix and the FlyFrame output](c4/see.svg)


### Implemented in v0

`FlyEye` (`eye.py`) turns a panorama and an optional honey mask into a `FlyFrame`
(activations `(N, 3)` in the order `R1_6`, `R7`, `R8`, validity, provenance) and `FlyLabels`
(`honey_coverage` only). It is built from:

| Component | Responsibility |
|---|---|
| `Projection` protocol, `EquirectSpec`, `PerspectiveSpec` (`projection.py`) | pixel to unit ray and pixel solid angle; `honey_factory_panorama` is honey-factory's `equirectangular-310x160-v1`; `PerspectiveSpec` is a level pinhole photo |
| Placement (`placement.py`) | field of view from object size and distance; the assumed default field of view |
| `Lattice` (`lattice.py`) | generated ommatidium directions, eye and subtype (`pale`, `yellow`, `dorsal_yellow`, `dra`), stored as package data |
| Sampling matrix (`sampler.py`) | sparse Gaussian weights in direction space, cached by key; the same matrix serves colours and mask |
| Spectral model (`spectral.py`) | linear light bands → Rh catches (physical or remapped pigment axis, remapped by default; ADR 0021) → channels |
| `adapt` (`adaptation.py`) | off by default; `frame_mean` is experimental |
| `frame.py`, `diagnostics.py`, `plot.py`, `cli.py` | `.npz` files, coverage, metamer and R7 checks, hex plots with one colour map per channel, `fly-vision convert` |

The decisions are in [ADR 0019](../adr/0019-fly-vision-v0-eye-model.md), amended by
[ADR 0021](../adr/0021-spectral-remap.md) (spectral remap). The input contract for
honey-factory is in the [interface note](../../packages/fly-vision/docs/interface.md).

**Design rule for other image types.** The lattice is the fly and is fixed. An adapter for
another image type (a perspective photo, a cube map) places the image in the fly's visual
field, meaning where its pixels point relative to the head, by implementing `Projection`.
Ommatidia the image does not cover are `valid = False`. The lattice is never adapted to the
image. The perspective adapter is implemented ([ADR 0020](../adr/0020-image-placement.md)); cube
maps and fisheye lenses remain deferred.

### Proposed

The current pipeline samples each frame through `FlyEye`. The table below describes a
proposed interface for comparing several models of vision from the same scene.

| Proposed component | Responsibility |
|---|---|
| `Scene` | RGB image plus optional metadata (depth, per-pixel block ids, sky mask, sun position); R7 and polarisation need sky information, which RGB frames and block labels do not measure |
| `Receptor` subclasses | One per receptor type (R1-R6, R7/R8 pale and yellow, DRA, ocelli), each with a spectral sensitivity |
| `VisionMode` subclasses + registry | `human`, `compound`, `photoreceptor`, `ocelli` |
| `FlyVision` facade | `render(scene, mode)`, `compare(scene, a, b)`, `pairs(scene)` |

The four proposed modes are `human` (RGB baseline), `compound` (ommatidial sampling),
`photoreceptor` (sampling with spectral channels), and `ocelli` (the three simple eyes).
`pairs()` would yield the six combinations of those modes. The class hierarchy and registry
remain open choices. The [assumptions register](../../packages/fly-vision/docs/assumptions.md)
describes the measured inputs, estimates and missing values.

### Eye-model sampling

Agreed 2026-10-22: expose an eye-model sampling-density setting in `fly-vision`,
independent of the Minecraft capture resolution. The collaborator will define its
parameterisation, defaults and supported biological or experimental presets.

Capture resolution controls source-image detail. Eye sampling controls the spatial
sampling layout used to produce receptor signals; it is also separate from temporal
sampling rate and the choice of receptor channels. Record the eye configuration and
model version with derived data so cached inputs remain traceable to their sources.

Higher-resolution images can feed the same fixed eye layout. With unchanged receptor
signal count, update rate and network, the extra work occurs in capture/preprocessing,
not the network's per-step computation. Increasing eye sampling density may change
input dimensions and cost; a connectome with fixed sensory neurons requires an
explicit mapping rather than assuming arbitrary sample counts fit its inputs.

Cache derived inputs for offline training where useful. Regenerate them when source
data or the eye configuration changes. This setting belongs to `fly-vision`; the mod
exports images and projection metadata without choosing the receptor layout.

## honey-factory

![honey-factory components: SceneRecipe and LayoutPart build a SceneSpec; RecipeGenerator, EnvironmentRuntime, CaptureService and DatasetWriter produce the dataset](c4/world.svg)


The Fabric mod:

- Generates scenes containing honey blocks with varying amounts of occlusion, using common
  code. Levels 1–5 (open platform, clutter, partial hiding, constructed settings, natural
  terrain) are built from scene recipes (ADRs 0011–0012).
- Captures RGB frames, visible-target masks and scene/camera metadata on the client, in
  perspective or as a 310-degree panorama (ADR 0010). Datasets exclude depth images.
- Records motion clips: the player driven by a teacher (scripted, reactive or hybrid with A*;
  ADRs 0023, 0034) or by a trained student (ADR 0033), with per-tick labels.
- Runs a lock-step control loop (M11): `EnvironmentRuntime.controlReset` and
  `controlStep` advance one frozen tick per motor command and return the frame, the body's
  senses and the true state. A loopback server (`ControlServer`) exposes the loop to
  external programs in the protocol of
  [control-protocol.md](../../packages/honey-factory/docs/control-protocol.md);
  `honey_factory_tools.control` is the Python client.

See the [package specification](../../packages/honey-factory/docs/spec.md) for agreed
capture requirements.

The dataset format is the JSON Schema contract in [`schemas/honey-factory/`](../../schemas/honey-factory/)
([ADR 0006](../adr/0006-dataset-contract-and-algorithms.md)); storage outside git is
[ADR 0025](../adr/0025-local-dataset-and-artifact-storage.md) (both settle
[#1](https://github.com/thedeadbolt/MineSophila/issues/1)).

The mod's own package layout (`contract`, `config`, `scene`, `world`, `environment`,
`capture`, `dataset`, `generation`, `clip`, `teacher`, `control`, `replay`, client `runtime`) is described in its
[README](../../packages/honey-factory/README.md#layout) and
[roadmap](../../packages/honey-factory/docs/roadmap.md).

## honey-factory-tools

![Inspection and evaluation: the inspector server (Catalog, Inspector, ReviewStore), its browser UI, and the evaluation CLI that scores every model by the same rules](c4/inspect.svg)


Python tools that never load Minecraft:

| Module | Responsibility |
|---|---|
| `schemas`, `records`, `dataset`, `canonical`, `ids`, `images`, `patch` | JSON Schema and single-record validation, whole-dataset validation, PNG and mask checks, and independent implementations of the contract's canonical JSON, seed, ID and scene-slot algorithms |
| `catalog`, `inspector`, `selection`, `reviews`, `static/` | Browser inspector over a read-only dataset index, reproducible sample selection, sidecar reviews |
| `orchestrate`, `merge`, `report` | Generation on several game instances, slice merging, M9 acceptance reports |
| `clips`, `clip_dataset`, `clip_report`, `student` | Reading clip datasets and their per-tick labels; clip metrics; the student link of student-driven clips (ADR 0033) |
| `control` | Client of the [control protocol](../../packages/honey-factory/docs/control-protocol.md) (`ControlClient`, `Command`, `Observation`) |
| `cli` | `honey-factory-tools` command |

## Adapters between the packages

The adapter once planned here as a separate package exists inside fly-brain,
`fly_brain.adapters`: `fly_vision.py` reads cached fly-vision receptor frames and labels,
`honey_factory.py` derives causal egocentric movement context and teacher-action targets from
honey-factory frame records, and `examples.py` joins them into examples. The caches themselves
are built in `fly_brain.datasets` and the live encoder, which call `FlyEye` directly; the
proposed fly-vision `Scene` type was not needed.

## fly-brain

![fly-brain connectome model: ConnectomeGraph, ComponentSpec and ComponentResolver, BrainNetwork, BrainModelSpec, BrainCompiler and CompiledBrain](c4/process.svg)

![fly-brain navigation: ModularPolicy composes a Perception and a Controller (RuleNavigator); EndToEndPolicy implements the same Policy contract](c4/act.svg)


`fly-brain` is a Python (JAX) workspace package downstream of `fly-vision` and
`honey-factory-tools` ([ADR 0024](../adr/0024-fly-brain-package-and-experiment-boundaries.md),
[ADR 0026](../adr/0026-jax-first-learning-backend.md)). Observations are time-major; permitted
egocentric context is kept apart from targets, privileged state and provenance, so world truth
never reaches a model input.

| Subpackage | Responsibility |
|---|---|
| `contracts/` | Observation, feature, sensor-layout and example types |
| `adapters/` | fly-vision and honey-factory data to fly-brain examples |
| `datasets/` | Still, frame, clip, receptor and eye-image caches; label audit |
| `connectome/` | MaleCNS v1.0 loader (`male_cns.py`), immutable neuron and synapse tables, selectors and named components, the sparse JAX compiler and neuron dynamics (ADRs 0027, 0037), eye-to-photoreceptor maps (`retinotopy.py`) and the full column grid with template photoreceptors (`column_inputs.py`, ADR 0039), optic-lobe columns (ADR 0036), pathways, central-complex compass and goal memory (ADRs 0028–0032), tracing |
| `models/` | Baselines (linear, MLP, CNN, CNN + GRU, spatial coverage, heatmap), the perception CNN, and the connectome models for stills and clips |
| `tasks/` | Training and evaluation: localisation, action imitation, memory, standard perception metrics (`perception_score.py`, ADR 0040), the offline gate, learning curve, saliency, diagnosis |
| `navigation/` | ADR 0038: `Perception`, `Controller`, `Policy` protocols; oracle, CNN, connectome-readout, smoothed and composite perceptions; the `RuleNavigator`; `ModularPolicy`; a factory that builds a policy from `configs/policies/*.json` |
| `live/` | The live loop over the control protocol: encoder (frame to eye to model input), agent, episode runner, reach rule, reflexes, DAgger and student clips, video |
| `experiments/` | Run folders, checkpoints, scene splits |
| `cli/` | The `fly-brain` command |

**The final design** (the [endgame](../records/issues/endgame/README.md)): perception is either the CNN or
the connectome's visual system (photoreceptors to visual projection neurons, every ommatidium on
its own column, wiring fixed, strengths per cell-type pair trained); control is the shared rule
navigator. Earlier stages, an end-to-end connectome with central-complex memory and steering,
are recorded in the [decision log](../records/decision-log.md) and the
[result notes](../records/results/README.md).
