# MineSophila architecture research

Research and diagram plan for the computer vision presentation · 2026-11-28

**The implementation lets us change one part of the experiment at a time.** We can change the arena recipe, eye encoding, selected brain circuit or navigation policy and keep the interfaces around that choice stable. The diagrams should show what each part is responsible for and what crosses its boundary. The audience first sees how the current chapter works, then sees that chapter reduced to one box as the next part is connected.

Source baseline: E1d completion at `a8c5a9b`, with the current branch checked through `29116e5` for the live connectome adapter and offline gate. The richer inspector was checked separately on `feat/visualizer-live-episodes` at `46f4307`. The team reports 476 tests passing for the E1d milestone. This report reviews code and recorded test evidence.

## What to borrow from architecture practice

| Practice | What it means here |
|---|---|
| **Information hiding and cohesive responsibilities** | Parnas recommends hiding design decisions likely to change behind a stable interface. The mod owns renderer state, masks and world ticks. The eye owns projection and sensor encoding. The connectome compiler owns neural dynamics. A downstream box should know the data it receives and its meaning. [Parnas, *On the Criteria To Be Used in Decomposing Systems into Modules*](https://doi.org/10.1145/361598.361623) |
| **Compose interchangeable objects through contracts** | Cockburn demonstrates how a stable port lets a real adapter and a test adapter drive the same logic. The MineSophila example is a rule navigator that accepts the same `Percept` from an oracle, a CNN or a composite source. This is a concrete use of composition, dependency on interfaces and test doubles. [Cockburn, *Hexagonal Architecture*](https://alistair.cockburn.us/hexagonal-architecture/) |
| **Zoom in and out without changing the map** | C4 keeps multiple views of the same system at different scales. arc42 explicitly opens a building block to show its internals, then uses that block as a black box in the enclosing view. For the talk, reveal a chapter’s internals once and keep the same name and outer connections when it shrinks. Label arrows with the data they actually carry. [C4 model](https://c4model.com/) · [C4 notation](https://c4model.com/diagrams/notation) · [arc42 building block view](https://docs.arc42.org/section-5/) |
| **Draw one runtime sequence where order matters** | PX4 explains its control stack through subsystem boundaries and message flow. JPL’s F Prime diagrams make component ports and their data types explicit. For MineSophila the runtime sequence worth walking through is one simulator tick. The other architecture views can show modules and data handoffs. [PX4 architecture](https://docs.px4.io/main/en/concept/architecture) · [F Prime ports, components and topologies](https://fprime.jpl.nasa.gov/latest/docs/user-manual/overview/03-port-comp-top/) · [C4 dynamic diagrams](https://c4model.com/diagrams/dynamic) |

Use these as design references. The presentation can demonstrate cohesive modules, composition and interfaces directly through the experiments. The project includes Java interfaces and records, Python protocols and dataclasses, NumPy functions, and compiled JAX computations. They play different roles within the same modular design.

## What the implementation actually supports

### 1. One perception evaluation contract (E1d)

Put the scorer on a branch that receives **predictions and simulator labels**. It owns the evaluation definitions. Models provide scores and directions, and the scorer decides which frames count and calculates the results.

- **In view** means visible honey with an apparent size of at least **2.5°**. The mask supplies visibility and size. The direction label is the ray from the eye to the honey block’s centre, relative to yaw and the horizon. Python uses the same geometry as the mod for live trace truth.
- **Detection** uses a standard 0.50 cutoff and reports detection rate, false-alarm rate and balanced accuracy with 95% Wilson intervals. Connectome reports additionally show the model’s selected threshold. Balanced accuracy averages detection rate and correct rejection rate.
- **Direction** reports mean, median and 90th-percentile azimuth, elevation and full 3D angular errors. Every ground-truth in-view frame counts, including missed detections. Medians can have 95% intervals bootstrapped over scenes, which accounts for frames from the same scene being correlated. Distance bands are 0–6, 6–10, 10–16 and 16+ blocks.
- **Where used** includes CNN `test.standard` (legacy figures are still labeled separately), connectome `test_standard`, `diagnose-perception` and the offline E5 gate. Live traces record predicted elevation and true azimuth and elevation. The navigator still steers by azimuth. Earlier CNN checkpoints load their 2D head, with zero elevation for compatibility.
- **Why test it**: a regression fixture makes an in-view frame fail detection and verifies that its direction error still counts. Otherwise a model could appear better at localisation by missing difficult examples. E5 checks median **azimuth** on the standard in-view set alongside detection and false alarms. The current ground-truth slide notes still describe a correct-detections-only E5 gate and should be corrected when the deck is next edited.

Sources [ADR 0040](../adr/0040-standard-perception-metrics.md) · [scorer](../../packages/fly-brain/src/fly_brain/tasks/perception_score.py) · [scoring tests](../../tests/fly-brain/test_perception_score.py) · [E5 gate](../../packages/fly-brain/src/fly_brain/tasks/perception_gate.py).

### 2–4. Composable engines, circuits and other module boundaries

This is an inventory at subsystem and interface level. The deeper component names are evidence for the report or speaker notes. The diagrams can use the shorter responsibilities.

| Module | Responsibility and what can vary | Contract or artifact |
|---|---|---|
| **World recipe and layout** | Honey Factory composes platform or natural terrain, registered layout parts, target placement, sight constraints and lighting. Parts include clutter, hiding structures, background structures, scattered blocks/items, built settings, near-aim blocks, look-alikes and decoy structures. Levels are presets in this recipe system. Seed streams separate layout, target, lighting and viewpoints. | Seed + JSON → resolved scene plan, viewpoints and layout hash. [Scene recipe ADR](../adr/0011-scene-recipes.md) · [recipe code](../../packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/scene/) |
| **Simulation runtime** | Applies scene plans and motor inputs, waits for camera/render readiness, advances and freezes the world. Dataset generation, replay and live control reuse the environment. | Scene reset or command → settled observation. [Mod specification](../../packages/honey-factory/docs/spec.md) · [live protocol](../../packages/honey-factory/docs/control-protocol.md) |
| **Capture and labeling** | Perspective or six-view panoramic capture. A cached reprojection samples RGB and masks onto matching directions. Candidate sight checks and the depth-tested mask have distinct roles. The generator can compose still or motion-clip capture, codecs, clip drivers and teacher variants. | RGB + aligned masks + pose, time and target metadata. [Panoramic capture](../../packages/honey-factory/docs/m5-panoramic-capture.md) · [clip and teacher ADR](../adr/0023-motion-clips-and-teacher.md) |
| **Dataset tooling** | Java writers and validators produce artifacts. Python tools validate, merge worker slices, select examples, audit datasets and inspect/replay captures using versioned records. | Stills or clips with manifests, IDs, hashes and scene-level splits. [Schemas](../../schemas/honey-factory/README.md) · [tools](../../packages/honey-factory-tools/README.md) |
| **Virtual eye** | `FlyEye` composes projection, receptor lattice, cached sparse angular sampler, spectral sensitivity and optional adaptation. Perspective or equirectangular pixels are mapped to rays. Physical and visible-remapped spectra are choices. | RGB → `FlyFrame` receptor array, validity and provenance. Optional mask → separate `FlyLabels` through the same sampler. [Eye interface](../../packages/fly-vision/docs/interface.md) · [eye implementation](../../packages/fly-vision/src/fly_vision/eye.py) |
| **Input adapters and derived caches** | Keep RGB and fly-eye rasters for CNNs, and receptor or port arrays for circuits. Prepare compatible offline inputs and live encoders from the same representations. Store model-visible features separately from targets, privileged metadata and teacher actions. | Sensor inputs / legal body context on one side, labels and provenance on the other. [Input contracts](../../packages/fly-brain/src/fly_brain/contracts/) · [dataset adapters and caches](../../packages/fly-brain/src/fly_brain/datasets/) |
| **Learned models** | RGB and fly-eye CNN paths test the representation under a shared architecture in the planned study. The MaleCNS readout supplies an alternative visual prediction. The action CNN + GRU is an independent policy path. The codebase also has spatial, temporal, heatmap and simple baseline models used in earlier experiments. | Vision models emit a visibility score and, where available, a direction. The action pathway emits commands. [Model implementations](../../packages/fly-brain/src/fly_brain/models/) |
| **Connectome graph and circuit selection** | Canonical neuron and directed-synapse tables represent a pinned release. Named components select cell IDs on that graph. `BrainNetwork` assembles them using edge policies for synapse count, internal edges, cross-component edges and recurrence. The network manifest already records component size, overlap and directed connectivity. | Graph release + component and edge rules → selected graph and manifest. [Network assembly](../../packages/fly-brain/src/fly_brain/connectome/network.py) · [component resolver](../../packages/fly-brain/src/fly_brain/connectome/components.py) |
| **Connectome ports, compiler and readouts** | Retinotopic mapping places receptor signals on identified neurons. Explicit input ports and output heads connect arrays to selected cells and read activity out. The sparse JAX compiler combines the graph with update dynamics, trainable gain policy and explicit state. The visual model selects photoreceptors, lamina, medulla, R7 pathway, optic-lobe columns and visual projection neurons. Separate experiments select compass, goal memory and additional pathways. | Circuit + input map + dynamics → executable model. Visual projection activity → learned honey visibility and direction. [Full-column eye mapping](../adr/0039-eye-on-the-full-column-grid.md) · [compiler](../../packages/fly-brain/src/fly_brain/connectome/compiler.py) · [visual-only config](../../packages/fly-brain/configs/connectome-perception-visual-v1.json) |
| **Policy assembly and control** | `Perception`, `Controller` and `Policy` are separate protocols. The rule stack can avoid collisions/drops, approach, use its last-seen goal and explore. The oracle isolates the shared controller with privileged input. CNN and connectome readers use that same controller in separate conditions. The composite condition can source honey from the connectome and clearance from a CNN. CNN + GRU plugs into the episode loop as a direct policy. | `Observation → Percept`; `Percept + body senses → Command`; episode runner drives the `Policy` interface. [Navigation ADR](../adr/0038-modular-navigation.md) · [interfaces](../../packages/fly-brain/src/fly_brain/navigation/interfaces.py) · [composite policy config](../../packages/fly-brain/configs/policies/connectome-rules-level1.json) |
| **Evaluation, runs and inspection** | Shared perception scorer, live reach evaluation, learning curves and diagnostic probes operate on recorded predictions and truth. Run folders carry configs, manifests, reports and checkpoints. The richer viewer uses a shared Scene/Eye/Brain selection, with live episodes shown through the viewer tooling and trace artifacts. Its Eye view can recompute a preview. Brain reads reports and traces across a file boundary. | Held-out reports and replayable records, joined by scene, clip and frame. [Run recorder](../../packages/fly-brain/src/fly_brain/experiments/runs.py) · [M8 inspector](../../packages/honey-factory/docs/m8-inspector-and-replay.md) · viewer ADR 0029 on `feat/visualizer-live-episodes`. |

**Where circuit swapping stops.** A named selection refers to the pinned connectome, including edges between selected regions. Adding or removing a component changes the graph and may require rebuilding its input map, recompiling and fitting or reloading compatible parameters. Existing manifests can answer “how many neurons overlap?” and “how many directed edges and synapses link these groups?” Retained versus cut boundary edges, degree distributions, reciprocal pairs, triads and betweenness are potential analysis for Learned. They need explicit measurements before appearing as findings. A software boundary and an anatomical boundary can differ.

### 5. What “pixel perfect” can mean in the talk

The strongest evidence is **pixel-aligned RGB and masks, with pixel-for-pixel mask replay on reference fixtures**. The renderer draws the target against scene depth for the visible mask and without scene occluders for the reference count. RGB and masks go through the same panorama geometry. RGB is interpolated, whereas categorical masks use nearest-neighbour sampling. The mask can distinguish a fully occluded in-view target from an absent or out-of-view one through the unoccluded reference and metadata.

- **M5 panorama gate:** partial occlusion, slabs, stairs, fences and leaves matched approved golden masks, with zero mismatches on the recorded ray checks. Ten frozen repeats per fixture were byte-identical.
- **M8 replay gate:** regenerated layout hashes and reproduced every stored mask pixel for the reference Level 1 perspective, Level 4 panorama, and Level 5 natural terrain datasets, including a rainy case. Level 4 RGB matched in that gate. Animated weather, water and dithering can vary in RGB. Exact natural terrain replay uses the generating world or its snapshot.
- **M11 tick/replay evidence:** the reported in-game replay of the reference run reproduced all 1,001 frames and masks byte for byte. The runtime also has motor, tick and control-loop tests. Cross-file validators and split/hash checks cover artifact integrity as a separate property.

Slide wording: **“We render aligned RGB and masks. In our replay tests, every reference mask pixel matched.”** This gives the audience a tested property and its scope. [M5 fixtures](../../packages/honey-factory/docs/m5-panoramic-capture.md) · [M8 replay](../../packages/honey-factory/docs/m8-inspector-and-replay.md) · [M11 control replay](../../packages/honey-factory/docs/m11-animal-like-control.md) · [test layout](../../tests/README.md).

### 6. JSON configuration, caches and saved experiments

| File or artifact | One thing to show | Why it matters |
|---|---|---|
| **Dataset JSON** | Preset, seed, arena size, one lighting override or layout part. | Change experimental conditions while preserving the capture and label contract. The World deck already has a clickable example. |
| **Model JSON** | In the E3 config, highlight `components`, `receptor_map`, `readout_components` and `edge_gain_mode`. In the CNN config, highlight widths and the 3D head. | The code that runs the model is separate from which scientific hypothesis or training settings are selected. |
| **Policy JSON** | `honey: connectome`, `space: cnn`, `controller: rules`. | The shortest demonstration of plugging together independently chosen components. Identify it as the composite test condition. |
| **Derived caches** | Cached eye sampling matrix, fly-eye images, and connectome port arrays. | Reuse fixed work across frames or training runs. Sampling geometry, input versions and provenance determine compatibility. |
| **Run folder** | `config.json` + `manifest.json` + `checkpoint.npz` + `report.json`, with maps and traces when emitted. | Recover the configuration, revision, input file hashes, runtime environment, weights and scores for a run. Model checkpoints, episode resets and simulator replay have distinct responsibilities. |

Sources [CNN config](../../packages/fly-brain/configs/perception-cnn-curve-v1.json) · [E3 model config](../../packages/fly-brain/configs/connectome-perception-visual-v1.json) · [policy factory](../../packages/fly-brain/src/fly_brain/navigation/factory.py) · [checkpoint format](../../packages/fly-brain/src/fly_brain/experiments/checkpoints.py) · [run manifests](../../packages/fly-brain/src/fly_brain/experiments/runs.py).

## Proposed diagram sequence

Use the existing chapter-end rhythm. Each view shows the earlier stages as small, named boxes. It opens the current stage and keeps the incoming and outgoing arrows attached to the same places. The next view closes that box. These are proposed contents for review before any Slidev drawing.

| Chapter | Collapsed context | Expanded responsibility | Handoff the audience should remember |
|---|---|---|---|
| **Biology** | | The existing scientific diagrams introduce the eye and the anatomical data. | These supply the biological design choices used later. |
| **World** | | Show **recipe → Minecraft runtime → capture and label**. Branch the capture into **RGB panorama** and **masks + geometry**. Show where the seed enters. One small test callout can point to aligned masks and replay. | Same scene can be regenerated and observed under a controlled setup. |
| **See** | **World** | Show **project rays and sample linear RGB → spectral catches → receptor frame**. Put **cached sampling matrix** beside angular sampling. Keep RGB visible as a bypass to the later control model. Keep the label arrow separate from the visual input. | The receptor values have a fixed order and can feed multiple readers. |
| **Process** | **World**, **Eye** | Branch to **RGB CNN**, **Fly-eye CNN** via rasterisation, and **MaleCNS vision** via receptor mapping → selected circuit → VPN readout. Join **predictions + simulator labels → shared offline scorer**. The compact core of the MaleCNS path can point to the existing circuit slide for the anatomy. | Comparable predictions on the same labelled frames. |
| **Act** | **World**, **Eye**, **Vision models** | Show one cycle: **observation → policy → motor command → next observation**. Open the policy to show the shared rule navigator and one switch for its perception source. Put the **CNN + GRU** in a parallel direct-action lane. **Oracle truth** enters only the oracle test condition. | A perception component can change while the loop and controller stay fixed. |
| **Inspect** | **World**, **Eye**, **Vision models**, **Policy** | Connect a read/inspection branch to **scene and labels**, **eye preview**, **neural trace**, and **episode trace**. Show the shared clip/frame selector across the Scene, Eye and Brain workspaces. A fourth video can be an episode replay without implying a fourth workspace. | Follow the same stimulus through the evidence collected at several stages. |
| **Learned / full system** | All stages collapsed, with familiar names and arrows. | Show the entire live loop, the offline scorer branch, and the inspection branch. If the Learned placeholder is used separately, use it to highlight an evidenced finding or a proposed intervention at specific boxes. | The audience can trace where data came from, what was changed, what was measured and what came back to the world. |

### Layout and content decisions for the next pass

- Keep **World → Eye → Vision models → Policy** in the same left-to-right order. Run **motor command** back to World along the bottom. Use the space above for truth and offline scoring, and a quieter lane for inspection. Label handoffs with data such as **RGB panorama**, **receptor values**, **visibility + 3D direction**, and **motor command**.
- Give the open stage most of the canvas with two to four internal responsibilities. Compact stages get a single line of description. Reuse positions and labels across views. Reveal the feedback arrow in Act, after the audience has seen how one prediction is made.
- Keep **runtime data** and **configuration** visually distinct. A JSON card points into the block it configures. A saved artifact points to an actual consumer such as the offline scorer or viewer. One lightweight legend can mark the different arrow types.
- The existing scientific slides already carry the camera maths, spectral curves, network architecture and numerical scoring example. Candidate architecture content is the responsibility, boundary and one concrete consequence of changing a component. Candidate speaker notes or backup content are the JSON keys, artifact formats, test names, and full circuit inventory. Decide the final allocation after reviewing the sequence together.
- The running plan has 34 proposed slots against the earlier 25-slide target, and the current deck still has placeholders. The proposed Act view can share the existing live-loop design or be backed by a dedicated chapter-end view if there is room. Keep the full-system recap short enough to deliver in roughly 30 seconds. [Current slide plan](slide-plan.md)

## Real-cell pathway figures · 2026-11-29

The two connectome slides now use MaleCNS v1.0 neuron skeletons and measured
neuron-to-neuron connections. Figure generation reads the circuit constants in
`visual.py`, `central_complex.py` and `pathways.py`, applies their connectivity-share
selection rules, and chooses a connected example maximizing the product of edge
counts along each named stage sequence. These are examples within the selected
families, not the complete model graph or evidence of a learned causal route.

The visual examples cover R1–6, R7 and R8. The decision examples cover the anterior
visual route into EPG, PFN–hDelta–FC2–PFL3 into descending output, and LC4 through a
collision relay into DNp06. All plotted morphologies use the same body IDs as their
adjacent graph. The frontal EM projection preserves shared coordinates. Faint official MaleCNS v4
neuropil mesh surfaces locate each pathway within the brain; all panels share the same
camera bounds and scale. Surface vertices in nm are divided by eight to match the SWCs.
Long descending axons below the brain surface extent are cropped. Raw counts label edges; trained gains do not.

Source: [official MaleCNS downloads](https://male-cns.janelia.org/download/), CC BY 4.0.
The annotation SHA-256 matches the repository's pinned loader. The weight file is
sorted by descending count; the downloader retains the prefix through the first
batch below five synapses. It checks range lengths and the renderer validates the
ordering and cutoff. This includes all 7,622,864 qualifying edges without the weak
edge tail. The full-file weight checksum is not computed. Per-batch and per-skeleton
hashes, body IDs, exact counts and source-code hashes are recorded in
`deck/public/assets/connectome-pathways-provenance.json`.

Reproduce from the repository root, keeping downloaded sources outside Git:

```sh
uv run docs/presentation/scripts/download_connectome_sources.py --cache /tmp/minesophila-malecns
uv run docs/presentation/scripts/render_connectome_context.py --cache /tmp/minesophila-malecns/surfaces
uv run docs/presentation/scripts/render_connectome_pathways.py \
  --data /tmp/minesophila-malecns \
  --batches /tmp/minesophila-malecns/batches \
  --schema /tmp/minesophila-malecns/schema.arrow \
  --cache /tmp/minesophila-malecns/skeletons
```

The scripts declare their Python dependencies. Only the finished figures and evidence
record belong in the presentation assets. The code assembly diagram remains pending.


### Circuit overview and release modes

The combined overview covers the union of the current perception configuration and
the earlier staged-action configuration: 77,164 unique reconstructed cells across
18 components. There are 63,012 selected cells with curated soma coordinates; all
contribute dots. The 107 real representative skeletons cover every component. Missing
coordinates are not imputed, and template receptors are excluded from these counts.
`connectome-selection.json` records complete component membership;
`connectome-overview.json` records coverage, grouping and the skeleton IDs and hashes.

Receptor inputs clamp continuous state; yaw and touch add drive. The shown perception
configuration uses graded release, `0.5*tanh(2*v)`. The earlier action configuration
adds continuous softplus-gated release for explicitly thresholded types and all
types in its goal/steering-output components. Type membership overlaps, so EPG and
DNa02 in the displayed chains inherit thresholding too. The code also supports hard
threshold-and-reset spiking with a surrogate gradient; neither shown configuration
enables it. Each node's mode is generated from its actual type membership.

After regenerating the selection and pathways, render the overview with:

```sh
uv run docs/presentation/scripts/render_connectome_overview.py \
  --data /tmp/minesophila-malecns \
  --skeletons /tmp/minesophila-malecns/skeletons
```


### Laterality and saved figure pipeline

The model keeps both eyes and distinct left/right receptor-to-column maps. Each
virtual eye has 863 sites; the reconstructed column grids contain 879 left and
892 right columns. Mirror symmetry is an approximation in generated eye geometry
and coupled column orientation, not a duplication of the reconstructed wiring.
Learned cell-type-pair gains and per-type dynamics are shared across sides, while
actual neuron IDs, anatomical edges and synapse counts remain distinct.

The visual figure script defaults to `--visual-side paired`: actual R and L chains
through the same cell-type sequence, each constrained to its annotated side. The
selection is independent within each side; it does not establish matched retinal
columns or measure bilateral asymmetry. Central decision examples retain measured
cross-side links. Node names include the release's soma/root side. In the frontal
x-z view, anatomical R is image left, verified against the official ME(R/L) meshes.
Both pathway panels and the combined overview carry orientation labels.

The complete saved workflow and its interpretation are in
[scripts/README.md](scripts/README.md). Build-time figure summaries live in
`deck/figure-data`, outside the repository's globally ignored `data/` directories.


The decision pathway figures also use bilateral paired examples. Pairing matches
the cell-type sequence and reverses the soma/root-side annotation pattern, while
retaining actual cross-side connections. Graph suffixes show each cell’s own side;
R/L lane labels refer to the starting cell. The same stage colours repeat on both
sides. These examples do not establish matched heading columns or quantify asymmetry.
Use `--decision-pairing paired` (default), or `single` for one decision example.


### Architecture views implemented · 2026-11-29

The chapter diagrams use typed elements, labelled relationships and ownership boundaries,
following the [C4 notation guidance](https://c4model.com/diagrams/notation). Editable SVG
lives in `deck/components/ArchitectureGraph.vue`; typed layouts and contents are in
`architecture-data.ts`; click transitions are in `ArchitectureDiagram.vue`.

Each local view uses the full canvas. One click fades the detailed text and folds a clean
outline into the matching overview element while the overview fades in. Text is never scaled
or stretched during this transition. Earlier sections remain visible; later ones are faint. The overview identifies
application and filesystem containers and explicitly expands the Python application into
three modules. Internals label components, protocols and value objects as such.

Slides: World 10, See 14, Process 23, Act 27, Inspect 29, Learned 31, combined 32.
Source references are in speaker notes. Learned frames testable comparisons without
claiming unreported held-out performance.


The final overview now has one additional click for the four-package repository layout.
Solid arrows reflect `fly-brain`'s declared dependencies on `fly-vision` and
`honey-factory-tools`; the dashed tools-to-mod link represents local TCP integration.
The Java/Fabric mod remains outside the three-package uv workspace. Detailed chapter
views identify their owning packages, including both tools and brain for Inspect.


Honey Factory composition prototype: slide 10 starts with the five actual Level 3
parts, represented as objects inside SceneRecipe. Parts can be selected to highlight
their illustrative arena contribution. Click 1 appends the registered
NearAimBlocksPart.DEFAULT, click 2 restores the full local architecture, and click 3
folds it into the system overview. The new part is reused from Level 4, not invented.
The isometric platform is a labelled schematic, not evidence of a generated scene.
The composition reveal is approved. Budget: at most one further Honey Factory capability
reveal within the existing slide, with its message to be selected before implementation.
Seeded generation and shared-runtime reuse are candidates, not separate planned reveals. Source: scene/ScenePresets.java, SceneRecipe.java,
LayoutPart.java, LayoutParts.java and NearAimBlocksPart.java.


Final Honey Factory capability reveal: one recipe, three seed variants. Slide 10
click 2 keeps the six-part recipe on the left and branches into three voxel scene
illustrations. Labels use actual seed-v1 layout seeds derived from dataset seed
2026103, scene indices 0–2 and attempt 0. The deterministic presentation renderer
uses these layout/target values for schematic variation; it is not Minecraft's
RecipeGenerator. The only visible qualification is “Illustrative layouts”.

The seed-check controls, numeric stream table and explanatory footer prose are
removed. Technical generation and reproducibility details stay in speaker notes.
Click 3 shows the local architecture; click 4 folds into the system overview. This
uses the one remaining reveal budget and adds no slides. The user's approved
composition notes and the first reveal are preserved.


### Fly Eye capability reveals

Slide 14 now starts with camera-format flexibility. The panorama and ray-reprojected
perspective image are processed through the same FlyEye API, holding lattice and
spectral settings fixed. Coverage changes from 1,724 to 360 valid directions while
FlyFrame keeps its (1726, 3) shape. The receptor channel tabs show actual outputs.

Click 1 shows geometry reuse: two captured inputs, one stationary SamplingMatrix,
and changing receptor outputs. Camera selection changes the matrix key and actual
CSR structure. Frames A/B share the same matrix object within each format. They
come from different scenes, not a claimed video sequence. Click 2 shows the local
architecture; click 3 folds it into the system overview. No new slides were added.

The reproducible script, provenance and interpretation are in scripts/README.md.
The encoder uses NumPy/SciPy; no GPU or speed claims are attached to this slide.


Architecture and capability views share the deck's existing `section-kicker`
typography (muted uppercase text with a short gold rule). Their visible header
identifies section, “Tech highlight” and the current topic; the main narrative
titles are unchanged. This applies to chapter reveals, architecture views,
system integration and the final package view.


### Process capability reveals

The existing slide 23 now has three capability views: assemble actual circuit
selections into BrainNetwork; configure BrainModelSpec independently of topology;
prepare indexed arrays with BrainCompiler and execute through JAX JIT on a GPU
(or CPU backend). Clicks 1/2 show configuration/execution, click 3 restores the
local architecture and click 4 folds into the growing system. No slide was added.

Circuit selection persists across the views. The six-family library spans the
perception and earlier staged-action configs. Vision remains the base for the
perception input/output example. Separate anatomy layers keep the established
colours, real somata, representative SWCs and bilateral context. Exact union and
edge counters are precomputed from source IDs and the complete >=5-synapse prefix,
not sums of overlapping group sizes. They exclude receptor template additions.

The full union contains 77,164 reconstructed neurons and 1,252,994 directed edges;
the vision selection contains 75,231 neurons and 1,156,930 directed edges. These
are anatomical library counts, not a claimed final trained-model size.

Configuration exposes existing graded/tanh/ReLU dynamics and global/type-pair/
per-edge gains; it distinguishes BrainParameters from changing BrainState.
BrainCompiler prepares representation; JAX separately compiles execution/training
functions. The GPU view shows batched clips, autodiff and explicit parameters/state,
with no invented throughput or claim that the browser executes the model.
Reproduction and source hashes are documented in scripts/README.md.
