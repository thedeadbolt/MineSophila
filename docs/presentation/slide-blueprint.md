# MineSophila presentation blueprint

> Visual and editorial plan for a 15-minute, maximum-25-slide Slidev deck. This document plans
> the deck; it is not the final slide copy. Use `story.md` for the full narrative and speaker-note
> material.

## 1. Deck contract

The deck should be easy to follow without making the project look simpler than it is. Every slide
has one job, expressed as a complete-sentence title. The audience should always know:

1. which stage of the perception-to-action system is under discussion;
2. what question was tested there;
3. what evidence we have;
4. what that evidence made us do next.

The 25 slides are a ceiling, not a target for equal speaking time. Several are 10-30 second visual
beats. The planned narration is approximately 13 minutes, leaving two minutes for pauses, small
overruns and switching to the live visualizer.

The main narrative is:

> We tried to build a virtual fly in Minecraft. We expected its unusual, low-resolution eye to be
> the main bottleneck. The visual signal survived the eye surprisingly well; the difficult part
> was preserving and converting it into action through an incomplete neural model.

The recurring transition is:

> The signal survived this stage. Does it survive the next one?

## 2. Evidence status language

Each planned visual below carries one of these production labels:

- **READY** — the value or artifact already exists and only needs formatting.
- **CALCULATE** — derive a value or figure from existing outputs before deck freeze.
- **CAPTURE** — record or export an image/video from the game or visualizer.
- **RUN** — requires a new experiment.
- **EDITORIAL** — wording, citation or scientific qualification still needs review.
- **CONDITIONAL** — retain the slide only if the evidence is ready and useful.

Do not present placeholders on the final slides. If a `RUN` item is unavailable at deck freeze,
replace that panel with an explicit limitation, merge the slide into its neighbour, or remove it.

## 3. Visual system

### 3.1 Visual identity

Use a modern scientific deck with a subtle Minecraft/fly identity, not a pixel-art theme.

- **Background:** near-black charcoal (`#111417`) or warm off-white for print-like diagrams.
- **World / RGB:** neutral white and slate.
- **Eye / sensory signal:** cyan (`#43C7E8`).
- **Brain / connectome:** violet (`#9A7FF5`).
- **Honey / task-relevant signal:** amber (`#F4B942`). This is the narrative tracer.
- **Successful result:** green (`#55C98B`).
- **Loss / omitted input:** coral (`#F06D6D`), used sparingly.
- **Body/action:** pale blue-grey.

Honey amber should recur as a small target, path or data series. It tells the audience what signal
they are following through the system.

### 3.2 Grid and type

- 16:9 canvas with a 12-column grid.
- Outer margins: 6% horizontally and 5% vertically.
- Assertion title: top 14-17% of the slide; normally no more than two lines.
- Main evidence: central 68-74%.
- Footer: source at bottom-left; section/stage marker at bottom-right.
- Title size: approximately 38-44 pt equivalent.
- Body size: approximately 24-30 pt equivalent; never shrink text to fit.
- Numeric result: 44-64 pt equivalent.
- Use a readable sans-serif such as Atkinson Hyperlegible or Inter. Use monospace only for compact
  dimensions, tensor shapes or identifiers.

### 3.3 Persistent signal rail

Most technical slides use a thin rail along the bottom:

```text
WORLD  ->  EYE  ->  OPTIC LOBE  ->  CENTRAL BRAIN  ->  ACTION
```

The current stage is fully coloured. Completed stages retain a dim coloured line; future stages
are grey. A small amber pulse represents the target signal. On the signal-loss slide, its size or
opacity changes using measured values. This rail is the audience's map and should not be rebuilt
differently on every slide.

### 3.4 Slide grammar

Use four recurring layouts:

1. **Claim + evidence:** sentence title above one dominant chart/image.
2. **Transformation:** input at left, operation in the centre, output at right.
3. **Comparison:** two or more aligned columns with identical scales and direct labels.
4. **Workspace:** full-bleed application capture with at most three numbered annotations.

Charts should use direct labels instead of legends where possible. Avoid decorative charts,
paragraphs on slides and matrices containing text too small to read from the back of the room.

### 3.5 Motion

Use motion to explain sequence, not to decorate it.

- Reveal a pipeline one stage at a time with Slidev `v-click`.
- Build charts by series only when the speaking order needs it.
- Use one restrained fade/slide transition throughout.
- Keep screenshots still unless a short clip demonstrates behaviour better than a metric.
- Avoid animated backgrounds, spinning 3D brains and per-bullet entrance effects.

Slidev supports custom layouts/components, UnoCSS styling, progressive reveals, Mermaid diagrams,
presenter notes and recording. The final implementation should encode repeated elements as
components rather than manually aligning them on every slide.

## 4. Slide-by-slide plan

### Slide 1 — MineSophila: from compound eyes to control

**Time:** 10 seconds  
**Job:** Establish the object, world and task immediately.

**Layout:** Full-bleed Minecraft panorama. Put the fly/avatar silhouette in the lower-left and a
small honey target in the right third. Overlay a faint ommatidial lattice from the left edge and a
faint neural graph from the right edge, meeting near the centre. Title occupies the upper-left
five columns. Names/course/date form one quiet line at the bottom.

**On-slide copy:** Title and subtitle only: `Can a virtual fly see — and use what it sees?`

**Assets:**

- **CAPTURE:** clean cinematic world frame containing the fly viewpoint and honey.
- **CAPTURE:** transparent ommatidial lattice and brain-graph overlays.

**Reveal:** None. Start cleanly.

---

### Slide 2 — We expected the eye to fail; the larger loss appeared downstream

**Time:** 35 seconds  
**Job:** Deliver the reversal that drives the story and state the research question.

**Layout:** 55/45 split. Left: RGB scene above the receptor-decoded view, with the same honey
region circled in amber. Right: the five-stage signal rail enlarged vertically. The amber signal
remains bright through `EYE` and becomes visibly faint at `CENTRAL BRAIN -> ACTION`. Place the
question beneath it: `Where is task-relevant visual information preserved, transformed or lost?`

**On-slide copy:** Only the title and question.

**Assets:**

- **CAPTURE:** one matched RGB/receptor example at a non-trivial distance.
- **CALCULATE:** choose a representative example where the target is genuinely recoverable, not a
  cherry-picked easiest frame.

**Reveal:** First the expectation (`eye` outlined in coral), then click to reveal the downstream
loss and final title wording.

**Speaker beat:** The project began as a playful idea, but the unexpected location of the
bottleneck turned it into an information-tracing experiment.

---

### Slide 3 — A fly-inspired controller is a complete perception-to-action system

**Time:** 35 seconds  
**Job:** Provide only the biology needed for the rest of the deck.

**Layout:** One horizontal biological-to-computational mapping. Above the centreline: stylized eye,
optic lobe, central brain and descending output. Below it: `non-Cartesian sampling`, `retinotopic
processing`, `state/steering`, `motor command`. Use four large visual nodes, not an anatomical
atlas. In a small qualification box: `RGB approximation: no UV or polarization input`.

**Assets:**

- **EDITORIAL:** verify the final eye/receptor counts and biological terminology against cited
  sources.
- **CAPTURE:** simplified anatomy illustration or original vector redraw with source attribution.

**Reveal:** Walk left to right in four clicks; the signal rail appears on the final click.

---

### Slide 4 — Minecraft gives us a world, renderer and laboratory in one platform

**Time:** 35 seconds  
**Job:** Sell Minecraft as an experimental design decision.

**Layout:** A large game screenshot fills the left eight columns. Four short callouts point to
visible features: `procedural scenes`, `fast renderer`, `modifiable world`, `closed-loop control`.
The right four columns contain a vertical stack of three outputs: RGB, target-only mask and exact
metadata. Bottom line: `The same environment generates training data and evaluates behaviour.`

**Assets:**

- **CAPTURE:** clean RGB, matching honey mask and a compact metadata card from one seed.
- **EDITORIAL:** name the relevant renderer/mod/API accurately without turning the slide into a
  software inventory.

**Reveal:** Screenshot first, then output stack, then bottom-line claim.

---

### Slide 5 — Controlled worlds let us generate labels that real fly footage cannot

**Time:** 30 seconds  
**Job:** Explain the synthetic-data and teacher pipeline.

**Layout:** Left-to-right transformation across the full width:

```text
scene recipe + seed -> rendered world -> RGB | mask | geometry | teacher action -> dataset/episode
```

Use real thumbnail examples in the output fan rather than icons. Put `privileged information is
used for labels/scoring, not inference` in a narrow band below the teacher branch.

**Assets:**

- **READY:** data products and teacher concept.
- **CAPTURE:** one coherent sample bundle.
- **CALCULATE:** number of scenes, clips and frames in the final evaluated datasets.

**Reveal:** Grow the pipeline left to right. Reveal the qualification before moving on.

---

### Slide 6 — Each experiment followed the signal one stage farther

**Time:** 30 seconds  
**Job:** Combine project chronology with the logical experimental sequence.

**Layout:** A single horizontal timeline with six uneven phases: world/capture, eye, visual
benchmarks, behaviour, connectome and visualizer. Under each phase show one artifact thumbnail and
one short decision, for example `signal survives -> test action`. Align each phase vertically with
the corresponding position on the signal rail below. Do not show a Gantt chart or implementation
task list.

**Assets:**

- **EDITORIAL:** insert real dates or week labels only if they improve the explanation.
- **CAPTURE:** one small representative artifact per phase.

**Reveal:** Reveal phases sequentially. The currently discussed phase brightens; prior phases dim.

---

### Slide 7 — The virtual eye replaces a dense image with 1,726 directional samples

**Time:** 35 seconds  
**Job:** Make the transformation visually understandable.

**Layout:** Three equal panels connected by arrows: equirectangular panorama; sampling rays or
ommatidial lattice projected into that panorama; three receptor maps labelled `R1-6`, `R7`, `R8`.
An inset magnifies one ommatidium and its Gaussian footprint. A small caveat notes that Minecraft
RGB is mapped to approximate receptor channels.

**Assets:**

- **READY:** eye geometry and receptor output.
- **CAPTURE:** publication-quality exports with identical scene/frame.
- **CALCULATE:** verify exact ommatidia per eye and total samples used in the presented run.

**Reveal:** Panorama, sampling lattice, then receptor channels.

---

### Slide 8 — We benchmarked the representation before asking it to control behaviour

**Time:** 30 seconds  
**Job:** Explain the fair visual benchmark and establish the RGB ceiling.

**Layout:** Four aligned input cards across the top: full RGB, reduced RGB, decoded fly-eye image,
raw receptors. Each points to the same evaluation box below: `presence`, `mask/localization`,
`bearing`, `distance`. In the far right, a compact green result card gives the RGB ceiling:
`0.9997 balanced accuracy`, `100% visible recall`, `0.17° median bearing`.

**Assets:**

- **READY:** Level-1 RGB result values.
- **EDITORIAL:** verify every model did not solve a different target or receive different labels.

**Reveal:** Inputs together, shared evaluation, then RGB result card.

---

### Slide 9 — The eye changes the representation dramatically, but size alone is not efficiency

**Time:** 30 seconds  
**Job:** Quantify the representation without overselling it as compression.

**Layout:** A proportional or logarithmic pair of blocks: `2480 × 1280 × 3 = 9,523,200 image
values` on the left and `1,726 × 3 = 5,178 receptor values` on the right. Between them, label
`1,839× fewer scalar samples`. Below, show the actual controller inputs at equal visual width:
`RGB CNN: 124 × 64 × 3` and `fly-eye CNN: 128 × 64 × 3`. The conclusion appears as a footer:
`This is a biology-inspired encoding and information bottleneck—not proof of superior learned
compression.`

**Assets:**

- **READY:** current dimensions and ratios.
- **CALCULATE:** recompute all ratios from the exact production configuration; optionally include
  raw byte sizes only if their data types are identical and clearly stated.

**Reveal:** Large raw-image comparison first; controller-input correction second. This correction
is the important intellectual point of the slide.

---

### Slide 10 — Honey direction remains recoverable after the eye transform

**Time:** 40 seconds  
**Job:** Answer the first experimental question with evidence.

**Layout:** Left eight columns: distance on the x-axis and target recall/bearing error on aligned
plots. Direct-label RGB and receptor curves; use amber for receptor target signal, grey for RGB
ceiling. Right four columns: one matched scene/receptor example and two large numbers: `~0.988 BA`
and `0.7° median bearing`. Annotate the 10-16 block interval with `up to 97.8% recall` only if the
aggregation and denominator are clear.

**Assets:**

- **READY:** headline receptor values.
- **CALCULATE:** confidence intervals, sample counts and distance-bin denominators.
- **EDITORIAL:** choose one consistent model/checkpoint and label metric scope precisely.

**Reveal:** Example first, recall curve, bearing curve, conclusion last.

**Transition:** `The signal survived the eye. Could a controller use it over time?`

---

### Slide 11 — Behaviour turns a visual prediction into a closed feedback loop

**Time:** 30 seconds  
**Job:** Explain why the task is harder than static detection.

**Layout:** Circular loop occupying the centre: world frame -> sensory encoding -> recurrent
controller -> action -> changed world frame. A small teacher branch enters only during training.
Three short challenge labels sit outside the loop: `partial observability`, `temporal state`,
`errors change the next input`. A GPU/cache badge sits discreetly beside training, not as the main
claim.

**Assets:**

- **READY:** training/control flow.
- **CALCULATE:** training throughput or speedup only if we want to justify the acceleration claim
  numerically.

**Reveal:** Build the loop clockwise; teacher branch appears last.

---

### Slide 12 — The model ladder isolates what visual and temporal information contributes

**Time:** 25 seconds  
**Job:** Make the action comparison legible before showing results.

**Layout:** Five horizontal model lanes sharing the same right-hand `GRU/controller -> action`
endpoint: blind, receptor GRU, fly-eye CNN+GRU, RGB CNN+GRU and connectome. Use identical widths for
shared components and visibly different input/encoder blocks. Under the lanes, list the matched
controls once: same task, split, teacher labels and evaluation.

**Assets:**

- **READY:** model families.
- **EDITORIAL:** confirm which training/evaluation settings are genuinely matched before claiming
  a controlled comparison.

**Reveal:** Blind baseline, receptor model, learned visual encoders, connectome last.

---

### Slide 13 — Learned visual encoders act reliably; the current connectome path does not

**Time:** 50 seconds  
**Job:** Present the main action result without hiding the strong baseline.

**Layout:** A grouped horizontal dot plot, not a table. Rows are the five models; columns are
`overall`, `target visible`, `reversal`. Use a common 0.5-1.0 axis for all metrics. Emphasize
fly-eye CNN+GRU and RGB CNN+GRU; keep blind/receptor/connectome muted. Place exact values as direct
labels. A callout points to the blind score: `overall accuracy is inflated by class balance / easy
states; visible and reversal subsets are more diagnostic` if supported by the evaluator.

**Data currently available:**

| Model | Overall | Visible | Reversal |
|---|---:|---:|---:|
| Blind GRU | 0.78 | 0.73 | 0.57 |
| Receptor GRU | 0.71 | 0.83 | 0.56 |
| Fly-eye CNN+GRU | 0.84 | 0.96 | 0.81 |
| RGB CNN+GRU | 0.87 | 0.98 | 0.91 |
| Connectome | 0.62 | 0.56 | 0.50 |

**Assets:**

- **READY:** provisional metric values.
- **CALCULATE:** uncertainty across seeds/checkpoints, test-set counts and chance/majority levels.
- **EDITORIAL:** use the evaluator's exact metric names and explain `reversal` in speaker notes.

**Reveal:** Overall column, visible column, reversal column. Conclude from the diagnostic subsets,
not from a single overall score.

---

### Slide 14 — Harder levels test whether the same representation generalizes

**Time:** 20 seconds  
**Job:** Reserve a clean slot for Level-2/3 evidence without derailing the story.

**Layout:** Three equal scene cards labelled Level 1, 2 and 3. Each shows one representative frame
and the same two metrics beneath it. Draw a single line through the cards to show degradation with
difficulty. If results are incomplete, this slide is removed rather than presented with `TBD`.

**Assets:**

- **RUN:** matched fly-eye CNN+GRU and RGB CNN+GRU evaluations on Levels 2 and 3.
- **CAPTURE:** representative scene for each level.
- **CALCULATE:** per-level sample counts and uncertainty.

**Status:** **CONDITIONAL.** Removing it creates extra time for Slides 18-19 or the live demo.

---

### Slide 15 — Existing embodied-fly systems usually learn or hand-design the missing transform

**Time:** 35 seconds  
**Job:** Position the work fairly against the state of the art.

**Layout:** Three paper/system cards in a row, each containing a tiny pipeline diagram, not an
abstract screenshot. Highlight the bridge from vision to control in each: `rules`, `CNN/learned
encoder`, or `task decoder`. Below, place our pipeline with the connectome bridge outlined. The
claim is a gap, not an accusation: `Published success does not necessarily imply a complete
biological vision-to-action model.`

**Assets:**

- **EDITORIAL:** final literature review, exact citations and careful wording.
- **CAPTURE:** redraw each compared pipeline consistently; do not copy dense figures directly.
- **CALCULATE:** optional comparison matrix for backup slides only.

**Reveal:** Existing approaches left to right; our question last.

---

### Slide 16 — Our fallback ladder separates biological ambition from engineering reliability

**Time:** 25 seconds  
**Job:** Show that fallbacks are controlled experiments, not last-minute confusion.

**Layout:** Four-rung diagonal ladder. Bottom/right is most reliable: RGB CNN+GRU. Above it:
fly-eye CNN+GRU, learned encoder + fly controller, full selected connectome. Two opposing arrows
label the axes: `biological constraint` increases upward; `current task reliability` increases
downward. Mark which rungs already run and which remain experimental.

**Assets:**

- **READY:** fallback hierarchy and current headline results.
- **EDITORIAL:** name the intermediate `learned encoder + fly controller` precisely once its
  implementation is final.

**Reveal:** Start at the biological goal and step downward as evidence requires.

---

### Slide 17 — The connectome model composes real wiring with simulated dynamics and readouts

**Time:** 35 seconds  
**Job:** Explain what the connectome controller actually contains.

**Layout:** Centre: simplified brain silhouette/graph divided into optic lobe, visual projection
neurons, central brain and descending/readout stages. Left: receptor inputs. Right: steering
outputs. Use solid edges for included biological connectivity and dashed edges for learned or
engineered interfaces. A compact legend distinguishes `wiring`, `dynamics`, `readout`, and
`omitted/unmodelled`.

**Assets:**

- **READY:** selected components and current implementation boundaries.
- **CALCULATE:** node/edge counts per included component and number of boundary edges.
- **CAPTURE:** clean graph export; avoid an unreadable hairball.

**Reveal:** Biological wiring, simulated dynamics, engineered readout, omissions.

---

### Slide 18 — The target signal decays across the selected neural pathway

**Time:** 45 seconds  
**Job:** Localize the current failure.

**Layout:** A descending connected-dot plot across receptor, optic-lobe, VPN, central PFN input and
steering stages. Y-axis is a common discriminability measure such as AUC; do not mix incompatible
metrics on one line. Use current values as direct labels: receptors `0.74`, optic lobe `0.57-0.61`,
VPN `0.54`, central input `~0.51`, steering `0.56`. Put separate task-output cards below for honey
readout (`0.92 BA`) and mean bearing error (`36°`) because these are different metrics.

**Assets:**

- **READY:** provisional stage-probe values.
- **CALCULATE:** harmonized probe definition, uncertainty, sample sizes, trained/untrained labels
  and chance baselines.
- **EDITORIAL:** ensure the plot does not imply causal loss merely from probe decodability.

**Reveal:** Move through stages one at a time; shrink the amber signal on the persistent rail in
sync with the plot.

---

### Slide 19 — Circuit extraction removed most of the context feeding the selected pathway

**Time:** 45 seconds  
**Job:** Use network science to turn a failure into a diagnostic programme.

**Layout:** Left half: `full graph G` and highlighted selected subgraph `G[S]`; boundary edges are
coral and retained internal edges violet. Place the current VPN-input composition as a stacked bar:
`8.0% simulated medulla`, `0.6% photo/lamina`, `14.9% recurrent VPN`, `76.5% omitted`. Right half:
a four-step analysis loop:

```text
measure boundary loss -> identify topology/motifs -> restore or ablate -> re-probe signal
```

Under the loop, show four compact planned measures: in/out degree by circuit, cross-circuit edge
mixing and reachability, SCC/feedback structure, directed triad motifs. Centrality/community and
coverage-growth curves can remain in backup material unless they lead to an intervention.

**Assets:**

- **READY:** current VPN input proportions.
- **CALCULATE:** node/edge retention, incoming/outgoing boundary coverage, source-to-readout path
  retention, connected/SCC counts, circuit mixing matrix, motif enrichment versus a degree-matched
  null and 50/75/90% coverage expansion sets.
- **EDITORIAL:** call this a diagnostic hypothesis, not yet proof that omitted edges cause the
  behavioural failure.

**Reveal:** Full graph, extraction, missing-input bar, then analysis/intervention loop.

---

### Slide 20 — MineSophila is an experimental engine, not one fixed fly

**Time:** 35 seconds  
**Job:** Sell the modular implementation through scientific operations.

**Layout:** A central experiment loop (`configure -> run -> probe -> compare -> restore`) surrounded
by four swappable module sockets: eye/receptor map, circuit components, neuron dynamics/readout,
controller/evaluator. Along the bottom, a provenance strip shows caches, checkpoints, saved state,
hashes and replay. Use two small experiment examples: `remove a circuit` and `swap the encoder`.

**Assets:**

- **READY:** modular architecture and save/cache capabilities.
- **CALCULATE:** one concrete cache/training speed or storage saving only if reliable.
- **CAPTURE:** architecture diagram derived from actual code boundaries.
- **EDITORIAL:** verify every advertised operation is implemented today; move aspirations to the
  final slide.

**Reveal:** Module sockets first, provenance strip, then two example interventions.

---

### Slide 21 — One selected frame links world state, eye activity and neural activity

**Time:** 15 seconds  
**Job:** Introduce the visualizer as an analysis instrument and orient the next three slides.

**Layout:** Three large overlapping windows labelled Scene, Eye and Brain, each showing the same
frame/time marker. A single amber vertical line connects the target through all three. Bottom
caption: `Change the scene, clip or frame once; inspect its consequences everywhere.`

**Assets:**

- **CAPTURE:** synchronized screenshots from the same sample and timestamp.
- **EDITORIAL:** confirm the exact synchronization capabilities currently implemented.

**Reveal:** Three windows appear left to right. This is a rapid visual transition.

---

### Slide 22 — Scene view establishes what the agent could see and what it should do

**Time:** 25 seconds  
**Job:** Demonstrate the world-level evidence.

**Layout:** Full-bleed Scene workspace screenshot. Darken the interface slightly and place no more
than three numbered callouts: `(1) RGB + target mask`, `(2) viewpoint/path`, `(3) scene metadata +
teacher/action`. Put a tiny `same frame: t = [...]` badge in the upper-right for continuity.

**Assets:**

- **CAPTURE:** polished Scene workspace with a scientifically useful sample selected.
- **EDITORIAL:** exact callout names must match the interface.

**Reveal:** Screenshot first, then three callouts together. Prefer a 5-8 second live interaction or
clip only if it is completely reliable.

---

### Slide 23 — Eye view makes the sensory transformation inspectable

**Time:** 25 seconds  
**Job:** Show that the eye is not a black-box preprocessing step.

**Layout:** Full-bleed Eye workspace screenshot using the same frame. Three callouts: `(1) camera vs
decoded view`, `(2) both eyes and receptor channels`, `(3) honey coverage / spectral response`.
Continue the same amber target annotation from Slide 22.

**Assets:**

- **CAPTURE:** matched Eye workspace frame at readable zoom.
- **CALCULATE:** any displayed honey-coverage statistic must be verified for that exact frame.

**Reveal:** One callout at a time, following input -> receptor activity -> measurement.

---

### Slide 24 — Brain view lets us connect circuit structure, activity and prediction

**Time:** 25 seconds  
**Job:** Show the diagnostic endpoint of the visualizer.

**Layout:** Full-bleed Brain workspace screenshot, same frame. Three callouts: `(1) selected circuit
and 3D location`, `(2) neural traces/compass state`, `(3) prediction vs truth and report`. The
amber annotation should now terminate at the readout so the three visualizer slides complete one
continuous visual story.

**Assets:**

- **CAPTURE:** matched Brain workspace with a graph that remains legible on a projector.
- **EDITORIAL:** distinguish live values from loaded experiment reports.

**Reveal:** Structure, activity, prediction.

---

### Slide 25 — The eye preserved the signal; building the missing brain context is the next step

**Time:** 35 seconds  
**Job:** Close with what was learned, what works today and what follows.

**Layout:** Return to the large five-stage signal rail from Slide 2. Above each stage place one
short outcome:

- World: `controlled data and closed-loop evaluation`.
- Eye: `target direction remains recoverable`.
- Learned control: `fly-eye CNN+GRU reaches 0.96 visible accuracy`.
- Connectome: `current extracted pathway loses discriminability/context`.
- Next: `restore/test topology, dynamics and interfaces`.

Bottom-right has a small three-item future-work stack: expand circuit coverage using network
science, tune heterogeneous neural dynamics/instinct priors, test full-brain or alternative input
interfaces. Bottom-left repeats the project name and repository/QR code if allowed.

**Assets:**

- **READY:** current conclusions.
- **EDITORIAL:** final metric wording and honest distinction between measured result and planned
  work.
- **CAPTURE:** optional short closing loop of the best successful fly-eye controller episode.

**Final line:**

> The unusual eye was not merely a handicap. It became a way to ask where an embodied visual
> system actually keeps—and loses—the information needed to act.

## 5. Production checklist

### 5.1 Must-have calculations

These affect the central claims and should be completed before polishing optional visuals:

1. Recompute raw image, receptor and controller-input dimensions from the final configuration.
2. Add sample counts and uncertainty to the eye benchmark and action-model comparison.
3. Confirm chance/majority baselines and the exact definitions of overall, visible and reversal
   metrics.
4. Harmonize the stage-probe metric and calculate uncertainty/chance at every connectome stage.
5. Compute graph extraction statistics: nodes/edges retained, boundary coverage, component mixing,
   path/reachability retention and SCC structure.
6. Verify the `76.5% omitted` VPN input figure and document its denominator.
7. Run Level-2/3 comparison only if it can be completed under matched conditions.

### 5.2 Must-have captures

Capture all linked views from a small set of named, reproducible examples:

1. One hero scene for the cover.
2. One challenging but representative RGB/receptor pair for the opening reversal.
3. One complete synthetic-data bundle: RGB, mask, metadata and teacher action.
4. One eye-transform sequence: panorama, sampling lattice and receptor channels.
5. One successful fly-eye CNN+GRU episode, ideally including a reversal.
6. One failed/ambiguous connectome episode if it genuinely clarifies the diagnosis.
7. One synchronized sample across Scene, Eye and Brain visualizer workspaces.

Record the seed, dataset version, checkpoint and frame/time for every capture. This prevents the
slides from accidentally combining incompatible examples.

### 5.3 Literature and editorial checks

1. Cite the biological facts used on Slide 3.
2. Select two or three directly relevant embodied-fly systems for Slide 15 and redraw their
   vision-to-action paths faithfully.
3. Replace any claim that papers “lie” with the precise distinction between task success and the
   biological scope actually modelled.
4. Label every learned, engineered and biologically constrained interface in the connectome
   figure.
5. Audit all titles after results freeze: each must state only what the evidence supports.

## 6. Slidev implementation plan

Create repeated elements as components so that late metric and style changes propagate safely:

```text
components/
  SignalRail.vue          # persistent WORLD -> EYE -> BRAIN -> ACTION map
  EvidenceBadge.vue       # optional internal READY/CALCULATE markers; hide in final export
  MetricCard.vue          # large value, metric, scope and uncertainty
  DirectDotPlot.vue       # model comparison with common scales
  StageProbe.vue          # stage-by-stage signal trace
  WorkspaceFrame.vue      # full-bleed UI capture with numbered callouts
  CitationLine.vue        # compact source/footer treatment
  PlaceholderPanel.vue    # development-only missing asset warning
```

Recommended custom layouts:

```text
layouts/
  assertion-evidence.vue
  transformation.vue
  comparison.vue
  workspace.vue
  section-bridge.vue
```

Use presenter notes for the spoken transitions and qualifications. Keep backup results and dense
network-science diagnostics after the closing slide or in a separate appendix deck; they should not
compete with the 15-minute story.

## 7. Timing and cut order

The planned slide narration totals 13 minutes before live-demo variance. If rehearsal is
long, cut in this order:

1. Remove Slide 14 unless Level-2/3 results materially change the conclusion.
2. Compress Slide 6 to 20 seconds; the deck itself already embodies the timeline.
3. Merge Slide 16 into Slide 15 as a footer ladder.
4. Show the visualizer as three rapid screenshots rather than a live interaction.

Do not cut the opening reversal, the eye result, the action comparison, the connectome stage probe
or the final synthesis. Those five moments are the causal spine of the presentation.

## 8. Design references used

- Slidev documentation: [layouts](https://sli.dev/guide/layout),
  [syntax and presenter notes](https://sli.dev/guide/syntax),
  [animations](https://sli.dev/guide/animations), and
  [recording](https://sli.dev/features/recording).
- [OpenPresentation slide design principles](https://www.openpresentation.org/docs/reference/slide-design-principles):
  visual hierarchy, stable grids, negative space, one main job per slide and presentation rhythm.
- [A practical guide to scientific presentations](https://pmc.ncbi.nlm.nih.gov/articles/PMC12826339/):
  design the talk for its audience and time limit rather than treating it as a compressed report.
- [AEA slide design guidelines](https://www.eval.org/Education-Programs/Potent-Presentations/Slide-Design-Guidelines):
  one idea per slide and visual evidence in place of text-heavy exposition.
