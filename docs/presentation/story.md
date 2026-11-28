# Presentation story: from fly vision to embodied control

> Working draft for a 15-minute oral presentation. The opening, final experimental results and
> exact timings still need revision. Text in square brackets is a placeholder.

## Possible titles

- **Can a Virtual Fly See? From Minecraft Pixels to Visually Guided Behaviour**
- **From Compound Eyes to Control: Fly-Inspired Visual Navigation in Minecraft**
- **MineSophila: Building a Virtual Fly in Minecraft**

## Central story

MineSophila began with a fairly unserious idea: put a fly in Minecraft and teach it to find honey.
We expected the fly's low-resolution vision to be the main limitation. It was not. Even when honey
is small and relatively distant, its position remains detectable in the virtual photoreceptor
responses. Much more information is lost later, as those signals travel through our incomplete
model of the fly's neural circuitry and are converted into steering.

That changed the project from simply modelling a compound eye into tracing task-relevant
information through an entire perception-to-action system. We ask where the target signal is
preserved, where it is transformed into a useful representation and where the model loses what it
needs to act.

Minecraft is not only a game or a convenient visual theme. It serves as an embodied simulation
environment and synthetic-data engine. Its modding APIs, renderer and interactive interface let us
build controlled worlds, add custom capture and annotation passes, generate exact datasets, create
a scripted teacher and then place the trained agent back into the same world for closed-loop
evaluation.

The investigation progresses through the complete signal path:

1. Can we approximate the visual input received by a fly?
2. Does target information survive the transformation from RGB to photoreceptor responses?
3. Which visual architectures preserve and extract that information?
4. Does the selected connectome pathway carry it into the central brain?
5. Can the remaining signal be converted into reliable action?

The recurring question between sections is:

> The signal survived this stage. Does it survive the next one?

The project is also a modular research platform. The eye, receptor mapping, connectome components,
neuron dynamics, readouts and controllers are separable objects. Models and intermediate data can
be cached, checkpointed, restored, inspected and compared through controlled ablations.

---

## Slide 1 — Opening

**Target time:** 30-45 seconds

The actual origin remains playful, but the opening immediately introduces the unexpected result
that drives the rest of the presentation.

### Visual

```text
Minecraft panorama -> Fly-eye representation -> A fly trying to reach honey
```

### Spoken story

> MineSophila started with a fairly unserious idea: putting a fly in Minecraft and teaching it to
> find honey.
>
> We expected the fly's low-resolution vision to be the main limitation. It wasn't.
>
> Even when the honey is small and relatively distant, its position remains detectable in the
> fly's photoreceptor responses. Much more information is lost later, as those signals travel
> through our incomplete model of the fly's neural circuitry and are converted into steering.
>
> That changed the project from simply modelling a compound eye into tracing visual information
> through an entire perception-to-action system. Where is the signal preserved? Where is it
> transformed? And where does the model lose what it needs to act?

Transition:

> To answer those questions, we had to construct every stage explicitly: the world, the eye, the
> neural circuits and the controller.

---

## Slide 2 — What did we want to build?

**Target time:** 60 seconds

### Main objective

> We wanted to model fly vision as closely as was practical from the available biology, connect it
> to neural processing and test it in an embodied task rather than only on static images.

The long-term pipeline is:

```text
Simulated world
      |
      v
Compound eye and photoreceptors
      |
      v
Fly visual and central-brain circuits
      |
      v
Motor commands
      |
      v
Behaviour in the world
```

### Biological overview

Keep the biology rough and visual:

- two compound eyes containing roughly 750-800 ommatidia each;
- a hexagonal, wide-field sampling lattice;
- approximately five-degree inter-ommatidial spacing;
- R1-R6 receptors associated mainly with achromatic and motion signals;
- R7 and R8 receptor types associated with colour channels;
- retinotopic processing through repeated optic-lobe columns;
- visual projection neurons carrying processed information into the central brain;
- central and descending pathways involved in memory, steering and motor control.

### Important qualification

> Minecraft renders RGB. It does not provide ultraviolet or polarization measurements, so our
> spectral receptor responses are approximations. The model is biologically inspired and
> structurally informed, but it is not a complete physical reconstruction of a fly eye.

### Computer-vision translation

> From a computer-vision perspective, we replace a dense rectangular image with a sparse,
> low-resolution and non-Cartesian sensor, then trace whether target presence and direction remain
> decodable through successive neural transformations and finally through behaviour.

---

## Slide 3 — Why Minecraft is a useful simulated world

**Target time:** 75 seconds

Minecraft should be presented as an engineering choice, not merely the joke or visual theme.

### Main claim

> Minecraft gives us an embodied simulation environment, a synthetic-data engine and an
> interactive debugging interface in one platform.

### Why it is useful

- We did not need to build a renderer, physics loop, world editor and interface from scratch.
- Fabric and Minecraft expose mature APIs for modifying the world and controlling the player.
- The existing renderer is fast and can be extended with custom render passes.
- Target-only rendering produces pixel-aligned honey masks.
- Ray-based measurements can provide controlled geometric or clearance signals when an experiment
  needs them.
- Procedural generation varies target position, distance, height, lighting, clutter, occlusion and
  distractors.
- Seeds make scenes repeatable and allow exact replay.
- The same world supports static images, temporal clips and live closed-loop episodes.
- The game interface provides immediate qualitative debugging alongside numerical evaluation.

### Data-generation flow

```text
Scene recipe + seed
        |
        v
Minecraft world and target placement
        |
        +----> RGB panorama
        +----> target-only mask
        +----> camera and scene metadata
        +----> body senses and teacher commands
        |
        v
Reproducible static or temporal dataset
```

### Teacher

> Because the environment is controlled, we can also create a scripted teacher. The teacher
> generates movement demonstrations for imitation learning, while privileged target information
> remains confined to labels and scoring rather than model inference.

Clarify that a teacher is not automatically biologically realistic. Some teachers use more world
knowledge than a fly could possess, so teacher type and available information must be reported.

---

## Slide 4 — Plan and project timeline

**Target time:** 75-90 seconds

This should combine the system flow with the project chronology. The final slide can use dates and
more detailed milestones chosen by the presenters.

### Persistent flow

```text
WORLD -> CAPTURE -> FLY EYE -> OPTIC LOBE -> CENTRAL BRAIN -> ACTION
  Is the target   Does the signal   Is direction     Does it reach    Does it steer?
  in the image?   survive sampling? survive vision?  control?
```

Keep this information-flow diagram visible or reuse it later. Each results section should
highlight the stage currently under test.

### Phase 1 — Build the simulated world

- Procedural scenes and levels.
- Panoramic capture and target masks.
- Deterministic seeds, validation and replay.
- Lock-step control and temporal clips.

### Phase 2 — Build the virtual eye (parallel work to phase 1)

- Approximately 1,726 ommatidia.
- Wide-field projection and Gaussian sampling.
- R1-R6, R7 and R8 receptor responses.
- Eye plots and diagnostic tools.

### Phase 3 — Establish visual benchmarks

- RGB segmentation ceiling.
- Coarse-resolution experiments.
- Raw-receptor localization.
- RGB versus fly-eye comparison.

### Phase 4 — Learn behaviour

- Scripted teachers and action labels.
- Recurrent visual controllers.
- GPU-accelerated training.
- Live closed-loop evaluation.

### Phase 5 — Connectome-constrained modelling

- MaleCNS graph and component selection.
- Optic-lobe, mushroom-body and central-complex experiments.
- Swappable neuron dynamics and readouts.
- Signal probes and controlled ablations.

### Phase 6 — Build the visualizer

The visualizer mirrors the perception-to-action pipeline through three synchronized workspaces:

- **Scene:** inspect RGB images and clips, masks, metadata, viewpoints, the fly's path and the
  target's position in the world.
- **Eye:** compare the camera image with the receptor-decoded image; inspect both eyes'
  ommatidia, R1-6/R7/R8 activity, honey coverage and spectral response curves.
- **Brain:** inspect experiment reports, circuit wiring, connectome components, neural traces,
  compass activity, predictions versus truth, the network graph and the 3D brain.

The same selected scene, clip and frame drives all three workspaces. This makes the visualizer more
than a final demo: it connects world state, sensory representation, neural activity and behaviour
at the same instant.

### Spoken transition

> Each phase tests the assumptions of the previous one. If behaviour fails, we can move backwards
> through the pipeline and ask whether the loss occurred in capture, the virtual eye, visual
> processing, temporal control or the motor pathway.
>
> At every boundary, we ask the same question: the signal survived this stage, but does it survive
> the next one?

---

## Slide 5 — First suspected bottleneck: the eye

**Target time:** 90 seconds

We expected low-resolution visual sampling to be the main bottleneck. Test that expectation as a
controlled information ladder:

```text
Full RGB panorama
      |
      v
Coarsened RGB
      |
      v
Ommatidia sampled from RGB
      |
      v
R1-R6/R7/R8 receptor responses
```

At each step, ask how much target-presence and bearing information remains.

### RGB ceiling

A small U-Net predicts a per-pixel honey segmentation map from the RGB panorama.

- Level-one balanced accuracy: 0.9997.
- Visible-frame recall: 100%.
- Median bearing error: 0.17 degrees.

> Level one is nearly solved by conventional computer vision. This validates the images, masks and
> task, but it is also a warning that level one is visually simple.

### Near-sightedness and spatial resolution

The initial concern was that a fly would be too near-sighted: at range, honey can cover about one
ommatidium or less.

- The same learned visual task remains strong even near five-degree sampling.
- A sub-ommatidial target still changes receptor intensity.
- A learned model can combine neighbouring responses to obtain limited hyperacuity.
- Simple backgrounds make this easier; clutter and same-colour distractors are required for a
  stronger test.

### Raw receptor result

- Approximately 0.988 balanced accuracy from receptor responses on level one.
- At 10-16 blocks, up to 97.8% recall.
- Approximately 0.7-degree median bearing error in that distance band.

### Representation size and task retention

The production panorama contains 2480 x 1280 pixels. With three RGB channels, one frame contains
9,523,200 scalar input values. The virtual eye produces 1,726 ommatidia x 3 receptor channels, or
5,178 scalar values.

| Representation | Shape | Scalar values | Relative scalar count |
|---|---:|---:|---:|
| Production RGB panorama | 2480 x 1280 x 3 | 9,523,200 | 1,839x |
| Fly receptor representation | 1,726 x 3 | 5,178 | 1x |

The receptor encoding therefore contains approximately **1,839 times fewer scalar values** than
the captured panorama. This is a dimensionality comparison, not yet evidence that it is a more
efficient encoding.

Storage depends on datatype:

- raw RGB uses approximately 9.52 MB per uncompressed frame at 8 bits per channel;
- the current receptor cache uses approximately 20.7 kB for 5,178 float32 values, before metadata;
- this is approximately a 460:1 raw-byte reduction in the current representation;
- an 8-bit quantized receptor representation would approach the 1,839:1 scalar ratio, but its task
  performance has not yet been measured.

This should be described as a **biology-inspired sensory encoding and information bottleneck**. It
was not optimized for the honey task, and it is not intended to reconstruct every RGB pixel. We
measure how much information relevant to our task happens to survive it: target presence,
direction and ultimately the correct action.

A CNN or GRU also learns smaller internal representations. The important comparison is therefore
not simply "pixels versus fewer receptor values." It is how a fixed biology-inspired encoding and
learned representations trade representation size against task performance, robustness and
computational cost.

### Important implementation qualification

The current action-model comparison does not yet demonstrate a 1,839x runtime improvement:

- the RGB CNN already uses a 124 x 64 x 3 image, downscaled by 20 along each spatial axis, rather
  than the full panorama;
- the fly-eye CNN expands the 1,726 receptor sites onto a 128 x 64 x 3 image grid;
- those two CNN inputs therefore have similar scalar counts: 23,808 and 24,576.

The present result shows that the **biological bottleneck retains task information**. Actual system
efficiency must be reported separately using storage, preprocessing time, inference latency, peak
memory and accuracy-per-feature measurements.

### Candidate representation-size figure

Plot an empirical representation-size/performance curve:

```text
task performance
  ^
  | full RGB       o
  | coarse RGB    o
  | fly receptors o
  |              o  channel / density / precision ablations
  +----------------------------------------------> representation size or bits/frame
```

This resembles a rate-distortion plot, but label it conservatively: the vertical axis measures
performance on selected tasks, not preservation of all information in the original scene.

Use several task measures rather than pixel reconstruction:

- presence balanced accuracy;
- bearing error in degrees;
- honey-visible turn agreement;
- visible-reversal turn agreement;
- level 2/3 robustness to clutter, look-alikes and occlusion.

### Representation and efficiency measurements still to run

| Measurement | Current status | Final value |
|---|---|---:|
| Full panorama scalar count | known | 9,523,200 |
| Receptor scalar count | known | 5,178 |
| Scalar-count ratio | known | 1,839:1 |
| Current raw-byte reduction | known, excluding metadata/compression | 460:1 |
| Receptor-cache bytes per frame on disk | [measure from generated cache] | [pending] |
| Eye preprocessing latency per frame | [benchmark warm and cached] | [pending] |
| RGB CNN inference latency | [matched benchmark] | [pending] |
| Receptor-native model inference latency | [matched benchmark] | [pending] |
| Peak memory per model | [matched benchmark] | [pending] |
| Accuracy per 1,000 input values | [derive after level 2/3 runs] | [pending] |

Useful ablations, in order of value:

1. **Ommatidial density:** uniformly retain 25%, 50%, 75% and 100% of sites, with spatial coverage
   preserved, then retrain the same decoder.
2. **Channel contribution:** R1-6 only, R7/R8 only, and all three channels.
3. **Quantization:** float32, 8-bit, 6-bit and 4-bit receptor values.
4. **Noise and dropout:** receptor noise and missing ommatidia to test robustness.
5. **Range and difficulty:** report the curves separately for distance bands and levels 1-3.
6. **Representation collisions:** find frames with nearby receptor vectors but different target
   labels or bearings; these are task-relevant metamers where the eye truly discarded information.

Avoid high-dimensional mutual-information estimates unless there is time to validate them. A
matched linear/nonlinear probe at every stage is a more defensible operational measure of how much
task information remains decodable.

For the 15-minute talk, keep only the 1,839:1 scalar-count figure, the task-performance result and
one representation-size/performance plot on the main slide. Move the storage qualification,
benchmark table and ablation plan into speaker notes, the report or backup slides.

### Main conclusion

> The RGB-to-fly transformation loses spatial detail, but it does not remove the task signal on
> level one. Honey is still detectable in the raw receptor responses. The eye imposes a real
> bottleneck, but it is not where the current system loses most of the information required for
> steering.

### Narrative transition

> The signal survives the eye. The next question is whether it survives visual processing and can
> be converted into action.

### Pending results

Add matched results when available:

| Input/model | Level 1 | Level 2 | Level 3 |
|---|---:|---:|---:|
| RGB CNN | available | [pending] | [pending] |
| Fly-eye CNN | available | [pending] | [pending] |
| Raw-receptor model | available | [pending] | [pending] |

Levels 2 and 3 should test clutter, look-alikes, distance and occlusion. Do not imply their outcome
before the runs finish.

---

## Slide 6 — From visual signal to action

**Target time:** 75 seconds

Static localization only shows that the signal exists. The agent must turn, move and update its
decision as the visual field changes.

This section changes the task from decoding information with an external probe to making that
information useful inside a closed perception-action loop.

### Behavioural pipeline

```text
Temporal visual input
        +
Permitted body senses
        |
        v
Visual encoder + recurrent state
        |
        v
Forward, turn and head-pitch commands
        |
        v
Next Minecraft observation
```

### Teacher-generated training data

- The teacher demonstrates approach, tracking, passing, recovery and search behaviours.
- Commands are aligned with the frame from which they were selected.
- Scenes, rather than individual frames, define train/validation/test splits.
- Target position and masks are labels, not inference inputs.
- Blind and senses-only controls measure how much can be predicted without vision.

### Why GPU acceleration became necessary

The computational problem grew at two levels:

1. Video datasets contain many correlated frames and require repeated visual preprocessing.
2. Connectome models simulate large sparse graphs over several transitions per frame and through
   time.

JAX provides differentiable sparse computation and accelerated training. GPU execution made it
practical to compare recurrent visual models and larger connectome-constrained experiments, while
cached visual inputs avoid repeatedly sampling the virtual eye.

Do not spend long on hardware details. The point is that temporal training and large neural graphs
made acceleration and caching part of the experimental method.

### Narrative transition

> We now know the sensory signal exists and can be processed through time. The next test is which
> architecture preserves the spatial information well enough to steer.

---

## Slide 7 — Which architectures can act from fly vision?

**Target time:** 90 seconds

### Compared models

```text
                    +-> Blind GRU
Body state + vision +-> Raw-receptor GRU
                    +-> Fly-eye CNN + GRU
                    +-> RGB CNN + GRU
                    +-> Connectome-constrained model
```

- **Blind GRU:** measures sequence, teacher and body-state shortcuts.
- **Raw-receptor GRU:** receives every receptor value but no explicit spatial convolution.
- **Fly-eye CNN + GRU:** preserves receptor information in a spatial layout and adds shared local
  processing.
- **RGB CNN + GRU:** establishes a conventional visual ceiling.
- **Connectome-constrained model:** tests whether the selected fly circuits can extract and route
  the information.

### Current level-one results

| Model | Overall turn agreement | Honey visible | Visible reversals |
|---|---:|---:|---:|
| Blind GRU | 0.78 | 0.73 | 0.57 |
| Raw-receptor GRU | 0.71 | 0.83 | 0.56 |
| **CNN + GRU on fly-eye input** | **0.84** | **0.96** | **0.81** |
| CNN + GRU on RGB | 0.87 | 0.98 | 0.91 |
| Connectome-constrained model | 0.62 | 0.56 | 0.50 |

### How to read the table

> Overall agreement is not sufficient. A blind model can exploit motion patterns, body state and
> repeated actions. Honey-visible frames and direction reversals better isolate visually guided
> steering.

### Main result

> The fly-eye CNN + GRU is close to the RGB CNN + GRU when honey is visible. The sensor therefore
> preserves most of the information needed for level-one steering, provided the model respects its
> spatial organization.

The raw-receptor GRU result supports the architectural point:

> Giving a model all receptor values is not enough. Shared local processing is a much better
> inductive bias than treating the receptor vector as an unstructured list.

### Narrative transition

> A conventional convolutional architecture can turn the fly-eye signal into action. Therefore,
> if the connectome-constrained model fails, neither the rendered scene nor the eye alone explains
> that failure. We have to follow the signal into the neural graph.

### Pending extension

Replace or extend this table with matched level 2 and 3 results before the presentation. Retain the
same splits, training budgets and metrics wherever possible.

---

## Slide 8 — What the state of the art actually models

**Target time:** 60-75 seconds

Avoid saying that published work lies. The defensible criticism is that impressive embodied-fly
results often solve only selected modules and abstract away the unsolved connections between them.

### Core point

> Existing systems can combine fly-like sensors, biomechanics and successful behaviour without
> modelling the complete path from photoreceptors through the central brain to descending motor
> neurons.

Examples from the reviewed work include:

- a hand-designed retinal-centroid rule for object tracking;
- a hexagonal CNN that extracts object direction, distance and size before a learned controller;
- a frozen connectome-constrained optic-lobe model followed by a decoder;
- explicit mappings from decoded visual state to descending commands;
- no end-to-end model of the complete central brain for goal-directed visual behaviour.

### Spoken interpretation

> These are valid and useful results, but they are modular solutions. The perception system often
> produces an object location or compact visual state, and another rule or network converts that
> state into behaviour.

This justifies the fallback hierarchy without pretending every fallback has the same biological
claim.

```text
Most biologically ambitious
            |
Raw receptors -> connectome visual pathway -> central brain -> actions
            |
Raw receptors -> learned encoder -> fly-derived controller
            |
Fly-eye image -> CNN -> GRU -> actions
            |
RGB panorama -> CNN -> GRU -> actions
            v
Most conventional
```

> Our CNN + GRU is therefore not an unusual escape hatch. It is a strong engineering baseline and
> is close to the modular strategy used by existing embodied-fly systems. What changes is the
> biological claim we can make about it.

### Narrative transition

> Published systems show that the perception and control modules can work when connected by an
> engineered decoder or rule. Our more ambitious question was whether task information could pass
> through the selected biological graph itself.

---

## Slide 9 — Where the connectome model loses the signal

**Target time:** 75-90 seconds

Keep this section adaptable until the final runs are complete. Do not build the presentation around
a failure whose final diagnosis may change.

### Ambition

> We attempted to go beyond a perception module plus controller by compiling selected MaleCNS
> pathways into a differentiable model. The model includes photoreceptors, optic-lobe relays,
> visual projection neurons and selected memory and steering circuits.

### Short methodological qualification

> During pipeline validation, we found that an early version received a supervised localization
> representation rather than raw receptor activity. We excluded those results and rebuilt the
> comparison from raw receptors.

### Current evidence

- The raw receptor signal contains honey position.
- The current connectome model can detect honey presence, but preserves direction much less
  reliably.
- In the current stage probe, left-versus-right AUC falls from 0.74 at the photoreceptors to
  0.57-0.61 in the optic-lobe columns and 0.54 at the visual projection neurons.
- Training then saturates the attempted central-complex input: its side AUC falls to 0.51, with
  0.56 at the steering outputs.
- Reliable steering is therefore substantially weaker than in the CNN models.
- The selected optic-lobe model omits many columnar cell types that provide major input to visual
  projection neurons.
- Only 8% of the visual projection neurons' synaptic input comes from the simulated medulla relays;
  76.5% comes from neurons omitted from the model.
- Some attempted downstream projections can saturate during training.
- The exact final diagnosis should be updated after the remaining experiments.

### Optional signal ladder

Use this only if it still reflects the final model:

```text
Photoreceptors             0.74 side AUC
       |
Optic-lobe columns         0.57-0.61
       |
Visual projection neurons  0.54
       |
Central-complex input      0.51 after training
       |
Steering output            0.56
```

### Provisional interpretation

> The negative result does not show that fly vision is insufficient. It shows that an incomplete
> selection of pathways, uniform or approximate neuron dynamics and an imperfect visual-to-motor
> route can lose information that is demonstrably present at the eye.

Be precise when speaking: the probe measures how decodable the task information is from each
stage. A lower probe score is evidence that the selected model makes the signal less accessible; it
does not prove that every possible decoder would fail.

### Likely next biological step

> The fly brain is highly recurrent and interconnected. Selecting isolated named pathways may
> remove inputs that are essential to their operating point. A longer-term model may need to move
> toward whole-brain simulation, or at least select components using measured graph coverage
> rather than anatomical names alone.

### Narrative resolution

> We expected the sparse eye to be the main information bottleneck. Instead, the target remains
> decodable at the receptors, while the larger loss appears inside our incomplete reconstruction of
> the neural pathway and its dynamics.

---

## Slide 10 — A modular experimental engine

**Target time:** 60 seconds

The implementation is not only a pipeline for one trained model. It is an engine for constructing,
fitting, intervening on and inspecting alternative fly models under the same data and evaluation
contracts. This is a major project contribution and should be sold explicitly.

### System modules

```text
Scene generator and teacher
            |
Capture and dataset contracts
            |
Fly eye and receptor mapping
            |
Connectome compiler and components
            |
Neuron dynamics and trainable gains
            |
Readouts and temporal controllers
            |
Offline evaluation, live agent and visualizer
```

### Experimental loop

```text
Compose components
        |
        v
Build or reuse versioned caches
        |
        v
Fit operating points and train models
        |
        v
Checkpoint parameters and reports
        |
        v
Probe, ablate, compare and run live
        |
        v
Inspect Scene -> Eye -> Brain
        |
        +---------------------------> revise one component and repeat
```

### What is modular

- Brain regions and pathways are explicit components that can be added, removed or silenced.
- Receptor mappings can be swapped while keeping the neural graph fixed.
- Neuron dynamics, release functions, gains and thresholds are configurable.
- Conventional models and connectome models use matched datasets and evaluators.
- Static frames, clips, raw receptors, mapped connectome ports and neural activities have reusable
  cache formats.
- Model parameters and fitted operating points can be checkpointed and restored; recurrent
  activity can be traced and cached for inspection.
- Runs record configuration, input kind, hashes and provenance, helping prevent an old or
  incompatible representation from silently training a different model.
- Knockouts and component readouts support controlled ablations.
- Offline and live inference share the same encoders and agent interfaces.
- The Scene, Eye and Brain workspaces follow the same clip and frame through the complete system.

### What this lets us test

The same engine can answer targeted questions by changing one component at a time:

- raw receptor map versus a rank-scrambled control;
- complete versus removed brain components;
- frozen versus trainable visual stages;
- graded, thresholded or alternative neuron dynamics;
- direct visual-to-descending routes versus central-complex routes;
- CNN, GRU and connectome models on the same cached observations;
- trained models with specific neuron types or pathways knocked out;
- offline imitation versus live closed-loop behaviour.

### Concrete example for the slide

```text
Same scene split + same receptor cache + same evaluator
                 |
                 +-> receptor GRU
                 +-> fly-eye CNN + GRU
                 +-> connectome model
                 +-> connectome model with component knockout
```

This makes the software contribution easy to understand: models are comparable because the engine
holds the world, inputs, splits and metrics constant while the visual or neural mechanism changes.

### Main claim

> Even where the biological model is incomplete, the implementation lets us change one assumption
> at a time and measure where information is gained, retained or lost. The product is not only one
> virtual fly; it is a reusable test bench for alternative virtual flies.

Avoid turning this into a software architecture lecture. One diagram and one concrete ablation
example are enough.

---

## Slide 11 — What do we destroy when we extract a circuit?

**Target time:** 45-60 seconds, or merge into future work

The connectome is a large directed, weighted and recurrent graph. Extracting a named circuit is not
neutral: it removes incoming drive, outgoing targets, feedback loops, parallel paths and the network
context that establishes each neuron's operating point.

Represent the full connectome as `G` and the modelled neurons as `S`. The compiled model is roughly
the thresholded induced subgraph `G[S]`. The analysis should quantify both what remains inside
`G[S]` and what crosses its boundary.

### Main slide visual: circuit-extraction scorecard

| Component | Neurons | Input strength retained | Output strength retained | Recurrent structure retained | Sensory-to-action paths retained |
|---|---:|---:|---:|---:|---:|
| Photoreceptors | [pending] | [pending] | [pending] | [pending] | [pending] |
| Optic-lobe columns | [pending] | [pending] | [pending] | [pending] | [pending] |
| Visual projection neurons | 9,201 | approximately 23.5% from simulated neurons | [pending] | [pending] | [pending] |
| Central complex | [pending] | [pending] | [pending] | [pending] | [pending] |
| Descending pathway | [pending] | [pending] | [pending] | [pending] | [pending] |

The 23.5% VPN figure combines simulated medulla, direct receptor/lamina and recurrent VPN input;
76.5% of their full synaptic input comes from omitted neurons. Recompute every row from the final
model before presentation.

### 1. Boundary and coverage analysis

For every neuron, cell type and component, calculate:

- full and retained in-degree and out-degree;
- full and retained weighted in-strength and out-strength, using anatomical synapse counts;
- **input coverage:** retained incoming synapse weight divided by whole-connectome incoming weight;
- **output coverage:** retained outgoing synapse weight divided by whole-connectome outgoing weight;
- internal, incoming-boundary and outgoing-boundary edge counts and weights;
- the distribution of coverage, not only its mean: median, lower quartile and fractions below 25%,
  50% and 75%;
- retained excitatory, inhibitory and other transmitter-weight shares where transmitter annotation
  is available;
- the cell types responsible for the largest missing afferent and efferent weights.

Use **afferent/incoming** and **efferent/outgoing** for graph direction. Reserve **ascending** and
**descending neurons** for their anatomical meaning in the fly.

### 2. Component interconnectivity

Construct a directed weighted mixing matrix `M`, where `M[i,j]` is the number of anatomical
synapses from component `i` to component `j`.

Report both:

- raw synapse counts;
- row-normalized output shares: where each component sends its signal;
- column-normalized input shares: where each component receives its drive;
- self-connectivity versus cross-component connectivity;
- asymmetry and reciprocity between every component pair.

Visualize this as a heatmap or Sankey diagram. Compare the matrix in the full graph with the
extracted model to show which inter-component relationships were removed.

### 3. Sensory-to-motor path preservation

For paths from photoreceptors to visual projection neurons and from visual projection neurons to
descending or action neurons, compare the whole graph and extracted graph:

- fraction of target neurons still reachable;
- weighted and unweighted shortest-path length;
- number of node-disjoint and edge-disjoint paths as a measure of redundancy;
- approximate maximum flow and minimum cuts using synapse counts as capacities;
- cell types appearing most often on retained paths;
- high-traffic bridge types that were excluded;
- path survival as the minimum-synapse threshold changes from 1 to 3, 5 and 10.

This directly tests whether circuit extraction leaves one fragile route where the full brain had
many parallel routes.

### 4. Recurrence and feedback

Measure how much of the graph's recurrent organization survives:

- reciprocal neuron pairs and reciprocal cell-type pairs;
- size and number of strongly connected components;
- fraction of neurons in the largest strongly connected component;
- feedback edges between components;
- cycle-length distribution for short cycles;
- recurrent in-strength and out-strength per component;
- change in these measures after extraction and edge thresholding.

This matters because a feed-forward-looking extracted pathway may have depended on feedback from
neurons that were labelled as belonging to another circuit.

### 5. Directed motifs and triplets

Count directed three-node motifs at neuron level where feasible and at cell-type/component level
for the full graph:

- feed-forward loop: `A -> B`, `A -> C`, `B -> C`;
- three-cycle or feedback loop: `A -> B -> C -> A`;
- reciprocal dyad with a third input or output;
- convergent fan-in and divergent fan-out;
- bi-fan motifs for shared upstream and downstream partners.

Do not interpret raw motif counts alone: large components and high-degree neurons automatically
create more motifs. Compare motif frequencies with degree-preserving directed null graphs and
report enrichment z-scores or ratios. If preserving edge weights is affordable, bin or shuffle
weights within cell-type pairs rather than destroying the graph's weight distribution.

The useful question is not merely "how many feed-forward loops exist?" It is:

> Which motif families are enriched in the whole pathway, and which of those motifs disappear when
> we extract the modelled circuit?

### 6. Centrality, communities and structural roles

Candidate diagnostics include:

- weighted in-degree and out-degree;
- approximate betweenness centrality for bridge neurons;
- PageRank or eigenvector-like centrality for recurrent influence;
- k-core or weighted core membership;
- directed community detection and comparison with named anatomical components;
- participation coefficient: neurons connecting several communities rather than remaining inside
  one;
- whether omitted high-centrality or high-participation cell types coincide with the stage where
  task information becomes less decodable.

Calculate expensive centralities on the cell-type/component graph first, then only on relevant
neuron-level subgraphs. Whole-graph exact betweenness may be unnecessarily expensive.

### 7. Connect topology to function

Network science becomes diagnostic only when it predicts functional interventions:

1. Rank omitted cell types by missing input weight, path participation, motif participation and
   bridge centrality.
2. Add the highest-ranked group to the compiled model.
3. Re-run the same stage-signal probe and action evaluation.
4. Compare the improvement with random or degree-matched added cell types.
5. Knock out retained high-ranking types and check whether the predicted stage loses signal.

This creates a closed loop:

```text
topology -> predicted missing component -> model intervention -> signal probe -> behaviour
```

### Extraction sensitivity curve

Rather than compare only "selected circuit" against "whole brain," grow the model incrementally:

```text
named circuit
    -> + top missing afferent types
    -> + recurrent partners
    -> + shortest-path bridge types
    -> + enough types for 50%, 75%, 90% input coverage
```

Plot task information and compute cost against circuit coverage. This provides a principled answer
to how much of the brain is enough.

### Important caution

> Graph importance is not the same as biological function. High degree or betweenness can suggest
> which neurons deserve investigation, but physiology, neurotransmitter sign, dynamics and cell
> type still determine what the circuit computes. Motif enrichment and reachability are hypotheses,
> not evidence that a subgraph performs a particular computation.

### Why it matters

> These measurements can turn component selection from a hand-written list of famous brain parts
> into a coverage-based process: include enough of the graph to preserve the inputs and recurrent
> context on which a pathway actually depends.

For the 15-minute presentation, show only the extraction diagram, the component scorecard and one
example: visual projection neurons receive 76.5% of their synaptic input from neurons omitted from
the model. Keep motif analysis, centrality and sensitivity curves for the report, backup slides and
future work.

---

## Slide 12 — Visualizer: Scene, Eye and Brain

**Target time:** 90 seconds

### Purpose

> Scores tell us whether a model works. The visualizer lets us inspect what the agent saw, what
> each circuit did and why a command was produced.

Show one coherent episode moving through the three synchronized workspaces.

### Scene workspace

- RGB panorama or temporal clip.
- Target mask and scene metadata.
- Top-down path, camera field of view and honey position.
- Teacher command, agent command and episode outcome.

### Eye workspace

- Original camera frame beside the receptor-decoded image.
- Ommatidia positioned across both eyes and on the globe.
- R1-6, R7 and R8 channels, false-colour response and honey coverage.
- Per-ommatidium receptor values and spectral response curves.

### Brain workspace

- Selected model components and their wiring diagram.
- Neural activity by cell type during clip playback.
- Compass, readout and prediction compared with ground truth.
- Connectome network and 3D brain views.
- If useful, a run comparison between the fly-eye CNN + GRU and connectome model.

The visualizer is not only presentation polish. Following the same frame from Scene to Eye to Brain
validates alignment between capture, sampling, labels, neural activity and action. It also makes
failures such as saturation, loss of direction or repeated wall pushing visible.

Use a prerecorded fallback instead of relying entirely on a live Minecraft launch.

---

## Slide 13 — Future work and conclusion

**Target time:** 60-75 seconds

### Near-term experiments

- Complete matched CNN + GRU evaluation on levels 2 and 3.
- Add honey-coloured distractors, clutter, occlusion and harder range distributions.
- Compare RGB, fly-eye images and raw receptors under the same splits and budgets.
- Build a representation-size/performance curve across ommatidial density, receptor channels and
  numeric precision, and compare it with learned CNN/GRU bottlenecks.
- Benchmark cache size, preprocessing throughput, inference latency and peak memory so
  representation reduction is separated from actual computational efficiency.
- Test a learned encoder feeding a fly-derived downstream controller.

### Visual-system improvements

- Replace the rectangular CNN with a hexagonal or graph-based shared-weight encoder.
- Add the missing optic-lobe columnar and recurrent cell types.
- Pretrain the perception stage, then test frozen versus end-to-end training.
- Use graph coverage to decide which visual neurons must be included.

### Connectome network science

- Produce an extraction scorecard for every modelled component: retained input, retained output,
  recurrent structure and sensory-to-motor reachability.
- Compare component mixing matrices before and after circuit extraction.
- Measure lost afferents, efferents, feedback loops and parallel paths.
- Test whether feed-forward, feedback and reciprocal triplet motifs are selectively destroyed.
- Rank omitted cell types using missing synaptic weight, bridge centrality and path participation.
- Grow circuits to explicit coverage targets and measure task performance against graph size and
  compute cost.
- Validate every structural prediction with a component addition, knockout and stage-signal probe.

### Dynamics and biological priors

Real neuron types do not all share one generic operating point. Future models could use:

- cell-type-specific time constants, thresholds and baseline firing or release rates;
- measured neurotransmitter signs and synaptic dynamics;
- developmental or instinct-like priors encoded as initial parameters rather than learned entirely
  from the small behavioural dataset;
- staged tuning of sensory, recurrent and motor circuits;
- neuromodulatory state where supported by evidence.

Avoid claiming that every individual neuron's firing rate is simply "tuned at birth." The safer
claim is that intrinsic physiology, cell type, development and evolved circuit structure provide
strong priors before task learning.

### Whole-brain direction

> Because the fly brain is deeply recurrent, the longer-term goal is to model a much more complete
> network rather than treating each named circuit as independent. Whole-brain simulation would
> preserve more of the input balance and recurrent context that selected pathways currently lose.

This remains a research direction, not a promise that adding every neuron automatically solves the
task.

### RGB-to-connectome control

Feeding RGB-derived features directly into the connectome could be useful as a diagnostic control:

- if the circuit works from a learned RGB encoder but not from receptor inputs, the bottleneck is
  sensory or optic-lobe processing;
- if both fail, the bottleneck is more likely downstream control or dynamics.

It should not be described as biologically realistic. The input mapping must be explicit, and its
claim is diagnostic rather than biological.

### Conclusion structure

> We built a simulated world, a biologically inspired visual sensor, an exact data-generation and
> training pipeline, several conventional and connectome-constrained models, and tools for
> inspecting them in closed loop.
>
> We expected the compound eye to be the main limitation. Instead, it retains enough information
> for localization and visually guided steering. A CNN + GRU can use it with only a small loss
> relative to RGB on level one.
>
> The larger bottleneck is downstream. Our current connectome-constrained model does not preserve
> or route directional information as reliably, which points to incomplete pathway coverage,
> approximate dynamics and the difficulty of extracting one circuit from a deeply interconnected
> brain.

### Possible final lines

> The fly-inspired eye can see enough to act. The remaining challenge is to build enough of the
> brain—and the right dynamics—to turn that signal into reliable behaviour.

Or, mirroring the opening more directly:

> We expected the fly's eye to be the problem. Instead, the eye preserved the target. The harder
> problem was preserving that information through enough of the brain to make the fly act on it.

---

## Intended story arc

```text
A funny idea
"What if we put a fly in Minecraft?"

        |
        v

A serious engineering opportunity
"Minecraft can become a controlled simulated world and data engine."

        |
        v

A biological vision problem
"We expect the low-resolution eye to be the main limitation."

        |
        v

A viability benchmark
"The eye loses detail, but the target signal survives."

        |
        v

Embodied learning
"A spatial CNN can turn the fly-eye signal into movement."

        |
        v

The reversal
"The larger loss occurs downstream in the incomplete connectome model."

        |
        v

Diagnosis
"Trace the signal through the graph and identify where it becomes less decodable."

        |
        v

A research platform
"Every stage is modular, inspectable and replaceable."

        |
        v

Future direction
"Harder visual levels, better dynamics and enough of the interconnected brain."
```

## If the presentation is too long

This draft contains more material than fits comfortably in 15 minutes. Cut or merge in this order:

1. Merge the network-statistics slide into future work.
2. Merge the implementation slide with the visualizer demonstration.
3. Reduce the state-of-the-art slide to one comparison diagram.
4. Reduce GPU acceleration to one sentence on the action-learning slide.
5. Keep only two biological details: ommatidial sampling and repeated retinotopic processing.

Do not cut:

- why Minecraft is a useful experimental platform;
- the RGB-to-fly information benchmark;
- the reversal that the eye is not the principal current bottleneck;
- the blind control and why overall action agreement can mislead;
- the fly-eye CNN versus RGB CNN comparison;
- the stage-by-stage connectome information loss;
- the difference between a working hybrid and a biological connectome claim;
- the limitations of level one and placeholders for levels 2 and 3.
