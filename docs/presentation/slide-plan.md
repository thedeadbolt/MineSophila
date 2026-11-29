# MineSophila slide plan

The tables below record the earlier narrative plan. The deck now gives each technical
example its own slide. Inspect has video placeholders and Learned has a divider for upcoming content. The Annex divider introduces the
interactive architecture slide, which contains the overview, five module views and
the package map.

Follow the signal from **what the fly can see**, to **what the model can recover**, to **whether it can
use that information to reach the honey**.

## Opening, Biology, World, and See · 6 minutes

| # | Slide | What the audience learns |
|---|---|---|
| 1 | **MineSophila** | The project name and who built it. |
| 2 | **A fly in Minecraft** | Putting a fly in a game turned into a question about what it could see and how it could use that information to find honey. |
| 3 | **Biology** | The compound eye and the fly's wiring guide the model. |
| 4 | **The compound eye** | Hundreds of lenslets face different directions. Zoom into one ommatidium and show how phototransduction turns absorbed light into a voltage response. |
| 5 | **The fly connectome** | MaleCNS supplies neurons, directed connections and synapse counts. We model how activity moves through the graph. |
| 6 | **World** | Introduce the simulated environment and the experiments it makes possible. |
| 7 | **Why Minecraft?** | Minecraft supplies geometry, rendering and collisions. Honey Factory applies a motor input, advances one tick and captures the next observation. Show the slowed replay. |
| 8 | **We can set up the arena we want to test** | Tune arena size, floor blocks, walls, clutter placement and weather. Click a level image to show its example JSON and command. Seeds let us replay layouts for comparisons. |
| 9 | **How do we capture what the fly can see?** | Ray casts screen viewpoints. Six square views are stitched into a 310° × 160° panorama. The GPU renders the honey with scene depth to get its visible mask and without scene depth to get its unobscured silhouette. Counting the two masks gives a visibility ratio and labels for fully visible, partly hidden and fully occluded targets. |
| 10 | **World implementation** | Interactive composition reveal: inspect the actual Level 3 parts, append NearAimBlocksPart, then show the full architecture and fold into the system. Composition plus seeded-experiment reveals implemented within this slide. The reveal budget is exhausted; no extra slides. |
| 11 | **See** | The panorama is the camera input. Next we turn it into the fly model's visual input. |
| 12 | **Which pixels feed one ommatidium?** | Follow one sample through linear light, angular weights, pixel solid angle and the cached sparse sampling matrix. |
| 13 | **What do its photoreceptors respond to?** | Follow the same sample into three receptor values. Neural superposition motivates one Rh1 catch per direction. The curves show why we remap pigment sensitivity when the renderer supplies RGB. |
| 14 | **See diagram** | Two reveals on this slide: swap panorama/perspective through Projection and show real FlyEye coverage; reuse one cached W across captured inputs. Then show the local architecture and collapse. No new slide. |

For slide 9, use the real Level 4 example on the slide. It has **3,735 visible pixels out of
4,254 potential honey pixels**, so **88%** of the projected target is visible. If honey would
occupy pixels in an unobscured view but none survive the depth test, the label is **fully
occluded**. The dataset also distinguishes targets that are absent, out of view or subpixel. The
World slide introduces the labels. The scoring slide uses the aligned mask and known geometry to explain
the prediction targets. [Honey Factory labeling spec](../../packages/honey-factory/docs/spec.md)

## Process · 3 minutes

Agreed connectome scope (2026-11-29): an overview of circuit selection and neuron
dynamics, then two slides with real cells and measured connections. Slide 17 overlays
all selected circuit families; dots mark selected somata and representative skeletons
cover every named component. Slide 18 shows R1–6, R7 and R8 examples. Slide 19 shows
the anterior visual route into the compass, the goal-to-steering route and a collision
route into descending neurons. Matching colours link the actual skeletons to body-ID
nodes; arrows carry measured synapse counts. Node labels state the release mode
resolved from each model configuration, including component overlaps. The figures show selected example chains,
not the entire network. Keep the current perception model distinct from the earlier
action model. Inputs, compass recurrence and the assumed synaptic goal store remain
explicit. Code objects, assembly and compilation stay in the implementation placeholder.

| # | Slide | What the audience learns |
|---|---|---|
| 15 | **Process** | Introduce the vision experiment and follow it through the offline benchmark. |
| 16 | **Three ways to see the honey** | Compare RGB CNN versus fly-eye CNN to test the encoding, then fly-eye CNN versus MaleCNS as readers of the same receptor samples. Show separate input shapes (RGB 64 × 124 × 3, fly-eye 64 × 128 × 3), rasterisation and the shared CNN architecture. Verify final shapes against run artifacts when available. |
| 17 | **Selected circuits and neuron dynamics** | Locate all selected circuit families in one registered brain view. Explain continuous receptor inputs, graded release, smooth thresholding and the unused spiking option. |
| 18 | **Real cells and connected visual pathways** | Follow measured R1–6, R7 and R8 chains to visual projection cells. Match their anatomy, body IDs and synapse counts; identify the learned VPN readout. |
| 19 | **From heading and goal to action** | Follow real anterior visual, goal/steering and collision chains. Show where the earlier model reads descending activity into commands; distinguish anatomical edges from added memory and sensory-input assumptions. |
| 20 | **What does the model predict?** | Show an explicitly illustrative visibility score and 3D prediction on one real frame. Explain the cutoff and how azimuth is used for steering. |
| 21 | **Where was the honey?** | Reveal the real mask on the same frame. Apply the 2.5° sighting rule and compare the two directions using the recorded direction to the block centre. Score azimuth, elevation and 3D error on every in-view frame, including misses; detected-only yaw is a separate diagnostic. |
| 22 | **How well can each model find honey?** | Fill the three-model by four-level offline benchmark with matched test results. Report detection by distance, false alarms and median 3D, azimuth and elevation errors. |
| 23 | **Process diagram** | Diagram pending. Show the path from the two input representations to the three perception results. |

Use one matched held-out set per level for all three vision systems. Keep the earlier
static experiment separate from these results. The [study handoff](claude-study-prompt.md)
specifies inputs, comparisons and the data the slides need.

## Act · 3 minutes 15 seconds

| # | Slide | What the audience learns |
|---|---|---|
| 24 | **Act** | Introduce the closed-loop navigation test. |
| 25 | **Can it reach the honey?** | Show the oracle first as the controller reference, followed by the two learned sources feeding the same rule navigator and the direct-action CNN + GRU. Show what one recorded command changes between two consecutive camera frames. |
| 26 | **A wall makes the fly choose a route** | Show why a bearing alone cannot tell the agent which way to go around an obstacle. The teacher gives one action per tick even when several routes could work. |
| 27 | **What happened when the fly drove itself?** | Show one successful rollout and one failure on a harder scene. Explain the direct-action reference. |
| 28 | **Which part of navigation is failing?** | Hold the rules and test scenes fixed. Compare the oracle with the learned perception conditions and identify what each policy receives. |
| 29 | **How often does it reach the honey?** | Show reaches out of all episodes and uncertainty for every policy on Levels 1–4 under matched conditions. Put the oracle reference first. Mark unfinished runs as pending. |

Use the same seeds, scenes, starting poses, tick limit and reach criterion. Keep seed
777 development runs separate from the final holdout. [Modular navigation design](../adr/0038-modular-navigation.md)

## Inspect · 45 seconds

| Slide | Planned content |
|---|---|
| **Four Views of a Run** | Four muted loops for panorama and ground truth, Fly Eye and bearing, visual-pathway activity, and a live episode with controller commands. Match scene, clip and frame IDs where available. |
| **Paired Replay** | Two recorded policies in the same scene from the same starting pose. Point out the first meaningful command difference in the trace. |

The paired replay carries the technical point about connecting an action to the footage. The detailed inspection map lives in the Annex.

## Learned · 2 minutes

| # | Slide | What the audience learns |
|---|---|---|
| 32 | **Learned · What worked?** | The fly-eye encoding carried enough signal to locate honey in simpler scenes. The simulator let us compare representations and controllers under matched conditions. |
| 33 | **What limited the harder runs?** | Distinguish the measured loss in recoverable visual direction from observed navigation failures. Penalizing disagreement with one teacher's route is a hypothesis we can test. |
| 34 | **What would we try next?** | Train and test perception, memory and steering on targeted tasks before combining them. Restore selected visual inputs and remeasure bearing. Add smell to test search under occlusion. Use reward-based training to test route choice when the rollout budget allows. |
| 35 | **Learned diagram** | Diagram pending. Show where the measured limits and proposed follow-up experiments sit. |

Spoken bridge into Act: **“We could estimate where the honey was. Then we put a wall in the way.”**

## Complete system

| # | Slide | What the audience learns |
|---|---|---|
| 36 | **Complete system diagram** | Diagram pending. Wire the chapter diagrams together so the audience can trace observations, labels, model inputs, actions and replay through the system. |


Process implementation update: slide 23 now uses three capability views on one
slide: real circuit assembly, model/learning configuration and JAX/GPU execution.
Four advance clicks include the local architecture and its collapse. Circuit
colours and real anatomical sources are preserved; counts are reconstructed library
unions, before receptor templates. No additional slides.
