# MineSophila slide plan

This is the current running order for the 15-minute Slidev deck. It has 32 planned slots
including placeholders for the World, See, Process, Inspect, Learned and combined diagrams.
Draw the diagrams after the rest of the deck is finished. The timing estimates cover the content slides. Presentation slots and timing will need review
against the 25-slide target once the diagrams are ready. The [story draft](story.md) and
[earlier visual blueprint](slide-blueprint.md) have background and alternate material.

Follow the signal from **what the fly can see**, to **what the model can recover**, to **whether it can
use that information to reach the honey**.

## Opening, Biology, World, and See · 6 minutes

| # | Slide | What the audience learns |
|---|---|---|
| 1 | **MineSophila** | The project name and who built it. |
| 2 | **A fly in Minecraft** | Putting a fly in a game turned into a question about what it could see and how it could use that information to find honey. |
| 3 | **Biology** | The compound eye and the fly's wiring guide the model. |
| 4 | **The compound eye** | Hundreds of lenslets face different directions. Zoom into one ommatidium to see where its receptor signals come from. |
| 5 | **The fly connectome** | MaleCNS supplies neurons, directed connections and synapse counts. We model how activity moves through the graph. |
| 6 | **World** | Introduce the simulated environment and the experiments it makes possible. |
| 7 | **Why Minecraft?** | Minecraft supplies geometry, rendering and collisions. Honey Factory applies a motor input, advances one tick and captures the next observation. Show the slowed replay. |
| 8 | **We can set up the arena we want to test** | Tune arena size, floor blocks, walls, clutter placement and weather. Click a level image to show its example JSON and command. Seeds let us replay layouts for comparisons. |
| 9 | **How do we capture what the fly can see?** | Ray casts screen viewpoints. Six square views are stitched into a 310° × 160° panorama. The GPU renders the honey with scene depth to get its visible mask and without scene depth to get its unobscured silhouette. Counting the two masks gives a visibility ratio and labels for fully visible, partly hidden and fully occluded targets. |
| 10 | **World implementation** | Diagram pending. Show how scene setup, capture and labeling fit together before introducing the eye and models in later chapters. |
| 11 | **See** | The panorama is the camera input. Next we turn it into the fly model's visual input. |
| 12 | **Which pixels feed one ommatidium?** | Follow one sample through linear light, angular weights, pixel solid angle and the cached sparse sampling matrix. |
| 13 | **What do its photoreceptors respond to?** | Follow the same sample into three receptor values. The before-and-after curves show why we remap pigment sensitivity when the renderer supplies RGB. |
| 14 | **See diagram** | Diagram pending. Show the flow from a panorama to the three receptor values per ommatidium. |

For slide 9, use the real Level 4 example on the slide. It has **3,735 visible pixels out of
4,254 potential honey pixels**, so **88%** of the projected target is visible. If honey would
occupy pixels in an unobscured view but none survive the depth test, the label is **fully
occluded**. The dataset also distinguishes targets that are absent, out of view or subpixel. The
World slide introduces the labels. Slide 15 uses the aligned mask and known geometry to explain
the prediction targets. [Honey Factory labeling spec](../../packages/honey-factory/docs/spec.md)

## Process · 3 minutes

| # | Slide | What the audience learns |
|---|---|---|
| 15 | **Process · Where is the honey?** | Show one labeled frame and a bearing arrow. Define the task as predicting whether honey is visible and estimating its bearing. Introduce balanced accuracy and bearing error before the benchmark. |
| 16 | **From one frame to two predictions** | Trace RGB through convolution and pooling, and receptor values through a graph built from angular neighbours within each eye. Both estimate visibility and a 3D direction from one frame. |
| 17 | **How much can we recover from the fly's view?** | Compare RGB and fly-eye inputs on the same test scenes. Show where the fly eye preserves useful signal and where both inputs struggle. |
| 18 | **Can the fly's wiring carry that information?** | Introduce the separate MaleCNS circuit. Follow raw receptor signals into mapped photoreceptor inputs, through selected lamina and medulla relays and other optic-lobe cells, to a readout on visual projection neurons (VPNs). Name the circuit variant used for the probe on the next slide. |
| 19 | **Where does direction become harder to recover?** | Show a verified raw-receptor stage probe. Alongside it, show that 76.5% of synaptic input to the visual projection neurons came from cells omitted in the earlier circuit. The percentage describes the wiring. The probe measures recoverable direction. |
| 20 | **Process diagram** | Diagram pending. Show where the localization models and the connectome probes read the signal. |

Sources for the results slides are the [static input comparison](../science/per-level-static-input-comparison.md)
and the [optic-lobe circuit analysis](../adr/0036-optic-lobe-columns.md). Verify the probe
against its run and input representation before plotting.

## Act · 3 minutes 15 seconds

| # | Slide | What the audience learns |
|---|---|---|
| 21 | **Act** | Introduce the closed-loop navigation test. |
| 22 | **A wall makes the fly choose a route** | Show why a bearing alone cannot tell the agent which way to go around an obstacle. The teacher gives one action per tick even when several routes could work. |
| 23 | **What happened when the fly drove itself?** | Show what end-to-end imitation achieved on easier scenes and one concrete failure on a harder scene. Use matched runs and a named baseline. |
| 24 | **Which part of navigation is failing?** | Define the comparison before showing results. Keep the controller and start poses fixed. Swap the detector estimate for simulator ground truth to measure what changes when perception is accurate. |
| 25 | **Can the new controller reach the honey?** | Compare success counts by difficulty for end-to-end imitation, the detector with the standard controller and, if available, the same controller with simulator ground truth. Mark unfinished runs as **pending**. |

Use the same scenes, starting poses and success criterion for direct comparisons.
[Modular navigation design](../adr/0038-modular-navigation.md)

## Inspect · 45 seconds

| # | Slide | What the audience learns |
|---|---|---|
| 26 | **Inspect · Four views of the experiment** | Four silent looping tiles show the Minecraft panorama and ground-truth mask, the fly-eye view and predicted bearing, visual-pathway activity, and a closed-loop run with the controller's action. |
| 27 | **Inspect diagram** | Diagram pending. Show where the four visualizer views tap into the experiment. |

Click any tile to enlarge it. Click outside it or press **Escape** to return to the grid. Name all
four views and enlarge one clip to explain a finding from Act.

## Learned · 2 minutes

| # | Slide | What the audience learns |
|---|---|---|
| 28 | **Learned · What worked?** | The fly-eye encoding carried enough signal to locate honey in simpler scenes. The simulator let us compare representations and controllers under matched conditions. |
| 29 | **What limited the harder runs?** | Distinguish the measured loss in recoverable visual direction from observed navigation failures. Penalizing disagreement with one teacher's route is a hypothesis we can test. |
| 30 | **What would we try next?** | Train and test perception, memory and steering on targeted tasks before combining them. Restore selected visual inputs and remeasure bearing. Add smell to test search under occlusion. Use reward-based training to test route choice when the rollout budget allows. |
| 31 | **Learned diagram** | Diagram pending. Show where the measured limits and proposed follow-up experiments sit. |

Spoken bridge into Act: **“We could estimate where the honey was. Then we put a wall in the way.”**

## Complete system

| # | Slide | What the audience learns |
|---|---|---|
| 32 | **Complete system diagram** | Diagram pending. Wire the chapter diagrams together so the audience can trace observations, labels, model inputs, actions and replay through the system. |
