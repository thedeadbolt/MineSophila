# MineSophila slide plan

This is the current running order for the 15-minute Slidev deck. It has 35 planned slots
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
World slide introduces the labels. The scoring slide uses the aligned mask and known geometry to explain
the prediction targets. [Honey Factory labeling spec](../../packages/honey-factory/docs/spec.md)

## Process · 3 minutes

| # | Slide | What the audience learns |
|---|---|---|
| 15 | **Process** | Introduce the vision experiment and follow it through the offline benchmark. |
| 16 | **Three ways to see the honey** | Compare the RGB control and fly-eye raster under the same CNN design, then show how MaleCNS uses receptor values as inputs to the biological graph. |
| 17 | **How does the eye feed the connectome?** | Trace three real receptor values into the aligned column grid. Explain template inputs for photoreceptors outside the reconstructed volume. |
| 18 | **Can the fly’s wiring carry the signal?** | Locate the optic lobes, name the modeled regions, and explain which connections are fixed, which gains are trained, and where the VPN readout sits. |
| 19 | **Can it see honey? Which way?** | Show the visibility score, selection of a cutoff on validation, and the horizontal bearing shared across models. |
| 20 | **How do we score what it sees?** | Use the visible mask and centroid to show the visibility target, the 2.5° sighting rule and the frame-level metrics. |
| 21 | **How well can each model find honey?** | Fill the three-model by four-level offline benchmark with matched test results. Report detection by distance, false alarms and median bearing error. |
| 22 | **Process diagram** | Diagram pending. Show the path from the two input representations to the three perception results. |

Use one matched held-out set per level for all three vision systems. Keep the earlier
static experiment separate from these results. The [study handoff](claude-study-prompt.md)
specifies inputs, comparisons and the data the slides need.

## Act · 3 minutes 15 seconds

| # | Slide | What the audience learns |
|---|---|---|
| 23 | **Act** | Introduce the closed-loop navigation test. |
| 24 | **Can it reach the honey?** | Introduce four policies: fly-eye CNN + rules, MaleCNS + rules, oracle + rules, and end-to-end CNN + GRU. The oracle is the control for the navigator. |
| 25 | **A wall makes the fly choose a route** | Show why a bearing alone cannot tell the agent which way to go around an obstacle. The teacher gives one action per tick even when several routes could work. |
| 26 | **What happened when the fly drove itself?** | Show one successful rollout and one failure on a harder scene. Explain the direct-action reference. |
| 27 | **Which part of navigation is failing?** | Hold the rules and test scenes fixed. Compare the oracle with the learned perception conditions and identify what each policy receives. |
| 28 | **Live navigation results** | Show reaches out of all episodes and uncertainty for every policy on Levels 1–4 under matched conditions. Mark unfinished runs as pending. |

Use the same seeds, scenes, starting poses, tick limit and reach criterion. Keep seed
777 development runs separate from the final holdout. [Modular navigation design](../adr/0038-modular-navigation.md)

## Inspect · 45 seconds

| # | Slide | What the audience learns |
|---|---|---|
| 29 | **Inspect · Four views of the experiment** | Four silent looping tiles show the Minecraft panorama and ground-truth mask, the fly-eye view and predicted bearing, visual-pathway activity, and a closed-loop run with the controller's action. |
| 30 | **Inspect diagram** | Diagram pending. Show where the four visualizer views tap into the experiment. |

Click any tile to enlarge it. Click outside it or press **Escape** to return to the grid. Name all
four views and enlarge one clip to explain a finding from Act.

## Learned · 2 minutes

| # | Slide | What the audience learns |
|---|---|---|
| 31 | **Learned · What worked?** | The fly-eye encoding carried enough signal to locate honey in simpler scenes. The simulator let us compare representations and controllers under matched conditions. |
| 32 | **What limited the harder runs?** | Distinguish the measured loss in recoverable visual direction from observed navigation failures. Penalizing disagreement with one teacher's route is a hypothesis we can test. |
| 33 | **What would we try next?** | Train and test perception, memory and steering on targeted tasks before combining them. Restore selected visual inputs and remeasure bearing. Add smell to test search under occlusion. Use reward-based training to test route choice when the rollout budget allows. |
| 34 | **Learned diagram** | Diagram pending. Show where the measured limits and proposed follow-up experiments sit. |

Spoken bridge into Act: **“We could estimate where the honey was. Then we put a wall in the way.”**

## Complete system

| # | Slide | What the audience learns |
|---|---|---|
| 35 | **Complete system diagram** | Diagram pending. Wire the chapter diagrams together so the audience can trace observations, labels, model inputs, actions and replay through the system. |
