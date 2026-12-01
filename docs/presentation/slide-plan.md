# MineSophila · presentation revision plan

**Question:** What can the fly’s eye resolve, and how much of that signal can we recover using the fly’s own wiring?

Use Minecraft to establish the experimental setup, spend most of the talk on the vision algorithms and their evaluation, and finish with a paired replay. Rehearse to **14 minutes** under the 15-minute course limit. This plan proposes edits to the [current deck](deck/slides.md). The [results record][results] governs benchmark values.

## Main deck in proposed order

| # | Slide | Action and speaking point |
|---:|---|---|
| 1 | MineSophila | **Keep.** Title and authors. |
| 2 | The Premise | **Refocus.** Introduce the honey search and ask what the eye and wiring each contribute. |
| 3 | Section · Biology | **Keep.** Advance directly. |
| 4 | The Compound Eye | **Keep.** Introduce the ommatidium as a directional sample of light. |
| 5 | The Fly Connectome | **Keep.** Explain what MaleCNS measures: cells, directed connections, and synapse counts. |
| 6 | Section · World | **Keep.** Advance directly. |
| 7 | Why Minecraft? | **Shorten the spoken explanation.** Controlled geometry, lighting, collisions, and repeatable observations. Save full playback for the end. |
| 8 | How We Generate Difficulty Levels | **Keep.** Show how recipes vary occlusion, look-alikes, and nearby geometry, and how seeds make comparisons repeatable. |
| 9 | How We Capture and Label a View | **Refocus.** Six cube faces become a 310° × 160° angular image covering the two-eye field. Explain ray reprojection, depth-tested masks, and ground-truth bearing. |
| 10 | Section · See | **Keep.** Advance directly. |
| 11 | Spatial Encoding | **Keep.** Follow one viewing direction into a Gaussian-weighted neighbourhood on the panorama. |
| 12 | The Spectral Approximation | **Keep.** Carry the same sample through sRGB linearization before averaging and the approximation to R1–6, R7, and R8 catches. |
| 13 | One Fly Eye, Two Camera Formats | **Keep as a short reveal.** The panorama covers directions the narrow camera misses. Skip this reveal if rehearsal runs long. |
| 14 | Section · Process | **Keep.** Advance directly. |
| 15 | Three Vision Models | **Refocus.** RGB CNN vs fly-eye CNN compares encodings under the same CNN design. Fly-eye CNN vs MaleCNS compares readers of the same underlying receptor samples. Show the raster and column-mapped inputs. |
| 16 | How the CNN Finds Honey | **Add.** Animate one shared filter crossing an input patch. Trace strided convolutions to presence and 3D direction. Explain why the direction loss applies only on in-view frames. |
| 17 | Selected Connectome Circuits and Neuron Dynamics | **Revise.** Map ommatidia to anatomical columns. Explain receptor templates where the reconstruction is incomplete. Show one graded recurrent update and unroll a few frames to explain training through time. Use the benchmark vision configuration. |
| 18 | Real Cells and Connected Visual Pathways | **Keep.** Trace one real bilateral pathway and connect visual projection cell activity to the prediction. |
| 19 | Visibility and 3D Direction | **Keep.** Show the two outputs on the real frame used for scoring. |
| 20 | Ground Truth and Vision Scoring | **Keep.** Compare the prediction with the mask and true bearing. Score direction on every in-view frame, including missed detections. |
| 21 | Does It Generalize? · TP7 | **Add.** Show how we split by whole scene, choose the connectome threshold on validation, and use balanced accuracy. Plot the E2 learning curve. |
| 22 | Offline Vision Benchmark | **Revise around a chart.** Compare detection by distance at Levels 1 and 3. Keep the full table available for the incoming export. |
| 23 | How Much Could the Connectome Learn? | **Add.** Draw several connections sharing one learned gain per directed cell-type pair. Show the linear readout from selected visual projection neurons beside the CNN’s learned filter coefficients. Ask whether we constrained the model too tightly. The diagram carries the slide on its own. |
| 24 | Section · Act | **Keep.** Advance directly. |
| 25 | Four Live Navigation Policies | **Keep.** Show the modular swap in honey perception, shared clearance estimates and rules, oracle control, and separate end-to-end CNN + GRU. |
| 26 | Close the Control Loop | **Move before Live Navigation Benchmark.** Follow one observation through eye encoding, perception, and action to the next tick. |
| 27 | Live Navigation Benchmark | **Revise around a chart.** Show reaches on matched held-out scenes and what the shared navigator achieved with privileged perception. Keep the full table available for the incoming export. |
| 28 | Section · Inspect | **Keep.** Advance directly. |
| 29 | Detection by Floor Colour · TP13 | **Add.** Explain how k-means groups floor patches by receptor colour. Plot detections alongside false alarms. Label seed 777 as Level 1 live development. |
| 30 | What Changes the Honey Score? · Saliency | **Add.** Reserve panels for the source image and target mask, CNN input gradients, and MaleCNS receptor gradients. Add an across-clip summary if ready. Write the takeaway after checking the maps. |
| 31 | Inspect · Paired Replay | **Keep and fill.** End with the same scene and starting pose under two policies. Mark the first meaningful difference in predictions or actions, then show the outcomes. |

**Rehearsal checkpoints:** 1:30 through Biology, 3:00 through World, 5:00 through See, 9:50 through Process, 11:40 through Act, 14:00 through Inspect. Dividers get no separate explanation.

## Figures to build

| Slide | Figure | Source and labels |
|---|---|---|
| TP7 generalization | Level 1 and Level 3 learning curves. Number of training scenes on x, balanced accuracy on y. | E2 development with the older eye map. Show individual seed points and the mean when seed data are available. Otherwise use recorded mean ± SD. |
| Offline benchmark | Separate level panels with three model series across the 0–6, 6–10, and 10–16 block bands. Use a common percentage scale. | Recorded test breakdowns. Label 95.1% vs 41.9% for the Level 1 far band. Use scene-level intervals if per-scene records are available. |
| Connectome learning limits | Diagram of tied gains, fixed wiring and signs, and where the linear readout takes its inputs. | Frozen model configuration. Include a probe or gain-sharing inset only if results arrive and can be checked. |
| Live benchmark | Dot-and-interval plot by policy and level, with reach counts and 95% Wilson intervals. | Final seeds 1001–1003. Note the same four Level 3 setup exclusions for every policy. |
| Floor diagnosis | Paired detection and false-alarm marks with cluster swatches and separate denominators. Order by receptor-space brightness. | Seed 777. Show that the darkest group had 100% detection and 100% false alarms. Mark unavailable rates with an em dash. |
| Saliency | Matched source and mask with both maps on comparable eye coordinates. If ready, summarize area-adjusted sensitivity over honey and floor across clips. | Incoming gradient exports. Use the same honey score and document the input history and colour scaling. Use the matched maps alone if the aggregate is delayed. If maps miss the deadline, go from floor diagnosis to replay. |

Export SVG for Slidev and vector PDF for the report. Use consistent model colours and marker shapes. Keep development and held-out estimates visibly labelled. For frame-based uncertainty, resample whole scenes where those records are available.

### Optional follow-ups

- **Frozen-activity probes:** Fit on training scenes, tune on validation, and compare linear and nonlinear probes against the frozen head on held-out scenes.
- **Paired floor swap:** Change floor material with geometry and camera path fixed. Include honey-present and honey-absent scenes and use the same recurrent warm-up. A brightness-only change would answer a separate question.
- **Gain-sharing ablation:** Compare cell-type-pair gains with finer-grained gains using the same wiring, readout, data, and training budget.

The talk is complete with the frozen benchmark, the floor-group association, and the constraints diagram. If a validated follow-up arrives, add at most one inset to the relevant slide or put the full result in the annex. Keep the frozen scores as the main benchmark.

## Annex map

Turn the current Annex divider into a clickable index. Retain the existing annex slide order and group the index links for quick access during Q&A.

| Group | Destinations |
|---|---|
| System | Architecture Maps |
| World and eye | Compose a Scene Recipe · Reuse a Scene Part · Generate Seeded Scenes · Reuse the Eye Sampling Matrix |
| Connectome | Heading, Goal and Action Pathways · Assemble Connectome Circuits · Configure Circuit Dynamics and Learning · Execute on CPU or GPU |
| Control and inspection | Choose a Rule by Priority · Four Views of a Run |

Use stable Slidev route aliases so links survive reordering. Put **Back to Annex Map** in the same corner on every destination. Keep the Architecture Maps × button for the separate action of returning from a module to the architecture overview. Add links for detailed benchmarks when their views are ready. Test every destination and return link in the browser, including presenter mode.

## Implementation order

1. **Set the sequence.** Move Close the Control Loop before Live Navigation Benchmark, add the five slide shells, and turn the Annex divider into the map.
2. **Revise the algorithm slides.** Work through World and See, then the three-model comparison, new CNN slide, recurrent update, and learning-constraints diagram.
3. **Build figures with available data.** E2 curve, offline detection by distance, live success, and floor diagnosis. Keep the full benchmark table placeholders until the exports arrive.
4. **Insert incoming material.** Add saliency, paired replay, and final tables. Add optional analyses only after checking their splits, controls, and results.
5. **Verify the deck.** Build Slidev, check figures at presentation size, try every annex link, export a PDF to check static readability, and rehearse to the checkpoints.

[results]: https://github.com/thedeadbolt/MineSophila/blob/108c569294c8123039e19637cf2ae08e0d8b3bde/docs/reports/2026-11-29-endgame-results.md
