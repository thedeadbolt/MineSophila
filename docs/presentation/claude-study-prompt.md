# Prompt for Claude

We are finishing MineSophila for a 15-minute computer vision presentation. Run or assemble the benchmarks below, following the repo’s endgame issue tree and any current run authorizations. Check the latest configs, manifests and completed runs first. Use existing artifacts when their inputs and protocol match. Report partial coverage explicitly so the deck can be filled as results arrive.

## Process · Offline vision

Compare three vision systems on each of Levels 1, 2, 3 and 4.

1. **RGB CNN.** Use the panorama’s RGB values as the reference input. Match the fly-eye CNN’s 64 × 128 × 3 input size, architecture, optimization and frame-level supervision. Align the raster with the fly-eye image’s viewing directions and document the RGB resampling, orientation and handling outside the source camera’s field of view. Record any difference that would affect the comparison.
2. **Fly-eye perception CNN.** Use the same captured frame, encoded by the fixed eye model and rasterized using the repo’s nearest-ommatidium raster. Its three channels are R1–6, R7 and R8. Start from the current perception CNN config and report architecture, parameter count, training budget and targets.
3. **MaleCNS vision.** Feed the same receptor samples into the revised retinotopic input map. Use the vision-only circuit and visual projection neuron readout specified by E1 and E3. Record exact components, graph and input-map hashes, mapped sites by eye, how many inputs use reconstructed or template receptors, trainable parameters, and the training and live inference configs. Confirm cache and live-path parity.

Compare the three with identical train/validation/test scene splits, frame IDs, target labels and input timing within each level. Split by scene or underlying scene seed so related frames cannot cross splits. Evaluate clips in order and reset any recurrent state at clip boundaries. Record whether the experiment trains one model across levels or one per level, and use the same choice for the three arms. Record model capacity, number of updates, training scene counts, and supervision differences. Use E2's data-size evidence where available.

Use the common visibility target from E3 and E5: visible honey with an apparent size of at least 2.5°. Derive the true horizontal bearing from the visible-mask centroid in camera coordinates. Select each model’s cutoff by balanced accuracy on validation and freeze it for all test evaluation. Report the cutoff, search rule and the labels used for live inference. For each model and level, return:

- Counts of validation/test scenes, clips, frames, positive frames and negative frames.
- Balanced accuracy, detection rate (recall), false-alarm rate, and the confusion counts behind them.
- Detection rate and denominators in the **0–6, 6–10 and 10–16 block** bands. Keep any farther frames in a separate band.
- For the main bearing comparison, use the median absolute circular yaw error on the **same ground-truth-positive frames for all three models**, regardless of their visibility calls. Use the direction output before visibility thresholding. Report missing or undefined directions and their counts. For every valid prediction, compute `abs((pred_deg - true_deg + 180) % 360 - 180)`.
- Also report median yaw error on **each model’s correctly detected positives** and the number included. This is the E5 gate metric. Report it alongside recall because it describes a different subset for each model.
- For the Level 1 E5 gate, the fixed-frame hold result through the live code path: 20 held-out approach clips, followed by a 140-tick hold of their last frame. Record detection during the hold and save a failure example if it collapses.

## Act · Closed-loop navigation

Run four policies on each of Levels 1, 2, 3 and 4:

1. Fly-eye perception CNN + rule navigator.
2. MaleCNS honey perception + rule navigator.
3. Oracle perception + rule navigator.
4. End-to-end CNN + GRU on fly-eye receptor images and the configured motion/touch context.

For the two learned modular policies, use the same rule controller and wall/drop clearance CNN. Match distance handling and smoothing so changing the honey visibility and bearing source is the main intervention. If the compared policies differ in distance or smoothing, report that difference and describe the result as a policy comparison. Record exactly what the oracle gets from the simulator and how its visibility signal is defined. Use the same episode starts, target positions, turn offsets, height range and tick budget for all four policies. Record sensing configurations and any differences.

Use seed 777 for development. For the final test, follow E7: seeds **1001, 1002 and 1003**, 20 scenes per seed and per level, for **60 episodes per policy per level**. Freeze configs before those runs. Score reaches using the current rule: visible honey and the eye within 1.5 blocks in 3D of the honey block’s nearest point. Return, per policy and level, **reached / total**, a **95% Wilson interval**, arena exits, and median steps among successful episodes. Preserve per-episode traces and the scene IDs so the comparisons can be paired. Keep old reach-rule runs and any trace rescoring identified as development evidence.

## Deliverables for the slides

Put a concise Markdown summary and two machine-readable tables in a stable, shared location. Return the absolute paths and the exact run/config IDs.

- **Offline table:** one row per model × level, with cutoff, confusion counts, distance-band detection and denominators, false alarms, and both median yaw errors and their denominators. Include signed yaw convention, source report and split identifiers.
- **Live table:** one row per policy × level, with seed set, reached/total, interval, arena exits, median steps, reach-rule version and source summaries.
- **Technical metadata:** input shapes and channels, architecture and parameter counts, dataset counts and splits, model and map versions, training targets, and controller inputs per policy. Export the revised column assignments or a figure that identifies actual site-to-column routing in both eyes.
- **Visual examples:** one labeled frame shared by the three perception models, with RGB/receptor view, ground truth and each predicted score/bearing. For Act, provide paths to one success and one informative failure with matching traces, using the same scene where possible.
- **Status:** enumerate missing cells and why. Keep the earlier static RGB/spatial benchmark and the seed-777 8/20 connectome run separate from these final comparisons.

Use the repo’s [endgame plan](../records/issues/endgame/README.md), [offline gate](../records/issues/endgame/E5.md), [final evaluation protocol](../records/issues/endgame/E7.md), and [navigation design](../adr/0038-modular-navigation.md) as the starting point.
