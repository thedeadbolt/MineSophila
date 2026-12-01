# Endgame results: the record behind every number

A running record of the endgame (`docs/records/issues/endgame/`), started 2026-11-28 23:50. Every number
gives where it came from: a run folder under `/mnt/fastvault/minesophila/`, a commit, a
command. It is filled in as each step finishes. It keeps what was measured and how, so any
figure in the presentation can be traced and defended.

**Conventions:**
- **Perception metrics** are the standard ones (ADR 0040, `tasks.perception_score`):
  - honey **in view** = visible and at least 2.5°;
  - **detection** = seen given in view; **false alarms** = seen given not in view;
  - **azimuth, elevation and 3D errors** = medians over every in-view frame, detected or not.
- **Numbers from before 2026-11-28 night** used older definitions and are marked "pre-E1d"
  where quoted.

---

## E1: the eye on the connectome's full column grid (ADR 0039)

**Question:** does every ommatidium reach the connectome?

**Source:**
- `fly-brain` with `receptor_map: column_template` (commits ad1c6a8, ed31887, 8b6396b,
  cc69b63);
- checked by building the model on MaleCNS v1.0 (`connectomes/male-cns-v1.0`) and reading
  the input map's `drive` details.

| | Old map (`retinotopic`), left / right | New map (`column_template`), left / right |
|---|---|---|
| Ommatidia driving the connectome | 569 / 667 of 863 | **863 / 863** of 863 |
| R1–6 photoreceptors driven | 1,107 / 2,237 | 5,160 / 5,178 |
| R7 driven | 542 / 687 | 863 / 863 |
| R8 driven | 624 / 698 | 863 / 863 |

**Why the old map lost a quarter of the eye:**
- the retina is outside the reconstructed volume, so only part of the photoreceptors exist
  (3,377 R1–R6, against about 6 per column);
- the old map went through them.

**The column grid is complete** (columnar cells with `assignedOlHex1/2`):

| | Left | Right |
|---|---|---|
| Columns | 879 | 892 |
| L1 cells | 884 | 892 |
| Mi1 cells | 886 | 887 |

**The fix:**
- one-to-one matching of columns to ommatidia;
- **template photoreceptors** in columns missing them, wired with counts measured on the
  reconstructed ones (Lappalainen et al. 2024);
- R7's multi-column partners (Dm8, Dm9, Tm5) added as the `r7_pathway` component.

**Measured template wiring** (mean synapses per photoreceptor, MaleCNS v1.0). It reproduces
the known pathways:

| Template | Own column | Multi-column |
|---|---|---|
| R1–R6 | L1 31, L2 32 | — |
| R7y | — | Dm8a 46, Tm5a 13, Dm9 12, MeTu3c 9 |
| R7p | — | Dm8b 36, Dm9 17, MeTu3c 16, Tm5b 8, Dm8a 6 |
| R7d (dorsal rim) | — | MeTu2a 23, Dm9 23, Dm2 6, MeTu2b 5, Mi15 5 |
| R8y | L1 9, Mi1 8, Mi4 13, Tm20 11 | Dm9 34, Mi15 21, Tm5c 12 |
| R8p | L1 11, Mi1 11, Mi4 17, Tm20 12 | Dm9 36, Mi15 11, Dm2 8 |

**Templates do not bias the input** (drive parity): photoreceptor synapses into each cell,
for cells fed only by real photoreceptors against cells fed only by templates.

| Pathway | Real only: median (IQR), cells | Template only: median, cells |
|---|---|---|
| R1–6 → L1 | 208 (168–242), 297 | 186, 941 |
| R1–6 → L2 | 219 (174–260), 295 | 192, 930 |
| R8 → Mi1 | 11 (8–13), 1,098 | 8, 399 |
| R8 → Mi4 | 16 (11–21), 1,163 | 13, 388 |

Templates are within the real spread, 10–15% below the median: a stated under-drive.

**Other counts:** 95 reconstructed photoreceptors exceeded the fly's 6/1/1 per column and are
not driven. The 16 left and 29 right edge columns have no ommatidium, and no templates.

## E1c: one pale/yellow map for the eye and the connectome (ADR 0039 amendment 2)

**Source:** `fly-brain derive-eye-subtypes`, writing
`fly_brain/eye_maps/male-cns-v1-subtypes.json` (commits cc69b63, c9d73c9).

| | Count |
|---|---:|
| Real R7/R8 on an ommatidium of their own subtype, before | 900 of 1,713 (**53%**, about chance against fly-vision's random 30/70 draw) |
| After taking the eye's map from this fly | 1,611 of 1,713 (**94%**) |
| Ommatidia set from reconstructed cells | 809 (374 changed) |
| Columns whose R7 and R8 disagree | 3 |

The remaining 102 mismatches are at the dorsal-rim boundary. The rim stays where fly-vision
places it, by elevation, because it anchors the column alignment.

## The connectome perception model (E3)

**Source:** `configs/connectome-perception-visual-v1.json`, built on MaleCNS v1.0 (commit
a1011ff).

| Component | Neurons |
|---|---:|
| Optic-lobe columns | 30,129 |
| Medulla relays | 17,646 |
| Photoreceptors (real + template) | 14,151 |
| Visual projection neurons (readout) | 9,201 |
| Lamina relays | 8,884 |
| R7 pathway | 3,273 |
| **Total** | **83,284** neurons, 1,176,023 synaptic edges |

The model has 13,790 input neurons (photoreceptors driven by the eye), carrying 5,178 distinct
signals: 1,726 ommatidia × 3 channels.

**Training choices, with reasons:** `docs/records/issues/endgame/README.md`, design table.
- wiring fixed, strengths per cell-type pair trained;
- the "visible" label (honey in view at 2.5° or more), the same as the CNN's;
- readout from the VPNs.

## E2: how many scenes per level (learning curve)

**Method** (`tasks.learning_curve`, `learning-curve`):
- the perception CNN (3D direction head, 15,000 steps × 64 frames at every size) trains on
  nested subsets of whole training scenes, seeds 0–2;
- it is scored on each level's fixed test scenes with the standard metrics;
- **stopping rule, set before the results:** a level has enough scenes when doubling them is
  predicted to gain less than max(1 point, the test set's scene-bootstrapped half-width) in
  **both** detection error and balanced error.

**Caches used:** the existing fly-eye caches (fly-vision's random pale/yellow map). This is
ruling 1 of the decision log, 2026-11-28: the curve sizes the data; final models train on the
rebuilt caches.

**Level 1** (`runs/e2-curve/l1-n*-s{0,1,2}`; test set: 57 scenes, 8,453 in-view and 17,763
not-in-view frames). Mean ± sd over 3 seeds (seed = model initialisation and scene subset).

| Train scenes | Detection | False alarms | Balanced accuracy | Azimuth error | Elevation error | Detection at 0–6 / 6–10 / 10–16 blocks |
|---|---|---|---|---|---|---|
| 25 | 85.3 ± 3.2% | 45.5 ± 12.7% | 69.9 ± 4.8% | 3.4 ± 0.9° | 3.3 ± 0.4° | 88.6 / 84.0 / 77.4% |
| 50 | 92.5 ± 0.8% | 44.2 ± 6.4% | 74.2 ± 3.6% | 2.2 ± 0.5° | 1.7 ± 0.3° | 96.6 / 92.1 / 81.7% |
| 100 | 96.8 ± 0.7% | 15.0 ± 8.2% | 90.9 ± 3.8% | 1.3 ± 0.2° | 1.1 ± 0.1° | 99.4 / 98.7 / 86.9% |
| 203, all | 98.7 ± 0.2% | 1.2 ± 0.4% | 98.8 ± 0.2% | 1.1 ± 0.2° | 0.9 ± 0.1° | 99.8 / 99.9 / 94.2% |

- **Test-set precision:** detection's scene-bootstrapped 95% interval at 203 scenes has a
  half-width of 0.8 points, so the stopping threshold is the 1-point floor.
- **The stopping rule as registered** (`runs/e2-curve/summary/learning-curve.md`, unweighted
  least-squares fit):
  - detection error: doubling from 203 gains 0.83 points, so **stop**;
  - balanced error: doubling gains 2.62 points, so **more**, about 812 scenes.
- **That balanced-error fit misses its own last point:** it predicts 6.2% error at 203 scenes,
  against 1.24 ± 0.2% measured. The unweighted fit is pulled by the 25- and 50-scene points
  (30% error with sd up to 5 points), and the curve has a sharp drop between 50 and 100 scenes
  (false alarms 44% → 15%) that a power law does not follow.
- **Checks on the same numbers:**

  | Check | Gain from doubling 203 | Verdict |
  |---|---|---|
  | Fit weighted by each size's seed spread | 0.93 points | stop |
  | Fit in log space | 1.27 points | more |
  | Bound without a model: the error left at 203 | at most 1.24 points | — |

- **Reading:** level 1 is at the edge of the rule. The CNN reaches 98.7% detection and 1.2%
  false alarms on the eye image at 203 scenes, and 94% at 10–16 blocks. The decision is in the
  rulings below (ruling 8).

**Level 3** (`runs/e2-curve/l3-n*-s{0,1,2}`; test set: 120 scenes, 15,547 in-view and
35,867 not-in-view frames). Mean ± sd over 3 seeds.

| Train scenes | Detection | False alarms | Balanced accuracy | Azimuth error | Elevation error | Detection at 0–6 / 6–10 / 10–16 blocks |
|---|---|---|---|---|---|---|
| 25 | 64.4 ± 0.9% | 52.6 ± 3.7% | 55.9 ± 1.5% | 22.5 ± 2.5° | 9.3 ± 0.1° | 68.8 / 59.1 / 56.5% |
| 50 | 71.2 ± 2.5% | 54.4 ± 4.4% | 58.4 ± 1.0% | 17.7 ± 0.8° | 8.5 ± 0.5° | 76.2 / 66.6 / 59.5% |
| 100 | 64.9 ± 1.7% | 39.3 ± 1.4% | 62.8 ± 0.2% | 15.0 ± 1.3° | 7.3 ± 0.4° | 71.1 / 59.5 / 50.2% |
| 200 | 62.1 ± 5.2% | 27.7 ± 5.0% | 67.2 ± 1.0% | 12.2 ± 0.3° | 6.3 ± 0.4° | 70.2 / 55.7 / 42.2% |
| 420, all | 67.1 ± 1.7% | 25.4 ± 3.5% | 70.9 ± 2.2% | 11.0 ± 2.6° | 6.7 ± 2.0° | 74.5 / 60.6 / 50.2% |

- **Test-set precision:** half-width 4.5 points (120 test scenes, large scene-to-scene spread).
- **The stopping rule says enough:**
  - detection error: flat, at a fitted floor of 34%;
  - balanced error: doubling to 840 scenes is predicted to gain 2.9 points of balanced
    accuracy, below the 4.5-point precision of the test set.
  - The weighted and log-space fits agree (2.9 points).
- **Reading:**
  - More level-3 scenes would mainly lower false alarms further. They would not lift detection,
    which stays at about 67% for this CNN at any size measured.
  - Level 3 is limited by the task (look-alikes, structures, occlusion), not by data volume.
  - This CNN does not meet E5's gate on level 3 at any size. That is reported as a limit of the
    reference model, and level 3 is not the 20/20 target.

**Levels 2 and 4:** first batches of 300 scenes each, generation started 2026-11-29 05:21
(`datasets/hybrid-l2-b1`, `hybrid-l4-b1`). **Level 1 top-up:** 300 scenes
(`datasets/hybrid-l1-b2`), decision 8.

## E4 pilot: the cost of training the connectome

**Source:** `runs/connectome-perception/pilot-50-b10` (50 steps, level-1 port cache with the
fly lattice, calibrated visual config, commit 05b6fad).

| | Value |
|---|---|
| Batch 20 × 128 frames | out of GPU memory (8 GB): a 3.85 GiB block (`pilot-50.log`) |
| Batch 10 × 128 frames | trains: **5.9 s per step** |
| Peak host memory | 34.9 GB |
| Wall time, 50 steps with compile and evaluation | 36 min |
| Calibration (ADR 0037) | converged in 7 passes; state spread per component 0.09–0.10 |
| Saturation after 50 steps (share of saturated cells) | at most 2% (visual projection), others 0–1% |
| Loss at step 50 | 1.06 |

The pilot's test score after 50 steps, a sanity check and not a result:
- at 0.5: detection 40.4%, false alarms 2.7%, balanced 68.8%;
- at the validation-selected threshold, 0.05: detection 81.0%, false alarms 40.0%;
- azimuth error 18.5°.

So it learns from the first steps without saturating. The full budget is decision 9.

---

## E4: the connectome perception, trained (level 1)

**Source:** `runs/connectome-perception/e4-full` (commit 1148bf6).
- **Input:** `derived/hybrid-l1-all-receptors-fly/ports-column`, which is level 1 v1 plus the
  b2 top-up.
  - 414 train scenes (1,656 clips used, 153,901 frames);
  - the original 57 test scenes, fixed.
- **Config:** the calibrated visual-only config, batch 10 × 128 frames, 2,000 steps, seed 0.
- **Cost:** wall time 3 h 27 min (5.4–5.8 s per step); peak host memory 42.8 GB.
- **Training:** loss 1.31 → about 0.75 (single-batch values from 0.62 to 1.04 late in
  training). Saturation stayed at 2% or less in every component; it is 0–1% at the end.

**Test, standard metrics (ADR 0040).** 8,453 in-view and 17,763 not-in-view frames.

| | At the validation-selected threshold (0.885) | At 0.5 |
|---|---|---|
| Detection | **64.8%** (scene 95% interval 55.7–73.3) | 85.6% (78.7–91.4) |
| False alarms | **18.9%** | 35.9% |
| Balanced accuracy | **72.9%** | 74.9% |
| Detection 0–6 / 6–10 / 10–16 blocks | 75.7 / 58.3 / 41.9% | 91.4 / 81.8 / 73.5% |
| In-view frames per band | 4,728 / 2,054 / 1,671 | same |
| Azimuth error, median, all in-view | 7.3° | 7.3° |
| Azimuth error, median, detected only | 4.2° (5,475 frames) | 6.1° (7,233) |
| Elevation / 3D error, median | 4.2° / 10.0° (3D p90 54.7°) | same |

- **Against the CNN on the same eye image** (E2, level 1, 203 scenes): detection 98.7%,
  false alarms 1.2%, azimuth 1.1°. The connectome is far below it in detection and false
  alarms; its bearing on in-view frames is usable (7.3°).
- **E5 gate:** the formal check follows (`perception-gate` against the CNN on the same merged
  cache). On these numbers, detection (≥ 95% per band) and false alarms (≤ 5%) fail;
  azimuth (≤ 10°) passes.
- **Decision 11:** this model goes to E6 and E7 as it is.

## E5: the offline gate (level 1), set before results

**Source:** `runs/connectome-perception/e5-gate.md` (`perception-gate`).
- Connectome: `e4-full`, at its validation-selected threshold, 0.885.
- CNN: `runs/perception-benchmark/l1-eye-s0`, the fly-eye CNN at 0.5, trained on the same
  merged level-1 cache (414 train scenes) and tested on the same 57 test scenes.

| Check (limit) | Connectome | CNN |
|---|---|---|
| Detection 0–6 blocks (≥ 95%) | 75.7% FAIL | 99.8% pass |
| Detection 6–10 blocks (≥ 95%) | 58.3% FAIL | 100% pass |
| Detection 10–16 blocks (≥ 95%) | 41.9% FAIL | 95.1% pass |
| False alarms (≤ 5%) | 18.9% FAIL | 0.2% pass |
| Median azimuth error, all in-view (≤ 10°) | 7.3° pass | 1.0° pass |
| **Gate** | **FAIL** | **PASS** |
| Balanced accuracy | 72.9% | 99.3% |
| Median elevation / 3D error | 4.2° / 10.0° | 0.9° / 1.6° |
| 3D error p90 | 54.7° | 3.9° |
| Median azimuth error, detected frames only | 4.2° (5,475 frames) | 1.0° |

- **Reading:**
  - With the same eye image, the same data and the same labels, the CNN sees the honey almost
    perfectly.
  - The connectome's visual system, as modelled, detects it far less often, and worse with
    distance. It also false-alarms on about one frame in five.
  - When it does report the honey, its bearing is usable, 4.2° on its detected frames.
- **Decision 11:** the connectome goes to E6/E7 as it is. This gap is the result.

**Hold test, through the live code path** (`runs/connectome-perception/e5-hold.json`,
`hold-test`):
- **Setup:** 20 held-out approach clips (level-1 test split, honey clearly in view at the
  end, at least 400 visible pixels). Then each clip's last frame is held for 140 ticks.
- **Threshold:** 0.885, as live.

**Result: 85% detected while held, against the gate's 95%, so FAIL.**
- Detection during the clips themselves averages 62%.
- 17 clips hold at 100%; 3 collapse to 0%: `s000060-c02` (staged vision collapsed on this
  scene too), `s000121-c01` and `s000163-c00`.
- Many clips detected only 15–30% of the time during the clip are held at 100%. On a still
  view the readout settles into "seen", so the hold test passes those clips while the
  detection itself is weak.

| Clip | Frames | Detected in clip | Detected while held |
|---|---|---|---|
| s000030-c01 | 75 | 100% | 100% |
| s000060-c00 | 69 | 19% | 100% |
| s000060-c01 | 85 | 28% | 100% |
| s000060-c02 | 74 | 46% | 0% |
| s000084-c00 | 28 | 100% | 100% |
| s000084-c01 | 54 | 98% | 100% |
| s000084-c02 | 51 | 100% | 100% |
| s000084-c03 | 39 | 100% | 100% |
| s000132-c00 | 50 | 100% | 100% |
| s000132-c01 | 64 | 100% | 100% |
| s000007-c02 | 53 | 79% | 100% |
| s000007-c03 | 42 | 76% | 100% |
| s000049-c00 | 85 | 65% | 100% |
| s000049-c01 | 66 | 70% | 100% |
| s000049-c03 | 71 | 65% | 100% |
| s000121-c01 | 57 | 21% | 0% |
| s000121-c02 | 30 | 30% | 100% |
| s000139-c01 | 58 | 22% | 100% |
| s000139-c03 | 82 | 15% | 100% |
| s000163-c00 | 48 | 2% | 0% |

The failure examples are the three collapsed clips. Their frames are in
`datasets/hybrid-l1-v1/slices/*/clips/test/*/<clip>/rgb.mkv`.


## E6: live development runs, level 1, seed 777

**Protocol:**
- 20 scenes, started turned 90°, every episode filmed;
- the #52 reach rule (the eye within 1.5 blocks of the honey block, honey in view);
- at most 200 steps;
- `--no-inputs`.

**Frozen policies** (decision 12). Each session ran in its own game folder (fix of 00:48).

| Policy | Reached | 95% Wilson | Median steps (successes) | Left arena | Source |
|---|---|---|---|---|---|
| Connectome eyes + CNN walls + rules | 10/20 | 30–70% | 38.5 | 0 | `live-final/l1-connectome-s777` |
| Fly-eye CNN + rules | 20/20 | 84–100% | 42.5 | 0 | `live-final/l1-cnn-s777` |
| Oracle + rules | 20/20 | 84–100% | 41.5 | 0 | `live-final/l1-oracle-s777` |
| End-to-end CNN + GRU | 19/20 | 76–99% | 48.0 | 0 | `live-final/l1-end-to-end-s777` |

- **E6 gate (≥ 19/20):** the CNN, the oracle and end-to-end pass; **the connectome fails at
  10/20.**
- **The connectome's 10 misses** all ran out the 200 steps without leaving the arena. Their
  start distances range from 4.6 to 15.9 blocks, so misses are not only far ones.
  - The user, watching live: on some floors (dirt) it goes straight for the honey; on others
    it seems blind.
  - `diagnose-perception` (detection by floor, distance and size) follows on the finished runs.
- **Decision 11:** nothing changes. E7 runs the same policies on seeds 1001–1003.

**Why the connectome misses: the floor.** Source:
`runs/live-final/l1-connectome-s777/diagnosis/report.md` (`diagnose-perception`).
- The percepts are the run's own reports, at its live threshold.
- The floor groups are k-means colour clusters of the floor in the fly-eye image (R1–6, R7,
  R8), fit on the level-1 training frames; F0 is the darkest.

| Floor (fly-eye colour) | In-view ticks | Detected | False alarms | Training frames (share) |
|---|---|---|---|---|
| F0 (11,7,11), darkest | 245 | **100%** | **100%** (41 ticks) | 14% |
| F2 (33,9,38), dark brown | 45 | **87%** | — | 10% |
| F1 (32,9,29) | 178 | 5% | 0% | 14% |
| F3 (55,30,54) | 881 | 12% | 0% | 33% |
| F4 (93,50,82) | 668 | 5% | 0% | 13% |
| F7 (169,102,170), brightest | 342 | **0%** | 0% | 13% |

**Reading:**
- On the darkest floor the readout answers "honey" on every tick, whether the honey is in view
  or not. That is not a detection.
- On the dark brown floor (dirt) it detects: the user saw it head straight for the honey.
- On mid and bright floors it is close to blind, though those floors are well represented in
  training (F3 is 33% of the training frames).
- **Hypothesis, not tested:** the trained VPN readout mostly reports how dark the scene is,
  plus a bright blob on a dark ground, rather than the honey as an object.
- Live detection and bearing are much worse than offline (detection 12–17% per distance band
  against 42–76% offline). The live bearing is scored on every in-view tick, including the
  many undetected ones, so its error is large (26–51° median).


## E7: final evaluation, level 1, held-out seeds 1001–1003

**Protocol:** E6's, unchanged between seeds.
- 20 scenes per seed, 60 episodes per policy, all started turned 90°;
- the #52 reach rule;
- at most 200 steps.

**Source:** `runs/live-final/l1-<policy>-s<seed>`.
- Two parallel workers, each with its own game folder (decision 13).
- The paired scene IDs are in each `episodes.jsonl`.

| Policy | Reached | 95% Wilson | Per seed (1001 / 1002 / 1003) | Median steps (successes) | Left arena |
|---|---|---|---|---|---|
| Connectome eyes + CNN walls + rules | **38/60** (63%) | 51–74% | 13/20 / 12/20 / 13/20 | 35.5 | 0 |
| Fly-eye CNN + rules | **60/60** (100%) | 94–100% | 20/20 / 20/20 / 20/20 | 39.5 | 0 |
| Oracle + rules | **60/60** (100%) | 94–100% | 20/20 / 20/20 / 20/20 | 38.5 | 0 |
| End-to-end CNN + GRU | **57/60** (95%) | 86–98% | 20/20 / 18/20 / 19/20 | 38 | 0 |

- **The headline:** with the fly's own visual circuit as its eyes (MaleCNS v1.0, visual-only,
  every ommatidium on its own column), the fly reaches the honey in **63%** of held-out
  episodes.
  - With a CNN on the same eye image, 100%. The rule controller's ceiling (the oracle) is also
    100%.
  - End-to-end CNN + GRU, without the modular perception, reaches 95%.
- **The connectome-only gap:** the controller, the walls, the starts and the scenes are the
  same for all four. Only the honey perception differs between the connectome and the CNN
  policies.
  - Offline, the connectome detects 65% at its threshold, against the CNN's 99%.
  - Live, the misses follow the floor (E6 diagnosis).
- **Seed 777 (development) against the held-out seeds:**
  - the connectome got 10/20 on 777 and 38/60 held out;
  - no setting changed in between.

## Offline benchmark: the CNN arms on every level (P1)

**Source:** `runs/perception-benchmark/l<level>-{eye,rgb}-s0`, seed 0.
- The same CNN architecture and budget for both arms (`perception-cnn-curve-v1`: 15,000 steps
  × 64 frames, 3D head).
- Each level's own caches, with the same scene splits for both arms.
- **Fly-eye:** the receptor raster, 64 × 128 × 3 (R1–6, R7, R8, this fly's pale/yellow map).
- **RGB:** the panorama downscaled by 20 (64 × 124 × 3), with no ommatidial resampling.
- **Data per level:**
  - level 1: v1 + top-up (414 train scenes);
  - level 2: 211 train scenes;
  - level 3: 420 train scenes;
  - level 4: 157 train scenes (230 of 300 generated before the crash).
- Threshold 0.5; standard metrics (ADR 0040). The RGB level-3 run predates the detected-only
  yaw field, so that cell is empty.

| Level | Model | Detection | 0–6 / 6–10 / 10–16 blocks | False alarms | Balanced | Azimuth, all in view | Azimuth, detected only | In-view / not-in-view frames |
|---|---|---|---|---|---|---|---|---|
| 1 | Fly-eye CNN | 98.9% | 99.8 / 100.0 / 95.1 | 0.2% | 99.3% | 1.0° | 1.0° | 8453 / 17763 |
| 1 | RGB CNN | 99.9% | 99.9 / 100.0 / 100.0 | 0.0% | 100.0% | 0.8° | 0.8° | 8453 / 17763 |
| 2 | Fly-eye CNN | 78.3% | 88.2 / 72.3 / 61.3 | 32.9% | 72.7% | 10.1° | 7.6° | 8995 / 14586 |
| 2 | RGB CNN | 87.4% | 94.5 / 86.7 / 70.3 | 27.8% | 79.8% | 3.8° | 3.2° | 8995 / 14586 |
| 3 | Fly-eye CNN | 69.0% | 77.9 / 58.7 / 52.7 | 26.2% | 71.4% | 8.5° | 6.2° | 15547 / 35867 |
| 3 | RGB CNN | 71.3% | 81.7 / 60.8 / 49.3 | 13.1% | 79.1% | 5.9° | nan° | 15547 / 35867 |
| 4 | Fly-eye CNN | 69.4% | 70.9 / 66.5 / 67.6 | 31.4% | 69.0% | 9.9° | 7.9° | 7788 / 9947 |
| 4 | RGB CNN | 82.1% | 86.3 / 77.0 / 72.4 | 27.0% | 77.6% | 6.3° | 5.1° | 7788 / 9947 |

The MaleCNS connectome row per level is added as each P2 run finishes. Level 1: 64.8%
detection, 18.9% false alarms, 7.3° (E4).

## P2: the connectome perception on level 3

**Source:** `runs/connectome-perception/p2-l3-full`, gate `p2-l3-gate.md`.
- **Training:** the calibrated visual config, batch 10 × 128 frames, 1,500 steps (decision
  14). With the OOM-resume it got 1,501 updates.
- **Data:** level 3's 420 train scenes; tested on its 120 test scenes (51,414 frames).
- **Cost:** about 2.4 h of training plus 0.8 h of evaluation; peak host memory 42.7 GB.
- **Training loss** (log): 1.23 at step 50, about 0.8–0.9 later. Saturation stayed at 1% or
  less.

| Test, standard metrics | At the validation threshold (0.95) | At 0.5 | Gate |
|---|---|---|---|
| Detection | 47.5% | 69.1% | FAIL |
| Detection 0–6 / 6–10 / 10–16 blocks | 47.4 / 50.5 / 43.1% | | FAIL |
| False alarms | 48.0% | 73.2% | FAIL |
| Balanced accuracy | **49.8%** | 47.9% | |
| Median azimuth error | 12.5° | | FAIL (≤ 10°) |

- **Reading:** on level 3 the connectome's honey readout is at chance. The threshold selected
  on validation sits at the edge of the search (0.95), so the output carries no usable
  information.
  - The fly-eye CNN on the same level reaches 71.4% balanced and 69% detection; it fails E5
    too.
  - The RGB CNN reaches 79.1%.
- **Decision 11:** reported as is. Level 3's live runs use this model.

## P3: live runs, level 3 (development seed 777; held-out seeds 1001–1003)

**Protocol:** E6/E7's.
- 20 scenes per seed, started turned 90°, at most 200 steps.
- The frozen level-3 policies: connectome `p2-l3-full`, CNN `l3-eye-s0`, the oracle, and the
  end-to-end CNN + GRU trained on level 3 before E1c.
- Two workers, each in its own game folder.

**Source:** `runs/live-final/l3-<policy>-s<seed>`.

**Not run (`RESET:INVALID_REQUEST`):** the game could not set those scenes up, so they are left
out of the denominators.
- The same 4 scenes for every policy: seed 1002, scenes 3, 5 and 18, and seed 1003, scene 2.
  So the comparison is paired on 56 held-out scenes.

**Left the arena (`OUT_OF_ARENA`):** a miss, and counted as one.

| Policy | Seed 777 | Held out: reached | 95% Wilson | Per seed (1001 / 1002 / 1003) | Median steps (successes) | Left arena | Not run |
|---|---|---|---|---|---|---|---|
| Connectome eyes + CNN walls + rules | 6/20 | **14/56** (25%) | 16–38% | 7/20 / 3/17 / 4/19 | 53.0 | 1 | 4 |
| Fly-eye CNN + rules | 14/20 | **32/56** (57%) | 44–69% | 14/20 / 8/17 / 10/19 | 53.5 | 0 | 4 |
| Oracle + rules | 20/20 | **49/56** (88%) | 76–94% | 17/20 / 16/17 / 16/19 | 40 | 0 | 4 |
| End-to-end CNN + GRU | 6/20 | **19/56** (34%) | 23–47% | 8/20 / 7/17 / 4/19 | 59 | 25 | 4 |

- **Reading:**
  - Level 3 is hard for every perception. The oracle reaches 88% held out, so the controller
    alone loses about 12%.
  - The CNN eyes reach 57%; the connectome eyes 25%. Offline the connectome was at chance
    (P2), so its live successes likely come from wandering close; the rules approach on any
    report.
  - The end-to-end CNN + GRU often walks out of the arena (25 of its level-3 episodes). It was
    trained before E1c, on the random pale/yellow map.

## Distance: perception and success by how far the honey is

**Offline detection by distance** (test, standard metrics, each model at its own threshold):
- connectome: `e4-full`, `p2-l3-full`;
- CNNs: `l<level>-{eye,rgb}-s0`.

| Level | Distance (blocks) | In-view frames | Connectome | Fly-eye CNN | RGB CNN |
|---|---|---|---|---|---|
| 1 | 0–6 | 4,728 | 75.7% | 99.8% | 99.9% |
| 1 | 6–10 | 2,054 | 58.3% | 100% | 100% |
| 1 | 10–16 | 1,671 | 41.9% | 95.1% | 100% |
| 3 | 0–6 | 9,148 | 47.4% | 77.9% | 81.7% |
| 3 | 6–10 | 3,978 | 50.5% | 58.7% | 60.8% |
| 3 | 10–16 | 2,421 | 43.1% | 52.7% | 49.3% |

**Live: honey reached by start distance,** on the held-out seeds 1001–1003. The scenes the game
could not set up are excluded; there were no starts beyond 16 blocks.

| Level | Start distance | Connectome | CNN | Oracle | End-to-end |
|---|---|---|---|---|---|
| 1 | 0–6 | 18/23 (78%) | 23/23 | 23/23 | 23/23 |
| 1 | 6–10 | 10/16 (62%) | 16/16 | 16/16 | 13/16 |
| 1 | 10–16 | 10/21 (48%) | 21/21 | 21/21 | 21/21 |
| 3 | 0–6 | 8/20 (40%) | 15/20 (75%) | 17/20 | 5/20 |
| 3 | 6–10 | 2/13 (15%) | 7/13 (54%) | 12/13 | 8/13 |
| 3 | 10–16 | 4/23 (17%) | 10/23 (43%) | 20/23 | 6/23 |

**Reading:**
- On level 1, the fly-eye CNN detects 95% at 10–16 blocks and reaches every far honey. So the
  fly's eye input resolves a distant honey, and the limit is the connectome model.
- On level 3, every learned perception fades with distance, while the oracle holds at 85–92%.
  Level 3's difficulty is perception.

## P2: the connectome perception on level 2

**Source:** `runs/connectome-perception/p2-l2-full`, gate `p2-l2-gate.md`.
- **Training:** the calibrated visual config, batch 10 × 128 frames, 1,500 steps (decision 14).
- **Data:** level 2's 211 train scenes; tested on its 60 test scenes (8,995 in-view and 14,586
  not-in-view frames).
- **Cost:** 3.1 h in total; peak host memory 37 GB.
- **Training:** loss 1.51 at step 50, about 0.8–1.0 later. Saturation at most 5% early,
  then 1–2%.

| Test, standard metrics | At the validation threshold (0.41) | At 0.5 | Gate |
|---|---|---|---|
| Detection | 91.0% | 86.5% | |
| Detection 0–6 / 6–10 / 10–16 blocks | 94.2 / 89.3 / 85.1% | | FAIL (≥ 95% each) |
| False alarms | 61.8% | 54.2% | FAIL |
| Balanced accuracy | **64.6%** | 66.2% | |
| Median azimuth error, all in view / detected only | 13.8° / 13.4° | | FAIL (≤ 10°) |

- **Reading:** the readout answers "honey" most of the time. Detection is high only because
  false alarms are too: 62%. Balanced accuracy is 64.6%.
- **For comparison, on the same level:** the fly-eye CNN reaches 72.7% balanced (78.3%
  detection, 32.9% false alarms) and the RGB CNN 79.8%.
- **Decision 11:** reported as is.

## Why the connectome misses: floor brightness (held-out live runs, pooled)

**Source:** `runs/live-final/l<level>-<policy>-s100<1,2,3>/diagnosis/diagnosis.json`
(`diagnose-perception`), pooled over seeds 1001–1003.
- The percepts are each run's own reports, at its live threshold.
- The floor groups are k-means clusters of the floor's colour in the fly-eye image (R1–6, R7,
  R8), fit on that level's training frames, so the groups are the same across seeds.
- Counts are ticks, not episodes.

**Level 1:**

| Floor (darkest first) | Connectome: detected | Connectome: false alarms | CNN: detected | CNN: false alarms |
|---|---|---|---|---|
| F0 (11,7,11) | 100% of 657 | 100% of 60 | 100% of 281 | — |
| F1 (32,9,29) | 22% of 1,525 | 0% of 157 | 99% of 650 | — |
| F2 (33,9,38) | 82% of 356 | — | 100% of 335 | — |
| F3 (55,30,54) | 22% of 1,910 | 0% of 322 | 100% of 873 | — |
| F4 (93,50,82) | 25% of 255 | 0% of 21 | 100% of 113 | — |
| F5 (99,58,98) | 63% of 19 | — | 100% of 19 | — |
| F7 (169,102,170) | 3% of 784 | 0% of 88 | 97% of 229 | — |

**Level 3:**

| Floor (darkest first) | Connectome: detected | Connectome: false alarms | CNN: detected | CNN: false alarms |
|---|---|---|---|---|
| F0 (11,7,11) | 0% of 498 | 0% of 773 | 71% of 417 | 36% of 773 |
| F1 (32,9,32) | 3% of 2,175 | 5% of 1,500 | 61% of 1,120 | 27% of 1,154 |
| F2 (51,27,50) | 50% of 1,163 | 49% of 1,151 | 72% of 936 | 32% of 1,015 |
| F3 (63,36,60) | 69% of 402 | 62% of 430 | 76% of 412 | 33% of 246 |
| F4 (90,49,82) | 88% of 147 | 82% of 535 | 81% of 169 | 41% of 361 |
| F5 (129,73,121) | 87% of 119 | 71% of 78 | 76% of 21 | 50% of 10 |
| F6 (164,86,140) | 90% of 196 | 80% of 127 | 81% of 59 | 46% of 41 |
| F7 (169,102,169) | 95% of 62 | 90% of 68 | 85% of 140 | 60% of 72 |

**Level 2** (diagnosed 13:43; same method):

| Floor (darkest first) | Connectome: detected | Connectome: false alarms | CNN: detected | CNN: false alarms |
|---|---|---|---|---|
| F0 (11,7,11) | 99% of 813 | 96% of 118 | 59% of 532 | 60% of 104 |
| F1 (32,9,30) | 96% of 1,870 | 96% of 360 | 54% of 1,829 | 52% of 272 |
| F2 (49,23,43) | 59% of 304 | 43% of 103 | 61% of 85 | 0% of 1 |
| F3 (52,29,52) | 78% of 942 | 76% of 206 | 59% of 654 | 21% of 63 |
| F4 (62,35,60) | 88% of 322 | 69% of 132 | 86% of 290 | 69% of 13 |
| F5 (82,46,77) | 95% of 59 | 100% of 7 | 35% of 37 | 0% of 3 |
| F6 (95,51,85) | 88% of 132 | 78% of 41 | 46% of 147 | 33% of 43 |
| F7 (167,98,163) | 37% of 547 | 24% of 80 | 80% of 388 | 57% of 51 |

Level 2's reading:
- On the dark floors (F0, F1) the connectome says "honey" on 96–99% of ticks, honey or not.
- **The fly-eye CNN also loses its discrimination there, live:** detection 54–59% against false
  alarms 52–60% on F0 and F1. Level 2's clutter breaks the CNN's live perception on dark
  floors too, consistent with its 59% live success and 32.9% offline false alarms.
- So the floor shortcut is strongest in the connectome, but on level 2 it is not exclusive to it.

**Reading: a brightness shortcut.**
- On every floor of both levels, the connectome's rate of saying "honey" is about the same
  whether or not honey is in view: detection and false alarms move together.
- What its output follows is the floor's brightness:
  - on level 1 it says "honey" on the darkest floor and almost never on the brightest;
  - on level 3 the dependence reverses, rising from 0% on the darkest floor to about 90% on
    the brightest.
- The CNN on the same eye image detects on every floor: 97–100% on level 1 and 61–85% on
  level 3, with false alarms independent of the floor on level 1.
- So the trained connectome readout learned a scene-brightness cue that happens to correlate
  with honey in each level's training data, not the honey as an object. This is the
  pre-model, exploratory explanation (k-means; TP13). The gradient saliency
  (`runs/saliency`, tonight) is the post-model one.

## E2, closed: the level-1 doubling check, and the level-2/4 curves (seed 0, decision 15)

**Level 1, measured instead of extrapolated (decision 8).** Fly-eye CNN, seed 0, on the merged
level-1 cache, with the same fixed 57 test scenes:
- **203 scenes:** `runs/e2-curve-fly/l1-n203-s0`, a seeded subset;
- **414 scenes (all):** `runs/perception-benchmark/l1-eye-s0`.

| Train scenes | Detection (scene 95% CI) | False alarms | Balanced | Detection at 10–16 blocks | Azimuth |
|---|---|---|---|---|---|
| 203 | 98.5% (97.3–99.5) | 1.10% | 98.72% | 94.1% | 1.3° |
| 414 | 98.9% (98.2–99.5) | 0.20% | 99.35% | 95.1% | 1.0° |

- **Result:** doubling gained 0.63 points of balanced accuracy and 0.4 of detection, under
  the rule's 1-point threshold.
- **So:** level 1 was at its data plateau. The registered fit's "812 scenes" was an artefact
  of the misfit, as decision 8 suspected. The connectome trained on the 414 scenes anyway.

**Levels 2 and 4** (`runs/e2-curve-l2-l4/report/learning-curve.md`). Fly-eye CNN, seed 0, on
nested subsets of each level's batch.
- **Level 2** (60 test scenes):

  | Train scenes | 25 | 50 | 100 | 211 |
  |---|---|---|---|---|
  | Balanced accuracy | 59.7% | 58.7% | 53.3% | 72.7% |

  - Doubling from 211 is predicted to gain 2.6 points of balanced accuracy.
  - The test set's precision (half-width) is 5.4 points, so: **enough.**
- **Level 4** (50 test scenes, 230 scenes generated):

  | Train scenes | 25 | 50 | 100 | 157 |
  |---|---|---|---|---|
  | Balanced accuracy | 58.6% | 60.6% | 67.5% | 69.0% |

  - Doubling from 157 is predicted to gain 3.4 points.
  - The precision is 7.5 points, so: **enough.**
- **Caveats:**
  - One seed per point, so the curves are noisier than levels 1 and 3's (three seeds).
  - The thresholds are wide because the test sets are small. "Enough" here means more data
    would not show at this test precision, not that the level is solved. Detection stays at
    about 70–80%, limited by the task.

## P3: live runs, level 2 (development seed 777; held-out seeds 1001–1003)

**Protocol:** E6/E7's: 20 scenes per seed, started turned 90°, at most 200 steps.
- **Frozen policies:**
  - connectome `p2-l2-full`, CNN `l2-eye-s0`, the oracle;
  - the end-to-end CNN + GRU trained on level 2 with this fly's eye map
    (`runs/level2-cnn/cnn-gru-eye-fly-s0`; decision 15).
- **Source:** `runs/live-final/l2-<policy>-s<seed>`. Two workers, each in its own game folder.

**Not run (`RESET:INVALID_REQUEST`): 27 of 80 scenes,** about a third, against 4 of 80 on
level 3.
- The same scenes for every policy on each seed, so the comparison is paired: 41 held-out
  scenes and 12 on seed 777.
- The game rejects many level-2 layouts at live setup. Data generation retries a scene up to 4
  times; the live reset does not retry.
- Level 2's live numbers therefore rest on fewer episodes, and their intervals are wider.

**Left the arena:** a miss, counted as one.

| Policy | Seed 777 | Held out: reached | 95% Wilson | Per seed (1001 / 1002 / 1003) | Median steps (successes) | Left arena | Not run |
|---|---|---|---|---|---|---|---|
| Connectome eyes + CNN walls + rules | 3/12 | **18/41** (44%) | 30–59% | 5/12 / 6/15 / 7/14 | 75.0 | 0 | 27 |
| Fly-eye CNN + rules | 8/12 | **24/41** (59%) | 43–72% | 6/12 / 10/15 / 8/14 | 46.5 | 3 | 27 |
| Oracle + rules | 12/12 | **41/41** (100%) | 91–100% | 12/12 / 15/15 / 14/14 | 45 | 0 | 27 |
| End-to-end CNN + GRU (trained on level 2, this fly's eye map) | 7/12 | **18/41** (44%) | 30–59% | 5/12 / 5/15 / 8/14 | 48.5 | 8 | 27 |

**By start distance** (held out; reached / run):

| Policy | 0–6 blocks | 6–10 | 10–16 | 16+ |
|---|---|---|---|---|
| connectome | 4/10 (40%) | 8/14 (57%) | 6/17 (35%) | 0/0 |
| cnn | 10/10 (100%) | 10/14 (71%) | 4/17 (24%) | 0/0 |
| oracle | 10/10 (100%) | 14/14 (100%) | 17/17 (100%) | 0/0 |
| end-to-end | 6/10 (60%) | 7/14 (50%) | 5/17 (29%) | 0/0 |

**Reading:**
- The oracle reaches every honey, so level 2's difficulty is perception.
- The CNN eyes reach 59%. The connectome eyes and end-to-end reach 44% each; their intervals
  overlap the CNN's on these 41 episodes.
- The connectome is relatively better here than on levels 1 and 3. Offline it said "honey" on
  most frames (62% false alarms), and an always-on approach with the rule controller still
  reaches honey that is in reach.

## Floors: what a model that ignores the image scores (offline)

**Detection (balanced accuracy): 50%, for any classifier that ignores its input.** If it says
"honey" with a fixed probability q whatever it sees, then detection = q, false alarms = q, and
balanced accuracy = (q + 1 − q) / 2 = 0.5. That is why balanced accuracy, not accuracy, is
reported.

**Bearing (median azimuth error, in-view test frames): the best constant guess.** It is
computed from the labels only (`dataset.direction`, the standard in-view rule), with no model.

| Level | In-view test frames | "Always straight ahead" (0°) | Best constant | Uniform random |
|---|---|---|---|---|
| 1 | 8,453 | **4.2°** | 0°: 4.2° | 90° |
| 2 | 8,995 | **4.3°** | 0°: 4.3° | 90° |
| 3 | 15,547 | **11.3°** | −1°: 11.2° | 90° |
| 4 | 7,788 | **20.9°** | +9°: 19.5° | 90° |

**Against the floor:**

| Level | Fly-eye CNN | Connectome (all in view) | Connectome (detected only) | Blind "ahead" |
|---|---|---|---|---|
| 1 | 1.0° | 7.3° | 4.2° | 4.2° |
| 2 | 10.1° | 13.8° | 13.4° | 4.3° |
| 3 | 8.5° | 12.5° | 12.6° | 11.3° |

- **A correction to earlier statements in this record:**
  - The connectome's bearing does not beat the blind "always ahead" guess on any level. On
    level 1 its detected-frame 4.2° equals the blind floor exactly.
  - Earlier readings called its bearing "usable" (E4, E5, E6). That is withdrawn: it carries no
    information beyond "ahead".
- **The E5 azimuth check (median ≤ 10°) is too weak.** The blind guess passes it on levels 1
  and 2. The connectome's only E5 "pass" (7.3° on level 1) is therefore not evidence of
  bearing.
- **The CNN's bearing is real:** 1.0° against 4.2° on level 1, 8.5° against 11.3° on level 3.
  On level 2 its median (10.1°) is worse than the blind guess; its errors come from frames where
  the honey is off-axis or the frame is cluttered.
- **Why the floor is low:** on in-view frames the honey is usually ahead, because approach clips
  steer toward it. Any bearing metric must be read against this floor.

## Direction in 3D against the blind baseline (the headline bearing metric)

**The metric:** the median 3D angle between the predicted and the true honey direction, over
every in-view test frame (ADR 0040 `angular_error_deg`).
- **The blind baselines** come from the labels only:
  - "ahead, level" is the direction (1, 0, 0);
  - "best constant" is the single direction that minimises the median error.
- **Skill** = 1 − model error / best-constant error: 0 is no better than blind, 1 is perfect.

**Why 3D and not azimuth:**
- The honey is somewhere in 3D: 0–2 blocks high, against the eye's 1.62.
- In 3D the blind floor is 15–32°, far from zero, so the metric discriminates.
- Azimuth alone has a near-zero floor on this benchmark: in-view honey is mostly ahead.
- Azimuth is still what the navigator turns by, so it is reported separately and judged
  off-axis.

| Level | In-view frames | Blind "ahead, level" | Blind best constant | Connectome | Fly-eye CNN | RGB CNN |
|---|---|---|---|---|---|---|
| 1 | 8,453 | 19.3° | 19.3° | 10.0° (skill +0.48) | 1.6° (+0.92) | 1.2° (+0.94) |
| 2 | 8,995 | 20.4° | 15.0° | 16.7° (−0.12) | 11.2° (+0.25) | 5.0° (+0.66) |
| 3 | 15,547 | 25.1° | 24.5° | 20.4° (+0.17) | 11.7° (+0.52) | 8.2° (+0.66) |
| 4 | 7,788 | 34.5° | 32.4° | 21.8° (+0.33) | 14.0° (+0.57) | 8.5° (+0.74) |

**Reading:**
- **Level 1:** the connectome carries real 3D direction (+0.48). Its azimuth adds nothing
  beyond "ahead" (floors section), so that information is mostly vertical: where the honey
  sits against the floor.
- **Level 2:** no better than blind (−0.12).
- **Level 3:** slightly better than blind (+0.17).
- **The CNNs:** well above blind on every level. The RGB input leads, and its margin grows with
  clutter (levels 2–4).

**This amends the floors section:** "carries no information beyond ahead" holds for the
connectome's azimuth, not for its 3D direction on level 1.

## The four learning curves together (for the slides)

**Figure:** `runs/e2-curve-all/report/learning-curve.png`, from `learning-curve` on links to
every curve run. Balanced error against train scenes, log scale; each level's power-law fit is
dashed, in its own colour.

| Level | Points (train scenes) | Seeds | Eye map in the caches |
|---|---|---|---|
| 1 | 25, 50, 100, 203 | 3 | the old random pale/yellow map (ruling 1) |
| 2 | 25, 50, 100, 211 | 1 | this fly's map |
| 3 | 25, 50, 100, 200, 420 | 3 | the old random map (ruling 1) |
| 4 | 25, 50, 100, 157 | 1 | this fly's map |

**Caveats to state with the figure:**
- **Level 1:** the fit's "more, about 812 scenes" is the registered fit's artefact. The doubling
  check (203 → 414 scenes, this fly's map) gained 0.6 points: level 1 is on its plateau (E2,
  closed).
- **Level 2's 100-scene point (balanced error 0.47)** is a single-seed outlier. Levels 2 and 4
  have one seed per point.
- **Levels 1 and 3 used the old eye map; levels 2 and 4 the current one.** The map changes the
  R7/R8 subtype of 374 of 1,726 ommatidia, not the scenes.

## P2: the connectome perception on level 4

**Source:** `runs/connectome-perception/p2-l4-full`, gate `p2-l4-gate.md`.
- **Training:** the calibrated visual config, batch 10 × 128 frames, 1,500 steps.
- **Data:** level 4's 157 train scenes (230 of 300 were generated before the crash); tested on
  50 test scenes (7,788 in-view and 9,947 not-in-view frames).
- **Cost:** 2.8 h in total; peak host memory 35.6 GB. Final loss 0.72; saturation 0–1%.

| Test, standard metrics | At the validation threshold (0.525) | At 0.5 |
|---|---|---|
| Detection | 61.6% | 64.0% |
| Detection 0–6 / 6–10 / 10–16 blocks | 62.5 / 64.9 / 52.4% | |
| False alarms | 39.0% | 41.4% |
| Balanced accuracy | **61.3%** | 61.3% |
| Median azimuth / elevation / 3D error | 15.0° / 9.4° / 21.8° | |

- **The gate:** fails detection and false alarms. The azimuth check fails too (15.0° > 10°).
- **3D direction:** 21.8° against the blind best constant of 32.4°, a skill of +0.33.
- **For comparison:** the fly-eye CNN reaches 69.0% balanced and 14.0° (+0.57); the RGB CNN
  77.6% and 8.5° (+0.74).
- **Decision 11:** reported as is. Level 4's live runs use this model (started 16:14).

## P3: live runs, level 4 (development seed 777; held-out seeds 1001–1003), with the floor control

**Protocol:** E6/E7's: 20 scenes per seed, started turned 90°, at most 200 steps.
- **Frozen policies:**
  - connectome `p2-l4-full`, CNN `l4-eye-s0`, the oracle;
  - end-to-end `level4-cnn/cnn-gru-eye-fly-s0` (trained on level 4 with this fly's eye map);
  - the floor, `blind-rules-level4-final` (decision 16).
- **Sessions:** level 4's live pair and the floor control ran as four games at once, each in its
  own game folder (decision 18).
- **Not run:** 6 scenes, the same for every policy, so the comparison is paired on 54
  held-out scenes.

| Policy | Seed 777 | Held out: reached | 95% Wilson | Per seed (1001 / 1002 / 1003) | Median steps (successes) | Left arena | Not run |
|---|---|---|---|---|---|---|---|
| Blind + rules (floor) | 2/20 | **5/54** (9%) | 4–20% | 1/16 / 1/18 / 3/20 | 90 | 3 | 6 |
| Connectome eyes + CNN walls + rules | 4/20 | **16/54** (30%) | 19–43% | 7/16 / 4/18 / 5/20 | 66.0 | 3 | 6 |
| Fly-eye CNN + rules | 12/20 | **30/54** (56%) | 42–68% | 10/16 / 11/18 / 9/20 | 67.0 | 1 | 6 |
| Oracle + rules (ceiling) | 10/20 | **39/54** (72%) | 59–82% | 12/16 / 14/18 / 13/20 | 44 | 0 | 6 |
| End-to-end CNN + GRU (trained on level 4) | 11/20 | **33/54** (61%) | 48–73% | 11/16 / 12/18 / 10/20 | 55 | 6 | 6 |

**Reading:**
- Searching alone reaches 9%; perfect perception with the same controller reaches 72%, so level
  4's structures cost the controller about a quarter.
- **The connectome eyes reach 30%:** above the floor, below the CNN eyes (56%).
- **End-to-end (61%) is level 4's best learned policy,** the only level where it passes the CNN
  + rules policy.

## Saliency: where each model looks (TP13, post-model explanation)

**Source:** `runs/saliency/l<level>/saliency.{md,json,png}` (`saliency`, commits 5b4bbfc and
c6fae41).
- **Frames:** 24 test approach clips per level; the last frame with the honey in view.
- **CNN maps:** the gradient of the presence logit with respect to the fly-eye image (Simonyan
  et al. 2014), and Grad-CAM on the last convolution (Selvaraju et al. 2017).
- **Connectome map:** the gradient of its presence readout with respect to every photoreceptor
  input over the clip, carried back to the ommatidia through the linear input map and drawn on
  the same raster.
- **Score:** "on target" is the share of each map's mass within 10° of the true honey
  direction. Chance is the share of the image that lies within those 10°.

| Level | Chance | CNN gradient | CNN Grad-CAM | Connectome gradient |
|---|---|---|---|---|
| 2 | 0.008 | 0.026 (3.3×) | 0.014 (1.8×) | 0.013 (1.6×) |
| 4 | 0.009 | 0.029 (3.2×) | 0.016 (1.8×) | 0.012 (1.3×) |
| 1 | 0.008 | 0.051 (6.6×) | 0.008 (1.0×) | 0.014 (1.8×) |
| 3 | 0.008 | 0.031 (3.9×) | 0.021 (2.6×) | 0.011 (1.3×) |

**Reading:**
- The CNN's input sensitivity concentrates on the honey, at about 3× chance.
- The connectome's is close to chance and, in the figures, spread over the lower visual field:
  the floor. That is the post-model counterpart of the floor-brightness shortcut found by the
  k-means analysis.
- **Grad-CAM is coarse here:** a 4 × 8 grid after four stride-2 convolutions on 64 × 128. The
  gradient maps are the primary visual.

## Navigation, all levels, between the floor and the ceiling (held-out seeds 1001–1003)

**Source:** `runs/live-final/l<level>-<policy>-s<seed>/episodes.jsonl`, decision 16 (the floor),
pooled over the held-out seeds.
- Scenes the game could not set up are excluded; they are the same for every policy on each
  level, so the comparison is paired.
- Walking out of the arena counts as a miss.

| Policy | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|
| Blind + rules (floor) | 14/60 (23%) | 3/41 (7%) | 3/56 (5%) | 5/54 (9%) |
| Connectome + rules | 38/60 (63%) | 18/41 (44%) | 14/56 (25%) | 16/54 (30%) |
| End-to-end CNN + GRU | 57/60 (95%) | 18/41 (44%) | 19/56 (34%) | 33/54 (61%) |
| Fly-eye CNN + rules | 60/60 (100%) | 24/41 (59%) | 32/56 (57%) | 30/54 (56%) |
| Oracle + rules (ceiling) | 60/60 (100%) | 41/41 (100%) | 49/56 (88%) | 39/54 (72%) |

**Reading:**
- **The floor varies by level:** searching alone reaches honey in an open arena (level 1) but
  rarely once there are structures and confusers.
- **The connectome's perception adds real navigation value over search on every level,** and
  far less than the CNN's. Its position between the floor and the ceiling is the quantitative
  version of the result.

## The full fly connectome steering the fly (decision 20), level 1: offline

**Source:** `runs/connectome-perception/full-brain-l1` (85,217 neurons).
- **Vision:** E4's, frozen and transferred exactly: all 9,253 pairs, all 83,284 neurons, and
  all 410 types' calibrated dynamics.
- **Central circuits from stage 2:** compass, central-complex steering, goal circuit, collision
  relays, 12 descending steering neurons (the action head), and 224 neurons in the clearance
  readout.
- **Training:** 400 steps at batch 6 (the largest that fits 8 GB) on level 1 v1 (203 train
  scenes; the merged cache did not fit in RAM), seed 0. Loss 1.97 → 1.40. 1.0 h; peak host
  memory 43 GB.

**Honey perception** (test, at the validation threshold 0.36): detection 81.7%, false alarms
35.1%, balanced accuracy 73.3%, azimuth 8.1°, 3D 11.6°. That is about E4's (72.9% balanced):
the vision is E4's frozen circuit with a relearned readout.

**Walls and drops, from its own circuits (clearance readout):**
- "blocked ahead" AUC 0.997, balanced accuracy 79.3%;
- wall-distance error 0.27 blocks, drop-distance error 0.58 blocks.

**Steering** (descending neurons → turn and forward commands, against the teacher, 25,084
test frames):

| | Full brain | Constant baseline (the mean command) |
|---|---|---|
| Turn-rate error (mean absolute) | 3.592 | 3.591 |
| Forward-speed error | 0.278 | 0.265 |
| Turn direction agreement | 63% | — |
| …on frames where the teacher switches direction | 50% (chance) | — |

**Reading:**
- The full brain's steering output is no better than a constant command. Its perception (honey
  from E4's vision; walls from its own collision circuits) works, but in 400 steps the central
  circuit did not learn to turn it into steering.
- Its only output path is 12 descending neurons with a linear map. This is the same failure
  mode the earlier staged-vision model showed (8/20 live).
- The live runs (seeds 777 and 1001–1003) show what this does in behaviour.

## The full fly connectome steering the fly (decision 20), level 1: live

**Source:** `runs/live-final/l1-full-brain-s<seed>`, policy
`end-to-end-full-connectome-level1.json`, E6/E7 protocol (turned 90°, at most 200 steps).

| | Seed 777 | Held out (1001–1003) |
|---|---|---|
| Reached | 0/20 | **1/60 (2%)** |
| Left the arena | 16 | 38 (63%) |
| Episodes with wall contact | 0 | 0 |
| Median episode length (steps) | 127.5 | 140.5 |

- **Reading:** the full brain does not navigate.
  - It reaches the honey in 1 of 60 held-out episodes, below the blind floor's 14/60.
  - It walks out of the arena in most episodes. Its own clearance readout detects drops offline
    (AUC 0.997), but that readout is not the steering path; the descending-neuron output never
    learned beyond the mean command.
- **For the talk:**
  - The full connectome gets vision in (E4's perception, frozen) and senses walls in its
    collision circuits.
  - Learning the vision-to-steering link through the descending neurons failed at this budget
    (400 steps), as the staged model did before.
  - That is why the endgame put the connectome in the perception role, with a fixed controller.

## Per-edge ablation (decision 19), level 1: offline

**Source:** `runs/connectome-perception/ablation-per-edge-l1`, gate
`ablation-per-edge-l1-gate.md`.
- **Setup:** E4's config, data (level 1 v1 + top-up), seed and 2,000 steps. The one change is
  one trainable gain per synapse (1,176,023) instead of one per cell-type pair (9,253).
- **Start:** E4's calibrated gains, expanded per synapse (`ablation-per-edge-l1-initial.npz`).
- **Trainable parameters:** 1,212,831, against E4's 46,061.
- **This is a labelled ablation, not a replacement for E4** (decision 11).

| Test, at the validation threshold | E4 (per type pair) | Per-edge ablation |
|---|---|---|
| Detection | 64.8% | 73.4% |
| …at 0–6 / 6–10 / 10–16 blocks | 75.7 / 58.3 / 41.9% | 82.7 / 67.1 / 54.8% |
| False alarms | 18.9% | 19.5% |
| Balanced accuracy | 72.9% | **76.9%** |
| Azimuth error (median) | 7.3° | 6.5° |
| 3D direction error (median) | 10.0° | 9.2° |
| 3D skill vs blind (19.3°) | +0.48 | **+0.52** |
| E5 gate | FAIL | FAIL (detection and false alarms) |

**Reading:**
- Freeing every synapse gains 4 points of balanced accuracy. It does that through detection,
  at every distance band; false alarms stay where they were.
- The cell-type-pair constraint costs a little, but it is not the main limit. With 26× the
  parameters, the connectome is still far from the CNN (99% / 0.2%) and still fails the gate.
- The limit lies elsewhere: in the wiring and the readout, or in the brightness shortcut.
  The ablation's floor diagnoses and saliency (decision 21) test whether the shortcut persists.

## Per-edge ablation (decision 19), level 1: live

**Source:** `runs/live-final/l1-connectome-per-edge-s<seed>`, policy
`connectome-per-edge-rules-level1-ablation.json`. E6/E7 protocol: turned 90°, the same rules
controller as the connectome policy, and no scenes not run.

| Level 1 live | E4 connectome + rules | Per-edge ablation + rules |
|---|---|---|
| Seed 777 | 10/20 | 8/20 |
| **Held out (1001–1003)** | **38/60 (63%)** | **38/60 (63%)** |
| Left the arena (held out) | 0 | 0 |
| Median steps to reach (held out) | 35.5 | 37 |

**Reading:**
- Live, the ablation changes nothing: exactly the same held-out count.
- Its 4 points of offline balanced accuracy (all in detection) do not turn into more reached
  honey.
- The per-type gain sharing is therefore not what limits the connectome's navigation on
  level 1.

## Per-edge ablation (decision 19), level 1: saliency

**Source:** `runs/saliency/l1-per-edge` (`saliency.md`, `saliency.png`). Same clips and method as
`runs/saliency/l1`: 24 test approach clips, last in-view frame, share of saliency within 10° of
the honey. Chance is 0.008.

| Map | On target | × chance |
|---|---|---|
| E4 connectome gradient | 0.014 | 1.8 |
| Per-edge ablation gradient | 0.017 | 2.1 |
| Fly-eye CNN gradient (same clips) | 0.051 | 6.4 |

**Reading:** the ablation looks at the honey only slightly more than E4. Its gradient still
sits mostly off target, on the floor, as E4's does.

## Per-edge ablation (decision 19), level 1: floor diagnosis

**Source:** `runs/live-final/l1-connectome-per-edge-s100<1,2,3>/diagnosis/diagnosis.json`,
pooled over seeds 1001–1003. Same method and floor clusters as the level-1 table in
"Why the connectome misses". The E4 columns are copied from that table.

| Floor (darkest first) | E4: detected | E4: false alarms | Per-edge: detected | Per-edge: false alarms |
|---|---|---|---|---|
| F0 (11,7,11) | 100% of 657 | 100% of 60 | 97% of 509 | 43% of 188 |
| F1 (32,9,29) | 22% of 1,525 | 0% of 157 | 33% of 1,380 | 2% of 193 |
| F2 (33,9,38) | 82% of 356 | — | 66% of 499 | 0% of 29 |
| F3 (55,30,54) | 22% of 1,910 | 0% of 322 | 27% of 1,847 | 0% of 253 |
| F4 (93,50,82) | 25% of 255 | 0% of 21 | 17% of 310 | 0% of 28 |
| F5 (99,58,98) | 63% of 19 | — | 17% of 108 | 0% of 90 |
| F6 (166,86,141) | — | — | 100% of 1 | 0% of 1 |
| F7 (169,102,170) | 3% of 784 | 0% of 88 | 4% of 801 | 0% of 65 |

**Reading:** the brightness shortcut survives the ablation.
- On the brightest floor (F7) the ablation still almost never detects honey that is in view:
  4%, against E4's 3%.
- On the mid floors (F1, F3, F4) detection stays at 17–33%.
- **One change:** on the darkest floor (F0), false alarms fall from 100% to 43%. Detection there
  stays at 97%, so "dark means honey" is weaker but still present.
- With every synapse free, the readout still follows floor brightness more than the honey. That
  agrees with the saliency (2.1× chance on target) and the identical live count (38/60).

## The full fly connectome, trained 2,000 steps (decision 21), level 1: offline

**Source:** `runs/connectome-perception/full-brain-l1-long`.
- **Setup:** the same start (E4 transferred), data (level 1 v1), batch (6) and seed as
  `full-brain-l1`, with 5× the steps.
- **Training:** 3.3 h, batch losses about 0.9–1.25 at the end (400 steps: 1.40).
- **The visual system is frozen** (`frozen_components`: photoreceptors to visual projection
  neurons), and the honey readout reads the same 9,201 visual projection neurons as E4.
- **The test set is identical to E4's and the ablation's:** 26,216 frames, 8,453 in view.

**Honey perception** (test, at each run's validation threshold):

| | E4 | Per-edge ablation | Full brain, 400 steps | **Full brain, 2,000 steps** |
|---|---|---|---|---|
| Detection | 64.8% | 73.4% | 81.7% | 73.3% |
| False alarms | 18.9% | 19.5% | 35.1% | **4.3%** |
| Balanced accuracy | 72.9% | 76.9% | 73.3% | **84.5%** |
| Azimuth (median) | 7.3° | 6.5° | 8.1° | 6.6° |
| 3D direction (median) | 10.0° | 9.2° | 11.6° | 10.1° |
| 3D skill vs blind (19.3°) | +0.48 | +0.52 | +0.40 | +0.48 |

**Walls and drops ahead** (clearance readout): blocked-ahead AUC 0.998 (0.997 at 400 steps),
balanced accuracy 87.2% (79.3%), wall error 0.15 blocks, drop error 0.51 blocks.

**Steering** (descending neurons, against the teacher):

| | 400 steps | 2,000 steps | Constant command |
|---|---|---|---|
| Turn-rate error | 3.592 | 3.774 | 3.591 |
| Forward error | 0.278 | 0.342 | 0.265 |
| Turn direction, where the teacher switches | 50% | 50% | — |

**Reading:**
- **Perception: the best connectome result of the project.** False alarms fall from about 19%
  to 4.3%, and balanced accuracy rises to 84.5%.
  - E4's visual gains are frozen here, so E4's visual activity already held this information.
  - What changed is downstream: the readout weights, and the trainable central-to-visual
    feedback edges (their gains are not frozen).
  - Which of the two did it is not separated here.
- **Steering is still not learned:** no better than a constant command, and slightly worse.
  - Longer training improved perception and clearance, but not the descending-neuron
    action head.
  - "Only undertrained" is ruled out for steering at this budget.
- Its live runs show whether the better perception helps behaviour at all.

## The full fly connectome, trained 2,000 steps (decision 21), level 1: live

**Source:** `runs/live-final/l1-full-brain-long-s<seed>`, policy
`end-to-end-full-connectome-long-level1.json`, E6/E7 protocol (turned 90°, at most 200 steps).
No scenes were not run.

| Level 1 live | Full brain, 400 steps | Full brain, 2,000 steps | Blind + rules (floor) |
|---|---|---|---|
| Seed 777 | 0/20 | 2/20 | — |
| **Held out reached (1001–1003)** | **1/60 (2%)** | **5/60 (8%)** | 14/60 (23%) |
| Left the arena (held out) | 38 (63%) | 16 (27%) | — |
| Median episode length (steps) | 140.5 | 200 (most time out) | — |

**Reading:**
- Longer training helps behaviour a little, but the full brain still does not navigate.
  - It reaches 5 of 60, below the blind floor.
  - It leaves the arena much less often: 27% against 63%, in line with its better clearance
    readout.
  - Most episodes now time out: the fly stays in the arena but does not steer to the honey.
- **Perception is no longer the problem** (84.5% balanced accuracy offline). The
  descending-neuron steering output, still no better than a constant command, is the
  bottleneck.

## The full fly connectome, trained 2,000 steps (decision 21), level 1: saliency

**Source:** `runs/saliency/l1-full-brain-long`, the same 24 test approach clips and method as
`runs/saliency/l1`. Chance is 0.008.
- **The fix that made it run:** commit 6a3eeb1. The saliency command now builds the
  connectome's inputs as training does: eye ports, then self-motion and touch ports.
- **Regression check:** E4 rerun after the fix (`runs/saliency/l1-check-after-fix`) gives the
  same 0.014 and CNN 0.051 as before.

| Map, level 1 | On target | × chance |
|---|---|---|
| E4 connectome | 0.014 | 1.8 |
| Per-edge ablation | 0.017 | 2.1 |
| Full brain, 2,000 steps | 0.013 | 1.6 |
| Fly-eye CNN | 0.051 | 6.4 |

**Reading:**
- The full brain's much better detection (84.5% balanced, 4.3% false alarms) does not come
  with attention on the honey. Its eye-input gradient sits off target, like E4's.
- This fits the frozen vision: the input-to-visual-neuron pathway is E4's. The readout and
  feedback now combine the same visual responses into a far better honey/no-honey decision.
- Single-frame gradient saliency cannot show which visual features it uses; that is a
  post-deadline question.

## Why the connectome misses: floor brightness, level 4 (held-out live runs, pooled)

**Source:** `runs/live-final/l4-<policy>-s100<1,2,3>/diagnosis/diagnosis.json`
(`endgame-diagnose-l4`), pooled on 12-01 at 06:25. The method is the same as for levels 1–3
("Why the connectome misses").

| Floor (darkest first) | Connectome: detected | Connectome: false alarms | CNN: detected | CNN: false alarms |
|---|---|---|---|---|
| F0 (11,7,11) | 36% of 662 | 1% of 751 | 69% of 636 | 22% of 455 |
| F1 (29,9,26) | 27% of 802 | 20% of 935 | 62% of 960 | 52% of 967 |
| F2 (34,11,37) | 21% of 715 | 16% of 758 | 79% of 433 | 60% of 552 |
| F3 (51,27,50) | 62% of 792 | 30% of 1,331 | 66% of 682 | 37% of 886 |
| F4 (63,36,61) | 60% of 574 | 68% of 308 | 69% of 380 | 29% of 171 |
| F5 (91,50,83) | 58% of 201 | 32% of 399 | 59% of 215 | 20% of 181 |
| F6 (154,82,134) | 94% of 113 | 93% of 126 | 84% of 75 | 32% of 122 |
| F7 (169,101,168) | 86% of 146 | 93% of 224 | 82% of 141 | 64% of 243 |

**Reading:**
- **The connectome follows brightness, in level 3's direction:** bright means honey.
  - On the two brightest floors (F6, F7) it says "honey" on about 93% of honey-free ticks,
    about as often as when honey is in view (86–94%).
  - On the darkest floor (F0) it rarely says "honey" either way: 36% detection, 1% false
    alarms.
- **The CNN discriminates on every floor:**
  - detection is above false alarms on all 8 floors (the margin is narrowest on F1: 62% against
    52%);
  - its false alarms are high on some floors (52–64% on F1, F2 and F7), but they do not track
    brightness.
- **With levels 1–3:** the connectome's shortcut appears on every level, and its direction
  depends on the level's training floors.

## Rulings made along the way

All are in `docs/records/decision-log.md` (2026-11-28 "Endgame E2 rulings" and
2026-11-29 "Endgame E2/E4 rulings, overnight"), with their evidence:
1. **Curve on the old caches.** It sizes the data; final models use the rebuilt ones.
2. **The same fixed training budget at every subset size.**
3. **The stopping rule covers balanced accuracy too,** so false alarms count. Decided after
   the first point showed 42% false alarms, before any curve result.
4. **First batches of 300 scenes** for levels 2 and 4.
5. **The E4 pilot runs before generation,** to measure the connectome's cost per step early.
6. **The cache rebuild runs all 12 slices at once** (one core and about 1 GB each).
7. **The E4 batch is 10, not 20** (8 GB of GPU memory); truncation stays at 128 frames.
8. **Level 1 gets one top-up batch of 300 scenes.** The registered fit's "812" misfits its own
   last point, so one doubling is measured instead. Level 3: enough.
9. **E4 full run:** 2,000 steps × 10 clips × 128 frames (2.7× the CNN's frames). It runs
   before the levels 2/4 curves.

## Development history (corrected errors)

Kept so the earlier numbers are not misread. Details are in `docs/records/issues/endgame/README.md`.

| Earlier result | What was wrong | Corrected in |
|---|---|---|
| Connectome eyes + rules, level 1: 8/20 (staged-vision stage 2) | Trained toward the teacher's belief, not "in view"; 400 steps; the wrong stage and threshold; only 72% of the eye reached it, lopsidedly; random pale/yellow map | E1, E1b, E1c, E3 |
| "The fly is nearsighted" | The connectome's misses were not acuity: the CNN on the same eye image detects 95–100% at 10–16 blocks on level 1 | E2 table above |
| Bearing errors in older reports | Mean or median; horizontal or 3D; visible, present or detected frames, each different and unlabelled | E1d (ADR 0040) |
