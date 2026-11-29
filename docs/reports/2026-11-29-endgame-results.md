# Endgame results: the record behind every number

A running record of the endgame (`docs/issues/endgame/`), started 2026-11-28 23:50. Every number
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

**Training choices, with reasons:** `docs/issues/endgame/README.md`, design table.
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

**Level 1** (`runs/e2-curve/l1-n*-s0`; test set: 57 scenes, 8,453 in-view and 17,763
not-in-view frames). **Seed 0 only so far.**

| Train scenes (frames) | Detection | False alarms | Balanced accuracy | Azimuth error | Elevation error | Detection at 0–6 / 6–10 / 10–16 blocks |
|---|---|---|---|---|---|---|
| 25 (10,055) | 84.4% | 42.2% | 71.1% | 4.7° | 3.4° | 87.5 / 84.5 / 75.6% |
| 50 (15,809) | 93.0% | 41.4% | 75.8% | 2.3° | 1.8° | 96.4 / 93.5 / 82.7% |
| 100 (36,633) | 95.8% | 3.5% | 96.2% | 1.6° | 1.1° | 98.9 / 98.3 / 84.1% |
| 203, all (69,880) | 98.9% | 0.7% | 99.1% | 0.9° | 0.8° | 99.8 / 100 / 94.8% |

- **Test-set precision:** at 203 scenes, detection's scene-bootstrapped 95% interval is
  98.0–99.6%, a half-width of 0.8 points (the plan asked for ±2).
- **Reading so far:** still improving at 203 scenes. The last doubling gained about 3 points
  of balanced accuracy, and detection at 10–16 blocks is still rising.
- **The fit and the decision come after seeds 1 and 2:** see below.

**Level 3** (`runs/e2-curve/l3-n*-s0`; test set: 120 scenes, 15,547 in-view and 35,867
not-in-view frames). **Seed 0 only so far.**

| Train scenes (frames) | Detection | False alarms | Balanced accuracy | Azimuth error | Elevation error | Detection at 0–6 / 6–10 / 10–16 blocks |
|---|---|---|---|---|---|---|
| 25 (7,044) | 64.0% | 48.3% | 57.9% | 19.6° | 9.4° | 67.6 / 59.6 / 57.7% |
| 50 (15,787) | 74.7% | 60.3% | 57.2% | 16.7° | 8.1° | 78.0 / 71.1 / 67.7% |
| 100 (41,272) | 67.2% | 41.1% | 63.0% | 13.2° | 6.7° | 73.2 / 62.2 / 52.6% |
| 200 (83,940) | 68.4% | 32.0% | 68.2% | 12.0° | 5.8° | 77.3 / 61.3 / 46.7% |
| 420, all (174,232) | 69.4% | 22.1% | 73.7% | 8.6° | 5.0° | 77.0 / 63.6 / 50.5% |

- **Test-set precision:** at 420 scenes, detection's scene-bootstrapped 95% interval is
  65.3–73.7%, a half-width of 4.2 points.
- **Reading so far:** level 3 is far harder than level 1.
  - Balanced accuracy still rises, about 5.5 points over the last doubling, mainly through
    fewer false alarms (48% → 22%).
  - Detection stays near 70%, and only about 50% at 10–16 blocks.
  - So more scenes help, but this CNN is far from E5's 95% on level 3 at any size measured.
- **The fit and the decision come after seeds 1 and 2.**

**Levels 2 and 4:** pending. First batches of 300 scenes each are generated after the E4
pilot.

---

## Rulings made along the way

All are in `docs/science/fly-brain-decision-log.md`, 2026-11-28, "Endgame E2 rulings", with
their evidence:
1. **Curve on the old caches.** It sizes the data; final models use the rebuilt ones.
2. **The same fixed training budget at every subset size.**
3. **The stopping rule covers balanced accuracy too,** so false alarms count. Decided after
   the first point showed 42% false alarms, before any curve result.
4. **First batches of 300 scenes** for levels 2 and 4.
5. **The E4 pilot runs before generation,** to measure the connectome's cost per step early.
6. **The cache rebuild runs all 12 slices at once** (one core and about 1 GB each).

## Development history (corrected errors)

Kept so the earlier numbers are not misread. Details are in `docs/issues/endgame/README.md`.

| Earlier result | What was wrong | Corrected in |
|---|---|---|
| Connectome eyes + rules, level 1: 8/20 (staged-vision stage 2) | Trained toward the teacher's belief, not "in view"; 400 steps; the wrong stage and threshold; only 72% of the eye reached it, lopsidedly; random pale/yellow map | E1, E1b, E1c, E3 |
| "The fly is nearsighted" | The connectome's misses were not acuity: the CNN on the same eye image detects 95–100% at 10–16 blocks on level 1 | E2 table above |
| Bearing errors in older reports | Mean or median; horizontal or 3D; visible, present or detected frames, each different and unlabelled | E1d (ADR 0040) |
