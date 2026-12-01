# New-result slides: drafts, ready to add one by one

**Prepared** 2026-12-01. Plan: [new-results-slide-plan.md](../new-results-slide-plan.md).

**Data:** [`new-results.json`](new-results.json), built from the run folders by
`../scripts/build_new_results.py`. Rerun the script to rebuild it; it also cross-checks the deck.
- **Cross-check result:** the deck's current offline and live numbers match the runs exactly.
- **One difference:** the deck's level-1 floor table (`benchmarks.json` → `floors`) uses an earlier,
  smaller diagnosis. The pooled held-out counts are in `new-results.json` → `floors.1`; for example
  F0 has 657 frames in view against the deck's 245. Use the pooled ones.

**Assets** (in `deck/public/assets/`):
- `saliency/l1.png`, `l2.png`, `l3.png`, `l4.png`, `l1-per-edge.png`, `l1-full-brain-long.png`;
- `replay/l{1..4}-{cnn,connectome}-s<seed>-scene<n>.mp4`: same-scene pairs, half speed, 1280 wide;
- `inspect/{1-scene,2-fly-eye,3-brain,4-live}-{clean,captioned}.mp4`: the four loops, 960×540,
  49–57 s each. Full 1080p versions and every full take are in
  `/mnt/fastvault/minesophila/runs/visualizer/demo/` (`loops/`, `edited/`, `clean/`, `captioned/`).

---

## 1. Live Navigation Benchmark: levels 2 and 4, and the blind floor

**Change:** `benchmarks.json` → `live` becomes `new-results.json` → `live`. It adds levels 2
and 4 and a fifth policy, "Blind + rules (floor)". The chart component must draw 4 levels and
5 bars.

| Held-out episodes reached | L1 (60) | L2 (41) | L3 (56) | L4 (54) |
|---|---|---|---|---|
| Oracle + rules | 60 (100%) | 41 (100%) | 49 (88%) | 39 (72%) |
| Fly-eye CNN + rules | 60 (100%) | 24 (59%) | 32 (57%) | 30 (56%) |
| MaleCNS + rules | 38 (63%) | 18 (44%) | 14 (25%) | 16 (30%) |
| CNN + GRU | 57 (95%) | 18 (44%) | 19 (34%) | 33 (61%) |
| Blind + rules (floor) | 14 (23%) | 3 (7%) | 3 (5%) | 5 (9%) |

**Notes, to add:**
- Scenes that could not be reset for any one policy are left out for every policy (paired):
  level 2 drops 19 of 60, level 3 drops 4, level 4 drops 6.
- The blind policy runs the same rules with no honey information: what the controller finds by
  wandering. Every learned policy is above it on every level.
- Per-seed counts and Wilson intervals are in the JSON.

## 2. Visibility and 3D Direction: skill against the blind guess

**Change:** add a small table (or a second panel on the Offline benchmark).
**Data:** `new-results.json` → `direction3d`.

| Median 3D error (skill) | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| Blind "always ahead" guess | 19.3° | 15.0° | 24.5° | 32.4° |
| RGB CNN | 1.2° (+0.94) | 5.0° (+0.66) | 8.2° (+0.66) | 8.5° (+0.74) |
| Fly-eye CNN | 1.6° (+0.92) | 11.2° (+0.25) | 11.7° (+0.52) | 14.0° (+0.57) |
| MaleCNS | 10.0° (+0.48) | 16.7° (−0.12) | 20.4° (+0.17) | 21.8° (+0.33) |

**On the slide:** "Skill = 1 − model error / blind error: 0 is blind, 1 is perfect."
**Notes:**
- Azimuth alone is nearly trivial here: in-view honey is mostly ahead, and the blind guess gets
  4–21° azimuth error. So 3D is the headline.
- The connectome is no better than blind on level 2.

## 3. What Changes the Honey Score? · Saliency (TP13, after the model)

**Change:** replace `<SaliencyPlaceholder />` with the `saliency/l<level>.png` figures (level 1
large, 2–4 as thumbnails) and this table. **Data:** `new-results.json` → `saliency`.

| Share of saliency within 10° of the honey, × chance | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| Fly-eye CNN, gradient | 6.6× | 3.4× | 3.9× | 3.3× |
| MaleCNS, input gradient | 1.8× | 1.7× | 1.3× | 1.4× |

**On the slide:** "The CNN looks at the honey. The connectome's gradient sits on the floor."
**Notes:**
- Method: 24 test approach clips per level, at the last frame with honey in view.
- CNN: the gradient of the "honey" logit with respect to each input value (Simonyan et al.,
  2014), plus Grad-CAM (Selvaraju et al., 2017).
- Connectome: the gradient back through the recurrent dynamics to each photoreceptor port,
  mapped onto the eye.
- Chance is the area within 10°, about 0.8% of the eye.

## 4. Same slide: the brightness shortcut, levels 1–4 (TP13, before the model)

**Change:** `floors` becomes one block per level and per policy (`new-results.json` → `floors`).
Show the connectome's detection and false-alarm rates per floor cluster, darkest to brightest.

**On the slide:** "The connectome says 'honey' by floor brightness, whether or not honey is
there. Which way round flips between levels."
- Levels 1–2: on the darkest floors it says "honey" on 96–100% of ticks, honey or not.
- Levels 3–4: on the brightest floors, false alarms are 80–93%.
- The CNN keeps detection above false alarms on every floor of levels 1, 3 and 4.
- On level 2's darkest floor the CNN also loses it: 59% detection against 60% false alarms. The
  shortcut is strongest in the connectome, but not unique to it.

**Notes:**
- k-means clusters of the floor colour in the fly-eye image (R1–6, R7, R8), fit on each level's
  training frames.
- Rates are pooled over the held-out live runs (seeds 1001–1003). Counts are ticks.

## 5. How Much Could the Connectome Learn? The per-edge ablation

**Change:** replace the sentence "More flexible gain sharing remains a follow-up experiment" with
the result. **Data:** `new-results.json` → `ablations.e4` / `ablations.perEdge`.

| Level 1 | One gain per cell-type pair (E4) | One gain per synapse |
|---|---|---|
| Trainable parameters | 46,061 | 1,212,831 |
| Balanced accuracy | 72.9% | 76.9% |
| False alarms | 18.9% | 19.5% |
| 3D skill vs blind | +0.48 | +0.52 |
| Live, held-out reached | 38/60 | 38/60 |
| Saliency on target | 1.8× | 2.1× |

**On the slide:** "26× the parameters: +4 points offline, the same live result. Gain sharing is
not the main limit."
**Notes:**
- Same config, data, seed and steps; it starts from E4's calibrated gains, expanded per synapse.
- The brightness shortcut survives: on the brightest floor it still detects 4% of the honey in
  view.

## 6. New slide in Act: "Can the whole fly brain steer?"

**Place:** after the Live Navigation Benchmark. **Data:** `new-results.json` →
`ablations.fullBrain400` / `ablations.fullBrain2000`.

| Level 1 | Full brain, 400 steps | Full brain, 2,000 steps |
|---|---|---|
| Honey balanced accuracy | 73.3% | **84.5%** (the best connectome result) |
| Honey false alarms | 35.1% | **4.3%** |
| Walls/drops ahead (AUC, its own circuits) | 0.997 | 0.998 |
| Turn error vs a constant command | 3.59 vs 3.59 | 3.77 vs 3.59 |
| Live: reached / left the arena | 1/60 / 38 | 5/60 / 16 |

**On the slide:** "It sees, but does not steer. The information is in the visual system; turning
it into action is the hard part."

**Visual:** the compass-ring segment of `inspect/3-brain-*.mp4` (the full brain on a scan clip),
or a still from it.

**Notes:**
- The full brain is E4's visual system, frozen, plus the central complex (compass, steering,
  goal circuit), 12 descending neurons and a clearance readout. 85,217 neurons.
- At 2,000 steps its honey readout is far better with the same frozen vision, so the
  information was already there.
- Its steering never beats the mean command: when the teacher switches turn direction, it
  follows 50% of the time, which is chance.
- This is why the main experiment uses a fixed controller.

## 7. Ground Truth and Vision Scoring (notes): what the false alarms are

**Add to the notes** (one line on the slide if there is room). **Data:** `new-results.json` →
`strictFalseAlarms`.
- Almost every frame without honey in view comes from scenes with no honey at all.
- There the CNNs still say "honey" about as often as overall:
  - level 1: 0.2% (fly-eye), 0.0% (RGB);
  - levels 2–4: 24–33% (fly-eye), 11–30% (RGB).
- So the false alarms are hallucinations of look-alike objects, not penalties for tiny or
  half-visible honey.

## 8. Inspect · Paired Replay

**Change:** two `<video autoplay muted loop>` tiles in place of the placeholders. For each level,
the same scene and start, half speed:

| Level | Fly-eye CNN + rules (reaches) | MaleCNS + rules (times out at 200 steps) | Start distance |
|---|---|---|---|
| 1 | `replay/l1-cnn-s1001-scene4.mp4` (79 steps) | `replay/l1-connectome-s1001-scene4.mp4` | 15.8 blocks |
| 2 | `replay/l2-cnn-s1001-scene17.mp4` (75) | `replay/l2-connectome-s1001-scene17.mp4` | 10.3 |
| 3 | `replay/l3-cnn-s1002-scene16.mp4` (153) | `replay/l3-connectome-s1002-scene16.mp4` | 12.9 |
| 4 | `replay/l4-cnn-s1002-scene11.mp4` (189) | `replay/l4-connectome-s1002-scene11.mp4` | 6.7 |

**Recommended:** level 1. Same start 15.8 blocks out: the CNN turns and walks in, while the
connectome wanders until time runs out. The status strip under each video shows the percept.

## 9. Inspect · Four Views of a Run (annex)

**Change:** four `<video autoplay muted loop>` tiles: `inspect/1-scene-*.mp4`,
`2-fly-eye-*.mp4`, `3-brain-*.mp4`, `4-live-*.mp4`. Use `-clean` for a quiet slide and
`-captioned` if it plays without narration.
- **Scene:** level 1 at night in rain, level 2 among look-alikes in a thunderstorm, level 3 with
  the mask following the honey behind structures.
- **Fly Eye:** receptor channels, fly colour, honey coverage, the globe turning, night with auto
  gain.
- **Brain:** E4 replayed on a clip, the circuit glowing, the 3D brain lighting up, the full
  brain's compass bump.
- **Live:** the full brain driving, with real masks recorded by the game (student datasets),
  then a live run's brain activity replayed exactly.

**Notes:**
- Recorded from the viewer with real data; nothing is synthetic.
- The brain-driven clips are "student" datasets: the brain drives through the same encoder and
  policy as `run-live`, and the game records the masks and truth.
- Loading gaps were cut.

## 10. Offline Vision Benchmark: levels 2 and 4 distance bands

**Change:** `benchmarks.json` → `offline` becomes `new-results.json` → `offline`. Levels 2 and 4
gain `inViewByBand` and per-band detection for all three models, plus the connectome rows
(MaleCNS was missing on 2 and 4).

| Detection by distance (0–6 / 6–10 / 10–16 blocks) | L2 | L4 |
|---|---|---|
| In-view frames per band | 4,668 / 2,468 / 1,859 | 4,845 / 1,808 / 1,135 |
| RGB CNN | 94.5 / 86.7 / 70.3 | 86.3 / 77.0 / 72.4 |
| Fly-eye CNN | 88.2 / 72.3 / 61.3 | 70.9 / 66.5 / 67.6 |
| MaleCNS | 94.2 / 89.3 / 85.1 | 62.5 / 64.9 / 52.4 |

- MaleCNS's high detection on level 2 comes with 62% false alarms: it says "honey" almost
  everywhere on the dark floors.

**Notes:** the same frames and labels for all models within a level. CNN cutoff 0.5; MaleCNS uses
each level's validation-selected cutoff (in the JSON as `threshold`).
