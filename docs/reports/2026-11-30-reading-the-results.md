# Reading the endgame results: what each number means

**Written** 2026-11-30, for the presentation and the report. Every number is in
[the results record](2026-11-29-endgame-results.md), with its source.

## 1. Two separate questions, two tables

The two tables measure different things, so they are kept apart.

**Table 1: perception, offline.** Does the model see the honey on test frames? Each cell is
detection / false alarms.

| Model | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|
| Fly-eye CNN | 99% / 0.2% | 78% / 33% | 69% / 26% | 69% / 31% |
| RGB CNN | 100% / 0.0% | 87% / 28% | 71% / 13% | 82% / 27% |
| Connectome (MaleCNS) | 65% / 19% | 91% / 62% | 47% / 48% | 62% / 39% |

**Table 2: navigation, live.** Does the fly reach the honey? Held-out episodes reached
(seeds 1001–1003).

| Policy | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|
| Oracle + rules (perfect perception: the ceiling) | 100% | 100% | 88% | 72% |
| Fly-eye CNN + rules | 100% | 59% | 57% | 56% |
| End-to-end CNN + GRU | 95% | 44% | 34% | 61% |
| Connectome + rules | 63% | 44% | 25% | 30% |
| Blind + rules (no honey information: the floor) | 23% | 7% | 5% | 9% |

**How the tables are bounded:**
- **The oracle and the blind policy appear only in Table 2.** They bound navigation from above
  and below; they are not detectors.
- **The oracle's misses are control failures,** for example getting stuck behind level 3's
  structures, since its perception is perfect.

## 1b. Ablations of the connectome, level 1 (for the slides)

Both are labelled ablations on level 1, beside the main result; they do not replace E4.
Sources: [the results record](2026-11-29-endgame-results.md), sections "Per-edge ablation"
and "The full fly connectome steering the fly".

**Table 3: does the per-type gain sharing hold the connectome back?** (offline, test set)

| Level 1 test | E4 (gain per cell-type pair) | Per-edge ablation |
|---|---|---|
| Trainable parameters | 46,061 | 1,212,831 |
| Detection | 64.8% | 73.4% |
| False alarms | 18.9% | 19.5% |
| Balanced accuracy | 72.9% | **76.9%** |
| 3D direction skill vs the blind guess | +0.48 | **+0.52** |
| Pre-registered pass/fail gate (E5) | fail | fail |
| Live, held-out episodes reached | 63% (38/60) | 63% (38/60) |

- One gain per synapse (26× the parameters) gains 4 points, all from detection; false alarms do
  not move.
- The constraint costs a little, but it is not the main limit: the connectome stays far from
  the CNN (99% / 0.2%).
- Live it changes nothing: the same 38 of 60 held-out episodes reached.

**Table 4: can the whole fly brain steer, not just see?** (level 1)

| | Full brain, 400 steps | Full brain, 2,000 steps |
|---|---|---|
| Honey perception, balanced accuracy | 73.3% | **84.5%** (best connectome result) |
| Honey false alarms | 35.1% | **4.3%** |
| Walls and drops ahead, from its own circuits (AUC) | 0.997 | 0.998 |
| Steering error vs a constant command | 3.59 vs 3.59 (no better) | 3.77 vs 3.59 (no better) |
| Live, held-out episodes reached | **2%** (1/60) | **8%** (5/60) |
| Live, walked out of the arena | 63% | 27% |

Blind floor, live: 23%. Main connectome + rules: 63%.

- The full brain uses E4's visual circuit, frozen, plus the central complex and descending
  neurons.
- **It sees.** With longer training, its perception becomes the best of any connectome model,
  with the same frozen vision as E4. The information is in the fly's visual system; reading it
  out was the limit.
- **It does not steer.** The descending-neuron output never beats a constant command, even
  at 5× the training, so the fly stays in the arena but wanders.
- This is why the main experiment uses the connectome as the eyes with a fixed controller.

## 2. What the perception metrics mean

**The models do not segment.** Every perception model (both CNNs and the connectome readout)
is a frame-level classifier with a direction regressor. Per frame it outputs:
- a probability that the honey is in view;
- a direction, in 3D.

It never receives or outputs a pixel mask. The generator does produce masks, but they are not
a training target.

**Honey in view** (the standard rule, ADR 0040): the honey is visible in the frame and appears
at least 2.5° across, the teacher's sighting rule.

**Detection** is the share of in-view frames where the model says "honey".

**A false alarm** is the model saying "honey" on a frame where the honey is not in view.
- It is a frame-level yes/no. It is never about pixels: a model is never wrong for being
  "1 pixel off".
- Where the model thinks the honey is, is scored separately, as direction error.

**Where the false-alarm definition is unfair:** "not in view" also contains frames that are
not honey-free.
1. **Honey visible but smaller than 2.5°:** a few pixels at a distance. A model that really sees
   it is penalised.
2. **Honey just leaving or entering view:** at the image edge, or behind an occluder. A
   "yes" one frame late counts as a false alarm.
3. **Live only:** the policies smooth their percept and hold "seen" for 2 ticks after a
   detection, which adds false alarms around every exit from view.

**What the CNNs' false alarms actually are**
(`runs/perception-benchmark/strict-false-alarms.json`, `work/2026-11-30-strict-fa.py`):
- Almost all honey-free test frames come from scenes with no honey at all.
- There, the CNNs still say "honey" on about the same share of frames as overall:
  - level 1: 0.2% (fly-eye) and 0.0% (RGB);
  - levels 2–4: 24–33% (fly-eye) and 11–30% (RGB).
- So the false alarms are real hallucinations, most likely of the look-alike objects. They
  are not penalties on tiny honey.
- **The metrics are kept as pre-registered:** the boundary cases are listed above for
  interpretation only, with no "ignore band" re-scoring.

**Balanced accuracy** is (detection + (1 − false alarms)) / 2.
- Any classifier that ignores the image scores exactly 50%, whatever its bias: if it says
  "honey" with probability q, then detection = false alarms = q.
- 50% is therefore the perception floor. Plain accuracy would reward "always no" on mostly
  honey-free data.

## 3. Direction: score it in 3D, against a blind baseline

**The bearing is scored on every in-view frame, detected or not.** It is the angle between the
predicted and the true honey direction.

**Azimuth alone is nearly trivial on this benchmark.**
- In-view honey is mostly near straight ahead, because the approach clips (60% of clips) steer
  toward it.
- A blind "always ahead" guess gets a median azimuth error of 4.2° on level 1.
- The E5 gate's azimuth check (median ≤ 10°) was therefore too weak.

**The 3D angle is the headline metric.**
- The honey sits 0–2 blocks high against an eye at 1.62 blocks, so elevation varies a lot.
- The blind floor is 15–32°.
- Skill = 1 − (model error / blind error): 0 is blind, 1 is perfect.

| Level | Blind best constant | Connectome | Fly-eye CNN | RGB CNN |
|---|---|---|---|---|
| 1 | 19.3° | 10.0° (+0.48) | 1.6° (+0.92) | 1.2° (+0.94) |
| 2 | 15.0° | 16.7° (−0.12) | 11.2° (+0.25) | 5.0° (+0.66) |
| 3 | 24.5° | 20.4° (+0.17) | 11.7° (+0.52) | 8.2° (+0.66) |
| 4 | 32.4° | 21.8° (+0.33) | 14.0° (+0.57) | 8.5° (+0.74) |

**Azimuth must be judged off-axis,** where the blind guess fails: 59–78° error on frames with
\|azimuth\| ≥ 20–30°. That breakdown is pending.

## 4. What the models learned (and did not)

**Level 1 is solved by the CNNs.** With no confusers, the CNN detects 99% and almost never
raises a false alarm. It can find the honey.

**Levels 2–4 add look-alikes and clutter by design.**
- At the fly-eye resolution (64 × 128 pixels for 320°, about 2.5° per pixel), a distant honey
  and a look-alike are each a few pixels.
- With only frame-level labels, nothing forces the model to learn the honey itself rather than
  "honey-like texture somewhere". So it raises false alarms on look-alikes.
- The RGB input halves false alarms on level 3 (13% against 26%): colour separates honey from
  look-alikes better than the fly's three receptor channels.

**The connectome learned a scene-brightness shortcut.**
- On each floor, its "honey" rate is about the same whether or not honey is in view. What it
  follows is how bright the floor is, and the direction flips between levels.
- Source: the pooled `diagnose-perception` floor tables.
- On level 2's dark floors the CNN also loses its discrimination live; the shortcut is
  strongest in the connectome but not unique to it.

**The CV lesson:** weak frame-level supervision on a few-pixel object yields a detector that
confuses look-alikes and can latch onto scene statistics. The standard remedies:
- **stronger supervision:** the masks exist and could train a detection or segmentation head;
- **higher input resolution;**
- **contrast normalisation of the input,** for the brightness shortcut.

**The saliency maps** (gradient and Grad-CAM for the CNN, the input gradient for the
connectome; `runs/saliency`, tonight) show directly what each model attends to.

## 5. How the course topics map onto this

| Lecture | Where it appears |
|---|---|
| TP7, statistical classifiers | splits by scene (no leakage); held-out seeds; threshold chosen on validation; learning curves (generalisation against data size); balanced accuracy and its 50% floor; blind baselines; k-means floor clusters |
| TP13, explainable AI | pre-model: k-means floor analysis (the brightness shortcut); post-model: gradient saliency and Grad-CAM (CNN), input-gradient saliency (connectome) |
