# New results: where they go in the deck

**Written** 2026-12-01, after the merge to `main` (247cd22). Every number is in
[the results record](../records/reports/2026-11-29-endgame-results.md); the slide-facing tables are in
[reading the results](../explanation/reading-the-results.md).

The deck is `deck/slides.md`; its charts read `deck/figure-data/benchmarks.json`.

## 1. Everything we ran, and its place

| # | Result (what was run) | Headline | In the deck now? | Goes to | Change |
|---|---|---|---|---|---|
| 1 | **Offline perception, 3 models × 4 levels** (fly-eye CNN, RGB CNN, connectome; E4 + P2) | Table 1: fly-eye CNN 99/0.2 → 69/31; connectome 65/19, 91/62, 47/48, 62/39 | Yes: Offline Vision Benchmark; levels 2 and 4 rows only | **Offline Vision Benchmark** | Add the level 2 and 4 distance bands (results record, "distance tables") so all four levels draw the same way |
| 2 | **3D direction against a blind baseline** (skill = 1 − model/blind) | Connectome +0.48/−0.12/+0.17/+0.33; fly-eye CNN +0.92/+0.25/+0.52/+0.57; RGB +0.94/+0.66/+0.66/+0.74 | No. "Visibility and 3D Direction" is illustrative only | **Visibility and 3D Direction** (a small table) or a second panel on the Offline benchmark | New: the blind floor (19.3/15.0/24.5/32.4°) and the skill per model and level |
| 3 | **What the false alarms are** (strict check, honey-free scenes) | The CNNs' false alarms happen in scenes with no honey at all: real hallucinations of look-alikes, not tiny honey | No | **Ground Truth and Vision Scoring** (notes) and the Offline benchmark notes | One line on the slide, the detail in the notes |
| 4 | **E2 learning curves, 4 levels** | Level 1 at its plateau (+0.6 points from doubling); levels 2–4 "enough" | Yes: Does It Generalize? | — | None; already current |
| 5 | **E5 gate and hold test** (connectome, level 1) | Gate failed; hold test 85% (failed) | Partly (annex) | **Annex · Offline Benchmark** | Add the hold-test line |
| 6 | **Live navigation, 5 policies × 4 levels** (E7 + P3), held-out seeds | Table 2: oracle 100/100/88/72; fly-eye CNN 100/59/57/56; end-to-end 95/44/34/61; connectome 63/44/25/30 | Partly: levels 1 and 3, four policies | **Live Navigation Benchmark** | Add levels 2 and 4 and the fifth policy (blind floor) |
| 7 | **Floor control: blind + rules** (decision 16) | 23/7/5/9%: the controller alone, with no honey information | No | **Live Navigation Benchmark** (the floor bar) and **Four Live Navigation Policies** (named as the floor) | New policy row |
| 8 | **Brightness shortcut** (k-means floor clusters, pooled live diagnoses, levels 1–4) | The connectome says "honey" by floor brightness; its direction flips by level (dark on 1–2, bright on 3–4). The CNN discriminates on every floor | Partly: `floors` holds level 1 only | **What Changes the Honey Score?** (TP13, pre-model explanation) | Add levels 2–4 floor tables; one sentence on the flip |
| 9 | **Saliency** (gradient and Grad-CAM for the CNN; input gradient for the connectome; 4 levels) | On-target attention: CNN 6.6/3.3/3.9/3.2× chance; connectome 1.8/1.6/1.3/1.3×; the connectome's gradient sits on the floor | No: the slide is a placeholder | **What Changes the Honey Score? · Saliency** | Replace the placeholder with `runs/saliency/l1/saliency.png` and the 4-level table |
| 10 | **Per-edge ablation** (one gain per synapse, 1.18 M; decision 19) | Offline 72.9 → 76.9% balanced; live the same 38/60; saliency 2.1×; the brightness shortcut survives | No; the slide still calls it "a follow-up experiment" | **How Much Could the Connectome Learn?** | Replace the follow-up sentence with the result (Table 3 in reading-the-results) |
| 11 | **The full fly brain steering** (vision + central complex + descending neurons; decisions 20–21) | Sees: 84.5% balanced, 4.3% false alarms at 2,000 steps (best connectome perception). Does not steer: steering no better than a constant command; live 2% → 8% (blind 23%) | No | **New slide in Act**, after the live benchmark: "Can the whole brain steer?" | Table 4 in reading-the-results; one sentence: the information is in the visual system, turning it into action is the hard part |
| 12 | **Slide videos from the live runs** (a success and a failure per policy and level; same-scene contrasts) | e.g. level 1, same scene: the CNN reaches, the connectome does not | No | **Inspect · Paired Replay** | Use the same-scene contrast clips (`runs/slides-videos/index.md`) |
| 13 | **Visualizer demo takes** (Scene images, clip player and speeds, level tour, Fly Eye, Brain; Live to come) | Captioned and clean, dark mode, real data | No | **Inspect · Four Views of a Run** (annex), cut from the takes | Cut four loops: Scene, Fly Eye, Brain, Live |
| 14 | **TP7 / TP13 mapping** | TP7: scene splits, validation threshold, curves, balanced accuracy, blind baselines. TP13: k-means floors (pre-model), saliency (post-model) | Partly | **Does It Generalize? · TP7** and **Saliency · TP13** | One line naming the method on each slide |

## 2. The story these add

1. **The eye is not the bottleneck.** On the same receptor signals, the CNN finds the honey
   (rows 1, 2).
2. **The connectome learns some of it, through a shortcut.** It follows floor brightness
   (row 8), and its attention sits off the honey (row 9). More freedom does not fix that: one
   gain per synapse gains 4 points offline and nothing live (row 10).
3. **The information is there; reading it out and acting on it is hard.** The full brain,
   with the same frozen vision, reaches the best connectome perception, but cannot turn it
   into steering (row 11).
4. **Bounded by controls.** Every live number sits between the blind floor and the
   perfect-perception ceiling (rows 6, 7).

## 3. Data to update for the charts

- `benchmarks.json`:
  - `live.levels`: add `"2"` and `"4"`, with episodes and rows;
  - `live.policies`: add the blind floor;
  - `offline.levels["2"]` and `["4"]`: add `inViewByBand`;
  - `floors`: one block per level instead of level 1 only.
- New: a saliency figure (copied from `runs/saliency/l<level>/saliency.png`), plus a small
  table for the ablation and the full brain.

## 4. Open questions for the user

- Who edits the deck: Codex on the laptop, from this plan; or I update `benchmarks.json` and the
  slide text here?
- The full brain: a new slide in Act, or a slot in a "Learned" section? The deck has no
  Learned slides yet.
- Does the per-edge ablation get its own panel, or a line on the parameter slide?
