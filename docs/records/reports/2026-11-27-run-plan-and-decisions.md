# Run plan and decision tree, 2026-11-27 to the deadline (about 2026-11-29)

The working plan, so nothing is lost between sessions. It updates GitHub #50; the issues are in
`docs/records/issues/fly-brain-vision-steering/`. Runs live under
`/mnt/fastvault/minesophila/runs/` (`level1-steer/`, `staged-vision/`).

## Where things stand (2026-11-27, 18:30)

| Model, level 1 test | Turn agreement, honey visible | Note |
|---|---|---|
| CNN + GRU, RGB panorama (3 seeds) | 0.98 | non-fly reference |
| CNN + GRU, fly-eye image (3 seeds) | 0.96 | the fly's eye carries enough |
| Receptor GRU (3 seeds) | 0.83 | |
| Blind GRU (3 seeds) | 0.73 | lower bound |
| Fly run 1 (egocentric map, central-complex readout) | 0.56 | PFNs saturated |
| Fly stage 2 (frozen stage-1 vision, descending-neuron readout) | 0.52 | no saturation; still chance |

- **Stage 1** (the eye-to-VPN path learns the honey) detects it at a balanced accuracy of
  0.85, with a bearing error of 32°.
- **The egocentric fix worked:** the PFNs now carry the honey's side best of all stages
  (AUC 0.76). Run 1 had 0.51.
- **Both fly runs predict turns worse than a constant guess** (turn MAE 3.70 against 3.59).
  That points at training of the action head, not only at which neurons it reads.

## Constraints

- **One GPU.** Training runs take about 2.5 h each. RAM fits one model at a time (about 30
  GB of 46 GB), so the CPU cannot run the 73k-neuron model alongside GPU training (the
  system killed such a job on 2026-11-27).
- **The game also uses the GPU.** Live tests and data generation run only between training
  runs. Keep Firefox closed while training: the GPU reset twice at 12:34, starting from
  Firefox's graphics queue.
- **Runs survive crashes:** partial checkpoints every 50 steps, auto-resume, up to 3 retries
  (`/mnt/fastvault/minesophila/work/2026-11-27-staged-r2.sh`).

## Runs, with their reasoning

| # | Run | Reasoning | When |
|---|---|---|---|
| A | **Safety net:** frozen stage-1 vision, steering read straight from the 9,201 VPNs (`staged-vision/vpn-readout-r2`) | NeuroMechFly's design: connectome vision plus a learned controller. The honey readout already works on the VPNs | running, done about 20:00 |
| B | **Turn-ceiling test:** ridge regression from each stage's activity (descending neurons, steering outputs, steering, goal circuit, PFNs, VPNs, photoreceptors) to the teacher's turn; turn agreement on test clips. Script: scratchpad `diag/turn_ceiling.py` (recreate if the scratchpad was cleared) | Separates "the neurons don't carry it" from "training doesn't extract it" | after A, on the GPU, about 10 min |
| C | **Readout-first training:** fit the action head in closed form (ridge) on brain activity, then train from it | The standard fix for a head that learns worse than a constant: start from a readout that already works | if B is good |
| D | **Seeds 1 and 2** of the winning fly model | Three seeds for a fair comparison | overnight |
| E | **Live level-1 test:** turned 90°, every episode filmed | The real proof that the fly walks to the honey | tomorrow morning |
| F | **Level-3 data** (walls, hidden honey; config `hybrid-level3-v1`) | Plan B, or the next level if a fly works | overnight if plan B |
| G | **CNN + GRU on level 3,** fly-eye and panorama inputs, 3 seeds (CPU, about 30 min each), then a live test | Plan B's working model | tomorrow if plan B |
| H | Write-up, push, PR | Results, the fly-brain diagnosis, the audits | tomorrow afternoon |

## Decision tree (at about 20:00, after A and B)

```
A: does the VPN-readout fly steer? (visible-frame turn agreement)
├── yes, clearly above the blind GRU (> 0.80)
│     → A is the fly model.
│       Tonight: D (seeds of A). Tomorrow: E (live test), then H.
│       Optional if time: C on the central-complex readout, to try the full brain.
└── no (≤ 0.80)
      B: does a linear readout of some stage predict turns? (turn agreement on test)
      ├── yes, a stage reaches > 0.80 (likely the PFNs or VPNs)
      │     → the information is there; the action head's training fails.
      │       Tonight: C (readout-first) on that stage, one run (about 2.5 h).
      │       Then: if C steers → D overnight, E tomorrow, H.
      │             if not → plan B (below), tomorrow.
      └── no stage does
            → the brain does not carry steerable information that far.
              Plan B: tonight F (level-3 data, game), tomorrow G, E with the CNN, H.
              The fly-brain work becomes a diagnosed finding in the write-up.
```

**Thresholds:** 0.80 sits between the blind GRU (0.73) and the receptor GRU (0.83). Below it,
a model is not clearly using vision.

**Plan B** (agreed with the user): the CNN + GRU on the fly's own compound-eye image is the
working model. It is close to NeuroMechFly's own approach (a CNN on the ommatidia). The story:
the fly eye carries enough to steer (0.96); routing that through the whole connectome is
harder, and the audits show exactly where and why it breaks. Level 3 for the fly brain is
dropped either way.

## Log

- 2026-11-27 10:49: stage 1 started. The GPU reset at 12:34 killed it at step 300.
- 12:44: restart with partial checkpoints (`-r2`). Stage 1 done 15:07.
- 15:07: stage 2 started. Done 17:32, and failed (0.52).
- 17:32: safety net (A) started.
- About 17:40: turn-ceiling test on the CPU was killed (low memory). It moves to the GPU,
  after A.
- 19:59: A (VPN readout) finished, and failed. Turn agreement on visible frames 0.60; turn
  MAE 6.12 against a constant 3.59.
- About 20:15: B (turn ceiling, stage-2 brain, 96 test clips). Best linear readout of the
  teacher's turn on visible frames:

  | Stage | Visible |
  |---|---|
  | Descending neurons | 0.58 |
  | Steering outputs | 0.60 |
  | Goal circuit | 0.73 (0.80 on all frames) |
  | PFNs | 0.71 |
  | VPNs | 0.72 |
  | Photoreceptors | 0.77 |

  No stage passes 0.80 on visible frames, so the tree says **plan B**. The brain makes the
  honey's direction no easier to read than the eye already does. Readout-first (C) would
  reach about the blind model's level.
- 20:06: plan B, step F. Level-3 data generation (`hybrid-level3-600-v1`: 600 scenes, 6
  instances, world seed 2026127) into `/mnt/fastvault/minesophila/datasets/hybrid-l3-600`.
  The generator process was stopped by mistake, but the clients finished on their own.
- 22:57: done. 600 scenes, 2,400 clips, 9 rejected; all slices `complete` (not yet merged
  into one dataset).
- 22:57: receptor caches per slice into
  `/mnt/fastvault/minesophila/derived/hybrid-l3-600-receptors`, about 2.2 h.
- `/mnt/fastvault/minesophila/work/2026-11-27-l3-pipeline.sh` runs detached, log next to it.
  It waits for the slices, merges them, builds the fly-eye image cache, then trains CNN + GRU
  on level 3 (fly-eye image and panorama, seeds 0–2, GPU) into
  `/mnt/fastvault/minesophila/runs/level3-cnn/`.
- **Tomorrow:** read the level-3 CNN results (3 seeds each), then live tests of the CNN + GRU
  on levels 1 and 3 (fly-eye input), then H.

## Overnight plan (2026-11-27 → 28), followed automatically

| # | Step | Done when | If it fails |
|---|---|---|---|
| N1 | Receptor caches for the 6 level-3 slices (running) | 6 logs say `wrote` | rerun the failed slice alone |
| N2 | Pipeline: merge, fly-eye image cache, CNN + GRU on level 3 (eye and panorama, seeds 0–2, GPU) | 6 run folders with `report.json` | rerun the failed seed; on OOM drop to CPU |
| N3 | **Code:** live input path for the fly-eye CNN (`EyeImageEncoder`: receptors → `eye_images`), chosen from the run's cache metadata. Tests first | tests pass; a dry encoding of one recorded frame matches the cache's image | the panorama CNN is the live fallback |
| N4 | Results table: level 1 and level 3, all models, 3 seeds | in this file and the write-up draft | — |
| N5 | Write-up draft: `docs/records/reports/2026-11-28-results.md` (models, results, fly-brain diagnosis, audits, next steps) | committed | — |
| N6 | Live-test commands, ready to paste (CNN eye, level 1 and level 3, turned 90°, filmed) | in this file | — |

No game overnight. Tomorrow morning: the live tests (N6), then finish the write-up, push, PR.

### N6: live-test commands (morning; the game uses the GPU, so nothing else runs)

Standard: 90° turned starts with the side set by the seed; every episode filmed into
`OUT/videos/`; 20 scenes per level; seed 777. `--launch` starts and stops the game.

```bash
cd MineSophila  # the repository root
source /mnt/fastvault/minesophila/work/2026-11-26/gpu-env.sh
M=/mnt/fastvault/minesophila/derived/matrix-cache
L=/mnt/fastvault/minesophila/runs/live

# Level 1, CNN + GRU on the fly-eye image (seed-0 model; 0.96 offline)
$FB run-live --launch --run-dir /mnt/fastvault/minesophila/runs/level1-steer/cnn-gru-eye-image-level1-v1-s0 \
  --matrix-cache $M --seed 777 --scene-indexes 0-19 --scene '{"preset": "level1"}' --out-dir $L/l1-cnn-eye-s0

# Level 1 blind control (the teacher's mean command every tick), for comparison
$FB run-live --launch --run-dir /mnt/fastvault/minesophila/runs/level1-steer/cnn-gru-eye-image-level1-v1-s0 \
  --matrix-cache $M --seed 777 --scene-indexes 0-19 --scene '{"preset": "level1"}' \
  --control-policy mean-command --port-cache /mnt/fastvault/minesophila/derived/hybrid-l1-v1-receptors/receptors.fly-brain.npz \
  --out-dir $L/l1-mean-command

# Level 3, CNN + GRU on the fly-eye image (the level-3 seed-0 model from tonight)
$FB run-live --launch --run-dir /mnt/fastvault/minesophila/runs/level3-cnn/cnn-gru-eye-s0 \
  --matrix-cache $M --seed 777 --scene-indexes 0-19 --scene '{"preset": "level3"}' --out-dir $L/l3-cnn-eye-s0
```
Each writes `summary.json` (reached, ticks, Wilson interval) and videos.
- 2026-11-28, 00:07–00:37: live level 1 (user's permission to run overnight). CNN + GRU on the
  fly-eye image: **19/20 reached** (95%, Wilson 76–99%), median 47 steps. Blind mean-command
  control: 0/20. Both in `/mnt/fastvault/minesophila/runs/live/*-r2` (the first try failed on
  `--inputs`, which only works for connectome runs; fixed with `--no-inputs`).
- 2026-11-28, 03:02–04:20: N1 and N2 done. Merged 2,400 level-3 clips (250,734 frames); fly-eye
  images; CNN + GRU on level 3, 3 seeds each. Visible-frame turn agreement: fly-eye 0.81,
  panorama 0.84, blind 0.73. Overall the CNNs equal the blind model (0.80–0.81).
- 04:21–04:51: live level 3, fly-eye CNN seed 0: 4/20 (20%, 8–42%); blind control 0/20.
  7 misses left the arena; about 5 ended 1.6–2.4 blocks away.
- 12:50: the session had run out of tokens overnight. The scripts finished on their own.
  **Next (proposed):** level-3 CNN with 3x the steps (seed 0), then live again if offline
  improves. Level 1's 19/20 is the headline.
