# The last 48 hours: priorities and GPU schedule

- **Written:** 2026-11-29 13:40.
- **Deadline:** about 2026-12-01 13:00.
- **Parent:** [index](README.md).
- **The deliverable:** the deck's benchmark, as specified in
  [the study prompt](../../../presentation/claude-study-prompt.md).
  - Offline: 3 perception models × 4 levels.
  - Live: 4 policies × 4 levels, 60 held-out episodes each.

Every result goes to `docs/records/reports/2026-11-29-endgame-results.md` with its source. Cells that
are not reached by the deadline are listed as missing, with the reason.

## Priorities

| Tier | What | Why this order |
|---|---|---|
| **P0** | Level 1 complete: <ul><li>connectome trained (E4);</li><li>offline gate and hold test (E5);</li><li>offline table for the three models;</li><li>live development runs (E6, seed 777);</li><li>final live runs for the four policies (E7, seeds 1001–1003, 240 episodes)</li></ul> | The main result: the connectome as the fly's eyes against the CNN, the oracle and end-to-end |
| **P1** | Offline table for the fly-eye CNN and the RGB CNN on levels 2, 3 and 4 | Two of the three models on every level, for a few short trainings |
| **P2** | MaleCNS trained on level 3, then levels 2 and 4 (about 3.5 h each) | The third model on the other levels |
| **P3** | Live runs on levels 2–4: E6, then E7, per level as its connectome is ready | The "should" row of E7 |
| **P4** | The levels 2/4 learning curves (24 trainings) and the extra seeds | Supports the data sizes; first to drop |
| **Always** | Write-up from the results record: ADR 0041, tables, videos | Frozen at the deadline, whatever is finished |

## Measured costs (the basis of the schedule)

| Job | Cost | Source |
|---|---|---|
| Connectome training, 2,000 steps | about 3.5 h | E4 pilot: 5.9 s per step, plus evaluation |
| CNN training, 15,000 steps | 5–13 min (13 when the CPU is loaded) | `runs/e2-curve` |
| Live episode, connectome eyes | about 1 min | `runs/live/l1-connectome-rules`: 20 videos in 19 min |
| Live episode, CNN eyes | about 20 s | `runs/live/l1-cnn-rules-l1model`: 20 in 6.5 min |
| Level-1 E7 (4 policies × 60 episodes) | about 2 h | from the two rows above |

Live episodes on levels 2–4 run longer than on level 1, so their cost is measured on E6 first.

## GPU queue (one job at a time, in this order)

1. **Now, while level 1's top-up converts:** CNN, seed 0, on level 3's rebuilt caches.
   - RGB, from the receptor cache's panorama;
   - fly-eye, from the eye image.
2. **E4:** the connectome on level 1 (v1 + top-up), 2,000 steps.
3. **E5:** `perception-gate` (CPU) and `hold-test` (20 clips × 140 held ticks).
4. **Level-1 CNN arms on the merged cache,** seeds 0–2: fly-eye and RGB. Then the E2 doubling
   check (fly-eye at 203 scenes, seeds 0–2).
5. **E6, level 1:** the connectome policy (20 episodes). The CNN, oracle and end-to-end
   policies are re-run on seed 777 if their last runs used another reach rule or another eye
   lattice.
6. **E7, level 1:** 4 policies × 3 seeds × 20 episodes.
7. **P1:** CNN arms on levels 2 and 4, as their caches finish.
8. **P2, P3, P4,** in that order, until the freeze.

**Freeze (2026-12-01 morning):** nothing new starts. The record, the tables and the videos
are finalised.

## Additions needed for the deck (test-first)

- **Score:** confusion counts, and the median yaw error on each model's *detected* positives,
  next to the standard all-in-view one (ADR 0040 stays the headline).
- **Benchmark tables:** `benchmark-tables` writes the offline and live tables (Markdown + CSV)
  from the run folders. Missing cells are marked with the reason.
- **RGB arm:** `train-perception` on the receptor cache trains on its RGB panorama, which has
  the same scene splits and labels. The raster is 64 × 124 (the panorama downscaled by 20),
  not 64 × 128, and has no ommatidial resampling. Both are documented as differences.

## Revised plan, 2026-11-30 11:10 (the deadline moved to 2026-12-01 24:00)

Decisions 14–15: one seed only. P4 covers the end-to-end models for levels 2 and 4 and their
curves. No end-to-end retrain on levels 1/3. No improvements before the deadline. Target: all
runs done tonight, about 20:00; Tuesday is buffer.

| # | Task | Resources | Runs beside | systemd unit / script | Status |
|---|---|---|---|---|---|
| 1 | Level 2: connectome evaluation, then its gate | GPU (6.3 GB) | CPU jobs | `endgame-after-live2` (`after-live.sh`) | running |
| 2 | Level 2 live: connectome, CNN, oracle (2 games) | GPU 3.4 GB + display | 6, 7, 9, 10 | `endgame-after-live2` → `live-pair.sh 2` | queued |
| 3 | Level 4: connectome training (1,500 steps) and evaluation, then its gate | GPU (6.3 GB) | CPU jobs | `endgame-after-live2` | queued |
| 4 | Level 4 live: 4 policies, end-to-end included (2 games) | GPU + display | 5 (third game, if GPU memory allows) | `endgame-after-live2` → `live-pair.sh 4` | queued |
| 5 | Level 2 live, end-to-end only | GPU + display | 4 | `endgame-final` (`final.sh`) → `live-pair.sh 2` | queued |
| 6 | E2 doubling check, level 1, n=203, seed 0 | GPU (small) | 2 | `endgame-parallel-cnn` | queued (after 1) |
| 7 | Learning curves, levels 2/4: n = 25, 50, 100, seed 0; then the report | GPU (small) + CPU | 2 | `endgame-parallel-cnn`; report in `endgame-final` | queued |
| 8 | End-to-end CNN + GRU training, levels 2 and 4 | CPU, 9 GB | all | `endgame-e2e-l2-l4` | running |
| 9 | `diagnose-perception`, level-1 held-out runs (connectome, CNN) | CPU | all | `endgame-diagnose` | queued (after 1) |
| 10 | `diagnose-perception`, level-3 held-out runs | CPU | all | `endgame-diagnose` | queued |
| 11 | Videos: one success and one failure per policy and level, same scene where possible | CPU | all | by hand, after 2 and 4 | to do |
| 12 | Results record: level-2/4 offline, gate, live and distance tables; diagnoses; curves | — | — | by hand | as results land |
| 13 | Learning-curve report, levels 2/4 (E2 closed) | CPU | — | `endgame-final` | queued |

**Guards:**
- Each live worker has its own game folder.
- The idle/sleep inhibitor is `endgame-inhibit2`, and the display must stay connected.
- Every GPU training job holds `work/gpu.lock`.
- `endgame-final` stops the after-live chain before its level-1 extra seeds.
- Every result goes to the results record with its source, and every decision to the decision
  log. Commit locally; push only when the user asks.

**Update, 13:20.** More work moved to run in parallel:
- **#9–10 done.** `diagnose-perception` on levels 1 and 3 finished at 13:03; the pooled result
  is in the results record ("brightness shortcut").
- **The level-2 diagnoses** (`endgame-diagnose-l2`, CPU) run now, while level 2's last live
  runs and level 4's training go on.
- **The TP13 saliency** (`endgame-saliency-cpu`, `work/2026-11-30-saliency-cpu.sh`) runs on
  the CPU during level 4's live runs, not after them. The games hold the GPU then, and about
  25 GB of RAM is free. It cannot run during level 4's training, which needs most of the RAM.
- **#6–7 done:** the E2 doubling check and the level-2/4 curves (results record, "E2,
  closed").
- **#8 done:** the end-to-end models for levels 2 and 4. Level 2's ran inside its live pair.
- **Still to come:** the level-4 diagnoses, after its live runs.
- **Decision 16, floor control:** blind + rules on levels 1–4 (`endgame-floor`), after level 4's
  live runs, about 19:30–20:30.

## Slot plan, 2026-11-30 14:15 (decision 18: as much in parallel as each slot allows)

**Resource budget:** GPU 8.6 GB, RAM 46 GB.
- Connectome training or evaluation: about 6.3 GB GPU and 35–45 GB RAM. Exclusive.
- One game with its perception: about 1.5–1.7 GB GPU and about 6 GB RAM.
- Saliency: about 25 GB RAM on the CPU; much less on the GPU.

| Slot (approx.) | GPU | Beside it (GPU / CPU) | Units |
|---|---|---|---|
| A: now → 16:00 | level-4 connectome training | nothing heavy (no RAM or GPU headroom) | `endgame-after-live2` |
| B: 16:00 → 16:20 | level-4 evaluation, then its gate | — | `endgame-after-live2` |
| C: 16:20 → ~19:00 | **four games:** level-4 live pair (connectome; CNN, oracle, end-to-end) + floor control (blind + rules, levels 1–4, two workers) | — | `endgame-after-live2`, `endgame-floor2` |
| D: ~19:00 → ~19:40 | saliency, levels 1, 3, 2, 4 (under the GPU lock) | level-4 floor diagnoses (CPU); `final.sh` closing steps (CPU) | `endgame-saliency-gpu`, `endgame-diagnose-l4`, `endgame-final` |
| E: ~19:40 → ~00:00 (if the user says go) | per-edge MaleCNS ablation, level 1: training, then evaluation | — | to be queued |
| F: ~00:00 → ~01:00 (optional) | per-edge gate and its live runs, level 1 | — | to be queued |

Without E and F, everything is done by about 19:40.
- **Slots E–F queued (decision 19, the user said go):** the per-edge ablation
  (`endgame-ablation`), about 19:40 → about 01:00.
- **Decision 20, the full fly connectome steering the fly** (`endgame-full-brain`). The GPU
  order after the games:
  1. its ports (CPU), about 19:45;
  2. saliency (`endgame-saliency-gpu2`), about 20:05–20:45;
  3. the full brain: training (400 steps, about 1.5–2.5 h), gate and live runs, until about
     00:00;
  4. the per-edge ablation (`endgame-ablation2`), about 00:00 → 05:30.
- **18:30, pulled forward:** the full-brain port parts (`endgame-full-brain-parts`, CPU) run beside the last 3 games. The merge still waits for the games.
- **19:05, pulled forward:** the full-brain port merge, then the saliency, now run beside the last game (level 3's floor); the full-brain training still waits for it.
- **Decision 21, the night queue** (`endgame-night`):
  1. the ablation's saliency and diagnoses, about 02:00–02:30;
  2. the full brain at 2,000 steps, about 02:30–05:45;
  3. its gate and live runs, about 05:45–06:30.
  - Slide videos are done: `runs/slides-videos/index.md`.
- **05:50, the idle slot after the night's live runs:** saliency of `full-brain-l1-long`
  (`endgame-saliency-fb`, `work/2026-12-01-saliency-full-brain.sh`), about 06:15–06:30. It
  analyses the finished model; nothing is retrained.
- **06:10–06:18:** the long full brain's saliency first failed on its input width. Fixed (commit
  6a3eeb1, with a test; 501 tests pass), then rerun (`endgame-saliency-fb2`). An E4 rerun
  matched the earlier numbers.
- **Every queued run is done. The machine is idle from 06:18.**
