# The last 48 hours: priorities and GPU schedule

- **Written:** 2026-11-29 13:40.
- **Deadline:** about 2026-12-01 13:00.
- **Parent:** [index](README.md).
- **The deliverable:** the deck's benchmark, as specified in
  [the study prompt](../presentation/claude-study-prompt.md).
  - Offline: 3 perception models × 4 levels.
  - Live: 4 policies × 4 levels, 60 held-out episodes each.

Every result goes to `docs/reports/2026-11-29-endgame-results.md` with its source. Cells that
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
