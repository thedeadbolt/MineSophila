# Overnight report, 2026-11-25 → 26

## Summary

- **Teacher fixed as asked:** the honey counts as seen only from 2.5° (configurable), and with
  no honey in sight the teacher scans its blind sector and then walks to unsearched ground
  (it used to walk to an edge). Checked in the game on a 12-scene smoke dataset: 0 validation
  errors, approach 26/26, no-honey clips scan and cover the whole arena.
- **Level-1 dataset: only 296 of 2,000 scenes.** Claude Code stopped the generation at 02:05
  because the machine ran low on memory, and its rule is not to restart that without you.
  Likely cause found and fixed: the game clients had no heap limit (now `-Xmx4G` each).
  **Needs your go-ahead to restart** (§3).
- **Non-fly vision model: level 1 is solved.** A small U-Net heatmap finds the honey in
  every visible test frame (balanced accuracy 0.9997, 57 held-out scenes) and points within
  0.17° (colour alone: 0.984, 4.4°) (§4).
- **Your distance hypothesis, on level 1:** the honey is in the fly's photoreceptor signal out
  to 16 blocks. A model reading only the 1,724 ommatidia's receptor values finds it in 98% of
  frames at 10–16 blocks within 0.7° (check A, §4). So a fly brain failing on level 1 loses
  the information after the eye. Level 1 has nothing beyond 16 blocks, so the far-honey
  question stays open for level 2+.
- **Fly-brain audit: 14 issues, 4 high** (`docs/records/issues/fly-brain-audit/`, §5). The one that
  fits the check-A finding: ommatidia are wired to photoreceptor neurons by sorted body ID,
  scrambling the image at the first synapse.
- Also fixed: grass floors crashing the arena check; instances racing to recompile (generate
  now builds once first); the heatmap centre for near honey.

## Decisions for you

1. **Restart the level-1 generation?** With the heap fix it should fit; it is unverified over
   a long run. 2,000 scenes take ~8 h on six instances. Alternatively keep the 297 scenes
   (enough for level-1 vision) and spend generation time on level 1b and level 2.
2. **Next data for vision:** level 1 can no longer rank models (everything learned scores
   above 0.98). Level 1b (honey-coloured look-alikes) and level 2+ (distance, clutter) are
   where the eye and the models will differ.
3. **Which audit issues to fix first** before any fly-brain training. My suggestion:
   1 (target alignment), 2 (receptor path cannot run), 3 (no input-transform check),
   4 (retinotopic mapping).
4. Mirror the dataset-bias issues 4, 6–9, 11, 13 and the audit tree to GitHub, if you want them
   there.

Written as the work went; the newest entries are at the bottom of each section. Everything
named here is committed on `feat/fly-brain-contracts` unless it says otherwise. Nothing was
pushed.

## 1. Teacher and generator fixes (before you went to sleep)

| commit | what |
|---|---|
| d7574df | Grass floors always failed the in-game arena check (`WORLD_MISMATCH`): the floor palette spelled `grass_block` without its `[snowy=false]` state. Exactly the two grass scenes of the first smoke run crashed. A test now holds every block to one spelling. |
| 0e37122 | The teacher sees the honey only once it spans **2.5°** (`clips.teacher.min_visible_degrees`, configurable; the validator checks it). The hybrid teacher **scans the blind sector, then walks to unsearched ground and scans again** (ground counts as searched within ~23 blocks, where honey still spans 2.5°). Search and no-honey clips are **400 ticks**. |
| aff3890 | Dataset-bias issue 13 and the decision-log entry, with the bench table. |
| 841181a | The level-1 dataset config (2000 scenes × 4 clips; approach, pass-by and scan only, since level 1 has nothing to hide honey behind). |

Bench (level-3 evaluation scenes, simulated, 400 ticks): scan-then-search 18/19 visible
starts and 53/57 hidden; plain wandering 19/19 and 54/57. At 200 ticks every teacher, A*
included, missed about 30% of hidden starts, so 200 ticks was cutting searches short.

## 2. In-game smoke test of the new teacher (12 scenes, 48 clips)

- **Two false starts, both build races, not teacher bugs.** The six game instances each run
  Gradle; when the build is stale (the mod's `buildInfo` records the git state, so any new
  file in the repo makes it stale) they all recompile the same folder at once and some
  crash. Fix in practice: build twice until up to date, then launch, and do not touch the
  repo until every instance has started. Worth a proper fix later (build once in
  `honey-factory-tools generate` before starting instances).
- **Third try (`hybrid-l1-smoke4`): 0 validation errors** (including the new 2.5° check),
  approach clips reached the honey 26/26, 0 falls, 0 teacher failures.
- **No-honey clips (8):** each scans in place first (first step at ticks 11–31), then walks
  ~75 blocks and turns 600–1000° in 400 ticks; coverage of the arena 100%. The behaviour you
  asked for, instead of walking to an edge.
- **Turned starts with the honey in the blind spot:** the teacher searched 5–6 ticks, saw it,
  tracked it.
- On level 1 the honey is always within ~16 blocks, so the 2.5° rule rarely bites there;
  it matters from level 2 on.
- Per-clip summary: `/mnt/fastvault/minesophila/work/2026-11-26/smoke4-behaviour.txt`.

## 3. The level-1 dataset (running)

- Generation rate: about 4.2 scenes a minute on six instances; expected to finish around
  09:00.
- Fixed the cause of the smoke run crashes for good (74470fd): `honey-factory-tools
  generate` now builds the mod once before starting any instance, and a failed build starts
  none. Tested; tools suite 356 passed.

- Config `packages/fly-brain/configs/hybrid-level1-v1.json`, output
  `/mnt/fastvault/minesophila/datasets/hybrid-l1-v1`, world seed 2026116, started 00:55.
- **Changed before launch: one frame per tick** (`frames_per_tick: 1`, was 3). Training only
  ever reads each tick's labelled frame, so two thirds of the capture and encoding was
  wasted, and six instances already saturate the CPU (load 60 on 32 cores). At 3 frames per
  tick 2000 scenes would have taken ~14 h. Consequence: clip videos play at tick rate, not
  three times smoother; nothing in fly-brain reads the in-between frames.
- Note from the smoke data: no-honey clips are ~17% of clips but ~54% of ticks (400 ticks
  each against 30–90 for an approach). See fly-brain audit issue 8.

### The level-1 run was stopped at 296 scenes (low memory), not restarted

- At **02:05 Claude Code stopped the generation itself because the machine was critically
  low on memory** (its background-task guard). The six instances had accepted **296 of
  2000 scenes (1,188 finished clips)** in 70 minutes. Its rule is not to restart such a job
  without you, so **I did not restart it**.
- **Likely cause:** the game clients ran without `-Xmx`, so each JVM may grow its heap to a
  quarter of the machine (~11.5 GB); six of them could claim ~69 GB of 46. Heaps grow
  lazily, which fits an hour of normal running followed by the squeeze.
- **Fix (de63a9a):** each game client now gets `-Xmx4G` (override with
  `-Dhoneyfactory.clientHeap=3G` etc.). I checked the run task carries the flag without
  launching the game; **it is not yet checked in a long run.** If you restart, I suggest
  watching `free -g` for the first hour, or starting Claude Code with
  `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` only if you are sure memory is fine.
- **The partial slices are intact** under
  `/mnt/fastvault/minesophila/datasets/hybrid-l1-v1/slices/` (lifecycle "generating", not
  merged). I trained the vision model on their finished clips (snapshot of finished clip
  records with complete videos: `/mnt/fastvault/minesophila/work/2026-11-26/snap-0205/`).
  Whether `generate` can resume a partial run I have not checked; a restart into a new root
  is the safe option.

## 4. Non-fly vision model

Research and design (from our data, not the literature):
- Task per frame: is honey visible, and in which direction (longitude, elevation).
- The honey is small: 2.5° is ~20 pixels across in the 2480-pixel panorama, ~2.5 pixels at
  1/8 resolution; at 10 blocks it is ~45 pixels (5.7°).
- Chosen: **segmentation** (a small U-Net predicting the honey's per-pixel cover, trained on
  the mask video). Presence is the heatmap's peak; direction is the weighted centre around
  the peak, converted to angles. Dense targets give a small, far honey many supervised
  pixels, where a global classifier gets one label per frame.
- Baseline: **colour only** (each pixel scored by its RGB distance to the honey's mean
  colour). It measures how much of a level is "find the yellow"; level 1 has nothing
  honey-coloured but the honey, so colour should already do well there, and level 1b or 2
  is where a learned model must earn its keep.
- Evaluation: presence (balanced accuracy, recall, false alarms) and direction error in
  degrees, by distance band and by the honey's visible size (<1°, 1–2.5°, 2.5–5°, 5°+), and a
  "teacher-visible" subset (≥2.5°), with 95% intervals over scenes.

Code (8576a4a): `fly-brain prepare-frames`, `fly-brain train-heatmap`;
`datasets/frames.py`, `models/heatmap.py`, `tasks/heatmap_eval.py`, `experiments/heatmap.py`,
config `configs/heatmap-level1-v1.json`. Tests: frame cache (synthetic ffmpeg clip), the model
learning small blobs, the evaluation.

Bug found while testing on real clips: a tick's labelled frame is the one that ends it
(`partial_tick` 1.0), not sub-frame 0 (which is mid-tick except at tick 0). Fixed before any
training.

### Pipeline checks on the smoke data (debug run, 715 frames, 300 steps)

- The cached frames and masks line up (checked by eye on frames at 1.3 to 10 blocks).
- A first finding: direction error was worst for **near** honey (median 6° at 0–6 blocks,
  under 1° at 10–16). The decoder averaged a 5x5 window around the heatmap's peak, but a near
  honey covers hundreds of cells, so the peak's neighbourhood is not its centre. Fixed
  (3650e91): the centre is now the weighted centre of the whole connected blob around the
  peak. On level 1 the colour baseline already separates honey from no honey perfectly on
  the smoke test frames, as expected.
- Lint, format and strict pyright pass on the new code; fly-brain suite 272 passed.

### v1 on the level-1 data (finished clips of the stopped run)

- **Data:** 1,188 clips from 297 scenes, every 5th tick (at most 40 frames a clip): 16,406
  frames at 1/8 resolution (310x160, 1° a pixel). Split by scene: 203 train, 37 validation,
  57 test scenes (10,573 / 2,286 / 3,547 frames). Cache
  `/mnt/fastvault/minesophila/derived/frames/l1-v1-partial-f8-s5`.
- **Model:** U-Net 16/32/64 channels, 4,000 steps of batch 32 (58 min on the RX 7600), best
  validation at step 3,250. Run folder `/mnt/fastvault/minesophila/runs/heatmap/l1-v1-f8`
  (report.json, checkpoint.npz, log.txt, test_predictions.npz).
- **Test results (57 scenes, 1,764 honey-visible and 1,783 honey-absent frames):**

| | heatmap U-Net | colour only |
|---|---|---|
| presence balanced accuracy | **0.9997** (95% CI over scenes 0.999–1.000) | 0.984 (0.976–0.990) |
| recall / false alarms | 100% / 0.06% (1 frame) | 96.7% / 0% |
| direction error median (p90) | **0.17° (0.32°)** | 4.4° (17°) |
| 0–6 blocks: median error | 0.17° | 8.0° |
| 10–16 blocks: recall, median error | 100%, 0.19° | 88%, 1.5° |

- **Reading:** level 1 is solved by an ordinary vision model: sub-pixel direction (a pixel is
  1°) and essentially no false alarms. Colour alone already detects most honey, but places
  it badly when the honey is near (it lights up the whole yellow blob and its edges) and
  misses some far honey.
- **What level 1 does not test:** the honey is never beyond ~16 blocks (no frame under 2.5°),
  nothing else is honey-coloured, and nothing hides it. These results say nothing about
  look-alikes, distance or occlusion.

- **No hidden weak spot in v1:** recall 100% and median direction 0.16–0.19° for every clip
  type (approach, pass-by, scan) and every honey elevation band (−70° to +90°, so raised honey
  seen from close by is fine). Its single false alarm (presence 0.093) is an empty no-honey
  frame; it counts only because validation pushed the threshold to the bottom of the search
  range (0.05), since no honey frame ever scored low.

### Does resolution alone hide the honey? Same model at coarser resolutions

Your hypothesis was that vision fails for far honey because of resolution. I trained the same
U-Net on the same frames area-averaged further (`fly-brain coarsen-frames`, exact block
averages of the 1/4 cache): 1/20 (124x64, 2.5° a pixel) and 1/40 (62x32, **5° a pixel, about
the fly's 5.4° ommatidial spacing**). Same 57 test scenes.

| resolution | U-Net balanced acc. | U-Net recall at 10–16 blocks | U-Net median direction | colour-only recall at 10–16 blocks |
|---|---|---|---|---|
| 1/8 (1°) | 0.9997 | 100% | 0.17° | 88% |
| 1/20 (2.5°) | 0.9986 (CI 0.996–1.000) | 99.7% | 0.44° | 59% |
| 1/40 (5°) | 0.995 (CI 0.991–0.998) | 96.7% | 0.97° | **3%** |

- At 5° a pixel, honey at 10–16 blocks (3.6–5.7°) is at most about one pixel and usually
  less. Colour thresholding then fails almost completely, but the learned model still finds
  it 97% of the time and points within about a degree: a sub-pixel honey still tints the
  pixel it falls in (hyperacuity from one pixel's colour).
- **So on level 1, resolution alone does not make the honey invisible out to 16 blocks.**
  Caveats: box-averaged RGB pixels are not fly photoreceptors (Gaussian acceptance, spectral
  channels, a hexagonal lattice); level 1's plain floor and sky make a faint tint easy to
  spot; and level 1 never puts honey beyond ~16 blocks. Clutter will make this harder.
- The 1/40 model overfits early (best validation at step 1,250 of 4,000).
- Runs: `/mnt/fastvault/minesophila/runs/heatmap/l1-v1-f20`, `.../l1-v1-f40`.

### Check A: is the honey in the fly's photoreceptor signal?

The real test of your hypothesis: the same frames sampled through the fly-vision eye
(`fly-brain eye-check`): the default lattice of 1,726 ommatidia (1,724 valid), Gaussian
acceptance 5° FWHM, receptor channels R1–6, R7, R8, exactly what the connectome's
photoreceptors get. A non-fly model (the existing topology-aware spatial graph network) learns
presence and direction from those values alone. Same 57 test scenes, same evaluation.

| fly-eye input + spatial network | balanced acc. (95% CI over scenes) | false alarms | 10–16 blocks: recall / median direction |
|---|---|---|---|
| receptors, small net (32 wide, 3 layers), 3k steps | 0.939 (0.916–0.961) | 2.2% | 70% / 8.5° |
| **receptors, larger net (64 wide, 4 layers), 8k steps** | **0.988 (0.977–0.996)** | 1.2% | **94.7% / 1.3°** |
| receptors, larger net, 20k steps | 0.986 (0.964–0.997) | 2.2% | **97.8% / 0.7°** |
| RGB through the same eye, small net | 0.989 (0.984–0.994) | 0.3% | 92.5% / 2.6° |
| RGB through the same eye, larger net | 0.995 (0.991–0.998) | 0% | 96.1% / 0.6° |
| (reference) U-Net on 5°-pixel RGB panorama | 0.995 (0.991–0.998) | 0% | 96.7% / 1.0° |

- **On level 1 the honey is in the photoreceptor signal out to 16 blocks:** a model that reads
  only the 1,724 ommatidia's receptor values finds it in 95% of frames at 10–16 blocks and
  points within about 1.3°.
- The first, small model's drop with distance (70%) was mostly the model, not the eye: more
  width, depth and steps closed most of the gap.
- What the eye costs: sampling itself costs little (RGB through the eye is as good as the
  5°-pixel U-Net). The spectral receptor transform costs a little (1.2% false alarms against
  0%; 0.9° against 0.6° overall direction).
- **Consequence for the fly brain:** on level 1 the information reaches the photoreceptors,
  so a fly model that cannot find honey at 10–16 blocks is losing it downstream (see audit
  issue 4: the ommatidia are mapped to photoreceptor neurons by sorted body ID, which
  scrambles the image at the first synapse). Level 1 says nothing beyond ~16 blocks; that
  needs level-2+ data, where the 2.5° teacher rule and clutter start to matter.
- Runs: `/mnt/fastvault/minesophila/runs/eye-check/` (`l1-v1-f8`, `-receptors-large`,
  `-rgb-base`, `-rgb-large`, `-receptors-large-20k`). With 20k steps the receptor model
  reaches 97.8% recall and 0.7° at 10–16 blocks, but keeps ~2% false alarms where RGB has
  none: the spectral receptor channels make empty frames slightly harder to call.

## 5. Fly-brain audit

Done by a subagent, read-only, as a local issue tree: `docs/records/issues/fly-brain-audit/`
(README + 14 issues, all open, none on GitHub). The headline issues:

1. **(high) Targets are one tick off from what the model sees.** A clip's target command is
   stored with the frame recorded after that command ran, but the teacher chose it from the
   frame before. Offline the model can read the answer off the motion it is shown; live it
   must decide first. On the smoke data the same-row yaw rate predicts the teacher's turn
   with 2.47°/tick mean error, against 2.93 for what is available live. DAgger recordings are
   aligned the live way, so mixing them mixes two alignments.
2. **(high) The receptor input path cannot run anywhere yet.** Every clip-cache command and
   `run-live` require `--frontend-checkpoint`, which a receptor config refuses.
3. **(high) Training does not check which input transform a cache was built with**, so a
   spatial-coverage (shortcut) cache would silently train a "receptor" config.
4. **(high) Ommatidia are mapped to photoreceptors by sorted body ID**, which scrambles the
   image at the first synapse; shared cell-type gains cannot undo it. L1 and Mi1 have column
   coordinates that could give a proper retinotopic mapping.
5. **(medium) Learned dense maps outside the connectome carry vision to steering** (all
   ~9,200 visual projection neurons into a 2-D vector fed to the PFNs), so a steering success
   cannot yet be credited to the circuit.

Issues 6–14 (medium/low) are: previous-command columns still in the GRU path; targets the fly
cannot know (truth presence on unseen frames, search labels from the teacher's map); no-honey
search dominating level-1 ticks; reports not like for like and single seeds; compass gains
fitted on archived data and stuck at the cap; small honey below one ommatidium; live
evaluation gaps (200-step default, no hidden or no-honey episodes, seeds that can replay
training scenes); lossy training frames against raw live frames; configs pointing at archived
folders. The README lists what was checked and found clean.

I have not acted on any audit issue (you asked for an audit only).
