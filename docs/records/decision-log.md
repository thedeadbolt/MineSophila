# fly-brain decision log

A chronological record of the decisions that shaped the fly-brain connectome model: what was
decided, the evidence for it, and where the detail lives. Each entry links to its ADR (the
decision), its results doc (the evidence) and, where useful, its commit. Add entries at the end;
do not rewrite past ones. If a later decision reverses one, say so in the new entry.

## How to read it

- **Decision:** what changed in the model or the plan.
- **Evidence:** the measurement that motivated it.
- **Status:** Accepted, Proposed (awaiting review) or Superseded.

---

## 2026-11-21: Graded, signed dynamics (ADR 0027, Accepted)

- **Decision:** neurons have a graded potential around rest, release is `0.5·tanh(2v)`,
  neurotransmitter signs are on, and type-pair gains are bounded.
- **Evidence:** the legacy ReLU policy diverged over clips (activity reached about 4 × 10⁵) and
  lost inhibition at the first synapse. The graded policy stays bounded and keeps the
  information (`pathway-information-ladder.md`).

## 2026-11-21: Readouts must be normalised; the loss was the readout, not the circuit

- **Decision:** connectome models z-score their readout neurons
  (`readout_normalization: "initial"`).
- **Evidence:** on level 1 the optic lobe keeps bearing to within 0.7° of the frontend (2.79°
  against 2.26° at the visual-projection neurons, measured with an MLP decoder). The trained
  linear readouts reached only about 14–23°.

## 2026-11-21: The central complex, not Kenyon cells, for direction memory

- **Decision:** direction memory is sought in the central complex. The mushroom body is kept for
  identity and value memory (#29).
- **Evidence:** visual Kenyon cells lose bearing (11.4–12.2° against 7.1° for their own inputs).
  Only 103 of the 9,201 visual-projection neurons feed them (`pathway-information-ladder.md`,
  `temporal-learning-results.md`).

## 2026-11-23: The compass was silent; ring-attractor operating point (9h)

- **Decision:** search the compass type-pair gains for a first-harmonic ring mode, and add tonic
  bias.
- **Evidence:** EPG activity was about 10⁻⁴ with a uniform leading mode, eigenvalue 0.52
  (`connectome-clip-memory-results.md`).

## 2026-11-23: Bridge angles were mirrored on the left (fix, 3e8ffc6)

- **Decision:** Ln and R(9−n) share a heading, as confirmed by MaleCNS Delta7 instance names.
- **Evidence:** the ring search had been optimising a scrambled pattern (harmonic content 0.63).
  After the fix it is clean.

## 2026-11-23: Thresholded release per cell type; fitted compass integrator (ADR 0028, Proposed)

- **Decision:** PEN release sits behind a smooth threshold. The compass is fitted by gradient as
  an integrator on recorded yaw, with bump gain about 0.4 and four transitions per frame.
- **Evidence:** linear PENs cannot rotate a bump. At gain 1 the circuit tops out at about
  2–3°/frame. The fitted compass dead-reckons hidden bearing at 23–34° on batch B (holding the
  last bearing gives 62°; the ceiling is 16.8°).

## 2026-11-23: Fan-shaped-body components with connectivity angles (ADR 0030, Proposed)

- **Decision:**
  - add opt-in PFN, hΔ, FC2 and FB5A components, with heading angles derived from connectivity;
  - add a learned egocentric vector into PFN, labelled an approximation, standing in for the
    noduli route.
- **Evidence:** PFL3's goal input comes from the fan-shaped body (FC2 13%, hΔ 20%, tangentials
  38%). No visual neuron reaches FC2 directly. FB column labels are about 35° off heading.

## 2026-11-23: FC2 does not hold the goal in activity

- **Decision:** abandon the activity-attractor goal memory.
- **Evidence:**
  - the hand-picked circuit has no persistent goal mode, and its hold fit stays at chance (94°);
  - FB5A is GABAergic, there is no FC2 → hΔ → FC2 loop, and hΔ scrambles ring patterns;
  - a literature check agrees: a neuron-level FlyWire preprint (arXiv:2607.18969) finds no FC2
    attractor (ADR 0030, literature section).

## 2026-11-23: Whole-connectome input fractions and two-ended headings (ADR 0031, Proposed)

- **Decision:**
  - optional normalisation by each neuron's *full* connectome input;
  - separate input-side and output-side headings for two-ended cells (hΔ).
- **Evidence:**
  - loaded-only normalisation inflated FC2's modelled input to 96% inside the circuit, against
    39% in reality;
  - hΔ input and output sides differ by a median of 117°.
  - The data-driven 865-neuron circuit with true fractions still has no FC2 attractor (0.26 at
    the gain cap).
- **Note:** the MVP keeps `"loaded"` normalisation. Switching needs a level-1 retrain and a
  compass re-fit.

## 2026-11-23: A synaptic goal store (ADR 0032, Proposed)

- **Decision:**
  - store the goal in plastic FB tangential → FC2 synapses (2,652 edges), with fast weights in
    the recurrent state, a gated rule, and the gate read from the model's own vision;
  - choose the goal circuit and steering outputs from the connectome, by input or output share;
  - train with 128-frame truncation.
- **Evidence:** the anatomy offers no activity attractor. Insect vector-memory models store
  goals in fan-shaped-body synapses, and memories set the FC2 goal in flies (Nature 2026).

## 2026-11-23: Proving the store works: probe-goal-store

- **Decision:** judge goal memory on three levels:
  1. behaviour (error by time since occlusion);
  2. mechanism (write, hold, gate selectivity, stored pattern);
  3. causality (freeze, erase, shut the gate, rotate the store).
- **Evidence for needing it:** a lower training loss can come from presence or visible frames.
  Only knockouts show the memory is causal.

## 2026-11-23: Goal store v1 is present but not used

- **Result:** 67.2° hidden bearing on batch B (compass only: 69.9°), with the best presence yet
  (0.797).
  - The knockouts change nothing and rotating the store shifts no prediction.
  - The gate is not selective (0.80 open with honey visible, 0.77 with it hidden).
  - FC2 minus EPG alone decodes hidden bearing at 50.8°.
- **Diagnosis:**
  - the store gets credit only through a readout that cannot express goal minus heading;
  - the half-open gate wrote noise.

## 2026-11-23: A biological nonlinear readout, and direct feedback for the store

- **Decision:**
  - **v2:** the readout sees *release* of PFL and steering-output neurons (thresholded, so
    nonlinear), and the write gate starts closed.
  - **v3:** add a training-only target, FC2 phase = EPG phase + k·bearing on honey-present frames.
- **Why not an MLP readout:** an artificial decoder could do the circuit's work. Nonlinearity
  should come from modelled neurons (PFL3 → LAL/DNa02). MLP decoders stay a diagnostic.

## 2026-11-23: GPU acceleration

- **Decision:** train on the RX 7600 through a separate environment (AMD JAX 0.9.1 + ROCm 7.13,
  `HSA_OVERRIDE_GFX_VERSION=11.0.0`), at batch 20.
- **Evidence:** 2.7 s/step against 9–11 s/step on the CPU. Batch 20 uses 3.5 GB of the 8 GB.
  GPU results should be checked against CPU once, because the JAX versions differ.

## 2026-11-23: Release readout helps; the store still needs direct feedback (v2)

- **Result:** reading thresholded PFL3 and steering outputs as release cuts hidden bearing from
  67.2° to 53.7° and visible bearing from 53.3° to 43.1°.
- **Store:** the closed gate never opened, so all knockouts are null. The store gets credit only
  through the readout, the same chicken-and-egg problem as v1. That motivates v3's direct
  goal-phase target.

## 2026-11-23: Graded, threshold and spiking neurons per component

- **Decision:** `neuron_models` chooses `"graded"`, `"threshold"` (a smooth rectifier, the
  firing-rate stand-in for spiking) or `"spiking"` for each component. Spiking means
  all-or-none release, a reset after each spike, and surrogate gradients.
  `learn_release_thresholds` makes the thresholds trainable per cell type, started at
  `release_threshold_initial` (−0.1, slightly below rest, like the fitted PEN).
- **Why:** in the fly, photoreceptors, the lamina and most medulla interneurons are graded,
  while most downstream neurons spike. Thresholds were what made the compass turn and PFL3
  compare goal with heading.
- **Rollout, one step at a time, each measured:** steering outputs (v4) → fan-shaped body →
  compass (re-fit) → visual projection (level-1 retrain).

## 2026-11-23: Run folders

- **Decision:** `train-connectome-clips --run-dir` writes one folder per run. It holds a copy of
  the config, a manifest (command, git revision and dirty flag, Python/JAX/devices, input
  hashes, times, exit code, result summary), the report and the checkpoint. `list-runs`
  compares them. v4 is the first run saved this way.

## 2026-11-24: Goal store v4–v6: the store is still unused; train the write path first

- **Results** (batch B, test split; hidden / visible bearing, presence):
  - v4 (threshold steering outputs, learned thresholds): 57.8° / 42.0°, 0.714.
  - v5 (v2 under the sign-aware rule, 8220c1f): 53.75° / 43.3°, 0.723. The gate stayed at 0.044.
  - v6 (v3's goal-phase target at weight 0.3, sign-aware rule): 55.1° / 42.3°, 0.792. The gate
    opened to 0.13–0.15, barely selective (correlation with visibility 0.20).
- **Store:** in every run, freeze, erase, gate-shut and rotate change hidden error by under
  0.05°. The stored pattern sits 154° from the goal in v6. The best hidden result is still v2's
  release readout (53.7°), and it gets there without the store.
- **Decision:** stop tuning end-to-end. Next, fit the write path in isolation (the stage-3
  `fit-goal-memory` write fit) so the store starts in a working state, as the staged fit did for
  the compass, and only then train end to end.

## 2026-11-24: Close 9i on v5; an action head on descending-neuron release closes Slice 9

- **Decision (9i):**
  - v5 is the 9i model: the release readout, with the store present but unused.
  - The goal store is recorded as a negative result, and work on it resumes after the deadline
    (fit the write path first).
- **Decision (action head):**
  - teacher forward, turn and pitch commands are read from the *release* of the steering-output
    neurons (DNa02, DNb01, LAL…) by a linear map, standing in for the ventral nerve cord;
  - it is trained with localisation, on visible and hidden frames, since the teacher still acts
    on the honey's true position while it is hidden.
- **Why release, and why linear:** as for localisation, nonlinearity should come from modelled
  neurons, not from an artificial decoder.
- **Comparisons:**
  - graded, threshold and spiking steering outputs;
  - threshold and spiking fan-shaped-body goal circuit;
  - a visual-projection shortcut ablation;
  - a GRU control trained on the same frames (three seeds).
- **Deferred:** threshold or spiking compass (needs an integrator re-fit) and visual projection
  (needs a level-1 retrain).

## 2026-11-24: Spiking steering outputs fire tonically; z-score the action head

- **Finding (action head):** the first action-head run stayed at the constant baseline.
  Steering-output release varies by about 1e-4, too little for a linear head trained 400
  steps with Adam to use.
  - **Decision:** z-score the action neurons' release, as the readout's is, fold it into the
    weights after training, and start the bias at the mean command (7d4e3ff).
  - **Result:** turn direction went from 49% to 76% (visible) and 61% (hidden).
- **Finding (spiking):** spiking steering outputs give chance turning and worse hidden bearing
  (71.6°).
  - Learned thresholds stay near their start of −0.1, below rest, while these neurons' activity
    moves only about 1e-4 around rest.
  - Each spiking neuron is therefore always over threshold: it fires on every transition,
    resets, and its release is constant.
  - **Decision:** threshold models stay the rate stand-in for now. Spiking needs the circuit's
    activity rescaled so that membrane swings cross a threshold above rest. That is a re-fit
    after the deadline, and the −0.1 start is not used for spiking components.
- **Evaluation-time knockouts** (`knockout-actions`, 3ad461d), graded model, level 3 test:
  - silencing all PFL lowers turn agreement from 76% to 64% (visible) and 61% to 54% (hidden);
  - silencing EPG lowers it to 68% and 55%;
  - silencing FC2 lowers it to 71% and 59%;
  - silencing PFL3 alone or DNa02 has little effect.
  - So steering runs through the compass and the PFL comparison, as in the fly.

## 2026-11-24: fb-threshold is the Slice 9 model, and Slice 9 closes on level 3

- **Decision:**
  - the live model is `fb-threshold`: threshold neurons in the fan-shaped-body goal circuit and
    the steering outputs, with learned thresholds (`runs/actions-v2-fb-threshold/`);
  - levels 1 and 2 are trained with it.
- **Evidence:**
  - best connectome bearing (51.9° hidden, 38.4° visible);
  - hidden-frame turn direction 69%, equal to the vision-only GRU, against 61% for graded;
  - knockouts: silencing EPG or PFL drops hidden turning to chance (51%).
  - Details: `fly-brain-slice9-actions-results.md`.
- **Rejected:**
  - graded (worse on hidden frames);
  - threshold steering outputs alone (worse bearing);
  - spiking (tonic firing at the −0.1 threshold);
  - the visual-projection shortcut (64% visible).

## 2026-11-24: Live evaluation as student-driven clip datasets (ADR 0033, Proposed)

- **Decision:** live evaluations and DAgger data come from the dataset generator, with the fly
  driving the teacher's ticks (`clips.student`, `fly-brain drive-student`), instead of a
  separate recorder.
- **Why:**
  - the generator already writes complete, validated clips (clip types, starts, the teacher's
    label every tick, reaching, miss reasons, full metadata), which the visualizer reads;
  - a student dataset goes through `prepare-port-clips` like any other, for neural traces and
    DAgger training data.
- **First run:** `student-l1` (6 scenes × 2 clips) completed and validated. The fly reached the
  honey in 6 of 7 approach clips, with one `student_failure` and 12 guarded ticks in one clip.
- **Also:** `target.height_blocks` puts the honey on a support column at varied heights. The
  teacher already reaches raised honey and looks up at it. Floor-only datasets are unchanged.
  This gives pitch something to learn (#35).

## 2026-11-24: DAgger round 1 swaps wall-pushing for freezing

- **Result:**
  - level 3 live: 1/10, against 2/10 before;
  - pushing into walls fell from 4 to 0 episodes, and stopped or frozen rose from 4 to 9.
- **Diagnosis:**
  - the fly imitates the teacher's stop (its most common act) without the turn that goes with
    it;
  - separately, post-reach linger frames teach it to stop when the honey is large and near,
    and it stops at 2.3–2.6 blocks.
- **Decision (proposed):** before more DAgger rounds, mask the linger frames, and rebalance
  stand-still frames so stops are only imitated with their turns. Measure on the same
  level-3 scenes. Details: `fly-brain-slice10-live-results.md`.

## 2026-11-24: Pathfinding through the collision pathway and a reactive teacher (ADR 0034, Proposed)

- **Problem:**
  - the fly finds the honey but fails around obstacles on level 3 (2/10; walker 5/10);
  - its turns agree with the teacher's only at chance on its own states;
  - the teacher's A* detours depend on a remembered map the fly cannot have.
- **Evidence:**
  - in MaleCNS, LPLC1 projects to DNp03 (20% of DNp03's input) and DNp06;
  - PFL3 projects to the LAL and to DNa02;
  - the ascending neurons AN06B012, AN06B075 and AN08B026 feed MDN;
  - the literature: Tanaka & Clark (LPLC1 slowing), Rayshubskiy et al. (DNa02 steering), MDN
    touch reversal;
  - camera-only systems constrain the command with explicit free-space predictions (Tesla,
    DroNet, TransFuser, ChauffeurNet).
- **Decision:**
  - the mod records clearance rays (privileged) and an antenna touch sense;
  - collision, descending and touch components are chosen from connectivity;
  - a clearance auxiliary target, with the action head reading the descending neurons;
  - a reactive (VFH and bug-style) teacher;
  - an optional reflex arm.
- **Plan:** `docs/records/plans/2026-11-24-fly-brain-slice10b-pathfinding.md`.

## 2026-11-24: ADR 0034 pathways resolved from MaleCNS

- **Selection:** `trace-circuits`, at synapse weight ≥ 5. Shares are measured per source or
  target cell type, as ADR 0032 does for inputs. Pooling all three collision types let
  LPLC2, the largest, swamp LPLC1's targets.
- **Collision relays:** 29 types, 216 neurons, including PVLP113, PVLP011, PLP219, LT83,
  DNp03, DNp06, DNp35 and the giant fiber DNp01.
- **Descending steering:** DNa02, DNa01, MDN, DNp03 and DNp06 (12 neurons).
- **Steering bridges:** 77 types, 515 neurons, including PS049, PS059, LAL083, LAL126,
  LAL300m, AOTU019, PFL3 itself and several ascending types.
- **Touch:** AN06B012 is the only ascending type giving at least 2% of MDN's input
  (2 neurons). AN06B075 (1.8%) and AN08B026 (1.7%) fall just below the cut.

## 2026-11-25: Reactive teacher fixed with body-wide corridors; level-3 data regenerated

- **Evidence:** in the first reactive level-3 data (232 clips), 13/30 detours reached the
  honey. The failed ones split into two groups:
  - timed out while grinding along walls, bumping on 46% of ticks;
  - searched for all 200 ticks and wandered off.
- **Bench:** the rebuilt evaluation scenes showed 16.9% bump ticks.
- **Fix:** steer by body-wide corridors, the centre line plus two lines just inside the body's
  half-width, in tracking and in search.
  - Bench after the fix: 19/20 reached (A* 18/20) and 0.6% bump ticks.
  - From hidden starts: 37/60 (A* 42/60).
- **Rejected on the bench:** structure following (4/20 from hidden starts) and a sweeping
  search (7/20).
- **Regenerated data (400 clips):** detour 39/60, search 36/44, occlusion 56/67,
  approach 149/153.
- **Limit:** U-shaped structures. See ADR 0034, "Results so far and known limits".

## 2026-11-25: The hybrid teacher (issue #42) does not beat both teachers; keep the reactive data

- **What was tried:** `HybridTeacher` steers locally like the reactive teacher. When it gets
  no 0.5 blocks nearer for 25 ticks, it follows A* over the seen map until 2 blocks nearer
  (or 80 ticks pass). It can optionally hand search over to the A* teacher's frontier search.
- **Bench** (rebuilt level-3 evaluation scenes; hidden starts ×3):

  | Variant | Evaluation scenes | Hidden starts (of 60) |
  |---|---|---|
  | Frontier search from the start | 17/20 | 41 |
  | Frontier search after 30 ticks | 18/20 | 36 |
  | Frontier search after 60 ticks | 18/20 | 31 |
  | Trap escape only | 19/20 | 37 |
  | Reactive | 19/20 | 37 |
  | A* | 18/20 | 42 |

  The spread is within the noise of 20 and 60 runs.
- **Why the hybrid can't help much here:** the remaining misses are search, not traps.
  - The search wanders far from the honey before seeing it: in one run it got from 11.7 to
    36 blocks away before seeing the honey at tick 180, too late to walk back.
  - In the regenerated data, failed detours do not grind (bump fraction 0.00). All 14
    detour "teacher failures" are pure search that never saw the honey.
  - The simulated U-traps were solved by both teachers (30/30).
- **Decision:**
  - Train the Slice 10b arms on the reactive level-3 data.
  - Keep `HybridTeacher` (trap escape only by default) as tested code.
  - The next lever is search: a search that stays near cover, or DAgger with the live
    teacher on the fly's own states.

## 2026-11-25: live evaluation starts turned 90 degrees, and every episode is filmed

- **Decision:** `run-live` now turns the body 90 degrees before the brain drives, by default.
  The side is left or right, fixed by seed and scene, so every arm gets the same starts.
  `--turn-before-deg 0` gives the old viewpoint start. Earlier results at 0 degrees stay
  labelled as such.
- **Evidence:** from the viewpoint, which mostly faces the honey, a blind walker that sends
  the teacher's mean command every tick reached 11 of 20 level-3 scenes (seeds 778 and 779).
  Every brain arm reached 0 to 8. The viewpoint start rewards walking ahead, not finding.
- **Also:** each live episode now writes `videos/s<seed>-scene<index>.mp4` (the fly's camera
  frame with a status strip for forward, turn, bumps and touch), to diagnose wall pushing.
- **Requested by the user.** The turned-start lanes for all arms are queued
  (`turned90.sh`), followed by DAgger on P1v, which collects with turned starts too.

## 2026-11-25: Hard reset: the connectome must do the vision; hybrid-teacher data; honest controls (proposed)

- **Decision (reset):**
  - All live runs, the Slice 10 action and pathfinding model runs, and the reactive-teacher data
    and caches are archived in `/mnt/fastvault/minesophila/archive/2026-11-25-reset/` (2.6 GB),
    leaving `runs/` empty.
  - The flat localisation reports and checkpoints stay.
  - Training restarts level by level (1, then 2, then 3). Each stage is filmed and reviewed in
    the viewer before the next.
- **Decision (input): no shortcut eye.**
  - The connectome receives raw receptor responses from fly-vision (R1–6, R7 and R8 per
    ommatidium), `input_transform: "receptor"`.
  - The frozen spatial-coverage frontend is dropped as an input. It is a supervised
    honey-segmentation network trained on the honey masks, and fed the connectome a
    per-ommatidium honey heatmap (status `SHORTCUT`). With it, the connectome only had to turn
    a heatmap into steering, and the recognition was done before the fly brain.
  - Every Slice 8–10 action result used that shortcut, including fb-threshold's 9/10 level-1
    lock-on (91% turn-toward). Those results do not carry over and are not the baseline.
- **Decision (models):**
  - **Under test:** the fb-threshold connectome (threshold neurons in the fan-shaped-body goal
    circuit and steering outputs, z-scored action head on descending release), with
    receptor input.
  - **Ceiling:** a conventional CNN + GRU trained end to end from the raw image to the teacher's
    commands on the same clips. It answers how well ordinary computer vision does the task.
  - **Control:** a GRU on the same raw receptor input as the connectome. It separates "the
    information is not in the receptors" from "the connectome cannot extract it".
  - **Dropped as controls:** the GRUs of Slice 9 got no picture. "Vision-only" got the
    frontend's four outputs (presence and direction: the answer); "context" added the previous
    tick's command, which offline lets a model repeat the teacher (copycat).
- **Decision (inputs besides vision):**
  - Allowed: body senses (speeds, yaw and pitch rate, head pitch, on ground, bumped, touch).
  - Left out: the previous tick's command, for the copycat reason.
  - No model ever receives the honey's position. Truth is used only for the teacher's labels
    and scoring.
- **Decision (data):**
  - New datasets per level, labelled by the **hybrid teacher** (reactive steering with A* over
    the seen map when stuck; `clips.teacher.kind: "hybrid"`).
  - Honey on the floor or on a 1–2 block column (`target.height_blocks: [0, 2]`), its top 1–3
    blocks up and always reachable.
  - The live evaluation keeps 90° turned starts.
- **Evidence:**
  - Teacher bench, level-3 evaluation scenes, seeds 778 and 779: hybrid 20/20 with the honey on
    the floor and 20/20 raised; A* 20/20 and 20/20. From hidden starts 46–50 of 60, with the
    misses never seeing the honey within 200 ticks.
  - Live in the game, the reactive teacher reached 20/20 with turned starts and raised honey.
  - Slice 7 receptor-input connectome, level-1 stills: presence 47%, bearing error 66°, at chance.
    That setup is older than graded signed dynamics, normalised readouts, per-type thresholds
    and clip memory.
- **Consequences:**
  - The level-1 result may start near chance. If the receptor-input connectome cannot find the
    honey while the receptor GRU can, the next decision is about the optic-lobe model, not
    steering.
  - New work is needed before training:
    - receptor port caches (the current caches hold frontend outputs);
    - a CNN + GRU action model (the existing image CNN is stills-only);
    - a receptor-GRU action config.
  - The hybrid teacher's search can still miss honey that stays hidden for 200 ticks; search
    clips carry that label noise.

## 2026-11-25: Where raw vision breaks: receptors, distance, or the connectome (proposed)

- **Question:** the fly brain should find the honey from raw receptor responses. Before training
  steering, find out where that can break:
  1. **In the eye model:** fly-vision's receptor responses lose the honey.
  2. **At distance:** far honey covers too few ommatidia (about 5° each) to see. The user's
     hypothesis; if true, a second sense (smell) is the remedy.
  3. **In the connectome:** the information is there, but the compiled optic lobe cannot
     extract it.
- **What is already known (no new run):**
  - The spatial-coverage model takes the same raw receptor responses (1,726 ommatidia × R1–6,
    R7, R8) and reaches 97.5% presence and 3.5° bearing on level-1 test stills
    (`first-connectome-model.md`). On average the honey is in the receptor signal.
  - A plain MLP on raw receptors reached 58% and 61° (Slice 5, `localisation-baseline-results.md`):
    an unsuitable or overfitted model, not missing information.
  - The connectome on raw receptors reached 47% and 66° (Slice 7), with a model much older than
    today's.
- **Check A, distance (now):** score the receptor-level spatial model on the level-1 test stills
  by distance to the honey and by its visible pixels.
- **Check B, connectome (after A):** train today's connectome on raw receptors for level-1
  localisation only, and score it the same way.
- **Outcomes and consequences:**

  | Check A at range | Check B | Meaning | Next |
  |---|---|---|---|
  | holds | works | the honest pipeline works | level-1 steering on hybrid-teacher data |
  | holds | fails | the eye is fine; the optic-lobe model is the bottleneck | work on the optic lobe only |
  | fails far, fine near | — | resolution limits far honey | add smell (or another long-range cue) for far honey; vision for near |
  | fails everywhere | — | the receptor model loses the honey | fix fly-vision first |

## 2026-11-25: Start from zero data: everything generated before today is archived

- **Decision:**
  - Every run, scene set, training set and derived cache is moved to
    `/mnt/fastvault/minesophila/archive/2026-11-25-reset-full/` (178 GB):
    - `datasets/`, `pilot/` (with the old pipeline scripts), `acceptance/`, `derived/`
      (caches, checkpoints, reports), `runs/`, `student/` and `trials/`;
    - the earlier Slice 10 archive.
  - Also archived: `cache/` (fly-vision sampling matrices and viewer graphs, which rebuild
    themselves), `handoffs/` (a deliverable made for someone else) and our derived
    `first-visual-network.json`.
  - Kept live: only the three official Janelia MaleCNS v1.0 files in
    `connectomes/male-cns-v1.0/`. They are source data, not ours, and their SHA-256 hashes match
    the values pinned in `male-cns-v1-inspection.md`, which the loader checks.
  - Nothing is deleted; the archive is removed only on the user's word.
- **Why:** the user does not trust data generated by earlier versions of the mod, teachers and
  pipelines, and wants every result from here on to rest on data generated and checked now.
- **Consequences:**
  - The "What is already known" numbers in the previous entry (97.5% and 3.5° for the
    spatial-coverage model on receptors, 58% for the MLP, 47% for the Slice 7 connectome) are
    history, not evidence. Checks A and B run on newly generated data.
  - Every model is retrained from scratch or from source-derived checkpoints only. The compass
    and integrator checkpoints were in `derived/`, so they are archived too, and any stage that
    needs them refits them on new data.
  - The viewer has nothing to show until the first new run.

## 2026-11-25: Dataset generator biases fixed; scene-recipe-v2

- **Decision:** fix the twelve generator biases found in review (`docs/records/issues/dataset-bias/`)
  before generating any data for the reset. The generator becomes `scene-recipe-v2`.
- **What changes in the data:**
  - **Clip starts:** detour and search clips start facing a random way (before, they faced
    their hidden honey). Half of approach and pass-by clips are turned too
    (`turned_start_fraction`).
  - **Support columns:** raised honey's column also stands in honey-absent scenes, in a
    material drawn per scene.
  - **Look-alikes:** they sit beside the honey in half of the level-2 and level-3 scenes
    (`near_lookalikes`).
  - **Decoys:** decoy hiding structures hug other cells (`decoy_structures`), and hiding
    structures rise with raised honey.
  - **`level1b`** adds sparse blocks, some honey-coloured, to level 1.
  - **Floor and light:** both are drawn per scene (neutral floors, 3000–9000 ticks of daylight).
  - **Linger ticks** after reaching the honey are labelled, and left out of imitation by
    default.
  - **Clips skipped** after all their attempts are counted. The clip report checks the
    delivered mix (`--max-mix-shortfall`) and the start distances. Hidden-start clips can
    start farther out (`hidden_start_distance_blocks`).
  - **Caches and reports:**
    - caches keep each frame's or sample's distance to the honey;
    - reports give results per distance band (0–6, 6–10, 10–16, 16+ blocks) and 95%
      intervals bootstrapped over scenes;
    - the acceptance report gives accepted honey heights and distances.
- **Evidence:** the code review in the issue tree. Each fix has a test, and the suites pass:
  mod 563, tools 354, fly-brain 260.
- **Consequences:**
  - `scene-recipe-v2` keys every random stream, so the same config gives different scenes
    than v1. No archived dataset is comparable with new ones, which the reset already
    accepted.
  - Level 1 still only tests "anything on the floor". Recognition claims need `level1b` or
    higher.
  - Not covered:
    - the client gametests' golden images (they need the game);
    - an end-to-end training run through the new report sections;
    - the camera's direction from the honey, which is not reported.

## 2026-11-25: The teacher must see what the fly could; search scans, then walks

- **Decision:**
  - The teacher counts the honey as seen only once its visible part spans at least 2.5°
    (`clips.teacher.min_visible_degrees`, chosen by the user as about half the 5.4°
    ommatidial spacing; configurable per dataset).
  - With no honey in mind, the hybrid teacher scans the camera's blind sector, then walks to
    ground it has not searched (within about 23 blocks, where honey still spans 2.5°) and
    scans again. It used to only wander.
  - Search and no-honey clips last 400 ticks (were 200 and 32).
  - Also fixed: grass floors always failed the in-game arena check (`WORLD_MISMATCH`), because
    the floor palette spelled grass without its block state. Two of six smoke instances crashed.
- **Why:** the user saw that searching without honey walked to an edge and that the teacher
  reacted to honey far beyond what the fly's eye resolves. Labels built on information the
  model never receives can only be learned as noise.
- **Evidence:** the level-3 bench in `docs/records/issues/dataset-bias/13.md`. At 400 ticks
  scan-then-search finds honey 18/19 from visible starts and 53/57 from hidden ones, against
  19/19 and 54/57 for wandering. At 200 ticks every teacher missed about 30% of hidden
  starts, A* included. The smoke crash: exactly the two grass-floor scenes (s9, s10) failed.
- **Consequences:**
  - The teacher no longer finds honey every time when it starts hidden (about 93% in 400
    ticks on level 3). Without cheating this is a limit, not a bug: a searcher that knows
    only what it has seen can run out of time. Every tick's label is still right for what was
    seen.
  - Approach labels start later for far honey (beyond about 23 blocks).
  - No-honey and search clips are twice as long, so generation takes longer.
  - Live evaluation should allow 400-tick episodes to match.
  - Not yet checked in the game; the level-1 smoke dataset is the first check.

## 2026-11-26: Non-fly vision reference on level 1, and check A (the eye's signal)

- **Decision:** the non-fly reference is a segmentation model: a small U-Net predicting the
  honey's per-pixel cover from the panorama (trained on the mask video), presence from the
  heatmap's peak, direction from the blob's weighted centre (`fly-brain train-heatmap`). Check
  A samples the same frames through the fly-vision eye and trains the spatial graph network on
  the receptor values (`fly-brain eye-check`).
- **Data:** the finished clips of the level-1 run that was stopped for low memory: 1,188
  clips, 297 scenes, 16,406 frames (every 5th tick, at most 40 a clip), split by scene
  (203 / 37 / 57). Not the planned 2,000 scenes; nothing archived.
- **Evidence (57 test scenes; 95% intervals over scenes):**
  - U-Net at 1° a pixel: balanced accuracy 0.9997 (0.999–1.000), median direction 0.17°;
    colour-only baseline 0.984, 4.4°.
  - Same U-Net at 5° a pixel (about the fly's ommatidial spacing): 0.995 (0.991–0.998);
    96.7% recall and ~1° at 10–16 blocks, where colour alone finds 3%.
  - Fly-eye receptors (R1–6, R7, R8 of 1,724 ommatidia) with a 64-wide, 4-layer spatial net:
    0.988 (0.977–0.996), 94.7% recall and 1.3° median direction at 10–16 blocks. A small
    under-trained net gave 70%, so most of the early distance drop was the model. RGB
    through the same eye: 0.995, 96.1%, 0.6°.
- **Consequences:**
  - On level 1 (honey within ~16 blocks) the honey's presence and direction are in the
    photoreceptor signal. A fly model that fails there loses the information downstream of
    the eye (first suspect: fly-brain audit issue 4, the scrambled ommatidium-to-photoreceptor
    mapping), not to the eye's resolution.
  - The user's resolution hypothesis is not refuted beyond 16 blocks: level 1 has no such
    frames. It needs level-2+ data with honey farther away.
  - Level 1 is too easy to rank vision models: everything learned scores above 0.98. Harder
    data (level 1b look-alikes, level 2+ distance and clutter) is the next test.
  - Single seed each; the larger eye-check runs were still improving at their last step.

## 2026-11-26: Level-1 imitation: loss shares per clip type, not shorter no-honey clips

- **Decision:** keep the 400-tick no-honey clips (full arena scans, as decided the night
  before) and give each clip type a set share of the action loss instead:
  approach 0.5, pass-by 0.15, scan 0.15, no-honey 0.2 (`action_clip_type_shares` in the
  fb-threshold configs, `clip_type_shares` in the level-1 GRU, senses-only and CNN + GRU
  configs). A clip type with labelled frames but no share is refused.
- **Evidence:** the finished level-1 clips (1,188 clips, 297 scenes, 111,735 labelled ticks)
  divide as no-honey 58.7% (164 clips × 400 ticks), approach 30.1% (633 clips, 53 ticks
  each), pass-by 7.0%, scan 4.2% (32 ticks each). Audit 8 estimated 60% from the config.
- **Why these shares:** approach is the skill level 1 tests, so it gets half. Pass-by and scan
  are the frames where honey is seen while the teacher does not walk straight to it, which
  is what separates seeing from habit, so each gets three times its natural share. No-honey
  search keeps a fifth: a student must still do something when nothing is visible, and the
  search labels depend on the teacher's map (ADR 0035), so they should not dominate.
- **Consequences:**
  - Reports give the natural share (`frame_share_by_clip_type`) beside the shares used, and
    split imitation by clip type, so the weighting cannot hide a clip type's score.
  - The shares are a judgement, not a fit. An arm with natural shares (empty setting) is one
    config line away.
  - Truncation (128 frames for the connectome, 32 for the GRU) stays until
    `probe-state-memory` has measured a trained brain's state horizon on the new data.

## 2026-11-26: The eye feeds the photoreceptors by retinotopic column

- **Decision:** the model under test (fb-threshold and its arms) uses
  `receptor_map: "retinotopic"` (`connectome/retinotopy.py`): each photoreceptor takes the
  medulla column of its strongest partner with `assignedOlHex1/2`, and columns are placed on
  fly-vision's eye. The old body-ID rank map stays as the named control arm
  (`…-fb-threshold-rank-map-v1`). Fly-brain audit 4.
- **Evidence (MaleCNS v1.0):**
  - Columns: 99% of R1–R6, 99.5% of R8 and 89% of R7 have a partner with a column, mostly
    L1/L2 (R1–R6, the lamina cartridges), and L3, Mi4, Mi9 and Tm20 (R7/R8). 202
    photoreceptors have none and get no input.
  - Hex geometry, from synapses between single-column cell types: the neighbours are
    (±1, 0), (0, ±1) and (1, 1)/(−1, −1). Weights to those offsets are 22,000–45,000, against
    about 3,000 to (1, −1).
  - Orientation: of the 12 lattice symmetries, those whose dorsal-rim columns (R7d/R8d) land
    within 35° of fly-vision's dorsal-rim ommatidia are kept; the left eye is the right one
    mirrored. The best outline then gives right = 60° rotation, left = its mirror. The
    dorsal-rim error is 26° (right) and 24° (left). A 60°-rotated alternative is close
    (outline error 13.8 against 12.5), and the manifest keeps every candidate's scores.
  - Neighbourhoods: photoreceptors in neighbouring columns get ommatidia a median 5.0°
    apart (88% within 8°) with the retinotopic map, and 55.9° (2%) with the rank map.
  - Drive: the left eye has 1,107 R1–R6, 542 R7 and 624 R8 on 569 of its 863 ommatidia; the
    right has 2,237, 687 and 698 on 667. Recorded in the map and every training report.
- **Consequences:**
  - Port caches built with the rank map no longer match the model under test (their
    input-map hash differs), so caches must be rebuilt.
  - About a third of the left eye's ommatidia, and a quarter of the right's, feed nothing,
    because the reconstruction lacks their columns' photoreceptors. A turning bias is
    possible; `probe-turn-bias` measures it on a trained run with left-right symmetric
    stimuli.
  - The orientation relies on fly-vision's dorsal-rim placement. If it is wrong, front and
    back may still be off by 60°, and the rank-map arm and the 60° alternative are how to
    tell.

## 2026-11-26: The teacher's sighting threshold stays at 2.5°, justified by Check A

- **Decision:** `min_visible_degrees` stays 2.5. Fly-brain audit 11 asked for it to be set
  from Check A, not from half the ommatidial spacing.
- **Evidence (Check A, level 1, 57 test scenes):** the best receptor model (fly-vision's 1,724
  ommatidia, 20,000 steps) finds visible honey of 2.5–5° on 93.5% of frames (154 frames),
  median direction error 0.9°, and of 5°+ on 99.9% (1,610 frames). RGB through the same eye
  gives 89.6% at 2.5–5° (8,000 steps). Level 1 has no visible honey smaller than 2.5°: every
  honey is within 16 blocks. So the threshold is reliable where it applies, and nothing in
  level 1 says whether a lower one would be.
- **Consequences:**
  - The threshold is revisited when level-2 data puts honey beyond 23 blocks, by
    Check A per visible angle on that data.
  - Imitation is reported per distance band by the shared action evaluator (audit 9), so
    level-1 results can be read per band.
  - A contrast-normalised receptor arm (`input_transform: "receptor_contrast"`, config
    `…-fb-threshold-receptor-contrast-v1`) is ready for when the connectome misses honey
    that Check A shows is in the receptors.

## 2026-11-26: Decisions delegated after the audit fixes

The user asked Claude to decide these.
- **ADR 0035 accepted:** level-1 imitation keeps the teacher's search labels, with
  per-clip-type loss shares and separate reporting; dropping them stays an arm
  (`action_beliefs`).
- **Level-1 loss shares confirmed:** approach 0.5, pass-by 0.15, scan 0.15, no-honey 0.2
  (entry above).
- **Compass cap:** chosen by rule once the refits end. The cap goes up to 8 only if the cap-8
  fit integrates yaw clearly better and its gains settle below 8; otherwise it stays 4. The user
  thinks the neuron model (how the rate neurons fire), not the anatomy, is the likely
  reason the fit wants stronger synapses, and there is no time to tune it now. A raised cap is
  a workaround, not a claim about the synapses.
- **No new data now:** the first fly-model comparison uses the 297 finished level-1 scenes,
  the data the non-fly reference was trained on. Level 2 (needed for far honey) comes after
  the first fly results. The full level-1 run is not restarted.
- **Push and PR** after the final whole-branch review passes. The audit and dataset-bias issue
  trees are not mirrored to GitHub for now.
- **Found while doing this:** the fb-threshold v1 config still had `input_transform:
  "spatial_coverage"`, the frozen-frontend shortcut the 2026-11-25 reset removed. The reset's
  "raw receptor input" was never written into the config. The audit's check (issue 3) would
  have refused it at training time. Version 2 sets `"receptor"`.

## 2026-11-26: The frozen spatial-coverage frontend is removed

- **Decision (the user's request):** the code that fed the brain the frozen spatial-coverage
  frontend's heatmap is deleted, not kept as an arm:
  - `input_transform: "spatial_coverage"` and `SpatialCoverageInputTransform`;
  - `--frontend-checkpoint` on every command;
  - `prepare-clips` (frontend presence and direction per frame) and the conversion path that
    ran the frontend;
  - the `train-recurrent` "static frontend" baseline;
  - the `shortcut_arm` setting;
  - the 41 configs that used it. Their runs are archived, and git keeps the files.
- **What stays:** old caches built through the frontend are still recognised, and refused, by
  every training command. The spatial network itself stays as a non-fly reference
  (`train-spatial`, check A). It reads receptors and never feeds the brain.
- **Why:** it handed the brain the honey's position (the 2026-11-25 reset), and the model
  under test still had it set (found today). Keeping it as an arm only invited mistakes.

## 2026-11-26: Neuron dynamics that carry the signal (ADR 0037)

- **Decision:** change the neuron and synapse model, with the connectome unchanged.
  - Type-pair gains become `exp(θ)`, with no cap.
  - Each cell type gets a trained resting potential and time constant, as in flyvis
    (Lappalainen et al. 2024).
  - Training starts from per-type input scales set by `calibrate-dynamics`. This is LSUV per
    cell type, applied only to inputs from another stage, with damped passes.
  - The old dynamics stay as Check B's "before" arm. Raw count weights (`"counts"`) are
    implemented but not used in v2, because the compass and goal fitters need gains of
    order 1.
- **Evidence:** untrained, calibrated on 8 smoke clips and probed on 24 (2,610 frames):
  - Activity fell from 0.37 in the photoreceptors to 0.0016 at steering (approach issue 7).
    After calibration every stage sits at 0.08–0.11. The steering outputs reach 0.10.
  - The honey's side stays decodable through the VPNs (AUC 0.79). It rises in the goal
    circuit (0.61 to 0.69) but not at the steering outputs (about 0.58).
  - Scaling within-stage recurrent edges made the ring and goal circuits oscillate between
    silent and saturated, so those edges are left out.
- **Consequences:**
  - Check B trains `check-b-dynamics-v2` after the two old-dynamics arms
    (`check-b-resume.sh`).
  - The verdict on issues 2, 5 and 7 waits for `probe-stage-signal` and the action eval on
    the trained runs.
  - If the new dynamics win, v2 and its arms switch to them.

## 2026-11-26: Calibration sets each neuron's centre and each type's spread

- **Decision:** `calibrate-dynamics` centres each neuron on its release threshold (or rest):
  a per-type part goes into the trained resting potential and the neuron's remainder into
  its fixed bias. Input scales then bring each type's frame-to-frame std to 0.1, and types
  more than 5% saturated are scaled down.
- **Evidence:** five variants are compared in ADR 0037. Mean-level targets rewarded
  constant offsets and lost the honey's side in the visual stages. The chosen variant
  leaves at most 11% of frames saturated, and no stage silent.
- **Consequences:**
  - Side AUC at the steering outputs stays at about 0.57 untrained in every variant. That
    is training's job, and Check B decides it.
  - Check B was restarted (`check-b-resume2.sh`, `-r2` run folders). The first run trained
    for 2 hours, then ran out of GPU memory in evaluation before saving. Fixed:
    evaluation runs in chunks of clips, and the checkpoint is saved first.

## 2026-11-26: Calibrated dynamics must be stable; calibration is tested against no calibration

- **Decision:** `calibrate-dynamics` ends with a stability step. Using the eigenvalue
  sensitivity, a Newton step with a line search lowers the gains that drive the leading
  eigenvalue of one transition's Jacobian to 0.98, over 8 clips at 3 frames each. Training
  clips gradients (norm 1.0) and skips non-finite batches. Calibration is kept only if the
  trained calibrated model beats the uncalibrated start, both with clipping.
- **Evidence:** the first level-1 steering run was NaN from step 50. The trace pointed to
  the backward pass, and the L1/Mi1 medulla loop. The leading eigenvalue was 1.96
  calibrated and 0.99 uncalibrated, and the gradient norm grew with the truncation length.
  ADR 0037, "Training stability", has the details and which corrections are standard.
- **Consequences:** a held-out gradient check (truncation 4 to 128 frames) gates every
  calibrated config before training. The level-1 comparison adds the uncalibrated arm.

## 2026-11-28: The eye drives every connectome column (endgame E1, ADR 0039)

- **Decision:** `receptor_map: column_template`.
  - Every optic-lobe column is matched one to one to an ommatidium.
  - Template photoreceptors bring each column to 6 R1–R6, 1 R7 and 1 R8. They are wired with
    the mean synapse counts measured on the reconstructed photoreceptors, within their
    column and onto the covering multi-column cells.
  - A new `r7_pathway` component adds Dm8, Dm9 and Tm5.
- **Evidence:**
  - The old map drove the connectome from 1,236 of 1,726 ommatidia, lopsidedly (R1–6:
    1,107 left, 2,237 right).
  - The reconstruction has 879 and 892 columns against 863 ommatidia per side, but only part
    of the photoreceptors (the retina is outside the volume).
  - With the new map: 863/863 ommatidia per side; R1–6 / R7 / R8 driven 5,183 / 872 / 866
    left and 5,237 / 869 / 863 right.
- **Consequences:**
  - Earlier connectome results rest on the old map. They are kept, labelled `retinotopic`.
  - The new network needs ADR 0037's calibration again and rebuilt port caches before any
    training (E3).

## 2026-11-28: Photoreceptor identity in the column map (endgame E1b, ADR 0039 amendment)

- **Decision:**
  - real photoreceptors are assigned by all their partners' columns, capped at 6/1/1;
  - no template cells in columns without an ommatidium;
  - template R7/R8 take their ommatidium's subtype, with per-subtype wiring;
  - the pale/yellow subtype agreement is reported;
  - photon noise is not modelled (the user's call).
- **Evidence:**
  - 95 reconstructed photoreceptors were over capacity;
  - R7 and R8 are now driven 863/863 per eye;
  - the per-subtype wiring reproduces yellow R7 → Dm8a, pale R7 → Dm8b and rim R7 → MeTu2a;
  - template drive into L1, L2, Mi1 and Mi4 lies within the spread of fully reconstructed
    columns (10–15% below the median);
  - real R7/R8 agree with their ommatidium's subtype 53% of the time, which is chance.
- **Consequences:**
  - The pale/yellow map from the connectome is open: it needs fly-vision changed and caches
    regenerated, and it is the user's call.
  - Calibration and port caches are rebuilt for E3 with this map.

## 2026-11-28: The eye's pale/yellow map comes from this fly (endgame E1c, ADR 0039 amendment 2)

- **Decision:**
  - ommatidia matched to a column with a reconstructed R7/R8 of known subtype take that
    subtype;
  - the dorsal rim stays as fly-vision places it;
  - every eye in fly-brain is built from `fly_lattice()`;
  - fly-vision's code is unchanged.
- **Evidence:** agreement of real R7/R8 with their ommatidium rose from 53% (chance) to 94%.
  809 ommatidia were set (374 changed), with 3 conflicts. The remaining 102 mismatches are at
  the rim boundary.
- **Consequences:** all receptor and eye-image caches are rebuilt with the new lattice, with
  E2's data. Earlier results used fly-vision's random map.

## 2026-11-28: One standard set of perception metrics (endgame E1d, ADR 0040)

- **Decision:** every model and report scores perception with `tasks.perception_score`:
  - honey in view at 2.5° or more;
  - detection rate, false-alarm rate and balanced accuracy at 0.5;
  - azimuth, elevation and 3D errors on every in-view frame, detected or not;
  - mean, median and p90, by distance, with scene-bootstrapped intervals.

  The perception CNN predicts a 3D direction.
- **Evidence:** four benchmarks used four definitions (mean or median; horizontal or 3D;
  visible, present or detected frames), unlabelled. Scoring on detected frames only favoured
  models that miss hard targets.
- **Consequences:**
  - Old numbers keep their definitions, labelled where quoted.
  - E5's gate is restated.
  - CNN runs before this load as bearing-only.

## 2026-11-28: Endgame E2 rulings, made before the learning curve's results

- **Decision 1:** the CNN learning curve for levels 1 and 3 runs on the existing fly-eye
  caches, built with fly-vision's random pale/yellow map before E1c.
  - **Evidence:** the curve measures how many scenes the task needs. The subtype map changes
    the R7/R8 values of 374 of 1,726 ommatidia, not the scenes' content.
  - **Consequence:** the caches are being rebuilt with the fly lattice
    (`derived/*-receptors-fly`, `*-eye-image-fly`). Every final model trains on the rebuilt
    ones.
- **Decision 2:** fixed training budget, the same 15,000 steps × 64 frames at every subset
  size. Subsets of 25, 50, 100 and all train scenes for level 1 (203); 25, 50, 100, 200 and
  420 for level 3. Seeds 0–2, each the subset and the training seed. Label: in view at 2.5° or
  more; 3D head.
- **Decision 3:** the stopping rule applies to detection error **and** balanced error, so false
  alarms count.
  - **Evidence:** the first run (level 1, 25 scenes) detected 84% but false-alarmed 42%. A
    detection-only rule would ignore that, and E5 gates false alarms (≤ 5%).
  - **Consequence:** stricter than the rule as written; a level stops only when both metrics
    do.
- **Decision 4:** levels 2 and 4 start with a first batch of 300 scenes each
  (`hybrid-level2-b1-v1`, `hybrid-level4-b1-v1`). The same clip mix, splits and teacher as
  levels 1 and 3.
- **Decision 5 (23:40):** the E4 pilot runs before the level-2/4 generation.
  - The pilot is the level-1 port cache with the fly lattice and the visual-only config, then
    ADR 0037 calibration, then 50 training steps.
  - **Evidence:** the connectome's cost per step decides how much data and how many steps are
    worth having, so it is measured first. The pilot is short; the generation is long.
  - **Consequence:** the GPU order is the level-1/3 curve, the pilot, generation of levels 2
    and 4, then their curve. Each waits for the previous: they share one GPU.
- **Decision 6 (23:35):** the fly-lattice cache rebuild runs all 12 slices at once instead of 3.
  - **Evidence:** each worker uses one core and about 1 GB, on a 32-core machine.
  - **Consequence:** the rebuild ends with the curve instead of hours later.


## 2026-11-29: Endgame E2/E4 rulings, overnight (unattended, under the user's full permission)

- **Decision 7 (04:43):** the E4 pilot's batch drops from 20 to the largest of 10, 8, 6 and 4
  clips that trains. Truncation stays at 128 frames.
  - **Evidence:** at batch 20 × 128 frames, the first step asked for a 3.85 GiB block and ran
    out of the RX 7600's 8 GB (`runs/connectome-perception/pilot-50.log`). The memory the
    gradient needs grows with batch × truncation × neurons (83,284).
  - **Why the batch, not the truncation:** 128 frames is the window over which the readout
    must hold a detection (E5's hold test). A smaller batch only makes the gradient noisier.
  - **Consequence:** the pilot reruns (`work/2026-11-29-e4-pilot-b.sh`). The batch that fits
    is the E4 batch.
- **Decision 8 (05:25): level 1 gets a top-up batch of 300 scenes** (`hybrid-level1-b2-v1`,
  world seed 2026112911). The connectome trains on level 1's old and new scenes together.
  - **Evidence:** `runs/e2-curve/summary/learning-curve.md`, seeds 0–2.
    - The rule as registered stops on detection error (doubling 203 gains 0.83 points). It
      does not stop on balanced error (2.62 points; about 812 scenes).
    - That fit predicts 6.2% balanced error at 203 scenes where 1.24 ± 0.2% was measured, so
      its 812 is not credible.
    - Other fits on the same numbers split: weighted by the seed spread 0.93 points (stop),
      in log space 1.27 (more). Without a model, the gain is at most the 1.24 points left.
  - **The ruling:** the registered rule says "more" and the method adds data in batches, so
    the top-up is one doubling (about 210 more train scenes). The curve is then re-measured at
    about 413 against 203, on the same rebuilt caches (`runs/e2-curve-fly`). That replaces
    the 812 extrapolation with a measurement.
  - **The split:** the top-up's test scenes become validation scenes, so level 1's 57 test
    scenes stay the fixed test set for every model. The top-up's IDs are prefixed `b2-`
    (both batches number scenes from s000000).
  - **Level 3, from the same report: enough.** Doubling is predicted to gain 2.9 points of
    balanced accuracy (all three fits agree), below the test set's 4.5-point precision.
    Detection is flat at about 67%. Level 3 is limited by the task, not by the data.
- **Decision 9 (05:25): the E4 full run** (`work/2026-11-29-e2-step3b.sh`).
  - **Budget:** the calibrated visual config at batch 10 × 128 frames, 2,000 steps.
    - That is 2.56 million frames, 2.7× the CNN's 960,000.
    - At the pilot's 5.9 s per step, about 3.3 hours. The checkpoint allows extending it if
      the loss has not plateaued.
  - **Truncation 128, not the clip length:**
    - 86% of level-1 clips are 128 frames or shorter, and are trained whole.
    - The other 14% are 401-frame clips, trained in 128-frame windows with the state carried
      across.
    - The whole clip would need batch 3 on 8 GB.
    - The fade is checked directly by E5's hold test.
  - **GPU order, changed:**
    - level-2 generation (already running; it started at 05:21, in the registered order);
    - the level-1 top-up;
    - level-4 generation;
    - **the E4 full run**;
    - the CNN reference on the rebuilt level-1 caches.
  - **Why the levels 2/4 curves (about 24 CNN trainings) move after E4:** level 1's
    connectome depends on neither of them, and it is the main result. The curves are a
    separate later step.
- **Decision 10 (13:20, the user's choices after a crash):** the terminal crashed at about
  11:05 and took every job with it.
  - **What was lost:**
    - level-4 generation, at 230 of 300 scenes;
    - the level-1 top-up conversion, at about 25%;
    - five of six level-2 slices, at 60–80% converted.
  - **What survived:** both generated batches, level 2 (300 scenes) and the level-1 top-up
    (300 scenes).
  - **Recovery:** the conversions were re-run (`work/2026-11-29-recover.sh`), now as systemd
    user units, so a terminal crash can no longer kill them.
  - **The user's choices:**
    - **E4 waits for the top-up,** so the connectome trains on level 1's v1 and b2 scenes
      (`work/2026-11-29-e4-chain.sh`).
    - **Level 4 uses its 230 finished scenes** (`--partial`; every slice's last clip was
      checked: video frames match labels). One scene in slice 0 has 3 of its 4 clips.
- **Decision 11 (17:30, the user): no iteration on the results.**
  - **The ruling:** E4's connectome is the level-1 model, whatever E5 shows. If it fails the
    gate, it still goes to E6 and E7, and the gap to the CNN is reported as the result.
    Nothing is retrained or tuned against the gate or the live runs.
  - **Why:** the deadline. A gated result reported honestly is a finding either way.
- **Operational, 2026-11-29 afternoon:**
  - **Conversions sharded:** the level-1 top-up as 24 shards, after six one-core workers
    crawled.
  - **E4 ran alone for memory:** it peaks at about 36 GB of host memory, and deriving level
    1's merged ports at about 40 GB. Levels 2 and 4 convert after E4.
  - **One glitch:** the handover's `systemctl stop` failed because one unit was already gone,
    so level 2 started early and was stopped by hand. E4 started at 15:53.
- **Decision 12 (21:10): E6 and E7 on level 1 run before the extra CNN seeds**
  (`work/2026-11-29-queue-c.sh`). This is a change to the order in `DEADLINE.md`.
  - **Evidence:**
    - The extra seeds only add intervals; E7 on level 1 is a "Must" cell.
    - The remaining level-1 CNN jobs (seeds 1–2 of both arms, the doubling check) take about
      2–3 h with the CPU loaded, and the level-3 fly-eye rerun is deferred.
  - **Consequence:**
    - After `l1-rgb-s0` and the hold test come E6 and E7: 4 policies × seed 777, then × seeds
      1001–1003. Each session holds the GPU lock.
    - Then the remaining CNN runs.
  - **The frozen E6/E7 policies:**
    - `connectome-perception-rules-level1-final.json`: honey from `e4-full`; walls and drops
      from `l1-eye-s0`; smoothing hold 2, bearing keep 0.5.
    - `cnn-rules-level1-final.json`: `l1-eye-s0`, with the same smoothing.
    - `oracle-rules.json`;
    - `end-to-end-cnn-gru-eye-level1.json`.
  - **Two differences, stated:**
    - The rule navigator does not read distance, so the connectome's missing distance readout
      does not matter.
    - The end-to-end CNN + GRU was trained before E1c (random pale/yellow map), while the live
      eye now uses this fly's map. It is not retrained (decision 11).
- **Fix (2ab19fe):** the live path built an action head for the perception-only connectome and
  failed (`need at least one array to concatenate`). That made the first hold test fail. Live
  now builds the head only when the run has action components, as training does. The hold
  test is rerun.
- **Operational (2026-11-29 21:30 → 11-30 00:30): live runs need a connected monitor.**
  - **What happened:** with every display output disconnected (the monitor off), the game
    could not open a window (`Unable to initialize SDL: no displays`). E6's first two runs
    failed, and the GPU sat idle about 3 h until the screen was back.
  - **The restart:** a watcher unit waited for a connected output, set the failed folders
    aside (`.no-display-2130`) and restarted queue C.
  - **Mitigation:** an idle/sleep inhibitor (`endgame-inhibit`) holds during the live runs.
  - **Meanwhile:** the level-2/4 conversions finished at 22:46. The connectome ports for
    levels 3, 2 and 4 are being derived on the CPU during E6/E7 (P2 preparation).
- **Decision 13 (11-30 00:40, the user): live sessions run in parallel from now on**
  (`work/2026-11-30-live-worker2.sh` beside queue C).
  - **Why:** to make the deadline after the 3-hour display outage. The rule "one GPU job at a
    time" is relaxed for live runs only.
  - **Measured headroom:** one game plus the connectome's live inference uses 2.2 of the 8 GB
    of GPU memory.
  - **Why results should not change:** the controller steps the game tick by tick, so a
    slower game gives the same episodes. This was not tested beforehand (the user chose to skip
    the test). Episode statistics are compared across the two workers afterwards.
  - **The split:** queue C runs E6 (seed 777, 4 policies), then E7's connectome runs. Worker 2
    runs E7's CNN, oracle and end-to-end runs on seeds 1001–1003. Queue C skips any run that
    already has a summary.
- **Fix:** the per-part port merge refused parts whose `receptor_cache` provenance named
  different slices.
  - v2 (`work/2026-11-30-ports-by-part-v2.sh`) records the level's merged receptor cache,
    which those slices make up, and lists the parts under `port_parts`.
  - The port values are unchanged.
- **Fix (00:48): parallel live sessions shared one game folder.**
  - **The cause:** `--game-run-dir` defaults to `packages/honey-factory/build/run/liveControl`.
    So worker 2's stop file ended queue C's connectome game at 13 of 20 episodes (00:46:48),
    and the two games shared a connection file.
  - **Runs set aside (`.shared-gamedir`) and rerun cleanly:** l1-connectome-s777,
    l1-cnn-s1001, l1-cnn-s777, l1-oracle-s1001, l1-end-to-end-s1001. Validity cannot be proven
    for runs that shared the folder.
  - **The new setup:** `work/2026-11-30-live-pair.sh` gives each worker its own game folder
    (`work/game-dirs/a-l<level>`, `b-l<level>`).
    - Worker A runs the connectome policy;
    - worker B runs the CNN, oracle and end-to-end policies;
    - both on seeds 777 and 1001–1003.
- **Decision 14 (00:55): levels 2–4 train for 1,500 steps, not 2,000.**
  - **Evidence:** E4's mean loss over successive 500-step windows (`e4-full` report,
    `loss_curve`):

    | Steps | Mean loss | sd |
    |---|---|---|
    | 0–500 | 0.961 | 0.146 |
    | 500–1000 | 0.822 | 0.081 |
    | 1000–1500 | 0.733 | 0.069 |
    | 1500–2000 | 0.763 | 0.106 |

    The last 500 steps gained nothing; steps 1,000–1,500 still did.
  - **Consequence:**
    - About 2.6 h per level instead of 3.5 h.
    - The same calibrated config; the calibration (ADR 0037) is from level 1's inputs, reused.
    - The order is level 3, then 2, then 4, each followed by its gate, frozen policies and live
      pair (`work/2026-11-30-after-live.sh`).
    - The level-1 extra seeds and the doubling check move to the end.
- **Level 3's port merge was killed by systemd-oomd** (28 GB plus 24 GB of swap, beside two
  games). The merges now run after the live runs, with nothing else running.
- **Fix (05:07, 55efc30): systemd-oomd killed level 3's training run in its final
  evaluation.**
  - **When:** at 05:03, after all 1,500 steps and after the trained checkpoint was saved.
  - **Why:** the padded training arrays were still held while the padded validation and test
    sets were built. Peak 40.8 GB plus 34 GB of swap, memory pressure over 80% for 30 s.
  - **The fix:** the training command now releases the training arrays before evaluating. This
    changes memory only; the model, the weights and the scoring are unchanged.
  - **The restart:** the chain resumed from the step-1,500 partial checkpoint. The resume logic
    redoes the last step once, so level 3 has 1,501 updates. That is recorded with its result.
- **Decision 15 (11-30 11:05, the user; the deadline is now 12-01 24:00): one seed only, and
  P4 items 1 and 3.**
  - **Item 1, the end-to-end CNN + GRU for levels 2 and 4:**
    - trained on the CPU, seed 0, with levels 1 and 3's config, on the current fly-eye caches
      (`runs/level{2,4}-cnn/cnn-gru-eye-fly-s0`);
    - run live with the other policies: level 4 inside its pair, level 2 afterwards.
  - **Item 3, the level-2/4 learning curves:** seed 0, at 25, 50, 100 and all train scenes
    (`runs/e2-curve-l2-l4`).
  - **Dropped:** the extra CNN seeds 1–2, on level 1 and on levels 2–4. The E2 doubling check
    keeps seed 0 only (`runs/e2-curve-fly/l1-n203-s0` against `l1-eye-s0`).
  - **Not done:** retraining the level-1/3 end-to-end models on the current eye map.
    - Those models were trained before E1c; the mismatch is a stated limitation.
    - Expected effect, small: level 1 already reaches 57/60. Level 3's model scored 4/20 even
      on its own matched map during development.
  - **Scripts:** `work/2026-11-30-e2e-l2-l4.sh` (CPU, running) and `work/2026-11-30-final.sh`.
    The final script stops the after-live chain before its level-1 extra seeds.
- **Decision 16 (11-30 13:40, the user): a floor control for the live runs, "blind + rules".**
  - **Why:** the oracle bounds the live results from above; nothing bounds them from below. The
    connectome's 25–44% on levels 2 and 3 cannot be read without knowing what searching alone
    reaches.
  - **The control:** a blind perception that never reports honey (no bearing, no distance),
    composed with each level's CNN for walls and drops, and the same rule navigator. Policies
    `blind-rules-level{1..4}-final.json`; `BlindPerception` registered as kind `blind`.
  - **Runs:** levels 1–4, seeds 777 and 1001–1003, 20 scenes each (`work/2026-11-30-floor.sh`).
    They start after level 4's live runs; two workers with their own game folders, about an
    hour.
  - **Offline floors, analytic:** a classifier that knows only the base rate has 50% balanced
    accuracy; a uniformly random bearing has a median azimuth error of 90°.
- **Decision 18 (11-30 14:15, the user: run as much in parallel as possible): slot plan.**
  - **The floor control runs beside level 4's live pair: four games at once.**
    - GPU memory: about 3.4 GB for the pair and about 3 GB for the two blind games, under 8.6 GB.
    - RAM: about 25–30 GB.
  - **The saliency moves to the GPU, after the games.** Beside four games it would need about
    25 GB more RAM than is free. On the GPU it covers all four levels instead of two.
  - **Level 4's floor diagnoses** run on the CPU beside the saliency.
  - Each live worker keeps its own game folder (`floor-{a,b}-l<level>`).
  - The slot table is in `DEADLINE.md`.
- **Decision 19 (11-30 14:20, the user): the per-edge MaleCNS ablation on level 1.**
  - **The question:** is the connectome limited by the type-level constraint (9,253 pathway
    gains for 1.18 M synapses) or by the wiring and its linear readout?
  - **The run:** E4 exactly, with one change: `edge_gain_mode: per_edge`, one gain per synapse
    (about 1.18 M).
    - The same calibrated model, data (level 1, v1 + b2), batch, truncation, 2,000 steps and
      seed.
    - At initialisation it is identical to E4: every gain is 1.
  - **The test:** `test_per_edge_gains.py`, a five-neuron brain (each synapse its own trainable
    gain, identical start, finite gradients).
  - **The chain:** `work/2026-11-30-ablation.sh`.
    - It runs after the saliency, under the GPU lock.
    - Then the E5 gate against `l1-eye-s0`, and live runs on seeds 777 and 1001–1003 on two
      workers (policy `connectome-per-edge-rules-level1-ablation.json`).
  - **Reported as a labelled ablation next to the frozen results.** It replaces nothing
    (decision 11).
- **Decision 20 (11-30 18:20, the user): the full fly connectome steering the fly, on the
  current eye (E1–E1c), one seed.**
  - **The model** (`configs/connectome-full-brain-level1-v1.json`):
    - **Vision:** E4's six visual components (photoreceptors through VPNs, column-template eye,
      R7 pathway), carried over from `e4-full` and frozen.
    - **Central circuits from stage 2** (`staged-vision/stage2-r2`): anterior visual inputs,
      tubercle–bulb, ring neurons, compass, steering, vector inputs, goal circuit, steering
      outputs, collision relays, descending steering, steering bridges, touch ascending.
    - **Readouts:** the descending-neuron action head and the clearance readout. No CNN and no
      rule navigator: the connectome both perceives and steers.
  - **Training:** stage 2's recipe (teacher actions, clearance and honey losses), 400 steps,
    batch 10 (20 does not fit in 8 GB), the "visible" honey label, seed 0, level 1 (v1 + b2).
  - **A fix it needed (test first):** `transfer_checkpoint` now moves per-cell-type resting
    potentials and time constants by name (`transfer_by_name`). Before, they reset to fresh
    values whenever the type list grew, which would have dropped E4's calibration (ADR 0037)
    from the frozen vision.
  - **The chain:** `work/2026-11-30-full-brain.sh`.
    1. Its ports (self-motion and touch added), part by part, once the games end.
    2. After the saliency: training under the GPU lock, then the E5 gate, then live runs on
       seeds 777 and 1001–1003 (`end-to-end-full-connectome-level1.json`).
  - **The new GPU order:** saliency, then the full brain, then the per-edge ablation.
  - **Reported as an additional condition** next to the frozen results.
- **Decision 20, what it took to run (19:37–20:00).**
  1. **19:37, attempt 1: killed by systemd-oomd** (39 GB plus 34 GB swap). The run loaded
     the 232k-frame merged ports and built both the old and the new graph in one process, to
     transfer E4.
     - **Fix:** `work/2026-11-30-full-brain-transfer.py` transfers E4 in its own process with no
       data loaded. All 9,253 E4 pairs, all 83,284 visual neurons and all 410 types' resting
       potentials and time constants carry over. The result is saved with the full graph's
       sha256 (`full-brain-l1-initial.npz`).
  2. **19:49, attempt 2: killed by oomd while loading** the merged 232k-frame cache beside the
     larger graph.
     - **Fix:** train on level 1's v1 batch only (203 train scenes, 112,923 frames, the same 57
       test scenes). The doubling check put level 1 on its data plateau at 203 scenes, and
       stage 2 also trained on v1.
  3. **19:54, attempt 3: out of GPU memory** at batch 10 × 128. A retry was refused because
     the failed attempt had left a run folder that counts as finished. Its "done" line started
     the ablation early.
     - **Fix:** the ablation was stopped (after 3 minutes) and requeued after the full brain.
       A batch probe (6, 4, 3) moves failed folders aside between tries.
  4. **19:58, attempt 4: batch 6 fits** (5.9 GB GPU, 5.8 s per step). 400 steps of central
     circuits on frozen E4 vision; saturation 0% at step 50.
  - **Config:** `configs/connectome-full-brain-level1-v1.json` is updated to batch 6.
- **Decision 19, the fix that let it run (21:40).**
  - **The problem:** the ablation stopped at startup with "type input scales need cell-type-pair
    gains". E4's calibration (ADR 0037) scales gains per cell-type pair, and per-edge mode has
    no pairs to scale.
  - **The fix:** `work/2026-11-30-ablation-init.py`.
    - It compiles E4's config in pair mode, applies the calibration exactly as E4 did, and sets
      each of the 1,176,023 synapses' gains to its pair's calibrated gain. Same subgraph and
      edge order (asserted).
    - Neuron and per-type resting potentials and time constants carry over unchanged.
    - The result is saved as `ablation-per-edge-l1-initial.npz`.
  - **The ablation config** drops `type_input_scale` and `type_pair_scale`, since the starting
    point already contains them.
  - **Result:** the ablation starts from exactly E4's starting point, with every synapse free.
    Training began at 21:37; at step 50 the loss is 1.51 at 5.9 s per step.
- **The full brain's live result (21:33):** 1 of 60 held-out episodes reached, 38 out of the
  arena (results record).
- **Decision 21 (11-30 22:15, the user: fill the night, done by 08–09).**
  1. **The ablation's analysis** after its live runs: saliency (`runs/saliency/l1-per-edge`) and
     floor diagnoses of its held-out runs.
  2. **The full brain trained 2,000 steps** (`full-brain-l1-long`).
     - The same E4-transferred start, data (level 1 v1) and batch (6) as `full-brain-l1`, with
       5× the steps.
     - It asks whether the full brain's steering (no better than a constant command at 400
       steps) was only undertrained.
     - It is a new condition, not a retrain of a reported model (decision 11).
     - Then its gate and live runs (seeds 777, 1001–1003).
  3. **Slide videos:** `runs/slides-videos/index.md` (47 clips from the held-out runs).
     - Per level: a same-scene contrast (CNN reaches, connectome does not).
     - Per policy: one success (the shortest) and one failure (an arena exit first, else the
       longest).
  - **Chain:** `work/2026-11-30-night.sh` (`endgame-night`), from about 02:00 to about 06:30.
- **Methodology note (12-01, raised by the user): the full brain's first run was short.**
  - Its first run (`full-brain-l1`, decision 20) trained 400 steps. The other connectome models
    had 1,500–2,000 steps and the CNNs 15,000.
  - The 2,000-step rerun (decision 21) cut its false alarms from 35.1% to 4.3%, but part of that
    is a stricter validation cutoff (0.36 → 0.79). Its steering did not improve.
  - E4 at 2,000 steps stayed at 18.9% false alarms. So the drop is not a general effect of
    training length, and it does not show the other models were under-trained.
  - The deck's full-brain slide says so, in a methodology note.
