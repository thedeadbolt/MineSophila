# Fly-brain Slice 10b: Pathfinding (Collision Pathway, Touch, Clearance, Reactive Teacher) Implementation Plan

> **Historical plan (checked 2026-11-30).** The reactive teacher and clearance senses were built ([ADR 0034](../../adr/0034-pathfinding-collision-pathway-and-reactive-teacher.md)); pathfinding through the connectome's collision pathway was replaced by the rule navigator ([ADR 0038](../../adr/0038-modular-navigation.md)).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The fly already finds the honey; this slice teaches it to get there around walls and edges instead of pushing into them or freezing.

**Architecture:** Four layers, each backed by the connectome or by what other camera-only systems do.

1. **The mod records ground truth.** Every tick, nine rays record the distance to the nearest wall and drop. The fly also gets an antenna-like touch sense, which it may use like any other sense.
2. **The brain gains the real circuits.** These are the collision and looming visual neurons, their relays, the descending neurons that steer, and a touch input through ascending neurons. They are chosen from MaleCNS connectivity, the same way ADR 0032 chose its components.
3. **The trainer gets a second target.** Alongside the actions, a clearance readout predicts the rays. This is the TransFuser and DroNet lesson: give the network an explicit "free space" target. The action head then reads the descending neurons, the fly's real motor output.
4. **The teacher's demonstrations become copyable.** A new reactive teacher (vector-field histogram plus bug-style wall following) shows detours that depend only on what the fly can sense now and on its goal memory. The current teacher plans A* over a remembered map, which the fly cannot have.

An optional live reflex turns the predicted clearance into "slow down and steer to the free side" as a separate test arm.

**Tech Stack:** Java 25 Fabric mod (honey-factory), Python 3.14 + JAX (fly-brain), MaleCNS v1.0 connectome feathers.

**Spec:** ADR 0034 (written in Task 1) is the spec. The evidence it argues from:
- `docs/science/fly-brain-slice10-live-results.md`, for the failure modes: wall-pushing 4/10, freezing 4/10 (9/10 after DAgger), and turn agreement at chance on the fly's own states.
- The circuit findings below.

## Circuit findings (MaleCNS v1.0, synapse weight ≥ 5), measured 2026-11-24

| Pathway | Connectome evidence | Literature |
|---|---|---|
| **Goal steering** | PFL3 → LAL121 (8.5% of PFL3 output), AOTU042, AOTU019, VES054, LAL126, LAL083, and directly DNa02 (736 synapses). DNa02's top inputs are PS049, PS059, PFL3, LAL083, LAL126 and VES051/052. | The turn rate follows the right–left difference in DNa02 activity, and PFL3 is in a see-saw arrangement onto DNa02 ([Rayshubskiy et al., eLife](https://elifesciences.org/articles/102230)). |
| **Collision slowing** | LPLC1 → PVLP113, PVLP011, LT83, PLP219, **DNp03** (LPLC1 provides 20% of DNp03's input), DNp35 and **DNp06**. | LPLC1 is required for collision-avoidance slowing in walking flies, and the circuitry downstream inherits its tuning ([Tanaka & Clark](https://pmc.ncbi.nlm.nih.gov/articles/PMC9177691)). DNp03 is a collision-avoidance hub, studied in flight ([Croke et al. 2025](https://researchdiscovery.drexel.edu/esploro/outputs/journalArticle/Drosophila-DNp03-descending-neurons-serve-as/991022145523604721)). |
| **Looming escape** | LPLC2 and LC4 → DNp01 (the giant fiber: LC4 17% and LPLC2 13% of its input), DNp04, DNp02, DNp11 and DNp103. | Looming detection drives escape ([looming](https://pubmed.ncbi.nlm.nih.gov/29120418/)). This is a jump, not steering, so we keep it out of the action head. |
| **Vision to turning** | Two-hop paths from LPLC2 and LC4 reach DNa02/DNa01 through PVLP141, PLP029 and PVLP137. From LPLC1 they go through LAL300m and PVLP201m_a–c. | Collision signals can reach the turning neurons through these relays. |
| **Touch → backing up** | MDN (4 neurons) takes input from GNG577, DNpe023 and ascending neurons AN06B012, AN06B075 and AN08B026. | MDN integrates antennal touch to switch to backward walking, and touch-lateral ascending neurons relay body touch at barriers ([MDN](https://pmc.ncbi.nlm.nih.gov/articles/PMC4359906), [TLAs](https://janelia.org/publication/twolumps-ascending-neurons-mediate-touch-evoked-reversal-of-walking-direction-in)). The TLAs are not named in MaleCNS, so feeding touch into MDN's top ascending inputs is an approximation. |
| **Antennal mechanosensation** | JO neurons → AMMC and SAD types, DNg29 and DNp73; no direct path to DNa02. | This is mostly hearing and gravity. We do not use it for touch. |

The scripts that produced these numbers are rebuilt as a tested command in Task 4.

## Global Constraints

- Conventional Commits, scoped to `fly-brain`, `honey-factory`, `tools` or `docs`. Every commit ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never push or open a PR. Never `rm -rf`, revert or drop code without the user's yes. Do not touch `packages/fly-vision`.
- Do not rebuild the mod while a live or gametest run is using `packages/honey-factory/build` (check `ps` for `runClientGameTest`).
- Privileged truth (the clearance rays, `target_center`) is used for training labels and scoring only. It never becomes an input to the brain. Touch is a sense, and it may be an input.
- Older clip caches and datasets must still load. New fields are optional, and if they are missing, their masks are false.
- Append each decision to `docs/science/fly-brain-decision-log.md` as a dated entry with the decision, the evidence and links.
- No time estimates in docs or messages.

## Review Focus

1. **A ray starting inside or touching a block** (the body pressed into a wall) must give a wall distance of 0, not 6 and not a crash. This is pinned in Task 2.
2. **Old caches with a 14-wide motion context** loaded by a model with `touch_input: "ascending"` must fail with a message that says to rebuild the cache, not with an index error. This is pinned in Task 3.
3. **No admissible ray** (a dead end in front): the reactive teacher must turn toward its committed side, not oscillate and not walk forward. This is pinned in Task 6.
4. **A connectome without one of the named types** (a toy or partial graph): selection must skip the missing types and report them, and fail only if a whole component ends up empty. This is pinned in Task 4.
5. **The clearance loss on frames with no label** (old clips, or the reset frame) must contribute nothing. This is pinned in Task 5.

---

### Task 1: ADR 0034 and the decision log

**Files:**
- Create: `docs/adr/0034-pathfinding-collision-pathway-and-reactive-teacher.md` (from `docs/adr/template.md`), status Proposed
- Modify: `docs/adr/README.md` (add a row), `docs/science/fly-brain-decision-log.md`

- [ ] **Step 1:** Write the ADR.
  - Context: the failure modes from the Slice 10 results doc; the teacher's A* runs over a remembered map; the research (Tesla occupancy, DroNet, TransFuser auxiliary tasks, ChauffeurNet, VFH and bug algorithms) with links.
  - Decision: the four layers of this plan's Architecture, and the circuit table.
  - Consequences: new datasets must be generated; the old teacher stays the default.
- [ ] **Step 2:** Add the README row and a decision-log entry dated 2026-11-24.
- [ ] **Step 3: Commit** with `docs(fly-brain): ADR 0034 pathfinding through the collision pathway and a reactive teacher`.

### Task 2: Mod: clearance rays and touch

**Files:**
- Create: `packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/teacher/Clearance.java`
- Modify:
  - `contract/FrameRecord.java`: `TickLabels` gains `@Nullable Clearance.Rays clearance`, written as `tick_labels.clearance` and parsed when present.
  - `control/BodySenses.java`: gains `Touch touch` and writes `senses.touch`.
  - Every caller of `BodySenses.of` (find them with `grep -rn "BodySenses.of\|new BodySenses"`).
  - `generation/ClipGenerator.java:761`: compute the rays for each tick label.
  - `control/TrueState.java`: add `clearance` to privileged live truth.
- Modify schemas:
  - `schemas/honey-factory/1.0/frame.schema.json`: optional `tick_labels.clearance` with `yaw_offsets_degrees`, `wall_blocks` and `drop_blocks` (each an array of 9 numbers); `senses.touch` with booleans `left`, `front` and `right`.
- Modify docs: `docs/control-protocol.md` (touch in senses; clearance in privileged truth).
- Test: `tests/honey-factory/java/io/github/thedeadbolt/honeyfactory/teacher/ClearanceTest.java`, plus additions to the existing FrameRecord and ControlStep tests.

**Interfaces:**
- Produces (Java):
  - `Clearance.OFFSETS_DEGREES = {-80,-60,-40,-20,0,20,40,60,80}`, `Clearance.MAX_BLOCKS = 6.0`, `Clearance.STEP_BLOCKS = 0.25`, `Clearance.ANTENNA_BLOCKS = 0.7`.
  - `record Rays(double[] wallBlocks, double[] dropBlocks)`.
  - `static Rays cast(SightGrid grid, BlockBox core, CameraPose pose)`: true geometry, built with `WalkGraph.of(grid, core, SeenMap.everything(core))`.
  - `record Touch(boolean left, boolean front, boolean right)`.
  - `static Touch touch(SightGrid grid, BlockBox core, CameraPose pose)`.
- Produces (JSON):
  - `tick_labels.clearance = {"yaw_offsets_degrees":[9], "wall_blocks":[9], "drop_blocks":[9]}`
  - `senses.touch = {"left":b, "front":b, "right":b}`
- How the rays work:
  - Each ray starts at the feet, `floor(pose.y)` arena-relative, and steps `STEP_BLOCKS` along body yaw plus the offset. Offsets are positive to the right, using the same yaw convention as `Steering.toward`.
  - The wall distance is the first step whose `footing` is BLOCKED. The drop distance is the first step whose footing is LEDGE.
  - If nothing is found within `MAX_BLOCKS`, the distance is `MAX_BLOCKS`.
  - A ray whose first column is BLOCKED gives 0.
- How touch works:
  - Touch probes at `ANTENNA_BLOCKS` along yaw −45° (left), 0° (front) and +45° (right).
  - A probe is true when its footing is BLOCKED.

- [ ] **Step 1: Write the failing tests** in ClearanceTest, using a scripted `SightGrid` (reuse the fixtures in the existing teacher tests):
  - `aWallThreeBlocksAheadIsSeenOnlyByTheForwardRays`: wall at z+3, facing +z. `wallBlocks[4]` is within 0.25 of 2.5, `wallBlocks[0] == 6.0` and every drop is `6.0`.
  - `aBodyPressedIntoAWallReadsZero`: Review Focus 1. `wallBlocks[4] == 0.0`.
  - `aLedgeAheadIsADropNotAWall`: platform edge 2 blocks ahead. `dropBlocks[4]` is within 0.25 of 1.5 and `wallBlocks[4] == 6.0`.
  - `touchFeelsOnlyTheSideTheBlockIsOn`: a block at +45°, 0.6 blocks away, gives `Touch(false,false,true)`.
  - FrameRecord round-trip: tick labels with clearance survive `toJson`/`fromJson`; a record without clearance still parses, with null clearance.
- [ ] **Step 2:** Run `just mod-build` with the tests. Expected: they fail to compile because `Clearance` doesn't exist yet.
- [ ] **Step 3:** Implement `Clearance`, then wire it into BodySenses (touch), the ClipGenerator tick labels (rays), TrueState, the schema and the docs.
- [ ] **Step 4:** Run the mod's JUnit suite. Expected: all pass, including the existing ClipGenerator and student tests, whose JSON now carries touch.
- [ ] **Step 5:** Run the tools validator on a scripted dataset (`uv run pytest tests/honey-factory-tools -q`). Expected: it passes.
- [ ] **Step 6: Commit** with `feat(honey-factory): clearance rays in tick labels and an antenna touch sense`.

### Task 3: fly-brain data: touch in the motion context, clearance in the cache

**Files:**
- Modify:
  - `packages/fly-brain/src/fly_brain/adapters/honey_factory.py`: add `touch_left`, `touch_front` and `touch_right` to the end of `_CONTEXT_FIELDS`, so `YAW_CONTEXT_INDEX` stays put. When `senses.touch` is missing, they read 0. Add a new `ClearanceTargetAdapter`.
  - `packages/fly-brain/src/fly_brain/datasets/clips.py`: `CachedClipDataset` gains `clearance: (frames, 18)`, ordered as 9 walls then 9 drops, and `clearance_mask: (frames,)`. Both are optional in `load()`; when absent, they are zeros and False. Also update `save`, `_ALIGNED_CLIP_FIELDS`, `combine_clip_features` and `convert_honey_factory_clips`.
  - `packages/fly-brain/src/fly_brain/live/encoder.py`: no change beyond what `motion_context` inherits.
- Test: `tests/fly-brain/test_clip_dataset.py` (or whichever file holds the cache tests; add to it), `tests/fly-brain/test_live_encoder.py`.

**Interfaces:**
- Produces:
  - `TOUCH_CONTEXT_NAMES = ("touch_left","touch_front","touch_right")` and `touch_context_indexes(width: int) -> NDArray[np.int64]`. It raises `ValueError("this cache's motion context has no touch; rebuild it with prepare-port-clips")` when the width is under 17.
  - `CLEARANCE_RAYS = 9`, `CLEARANCE_MAX_BLOCKS = 6.0`.
  - `CachedClipDataset.clearance_targets(split) -> tuple[NDArray[np.float32], NDArray[np.bool_]]`, returning nearness `1 - min(d, 6)/6` with shapes (B, T, 18) and (B, T).

- [ ] **Step 1: Write the failing tests:**
  - `test_touch_is_read_from_senses_and_defaults_to_zero`
  - `test_an_old_cache_loads_with_no_clearance`: save without the new arrays, then `load`; `clearance_mask.any()` is False.
  - `test_clearance_nearness`: d = [0, 3, 6, 9] gives [1, 0.5, 0, 0].
  - `test_touch_indexes_refuse_an_old_context`: Review Focus 2.
- [ ] **Step 2:** Run `just test fly-brain -k "touch or clearance"`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `just test fly-brain`. Expected: every test passes.
- [ ] **Step 5: Commit** with `feat(fly-brain): touch in the motion context and clearance targets in clip caches`.

### Task 4: fly-brain connectome: collision, descending and touch components

**Files:**
- Modify:
  - `packages/fly-brain/src/fly_brain/connectome/central_complex.py`: next to `data_driven_component_specs`, add the new constants and specs.
  - `packages/fly-brain/src/fly_brain/models/connectome.py`: add config fields.
  - `packages/fly-brain/src/fly_brain/cli.py`: resolve the new selections where the goal circuit's are resolved. Add a `touch` `InputPort`, alongside the existing `SELF_MOTION_PORT`. Add the `trace-circuits` command.
- Test: `tests/fly-brain/test_central_complex.py` (or the existing ADR 0032 selection tests), `tests/fly-brain/test_cli_circuits.py`.

**Interfaces:**
- Produces constants:
  - `COLLISION_VPN_TYPES = ("LPLC1","LPLC2","LC4")`
  - `DESCENDING_STEERING_TYPES = ("DNa02","DNa01","MDN","DNp03","DNp06")`
  - `COLLISION_RELAY_SHARE = 0.02`
  - `STEERING_BRIDGE_SHARE = 0.01`
  - `TOUCH_ASCENDING_SHARE = 0.02`
- Produces functions:
  - `select_downstream_types(graph, sources, share) -> tuple[str, ...]`: the types receiving at least `share` of `sources`' combined output, excluding the sources themselves.
  - `select_bridge_types(graph, upstream, targets, share) -> tuple[str, ...]`: the types giving at least `share` of `targets`' input that also receive input from `upstream`.
  - `select_touch_types(graph) -> tuple[str, ...]`: ascending-neuron types (superclass `ascending_neuron`) giving at least `TOUCH_ASCENDING_SHARE` of MDN's input.
- Produces components: `collision_relays`, `descending_steering` and `steering_bridges`, all `BiologicalStatus.ANATOMICAL`; the touch port is `BiologicalStatus.APPROXIMATION`.
- Produces config fields:
  - `pathway_components: tuple[str,...] = ()` (any of `"collision_relays"`, `"descending_steering"`, `"steering_bridges"`)
  - `touch_input: Literal["none","ascending"] = "none"`
  - `touch_scale: float = 1.0`
- Touch port values per frame:
  - left touch goes to the left-side touch neurons and right touch to the right-side ones, using `graph.neurons.sides`; front touch goes to both.
  - The value is `touch_scale` times the touch.
  - It is built by `touch_port_values(context, indexes, sides, scale)`, which mirrors `self_motion_port_values`.
- `trace-circuits --connectome-root R --out report.json` writes every selection with each type's share. It must reproduce the circuit table above on MaleCNS.

- [ ] **Step 1: Write the failing tests** on a toy `ConnectomeGraph`, built the way the existing selection tests build theirs:
  - `test_downstream_selection_takes_types_over_the_share_and_not_the_sources`
  - `test_bridges_need_input_from_upstream_and_a_share_of_the_targets`
  - `test_missing_named_types_are_skipped_and_reported`: Review Focus 4. A graph without MDN gives a `descending_steering` without MDN and a `skipped` entry. A graph with none of the types raises a `ValueError` naming the component.
  - `test_touch_goes_to_its_own_side`: left touch only moves the L neurons.
- [ ] **Step 2:** Run `just test fly-brain -k "selection or bridge or touch_goes"`. Expected: FAIL.
- [ ] **Step 3:** Implement, then add `trace-circuits`.
- [ ] **Step 4:** Run `just test fly-brain`. Expected: it passes. Then run `uv run fly-brain trace-circuits --connectome-root /mnt/fastvault/minesophila/connectomes/male-cns-v1.0 --out <scratchpad>/circuits.json`. Expected: `collision_relays` contains PVLP113, PVLP011 and DNp03; `steering_bridges` contains PS049 or LAL083; `touch` lists AN06B012. Record the neuron counts the new components add in the decision log.
- [ ] **Step 5: Commit** with `feat(fly-brain): collision, descending-steering and touch pathways selected from the connectome`.

### Task 5: fly-brain trainer: clearance readout, descending-neuron action head

**Files:**
- Modify:
  - `packages/fly-brain/src/fly_brain/models/connectome_clips.py`: add `ClearanceHead`, mirroring `ActionHead` (z-scored inputs, with the bias starting at the mean target). Add the term `clearance_weight * masked MSE` in `_loss`, and `clearance_metrics`.
  - `packages/fly-brain/src/fly_brain/compiler.py`: `BrainParameters` gains `clearance_weights` and `clearance_bias`, initialised to zeros when absent, so old checkpoints still load.
  - `models/connectome.py`: add config fields.
  - `cli.py`: training passes the clearance targets; the report includes `clearance` metrics per split.
  - `live/agent.py`: `AgentStep` gains `clearance: NDArray | None`.
- Create configs: `packages/fly-brain/configs/connectome-clips-central-complex-pathfinding-v1.json`. Copy the anti-inertia-collision config, then set:
  - `pathway_components` = all three
  - `touch_input` = `"ascending"`
  - `action_components` = `["descending_steering"]`
  - `clearance_components` = `["collision_relays", "descending_steering"]`
  - `clearance_weight` = 1.0
  - Keep `action_cell_types` and remove nothing else.
- Test: `tests/fly-brain/test_connectome_clips.py`.

**Interfaces:**
- Consumes: `CachedClipDataset.clearance_targets` (Task 3) and the components (Task 4).
- Produces:
  - `ClearanceHead(indexes, scales, weight)`
  - `predict_clearance(params, release) -> (B, T, 18)`
  - config fields `clearance_components: tuple[str,...] = ()` and `clearance_weight: float = 0.0`. A positive weight requires the components to be set, or the config fails validation.

- [ ] **Step 1: Write the failing tests:**
  - `test_clearance_loss_ignores_unlabelled_frames`: Review Focus 5. Changing the targets where the mask is False leaves the loss bit-identical.
  - `test_clearance_head_learns_a_linear_signal`: 200 steps on synthetic release that encodes nearness linearly; MSE falls below 0.01.
  - `test_old_checkpoint_loads_without_clearance_parameters`
  - `test_config_rejects_weight_without_components`
- [ ] **Step 2:** Run `just test fly-brain -k clearance`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `just test fly-brain`, `just lint` and `just typecheck`. Expected: all are clean. Lint and typecheck must pass **before** committing.
- [ ] **Step 5: Commit** with `feat(fly-brain): clearance readout and a descending-neuron action head`.

### Task 6: Mod: the reactive teacher

**Files:**
- Create: `packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/teacher/ReactiveTeacher.java`
- Modify:
  - `contract/ClipSettings.java`: `teacher.kind`, either `"realizable"` (the default, written only when not default) or `"reactive"`.
  - `config/ConfigResolver.java`: allow the key.
  - The teacher factory where `new RealizableTeacher(` is built (find it with grep).
  - `teacher/LiveTeacher.java`: accept the kind.
  - `schemas/honey-factory/1.0/dataset.schema.json`: the `kind` enum.
- Test: `tests/honey-factory/java/io/github/thedeadbolt/honeyfactory/teacher/ReactiveTeacherTest.java`

**Interfaces:**
- Consumes: `Clearance.cast` (Task 2).
- Produces: `ReactiveTeacher implements Teacher`, built with `new ReactiveTeacher(int reacquireTicks)`.
- The goal:
  - When the honey is seen, the goal is the honey (TRACK).
  - Otherwise it is the memory's last sighting while re-acquiring, with the same timing rules as `RealizableTeacher` (REACQUIRE).
  - Otherwise the teacher falls back to `SearchBehaviour` (SEARCH).
- How a step is decided:
  - **Goal direction:** `e` is the goal's yaw error, the same as `Steering.toward`.
  - **Free distance:** each ray's free distance is `min(wall, drop)`.
  - **Admissible rays:** a ray is admissible if its free distance is at least `CLEAR_BLOCKS = 1.5`, or at least the horizontal distance to the goal.
  - **Steering into free space:** the teacher steers at the admissible ray whose offset is closest to `e`.
    - While a ray on the committed side is admissible and the goal's own ray is not, it prefers that side. This is bug-style wall following.
    - `side` is set when the teacher first deviates, and cleared once the ray nearest `e` is admissible.
  - **Speed:** the teacher aims at a point `min(free, 2.0)` blocks along the chosen ray, through `Steering.toward(..., walk=true)`. Forward speed is then multiplied by `min(1, freeAhead / 2.0)`, where `freeAhead` is ray 4.
  - **Dead end:** with no admissible ray, the teacher turns in place toward `side` (choosing right if no side is set), at the maximum turn rate, with forward 0.
  - **Inside reach:** the teacher behaves the same as `TrackBehaviour`.
  - **Edge brake:** `EdgeBrake.apply` still runs last.
  - It uses no `PathPlanner` or `WalkGraph` paths, only the rays, which stop at the first obstacle, so they cover only geometry the fly can see.

- [ ] **Step 1: Write the failing tests** with scripted grids:
  - `itWalksStraightAtVisibleHoneyOnOpenFloor`: forward 1, |turn| < 1.
  - `aWallBetweenItAndTheHoneyMakesItTurnAlongTheWall`: wall across, honey behind it. The turn is non-zero, and it keeps the same sign over 10 ticks of a simple kinematic rollout.
  - `aDeadEndTurnsInPlaceWithoutWalking`: Review Focus 3. Forward 0, |turn| equals the maximum, and the sign is the same on consecutive ticks.
  - `itNeverReadsAPath`: the teacher's class doesn't reference `PathPlanner` (a reflection or source check).
  - `aDatasetCanChooseTheReactiveTeacher`: config round-trip; an unknown kind is rejected.
- [ ] **Step 2:** Run the mod JUnit suite. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the mod JUnit suite and `uv run pytest tests/honey-factory-tools -q`. Expected: both pass.
- [ ] **Step 5: Commit** with `feat(honey-factory): a reactive teacher that detours by what the fly can sense`.

### Task 7: Live reflex arm and live senses

**Files:**
- Create: `packages/fly-brain/src/fly_brain/live/reflex.py`
- Modify:
  - `live/episode.py`: record `touch_ticks` and `min_wall_blocks` per episode from live truth, plus a `"wall"` failure kind if one is not already counted. Apply the reflex when given.
  - `cli.py`: `run-live --avoidance-reflex`.
- Test: `tests/fly-brain/test_live_reflex.py`, `tests/fly-brain/test_live_episode.py`.

**Interfaces:**
- Consumes: `AgentStep.clearance` (Task 5).
- Produces: `AvoidanceReflex(clear_blocks=1.5, slow_blocks=2.0).apply(actions: NDArray, clearance: NDArray) -> NDArray`. It applies the same rule as the reactive teacher, but to the *predicted* nearness: nearness is converted back to blocks, forward is scaled by the free distance ahead, and the reflex turns toward the admissible ray nearest the current turn command's direction.

- [ ] **Step 1: Write the failing tests:**
  - `test_reflex_leaves_an_open_view_alone`
  - `test_reflex_stops_forward_into_a_predicted_wall`
  - `test_reflex_turns_to_the_free_side`
  - `test_episode_counts_touch_ticks`
- [ ] **Step 2:** Run `just test fly-brain -k "reflex or touch_ticks"`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `just test fly-brain`, `just lint` and `just typecheck`. Expected: all clean.
- [ ] **Step 5: Commit** with `feat(fly-brain): optional avoidance reflex on predicted clearance`.

### Task 8: Data, training and live evaluation

This is the experiment. It needs the mod rebuilt, so first check that no live run is using the build folder. The user has allowed game launches in this session.

**Files:**
- Create: `packages/fly-brain/configs/reactive-level1-v1.json`, `reactive-level2-v1.json` and `reactive-level3-v1.json`. Copy the configs that produced the current level-1, level-2 and level-3 occ-b caches (find them with `grep -l` over `packages/fly-brain/configs`), with `clips.teacher.kind = "reactive"` and new dataset names.
- Modify: `docs/science/fly-brain-slice10-live-results.md` (new section), the decision log.

- [ ] **Step 1:** Generate the three reactive datasets. Run them in parallel, sized to RAM and VRAM: about 2.5 GB RAM per game instance, and leave 8 GB free. Then run `prepare-port-clips` on each, and `trace-clip` on one clip per level to check that clearance and touch are present.
- [ ] **Step 2:** Data check, before any training:
  - **Dataset composition:** for each level, the fraction of ticks with touch, the distribution of `wall_blocks[4]` (the ray straight ahead) and the teacher modes.
  - **Inertia check:** for the reactive teacher, the share of "still" frames on L3 compared with the old teacher. If still frames are above 30%, stop and report.
- [ ] **Step 3:** Train these arms, all from the same initial checkpoint as the anti-inertia runs, on L3:
  - **P0:** the anti-inertia config on reactive data. This tests the teacher change on its own.
  - **P1:** the pathfinding config on reactive data, with everything.
  - **P2:** P1 with `clearance_weight` 0. This tests what the auxiliary target adds.
  - **P1-KO:** P1 evaluated with `collision_relays` silenced, through `knockout-actions`. This tests whether the pathway is actually used.
- [ ] **Step 4:** Run the live evaluation on L3, seed 778, scenes 0–9:
  - P0, P1, P2
  - P1 with `--avoidance-reflex`
  - the anti-inertia arms from the earlier run, if they have results; otherwise rerun them
  - the walker

  Then, on L1 turned-start seed 779 and L2 seed 778, run P1 and the best arm, to check nothing regressed. Report reached / walked_off / wall / stopped, touch ticks and `min_wall_blocks` for each.
- [ ] **Step 5:** Write the results section, with a table against baseline 2/10, DAgger round 1 1/10 and the walker 5/10, a decision-log entry, and an update to #36 (post only after asking the user). Commit with `docs(fly-brain): pathfinding arms on level 3`.

---

## Self-review notes

- **Coverage:**
  - mod rays: Task 2
  - touch: Tasks 2 to 4
  - circuits: Task 4
  - trainer: Task 5
  - teacher: Task 6
  - steering and reflex: Task 7
  - evaluation: Task 8
- **Types:** these names are used the same way across tasks:
  - `Clearance.Rays` (wallBlocks, dropBlocks)
  - JSON keys `wall_blocks` and `drop_blocks`
  - cache `clearance` (18 = 9 + 9)
  - `ClearanceHead` and `AgentStep.clearance`
  - `AvoidanceReflex`
- **Old data:** clearance and touch are optional all the way through. Only `touch_input: "ascending"` and `clearance_weight > 0` require new caches, and both fail with a message that says to rebuild.
