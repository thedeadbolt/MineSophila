# 0034: Pathfinding through the collision pathway and a reactive teacher

- **Status:** Accepted; layers 2–3 (collision circuits and descending-neuron trainer) superseded by [0038](0038-modular-navigation.md). The ray labels, touch sense and reactive teacher are implemented and kept.
- **Date:** 2026-11-24

## Context

The Slice 9 and 10 fly finds the honey: on level 1 with turned starts it turns toward it in
about 81–91% of ticks. It does not get there around obstacles. On the ten level-3 live
scenes (seed 778):

| Agent | Reached | Pushing into a wall | Stopped or frozen | Walked off an edge |
|---|---|---|---|---|
| Baseline | 2 | 4 | 4 | 0 |
| DAgger round 1 | 1 | 0 | 9 | 0 |
| Blind walker | 5 | 0 | 1 | 4 |

On the fly's own states, its turns agree with the teacher's only at chance (47–54%).
Details are in `docs/records/results/fly-brain-slice10-live-results.md`.

Three causes:

1. **Nothing in training says "a wall is there".** The action head reads only the steering
   outputs, which carry goal-minus-heading. The collision neurons (LPLC1, LPLC2 and LC4)
   are simulated but go unused, and the brain has no touch.
2. **The teacher's detours can't be copied.** The teacher runs A* over a map of every block
   it has seen during the clip. Which way it goes around a wall depends on that map, which
   the fly can't have. Imitation can't learn a choice that depends on information the
   student never receives.
3. **Inertia.** Behaviour cloning copies the teacher's frequent stops (Codevilla et al.
   2019; Wen et al. 2020). The anti-inertia weighting addresses this separately.

### What other camera-only systems do

- **They predict free space explicitly** and constrain the command with it.
  - Tesla: an occupancy network over the camera feeds, searched by a planner.
  - DroNet: one camera, with outputs for steering and collision probability; speed is
    scaled by 1 − p ([paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf)).
  - TransFuser and its successors: auxiliary perception targets cut collisions sharply
    ([TransFuser](https://arxiv.org/pdf/2205.15997)).
  - ChauffeurNet: perturbed starts plus collision losses, because imitation alone was not
    enough.
- **With only local sensing, robots plan reactively.**
  - Bug algorithms: go to the goal; when blocked, follow the edge until the goal is free.
  - Vector field histograms: steer into the free sector closest to the goal.
- **Flies do this with neurons, not maps.**
  - PFL3 compares goal and heading and drives DNa02. The turn rate follows the right–left
    difference in DNa02 ([Rayshubskiy et al.](https://elifesciences.org/articles/102230)).
  - LPLC1 drives collision-avoidance slowing in walking flies
    ([Tanaka & Clark](https://pmc.ncbi.nlm.nih.gov/articles/PMC9177691)).
  - MDN switches walking backward on antennal and body touch
    ([MDN](https://pmc.ncbi.nlm.nih.gov/articles/PMC4359906)).

### The circuits in MaleCNS v1.0 (synapse weight ≥ 5)

- **Goal steering:**
  - PFL3 projects to LAL121 (8.5% of its output), AOTU042, AOTU019, VES054, LAL126, LAL083
    and DNa02 directly (736 synapses).
  - DNa02's top inputs are PS049, PS059, PFL3, LAL083, LAL126 and VES051/052.
- **Collision:**
  - LPLC1 projects to PVLP113, PVLP011, LT83, PLP219, DNp03, DNp35 and DNp06.
  - LPLC1 supplies 20% of DNp03's input; LPLC4 and LC4 supply most of the rest.
- **Looming:** LPLC2 and LC4 project to DNp01 (the giant fiber), DNp04, DNp02, DNp11 and
  DNp103. These drive escape jumps, not steering.
- **Vision to turning:** two-hop paths reach DNa02 and DNa01. They run through PVLP141,
  PLP029 and PVLP137 from LPLC2 and LC4, and through LAL300m and PVLP201m from LPLC1.
- **Touch:**
  - MDN takes input from GNG577, DNpe023 and the ascending neurons AN06B012, AN06B075 and
    AN08B026.
  - The touch-relaying ascending neurons from the literature are not named in MaleCNS.
  - The antenna's JO neurons go mostly to AMMC and SAD and do not reach DNa02.

## Decision

Teach reactive pathfinding through the fly's own collision and descending pathways. Use
four layers, each optional in config so earlier models still load and run.

1. **Mod truth and touch.**
   - Each tick label records nine rays, at −80° to +80° in 20° steps from the body's yaw,
     up to 6 blocks. Each ray gives the distance to the first wall and the first drop.
   - The rays are privileged: they are used for training labels and scoring, never as brain
     input.
   - The body gains an antenna-reach touch sense (left, front, right). It is a sense, given
     to the agent like any other.
2. **Circuits.** Three components are added, selected from connectivity as in ADR 0032:
   - **Collision relays:** types receiving at least 2% of LPLC1, LPLC2 and LC4 output.
   - **Descending steering:** DNa02, DNa01, MDN, DNp03 and DNp06.
   - **Steering bridges:** types giving at least 1% of the descending neurons' input that
     also receive from the steering outputs or the collision pathway.

   Touch enters through the ascending types that give at least 2% of MDN's input, marked as
   an approximation. `trace-circuits` reproduces the selection.
3. **Trainer.**
   - A clearance readout learns the rays' nearness from the collision relays and
     descending neurons, as an auxiliary target.
   - The action head reads the descending neurons, the fly's motor output, instead of the
     steering outputs.
4. **A reactive teacher**, a new teacher kind; the A* teacher stays the default.
   - It heads for the seen or remembered goal and steers into the admissible ray closest to
     it.
   - It keeps to one side while following a wall, and turns in place at a dead end.
   - It uses only the rays, which stop at the first obstacle, so its choices depend on what
     the fly can sense.

An optional live reflex applies the same rule to the *predicted* clearance. It is a
separate evaluation arm, not part of the model.

## Consequences

- **New datasets are needed** for the reactive teacher, plus port caches rebuilt with the
  touch context and clearance labels. Old caches still load: clearance is masked out and
  touch reads zero. A model that uses touch or clearance refuses an old cache with a message
  that says to rebuild it.
- **The evaluation separates the effects**:
  - the teacher change alone;
  - everything together;
  - everything without the clearance target;
  - everything with the collision relays silenced, to check that the pathway is used;
  - the reflex arm.
- **The touch port is an approximation.** If the true touch relays are identified, its
  target should move to them.
- **The reactive teacher can fail** in mazes that a map-based planner solves. Levels 1–3
  have open arenas with single obstacles, so the evaluation measures whether the reactive
  behaviour is enough there.

## Results so far and known limits (2026-11-25)

**The reactive teacher on the rebuilt level-3 evaluation scenes** (`EvaluationScenesBenchTest`;
seeds 778 and 779, scenes 0–9; honey seen only along a clear line of sight):

| Teacher | Reached from the viewpoint | Reached from hidden starts | Ticks bumping a wall |
|---|---|---|---|
| Reactive, centre-line rays | 20/20 | n/a | 16.9% |
| Reactive, body-wide corridors | 19/20 | 37/60 | 0.6–0.9% |
| A* (realizable) | 18/20 | 42/60 | 0.4–0.9% |

**Generated level-3 data** (`reactive-level3-v1.json`, 400 clips): approach 149/153,
occlusion 56/67, search 36/44 and detour 39/60 reached. The A* teacher on level 4 reached
59/69 detours.

**Known limits of the reactive teacher:**
- **Inside a U-shaped structure** it cannot find its way out, because it keeps no record of
  where it first hit the obstacle (bug-style following without a hit point). This is most of
  the remaining detour gap.
- **Its committed side can reset** when the goal's direction hovers at the free-distance
  threshold near a convex corner.
- **The rays and corridors sample only the starting feet height**, which is fine on the flat
  level 1–3 arenas.
- **Two other search designs did worse** on the bench: structure following reached 4/20 from
  hidden starts, and a sweeping search 7/20. The open-space wander stays.
