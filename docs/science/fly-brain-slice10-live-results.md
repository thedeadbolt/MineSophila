# Slice 10: closed-loop live results

The trained fly brain drives Honey Factory through the lock-step control protocol. It sees
only the RGB panorama and its body senses. A privileged connection supplies the truth, used
only to score episodes, and the teacher's labels for DAgger.

Code and decisions: `docs/superpowers/plans/2026-11-24-fly-brain-slice10-live-loop.md` and
`fly-brain-decision-log.md`.

## Setup

- **Models:** the Slice 9 `fb-threshold` action model (threshold neurons in the fan-shaped-body
  goal circuit and the steering outputs), trained per level: `runs/actions-v2-fb-threshold`
  (level 3), `-level1` and `-level2-occ-a`.
- **Launch:** `fly-brain run-live --launch` starts the mod's `LiveControl` client game test,
  which creates and claims a dataset world with the datasets' capture settings, then drives it.
  Up to six instances run side by side; each costs about 2.5 GB for the game, about 3 GB for
  the brain process and about 0.7 GB of VRAM.
- **Scoring:**
  - success means coming within 1.5 blocks horizontally of the honey's centre (the teacher's
    `reach_distance_blocks`), within 200 ticks;
  - turn-toward is the share of turning ticks whose turn points at the honey (teacher's yaw
    error, more than 5° off).
- **Control:** the blind walker sends the teacher's mean command every tick (forward 0.68, a
  slight right turn and downward tilt) and ignores the frame.
- **Turned starts:** after reset the body turns ±90° (random side per scene) on the true yaw
  with the teacher's braking rule, then the brain starts fresh.
- **Replay check:** `replay-clip` reproduces offline predictions to about 1e-6. Each tick costs
  about 200 ms to encode the frame (eye and frontend) and 3.5 ms for the brain step.

## Results (10 scenes each)

| Level, start | Seed | Fly | Blind walker | Fly turn-toward |
|---|---:|---:|---:|---:|
| 1, viewpoint | 777 | **10/10** (median 57 ticks) | 6/10 (4 walked off) | – |
| 1, ±90° turned | 778 | **9/10** (median 59) | 0/10 (9 walked off) | **91%** |
| 1, ±90° turned + neck limit 0–45° | 778 | 9/10 (identical) | – | 91% |
| 2 (clutter), viewpoint | 778 | 4/10 | 6/10 | 53% |
| 3 (walls), viewpoint | 778 | 2/10 | 5/10 | 54% |

- **Level 1: the fly steers.**
  - Viewpoint starts often face the honey, which is why a blind walker reaches it in 6/10.
  - From turned starts the walker reaches none, while the fly turns back and reaches 9/10,
    with 91% of its turns pointing at the honey.
- **Level 2: the fly is worse than walking straight.** The level-2 model was already weak
  offline: turn error above the constant baseline, 62% turn agreement.
- **Level 3: the fly finds the honey's direction but cannot get there.**
- **The neck limit changed nothing on level 1.** The head never passed 45° before reaching the
  honey.

## Failure modes (from per-tick traces)

| Run | Reached | Walked off | Pushing into a wall | Stopped or spinning |
|---|---:|---:|---:|---:|
| 1 turned, fly | 9 | 0 | 0 | 1 (still closing in at timeout) |
| 1 turned, walker | 0 | 9 | 0 | 1 |
| 2, fly | 4 | 0 | 0 | 6 |
| 3, fly | 2 | 0 | 4 | 4 |
| 3, walker | 5 | 4 | 0 | 1 |

"Pushing into a wall" means average forward command near 1 over the last 50 ticks with no
progress in distance. "Stopped" means average forward near 0.

1. **Walking into walls (#36):** on level 3 the fly keeps its heading towards hidden honey and
   presses into the wall in between. The action head reads only steering-output neurons, which
   carry goal against heading (EPG → PFL), and nothing about obstacles.
2. **Freezing:** on level 2 (forward 0.20 on average, against the teacher's 0.68) and in half
   the level-3 misses, the fly stops and turns on the spot, often 2–7 blocks from the honey.
   - **Likely cause:** the teacher stops walking when the honey is more than 90° off its
     heading (`Steering.STOP_ERROR`) and turns in place. The fly copied "stop and turn", and
     with an uncertain bearing it stays stuck there.
   - **Training clips support it.** The teacher stands still (forward < 0.1) in 26–28% of
     frames on every level. On level 2 that rises to 43% of hidden-honey frames. While still,
     it turns fast (6–8°/tick, against 4–5° when walking).
   - So stop-and-turn is a large part of what the fly imitates, and a linear head that has
     barely learned *when* to stop stops too often.
   - Live traces now log visible pixels, contact and pose, to check whether freezing happens
     when the honey is out of view.
3. **Head tilt (#35):** the fly tilts down past the training range; it has no pitch sense.
   Harmless so far.

## DAgger

A privileged session now runs the clip generator's teacher alongside the fly (`LiveTeacher`)
and returns its decision for every observed state (`teacher_label`). `run-live --record-dagger`
keeps, per tick, what the brain saw, the truth targets and those labels, as a clip cache.
`merge-clip-caches` adds such rounds to the original clips for retraining.

Round 1 (level 3, seeds 900–902, 30 episodes) is being collected.

## Open questions for the next decision

- Do DAgger labels from the fly's own states, such as pressing into walls or freezing, reduce
  these failures?
- **Freezing:** if it comes from the teacher's stop-and-turn rule, it may be better to relabel or
  reweight those frames than to change the circuit.
- **Walls:** whether the circuit needs an obstacle pathway (#36), held until DAgger is measured.
