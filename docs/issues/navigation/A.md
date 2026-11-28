# Navigation A: Split perception and planning

- **Status:** done (2026-11-28)
- **GitHub:** not yet
- **Parent:** [index](README.md)

**Idea.** The learned network only sees; a small, deterministic controller decides.
- **Perception (learned):** a CNN on the fly-eye image. Per frame it reports whether the
  honey is in view, its bearing, and the free space around the fly (the clearance rays of
  ADR 0034, walls and drops). It is trained supervised on the ground-truth labels the clip
  caches already hold, not by imitating the teacher.
- **Navigation (rules):**
  - honey in view: steer toward it, slowing when the bearing is large;
  - honey lost recently: keep turning toward where it was, updated by the fly's own yaw;
  - otherwise explore: scan, then walk toward open space;
  - always: when a wall or drop is close ahead, turn toward the most open direction.

**Observed in the live viewer (user, 2026-11-28),** for the end-to-end CNN + GRU on level 3:
- it reaches a honey that is close with no wall in between;
- it walks toward a visible honey with a stutter;
- it quickly loses the honey behind walls, then walks in a rough straight line until the
  episode ends. It has no memory of where the honey is.

**Additions for these:**
- **Goal memory by path integration:** the honey's position relative to the fly, kept
  current from the fly's own turning and walking (as insects do), not just its bearing.
- **Wall following (Bug2):** when a wall blocks the way to the remembered goal, follow the
  wall until the way toward the goal is clear again.
- **Smoothing as a decorator:** `SmoothedPerception` wraps any perception and filters the
  seen probability and bearing over a few ticks. The controller turns first and walks once
  it faces the honey.

**Plan (agreed 2026-11-28), following the class diagram of ADR 0038.** Each step is
verified before the next.

| # | Step | OOP piece | Verified by |
|---|---|---|---|
| 1 | `Behaviour` protocol (`propose(percept, memory, free) -> Command or None`). `AvoidCollision`, `ApproachHoney`, `FollowWall` (Bug2), `GoToGoal`, `Explore` each a class; `RuleNavigator` holds an ordered list, first answer wins. `GoalMemory` keeps the honey's position by path integration | Strategy; chain of responsibility (subsumption) | unit tests per behaviour and for the stack, including a scripted pillar scene |
| 2 | `SmoothedPerception` wraps any `Perception` | Decorator | smoothing test |
| 3 | `EndToEndPolicy` wraps today's encoder and agent, so `run_episode` has one path, `policy.step(observation)`. The CNN + GRU and the connectome run through it unchanged | Adapter | the existing episode and run-live tests pass unchanged |
| 4 | `PolicyFactory` with a registry: a JSON config names the policy, perception and controller; `run-live --policy config.json` replaces `--navigator` and the if-chain over run formats. Configs for oracle + rules, cnn + rules, end-to-end CNN + GRU and end-to-end connectome | Registry, factory, dependency injection | factory tests; each config builds |
| 5 | Controller ceiling: oracle + rules, live on level 3 | an experiment is a config | reached count above the end-to-end 4/20; the trace names the behaviour at each tick |
| 6 | `CnnPerception`: a network on the fly-eye image reporting honey seen, bearing and distance, and 18 clearance rays; trained supervised on the true labels (`train-perception`) | a new Strategy behind `Perception` | offline: seen balanced accuracy, bearing error, clearance error |
| 7 | Real result: cnn + smoothing + rules, live on level 3 and level 1 | an experiment is a config | level 3 against 4/20; level 1 stays near 19/20 |
| 8 | ADR 0038 updated to the final structure; the class diagram matched to the code; this issue resolved | — | — |

**Later:** the `ConnectomePerception` adapter, and a learned controller: one more Strategy
each, nothing else changes.

**Success bar (proposed):** at least 10/20 on level 3 with the CNN perception, and at least
17/20 on level 1.

**Step 5 log (oracle perception, level 3, 20 scenes, current reach rule):**

| Navigator | Reached | What changed |
|---|---|---|
| first (bearing memory, no wall following) | 9/20 | — |
| path-integrating memory, wall following, raised-honey and edge fixes | 16/20 | the honey's column and the arena edge no longer count as obstacles |
| + turn toward a goal behind, aim at the visible part of the honey | 19/20 | the misses were wall-following circles |
| + Unstick (bumper reflex), + Bug2 leave rule, + FollowWall takes remembered goals round corners | 18/20 | scenes 1 and 15 end 1.8 blocks from a honey hidden behind a corner, circling in follow_wall |

**Step 5 closed (2026-11-28).** With perfect sight the navigator reaches 18–19/20 level-3 scenes, against 4/20 for end-to-end imitation: the navigation logic is sound; what remains is perception (step 6).

**Known limitation:** in a tight corner next to the honey, FollowWall only steers into rays with 3 blocks of open space, which none has, so it turns in place. Next fix when this is picked up again: scale that threshold with the goal distance. Each run is one sample, so 18 against 19 is one corner case, not a trend.

**Step 6 (2026-11-28): perception CNN** (`train-perception`, level-3 fly-eye cache, test split):

| Model | Seen (balanced accuracy) | Bearing | Distance | Clearance |
|---|---|---|---|---|
| 3,000 steps | 0.76 | 18° | 1.6 blocks | 0.46 blocks |
| 15,000 steps (used) | 0.73 | 19° | 1.4 blocks | 0.16 blocks |
| 15,000 steps, seen from 2.5° (teacher rule) | 0.73 | 19° | 1.4 blocks | 0.20 blocks |

Honey detection per frame tops out around 0.73–0.76 on level 3 whatever the label: look-alikes
and partial hiding at fly-eye resolution. Walls are learned well.

**Step 7 (2026-11-28): live level 3, same 20 scenes, current reach rule:**

| Policy | Reached | Left the arena |
|---|---|---|
| End-to-end CNN + GRU | 4/20 | 7 |
| **CNN perception + smoothing + rules** | **7/20** | **0** |
| Oracle perception + rules (ceiling) | 18/20 | 0 |

The controller is the same as with the oracle, so the gap to 18/20 is perception. Misses either
end close (1.7–2.5 blocks) while wall-following, from bearing and distance errors near walls, or
never find the honey.

**Step 7, level 1:**

| Policy | Reached |
|---|---|
| End-to-end CNN + GRU | 19/20 |
| CNN perception trained on level 3 + rules | 10/20: in 9 of 10 misses it never saw the honey (domain shift) |
| **CNN perception trained on level 1 + rules** | **20/20**, none out of the arena, median 50 steps |

Level-1 perception scores (test): seen 0.99, bearing 1.6°, distance 0.4 blocks, clearance 0.12 blocks.

**Why.** It is how NeuroMechFly v2 builds its trained visual task (a CNN extracts object
direction and distance, a separate controller acts; Fig. 5) and how most robots navigate.
Every part can be tested on its own, and it does not need a copyable teacher (issue B).

**Done when.**
- Perception is scored offline: presence balanced accuracy, bearing error, clearance error.
- The controller is unit-tested on scripted senses.
- Live level 3 (20 scenes, turned 90°, filmed) beats the imitation CNN's 4/20. Level 1 is
  checked too, so it does not get worse than 19/20.

**Resolution (2026-11-28).** Built as planned (ADR 0038): `fly_brain.navigation` (Perception,
Controller and Policy protocols; ModularPolicy; EndToEndPolicy for the trained models; the
SmoothedPerception decorator; OraclePerception and CnnPerception; the RuleNavigator's behaviour
classes; PolicyFactory with `run-live --policy`) and `train-perception`. Results above:
- level 1: 20/20, against 19/20 end to end;
- level 3: 7/20, against 4/20 end to end, never out of the arena, with an 18/20 ceiling.

The remaining gap on level 3 is perception (honey seen 0.73 per frame). Open follow-ups:
- better level-3 perception (temporal context, more data);
- the corner limitation above;
- the ConnectomePerception adapter;
- the reach rule (#52).
