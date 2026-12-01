# 0038: Modular navigation: swappable perception and controller

- **Status:** Accepted
- **Date:** 2026-11-28
- **Issue:** [navigation A](../records/issues/navigation/A.md)

## Context

End-to-end imitation reaches the honey live in 19/20 level-1 episodes, but in only 4/20 on
level 3. On level 3, offline, it barely beats a blind model. Training only on the teacher's
unplanned ticks does not help (0.80 either way). One opaque model mixes seeing and deciding,
so a failure cannot be traced to either. The user asked for a codebase where perception
models and decision-making can be swapped, and where the connectome still fits.

## Decision

A `fly_brain.navigation` package, with three structural interfaces (`typing.Protocol`):
- **`Perception`:** `perceive(observation) -> Percept`.
- **`Controller`:** `act(percept, senses) -> Command`.
- **`Policy`:** `step(observation) -> AgentStep`. This is what the live loop drives.

The data types are frozen dataclasses:
- **`Observation`:** frame, senses, and the privileged truth when the connection has it.
- **`Percept`:** honey seen (a probability), bearing in degrees (positive right), distance
  in blocks, and clearance (9 wall and 9 drop rays at -80° to 80°, in blocks).
- **`Command`:** forward speed (0–1), turn rate (degrees per tick, positive right).

Implementations:
- **`ModularPolicy(perception, controller)`** (composite).
- **Perceptions:**
  - `OraclePerception`: privileged truth, to measure a controller on its own;
  - `CnnPerception`: the fly-eye CNN, trained supervised on the true labels;
  - `ConnectomePerception`: later, an adapter over the connectome's VPN honey readout.
- **Controllers:**
  - `RuleNavigator`: a subsumption stack (Brooks 1986). Behaviours are tried in order and
    the first that answers wins: avoid walls and drops, approach the seen honey, go to the
    last-seen bearing (a `GoalMemory` updated by the fly's own yaw), explore.
  - A learned controller can come later, behind the same interface.

`run_episode` always drives a `Policy`. A trained end-to-end model (the CNN + GRU, the
connectome) runs as an `EndToEndPolicy` around its encoder and agent, unchanged in behaviour.

Conventions, checked on level-1 data:
- a positive turn command turns toward a honey on the right (correlation 0.94);
- the `yaw_rate` sense has the same sign as the command;
- turn is limited to ±9° per tick, and forward runs from 0 to 1.

## As built (2026-11-28)

- `navigation/types.py`: `Observation` (frame, senses, truth, teacher label), `Percept`,
  `Command`.
- `navigation/interfaces.py`: the `Perception`, `Controller` and `Policy` protocols.
- `navigation/perception.py`: `OraclePerception`, which aims at the visible part of the honey
  (its pixel centroid); `SmoothedPerception` (decorator: holds a sighting for 2 missed frames
  and averages the bearing); `CnnPerception`.
- `navigation/rules.py`: `Situation`; the behaviours `Unstick`, `AvoidCollision`,
  `ApproachHoney`, `FollowWall` (Bug2 leave rule) and `GoToGoal`, then `Explore`;
  `GoalMemory` (path integration); `RuleNavigator` (an ordered list of behaviours).
- `navigation/policies.py`: `ModularPolicy`; `EndToEndPolicy`, in `live/policy.py`, so the
  live loop has one path.
- `navigation/factory.py`: `PolicyFactory` and `default_factory`. `run-live --policy` takes a
  `configs/policies/*.json`, and `run-live` registers the `cnn` perception, which needs the eye.
- `models/perception_cnn.py` and `train-perception`.

Results: issue [navigation A](../records/issues/navigation/A.md). Level 1 20/20, level 3 7/20, with an
18/20 ceiling given perfect perception.

## Consequences

- **Each part is testable alone.** The controller is unit-tested on scripted percepts, and
  the oracle gives its live ceiling apart from perception.
- **Every combination is one experiment:** oracle plus rules, CNN plus rules, and later
  connectome plus rules.
- **The rules are hand-written, not learned.** In this design the learning is in
  perception, where the computer-vision problem is.
