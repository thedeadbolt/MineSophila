# fly-brain Slice 10: close the live loop — Implementation Plan

> **Implemented (checked 2026-11-30).** The live loop is `fly_brain.live` and `fly-brain run-live`; see the [Slice 10 live results](../../science/fly-brain-slice10-live-results.md).

**Goal:** the trained fly brain drives Honey Factory through the lock-step control protocol,
with no privileged input, and a closed-loop evaluation reports search success.

**Spec:** `docs/superpowers/plans/2026-11-19-fly-brain-foundation.md`, "Slice 10 — Close the
live loop" and "`BrainAgent`, `ActionMapper` and `LiveBrainClient`";
`packages/honey-factory/docs/control-protocol.md` (protocol v1).

**Model:** the Slice 9 graded action model (`runs/actions-v2-graded*`).

## Global constraints

- Offline and live inference use the same compiled model and the same frame-to-port path. A
  replay of recorded frames must reproduce the offline cache and predictions.
- The student connection never receives masks or truth. The encoder samples the eye with an
  all-zero mask, so it cannot read the honey from a mask.
- Commands stay within the server's `motor` limits: `forward` in [−1, 1], `|turn_rate|` ≤
  `max_turn_rate`, `|pitch_rate|` ≤ `max_pitch_rate`, `strafe` 0, `jump` false and
  `delay_ticks` 0.
- Never launch the game without the user's OK, and only during the day. Everything up to task
  5 runs offline with fakes and recorded data.

## Tasks

1. **`FrameEncoder`** (`fly_brain/live/encoder.py`):
   - turns RGB (H×W×3 uint8) plus `senses` into port values (1, input_width) and a
     motion-context row;
   - uses the same `FlyEye` (PANORAMA_310, 2480×1280), frozen spatial-coverage frontend and
     self-motion ports (PEN yaw × scale × side) as `prepare-port-clips` and training;
   - **test:** a synthetic frame gives the same values as the offline conversion functions.
2. **`BrainAgent`** (`fly_brain/live/agent.py`):
   - holds the immutable parameters and an explicit `BrainState`;
   - `reset()`, and `step(port_values) -> AgentStep(actions, presence, direction)`, one jitted
     frame of `transitions_per_frame` transitions;
   - **test:** stepping frame by frame equals `predict_actions` and `run` on the batch.
3. **`ActionMapper`** (`fly_brain/live/actions.py`):
   - maps actions in teacher units to a bounded protocol `Command`, using the `hello` motor
     settings;
   - **tests:** clipping, and NaN rejected (stop instead).
4. **`LiveBrainClient` / episode runner** (`fly_brain/live/episode.py`):
   - each tick: reset → observation → encoder → agent → mapper → `step(student=...)`;
   - optional privileged connection, used *only* for scoring: distance to target, success
     (≤ 1.5 blocks, the teacher's `reach_distance_blocks`), time to reach, failures
     (`OUT_OF_ARENA`, errors), latency per step;
   - **test:** a fake control client covers stepping, success, failure and the step limit.
5. **CLI:**
   - `replay-clip` runs recorded clip frames through encoder and agent, and reports the maximum
     difference from the cached ports and from offline predictions;
   - `run-live` runs N episodes from scene recipes and seeds, writing episodes.jsonl and a
     summary into a run folder.
6. **Closed-loop evaluation** (needs the user's OK): level 1, then level 3, as success rate and
   time to reach. Compare with an untrained-brain baseline and, from recorded clips, the teacher.

## Deferred

- DAgger (after stable replay and student-driven evaluation).
- A Python teacher for live teacher-disagreement; for now it is measured offline.
- Outcome-weighted imitation.
