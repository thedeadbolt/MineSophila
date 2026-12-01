# 0033: Student-driven clips from the dataset generator

- **Status:** Accepted. Implemented: the `student` driver and link (`fly-brain drive-student` with `clips.student` generation configs), used for the Slice 10 datasets.
- **Date:** 2026-11-24

## Context

Slice 10 runs the trained fly brain live through the control protocol (ADR 0018). Those
episodes leave only per-tick numbers. They cannot be opened in the visualizer (ADR 0029),
which reads clip datasets, and debugging the fly's failures (walking into walls, freezing)
needs to see them.

DAgger needs the teacher's command on every state the fly reaches.

The dataset generator already does almost all of this for its own clips:
- clip types and starts, the teacher's decision on every tick, reach detection and miss
  reasons;
- the full scene, clip and frame records, validation, and the files the visualizer and
  `prepare-port-clips` read.

What it lacks is a way for someone other than the teacher or a script to drive.

## Decision

- **A `student` driver.** A generation config may set `clips.student`. Ticks the teacher would
  drive (approach, detour, search and no-honey clips, and occlusion clips after their scripted
  walk) are executed by a connected external program instead. The teacher still decides and
  records its command on every tick, exactly as now. Scripted ticks stay scripted, and there is
  no drift on student ticks.
- **Contract.** `student` becomes a value of `driver`. `ticks_by_driver.student` is an optional
  count. `student_failure` becomes a miss reason: the honey was reachable and the student did
  not reach it. All are optional, so existing datasets and fixtures stay valid.
- **A student link.** While such a generator runs, the mod listens on 127.0.0.1. It writes a
  connection file (port and token) into the game directory and uses the control-protocol
  framing (ADR 0018). For each student tick it sends the student what it may sense: the frame
  that ended the previous tick and the body's senses. It also sends the clip and frame
  identifiers. On a privileged link, it adds the truth and the teacher's decision for scoring,
  never for the student's input. It then waits for one command. Clip start and end messages
  carry the dataset, scene and clip ids, so the program can file per-clip data such as the
  fly brain's neural traces.
- **No blocking.** A driver may return its command as a future. The generator composes it into
  its tick chain, so waiting for the student never blocks the game thread.

## Consequences

- **Evaluation is a dataset run.** A live evaluation is a normal, validated clip dataset, with
  the same viewer, reports and tooling. A student dataset can also go straight through
  `prepare-port-clips` into DAgger training data: the frames are the student's own states and
  the labels are the teacher's.
- **One protocol framing, two directions.** In the control protocol the client drives the loop.
  In the student link the generator does. Both share message framing and tokens.
- **The student must keep up.** The generator waits indefinitely for each command, and a closed
  link fails the run.
