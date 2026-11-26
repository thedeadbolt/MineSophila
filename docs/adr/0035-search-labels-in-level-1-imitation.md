# 0035: Search labels in level-1 imitation

- **Status:** Accepted (2026-11-26, decided by Claude at the user's request)
- **Date:** 2026-11-26

## Context

In no-honey and search clips the hybrid teacher walks to ground it has not yet searched,
using its own arena map (`SeenMap`), which is built from its position on the grid. The fly
has no position sense, so a student can learn these commands only as noise or as habits tied
to the arena's shape (fly-brain audit 7). Without honey, the teacher's belief is `none` on
every frame. With honey present, a search clip's commands follow the map until the honey is
seen. Level 1 has 15% honey-absent scenes, and their 400-tick clips are about 60% of imitation
frames (audit 8).

Three choices were possible:
1. Train on every teacher command, as before.
2. Leave out frames whose belief is `none` (the search part) from the action loss.
3. Keep them, but give each clip type a set share of the action loss, and report search and
   no-honey imitation apart from approach imitation.

## Decision

Option 3 is the default for level 1:
- Search behaviour is still what the student must do when it sees nothing, so its labels
  stay in training. The teacher's map is the best available supervisor for "cover the
  arena", and option 2 would leave a student with no behaviour at all when the arena is
  empty.
- The loss share per clip type is a config setting (`action_clip_type_weights`, audit 8), so
  search frames cannot dominate the objective.
- Every action report splits imitation by clip type and by the teacher's belief (`seen`,
  `memory`, `none`), so approach skill is never hidden in an average with search.

Option 2 stays available as an arm: `action_beliefs: ["seen", "memory"]` drops `none`
frames from the action loss.

## Consequences

- Level-1 approach results are read from the `clip_type_approach` and `belief_seen` rows of
  a report, not from `all`.
- Search imitation is not evidence of vision. It is scored as a separate behaviour, and the
  live no-honey start mode (audit 12) tests it in closed loop.
- Open question: whether a student should instead learn search from a teacher without a map
  (for example a scan-and-wander teacher). That needs a teacher change and is left for later.
