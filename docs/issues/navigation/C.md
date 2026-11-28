# Navigation C: DAgger

- **Status:** open
- **GitHub:** not yet
- **Parent:** [index](README.md)

**Problem.** Imitation trains only on states the teacher visits. Live, the student drifts
into states the teacher never saw (against walls, at the arena edge) and does not know how
to recover.

**Fix.** DAgger (Ross et al. 2011), already built (ADR 0033, `drive-student`): the student
drives, the teacher labels every tick, and the student is retrained on the union. Repeat for
several rounds.

**Cost.** Game time for each round. It works best once the teacher is copyable (issue B).
