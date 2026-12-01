# Reliable navigation on level 3 (issue tree)

> **Closed by the endgame (2026-11-28).** A became [ADR 0038](../../../adr/0038-modular-navigation.md)
> and the design of the [endgame](../endgame/README.md). B, C and D were not pursued: the endgame plan admits no
> work outside it.

Opened on 2026-11-28. On level 1 the CNN + GRU on the fly-eye image reaches the honey live in
19/20 episodes. On level 3 (walls, look-alikes, hidden honey) it reaches 4/20, and offline it
barely beats the blind model.

**Why level 3 fails:**
1. **The teacher is not copyable.** 67% of its level-3 training ticks are A* plans over a map
   it built while exploring (level 1: 0%). The student sees only the current view. Its turn
   agreement is 0.83 on its own training clips and 0.81 on test clips, so it is not
   overfitting.
2. **No memory of space.** A GRU keeps a few seconds of the past, not where walls are.
3. **No sense of the arena edge.** 7 of the 16 live misses walked out of the arena.
4. **A strict reach.** About 5 misses ended 1.6–2.4 blocks away, against a reach of 1.5.

Each issue ends with a **Resolution** section when it is done.

| # | Approach | Status | GitHub |
|---|---|---|---|
| [A](A.md) | Split perception and planning: a learned visual system, a rule-based navigator (8-step plan inside) | done: level 1 20/20, level 3 7/20 (ceiling 18/20) | not yet |
| [B](B.md) | A copyable teacher: relabel level 3 with only what the fly could know | open | #42 |
| [C](C.md) | DAgger: the teacher labels the states the student reaches | open | not yet |
| [D](D.md) | Reinforcement learning: reward for reaching the honey | open | not yet |
