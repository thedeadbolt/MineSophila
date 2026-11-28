# Navigation B: A copyable teacher

- **Status:** open
- **GitHub:** #42
- **Parent:** [index](README.md)

**Problem.** 67% of the level-3 teacher's ticks are A* plans over a map built while
exploring. A student that sees only the current view cannot copy them.

**Fix.** Relabel, or regenerate, level 3 with a teacher that uses only what the fly could
know:
- reactive steering on what is in view;
- memory of the goal's direction once seen;
- a planner gated to the seen map, as the hybrid teacher in #42 proposes.

Imitation should then work as it does on level 1.

**Cost.** About 3 hours of game time for 600 scenes, then training.
