# Project records

The dated history of the research: what was planned, what was decided, what was measured.
Each record describes the state on its date and is not rewritten afterwards. A banner at the
top says when a later record replaced it.

To understand the system as it is now, read the [explanation](../explanation/README.md) pages
instead. Come here to check where a number came from or why something changed.

| Folder or file | Contents |
|---|---|
| [`reports/2026-11-29-endgame-results.md`](reports/2026-11-29-endgame-results.md) | **The final results record:** every final number with its run folder, commit and command |
| [`decision-log.md`](decision-log.md) | Every dated fly-brain decision, with its evidence and consequence |
| [`results/`](results/README.md) | One note per experiment before the endgame, in the order they were run |
| [`reports/`](reports/README.md) | Dated reports: audits, overnight runs, run plans, results drafts |
| [`issues/`](issues/README.md) | Issue trees: a plan split into numbered issues with a status table, the endgame last |
| [`plans/`](plans/README.md) | The project roadmap and the implementation plans and specs written before each milestone |
| [`audits/`](audits/README.md) | Repository audits |

Design decisions are in the [ADRs](../adr/README.md). Each package's milestone findings are in
its own `docs/` folder; see [honey-factory's documents](../../packages/honey-factory/docs/README.md).

## Timeline

| Dates | Stage | Records |
|---|---|---|
| 2026-10-22 → 10-27 | Plan; build the Minecraft dataset generator (milestones M0–M12) | [Roadmap](plans/2026-10-22-project-roadmap.md), [honey-factory roadmap](../../packages/honey-factory/docs/roadmap.md), M11–M12 [plans](plans/README.md) |
| 2026-11-19 → 11-21 | First fly-brain models: static localisation, first connectome model | [Results](results/README.md) 1–5 |
| 2026-11-21 → 11-24 | Temporal models, memory, actions, first live runs | [Results](results/README.md) 6–10 |
| 2026-11-25 → 11-27 | Audits: dataset biases, the fly-brain model, vision to steering | [Issue trees](issues/README.md), [reports](reports/README.md) |
| 2026-11-28 → 11-30 | **Endgame:** the connectome's visual system against a CNN as perception, shared rule navigator | [Endgame issue tree](issues/endgame/README.md), [results record](reports/2026-11-29-endgame-results.md) |
