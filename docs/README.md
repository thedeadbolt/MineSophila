# Documentation index

Start with the [repository README](../README.md) for what the project is. This page lists every
document folder, newest and most important first. Dated documents describe the state on their
date; a banner at the top says when a later document replaced one.

## Read these first

| Document | What it is |
|---|---|
| [Architecture](architecture.md) | How the four packages fit together, and what each module does |
| [Endgame issue tree](issues/endgame/README.md) | The final plan (2026-11-28 onwards): connectome visual system against a CNN as perception, with gates |
| [Endgame results record](reports/2026-11-29-endgame-results.md) | Every final number with its source run, commit and command |
| [fly-brain decision log](science/fly-brain-decision-log.md) | Every dated decision, with its evidence and consequence |
| [ADR index](adr/README.md) | Architecture decision records 0001–0040 |
| [Presentation](presentation/story.md) | The story of the final presentation; the deck is in [`presentation/deck/`](presentation/deck/) |

## Project-level documents

| Document | What it is |
|---|---|
| [Roadmap](roadmap.md) | The original phase plan (2026-10-22), with a status note |
| [Hardware and capacity](hardware-and-capacity.md) | The machine used, and network-size estimates |
| [Contributing](contributing.md) | Development workflow, commits, releases |
| [Repository audit 2026-11-30](audit/2026-11-30-repo-audit.md) | This hand-in's documentation and organisation audit |

## Science notes and results (`science/`)

Background:
- [The *Drosophila* visual system](science/fly-vision.md): biology behind `fly-vision`.
- [MaleCNS v1.0 inspection](science/male-cns-v1-inspection.md): the connectome release, its files
  and checksums.
- [fly-brain evaluation criteria](science/fly-brain-evaluation.md).

Results, in the order they were obtained (all superseded as the final word by the endgame record):

| Stage | Note |
|---|---|
| Static localisation baselines | [First localisation baselines](science/localisation-baseline-results.md), [per-level static input comparison](science/per-level-static-input-comparison.md) |
| First connectome models | [First visual network](science/first-visual-network.md), [first connectome model](science/first-connectome-model.md), [ablations](science/connectome-ablation-results.md) |
| Temporal models and memory | [Temporal learning](science/temporal-learning-results.md), [pathway information ladder](science/pathway-information-ladder.md), [clip memory](science/connectome-clip-memory-results.md) |
| Actions and live runs | [Slice 9: action imitation](science/fly-brain-slice9-actions-results.md), [Slice 10: live results](science/fly-brain-slice10-live-results.md) |

[`science/fits/`](science/fits/) holds the fitted compass-integrator parameters (ADR 0028).

## Dated reports (`reports/`)

| Date | Report |
|---|---|
| 2026-11-26 | [Overnight report](reports/2026-11-26-overnight.md), [approach audit](reports/2026-11-26-approach-audit.md), [audit fixes](reports/2026-11-26-audit-fixes.md) |
| 2026-11-27 | [Vision-to-steering audit](reports/2026-11-27-vision-to-steering-audit.md), [run plan and decisions](reports/2026-11-27-run-plan-and-decisions.md) |
| 2026-11-28 | [Results draft](reports/2026-11-28-results.md) |
| 2026-11-29 → | [Endgame results record](reports/2026-11-29-endgame-results.md) (current) |

## Issue trees (`issues/`)

Each tree is a README with a status table and one file per issue. In order of opening:

| Tree | Opened | State |
|---|---|---|
| [Dataset biases](issues/dataset-bias/README.md) | 2026-11-25 | Fixed |
| [Fly-brain audit](issues/fly-brain-audit/README.md) | 2026-11-26 | Historical: the model it audited was replaced |
| [Fly-brain approach](issues/fly-brain-approach/README.md) | 2026-11-26 | Superseded by the vision-to-steering tree, then the endgame |
| [Vision to steering](issues/fly-brain-vision-steering/README.md) | 2026-11-27 | Superseded by the endgame |
| [Navigation](issues/navigation/README.md) | 2026-11-28 | A done (ADR 0038); B–D not pursued |
| [Endgame](issues/endgame/README.md) | 2026-11-28 | **Current** |

## Package documents

- **honey-factory:** [specification](../packages/honey-factory/docs/spec.md),
  [implementation roadmap](../packages/honey-factory/docs/roadmap.md) (milestones M0–M14),
  [operator guide](../packages/honey-factory/docs/operating.md),
  [control protocol](../packages/honey-factory/docs/control-protocol.md), and one findings note
  per milestone: [M0](../packages/honey-factory/docs/m0-rendering-feasibility.md),
  [M3](../packages/honey-factory/docs/m3-level1-vertical-slice.md),
  [M4](../packages/honey-factory/docs/m4-dataset-runner.md),
  [M5](../packages/honey-factory/docs/m5-panoramic-capture.md),
  [M6](../packages/honey-factory/docs/m6-constructed-natural.md),
  [M7](../packages/honey-factory/docs/m7-movement-actions.md),
  [M8](../packages/honey-factory/docs/m8-inspector-and-replay.md),
  [M9](../packages/honey-factory/docs/m9-acceptance.md),
  [M11](../packages/honey-factory/docs/m11-animal-like-control.md),
  [M12-1](../packages/honey-factory/docs/m12-1-fast-parallel-generation.md),
  [M12-2](../packages/honey-factory/docs/m12-2-motion-clips.md).
- **fly-vision:** [interface for honey-factory](../packages/fly-vision/docs/interface.md),
  [assumptions register](../packages/fly-vision/docs/assumptions.md),
  [v0 brief](../packages/fly-vision/docs/fly-vision-agent-brief.md) and its
  [plans](../packages/fly-vision/docs/plans/).
- **fly-brain:** [package README](../packages/fly-brain/README.md) and the
  [config map](../packages/fly-brain/configs/README.md).
- **Dataset contract:** [`schemas/honey-factory/`](../schemas/honey-factory/).

## Implementation plans (`superpowers/`)

Step-by-step plans and design specs written before implementing a milestone or slice. All are
historical: each has been implemented or replaced, as its banner says.

- honey-factory: M11 ([spec](superpowers/specs/2026-10-25-m11-animal-like-control-design.md),
  [plan](superpowers/plans/2026-10-25-m11-animal-like-control.md)), M12-1
  ([spec](superpowers/specs/2026-10-25-m12-1-fast-parallel-generation-design.md),
  [plan](superpowers/plans/2026-10-25-m12-1-fast-parallel-generation.md)), M12-2
  ([spec](superpowers/specs/2026-10-25-m12-2-motion-clips-design.md),
  [plan](superpowers/plans/2026-10-26-m12-2-motion-clips.md)).
- fly-brain: [foundation](superpowers/plans/2026-11-19-fly-brain-foundation.md),
  [9i goal memory](superpowers/plans/2026-11-23-fly-brain-9i-goal-memory.md),
  [Slice 10 live loop](superpowers/plans/2026-11-24-fly-brain-slice10-live-loop.md),
  [Slice 10b pathfinding](superpowers/plans/2026-11-24-fly-brain-slice10b-pathfinding.md).
