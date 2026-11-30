# Documentation index

Start with the [repository README](../README.md) for what the project is.

This page sorts every document by what a reader needs, following [Diátaxis](https://diataxis.fr/):

- **tutorials** teach by doing;
- **how-to guides** solve one task;
- **reference** describes the machinery exactly;
- **explanation** says why it is built this way.

A fifth part, **project records**, holds the dated documents of the research itself: decisions,
results, reports and plans. Each record describes the state on its date; a banner at the top
says when a later record replaced it.

Existing files stay where they were written: many links point at them, some from records that
must not change. So this index, not the folder tree, carries the layout. New documents go into
[`tutorials/`](tutorials/), [`reference/`](reference/), and `how-to/` or `explanation/` when the
first one is written.

## Read these first

| Document | Why |
|---|---|
| [Architecture](architecture.md) | How the four packages fit together, with C4 views |
| [Endgame issue tree](issues/endgame/README.md) | The final plan (2026-11-28 onwards): connectome visual system against a CNN as perception, with gates |
| [Endgame results record](reports/2026-11-29-endgame-results.md) | Every final number with its source run, commit and command |
| [Presentation](presentation/story.md) | The story of the final presentation; the deck is in [`presentation/deck/`](presentation/deck/) |

## Tutorials

| Tutorial | You will |
|---|---|
| [See a scene through the fly's eye](tutorials/first-fly-eye-frame.md) | Set up the repository, run its checks and turn a picture into the eye's 1,726 × 3 receptor signals. No game or data drive needed |
| [Operating honey-factory](../packages/honey-factory/docs/operating.md) | Take one dataset from configuration to a reviewed, reproducible result in Minecraft |

## How-to guides

| Task | Guide |
|---|---|
| Set up, test, commit and release | [Contributing](contributing.md) |
| Generate, validate, inspect or replay a dataset | [Operating honey-factory](../packages/honey-factory/docs/operating.md), sections 3–7 |
| Drive the player from Python through the control server | [Operating honey-factory, section 8](../packages/honey-factory/docs/operating.md#8-drive-the-player-from-python) |
| Convert an image, an equirectangular panorama or a phone photo into fly-eye signals | [fly-vision README](../packages/fly-vision/README.md#usage) |
| Rerun a fly-brain experiment from its config | [Config map](../packages/fly-brain/configs/README.md) (the *Paths* section), then the run's command in the [results record](reports/2026-11-29-endgame-results.md) |
| Run the final experiment's steps (caches, training, gate, live runs) | [fly-brain: main commands of the final experiment](../packages/fly-brain/README.md#main-commands-of-the-final-experiment) |
| Run the tests of one package, integration or e2e | [Test guide](../tests/README.md) |
| Record a design decision | [ADR template](adr/template.md) and the [ADR index](adr/README.md) |

## Reference

| Subject | Reference |
|---|---|
| Command-line tools: every command | [Command reference](reference/commands.md) |
| Dataset contract | [JSON Schemas](../schemas/honey-factory/) and the [honey-factory specification](../packages/honey-factory/docs/spec.md) |
| Control protocol (game ↔ agent, one tick per command) | [Control protocol, version 1](../packages/honey-factory/docs/control-protocol.md) |
| Eye output for honey-factory frames | [fly-vision interface](../packages/fly-vision/docs/interface.md) |
| Eye parameters and their provenance | [fly-vision assumptions register](../packages/fly-vision/docs/assumptions.md) |
| fly-brain configs: families, commands, results | [Config map](../packages/fly-brain/configs/README.md) |
| Modules of each package | [Architecture](architecture.md) (module tables), [fly-brain modules](../packages/fly-brain/README.md#modules), [package overview](../packages/README.md) |
| The connectome release used | [MaleCNS v1.0 inspection](science/male-cns-v1-inspection.md): files and checksums |
| The machine and its capacity | [Hardware and capacity](hardware-and-capacity.md) |

## Explanation

| Topic | Document |
|---|---|
| How the system is put together | [Architecture](architecture.md) and its [C4 views](diagrams/c4/README.md) |
| The biology behind the eye | [The *Drosophila* visual system](science/fly-vision.md) |
| How the fly brain is judged | [fly-brain evaluation criteria](science/fly-brain-evaluation.md) |
| Why each design choice was made | The [architecture decision records](adr/README.md), 0001–0040 |

## Project records

### Decisions

- [ADR index](adr/README.md): architecture decision records 0001–0040.
- [fly-brain decision log](science/fly-brain-decision-log.md): every dated decision, with its
  evidence and consequence.

### Results, in the order they were obtained

All are superseded as the final word by the
[endgame results record](reports/2026-11-29-endgame-results.md).

| Stage | Note |
|---|---|
| Static localisation baselines | [First localisation baselines](science/localisation-baseline-results.md), [per-level static input comparison](science/per-level-static-input-comparison.md) |
| First connectome models | [First visual network](science/first-visual-network.md), [first connectome model](science/first-connectome-model.md), [ablations](science/connectome-ablation-results.md) |
| Temporal models and memory | [Temporal learning](science/temporal-learning-results.md), [pathway information ladder](science/pathway-information-ladder.md), [clip memory](science/connectome-clip-memory-results.md) |
| Actions and live runs | [Slice 9: action imitation](science/fly-brain-slice9-actions-results.md), [Slice 10: live results](science/fly-brain-slice10-live-results.md) |

[`science/fits/`](science/fits/) holds the fitted compass-integrator parameters (ADR 0028).

### Dated reports (`reports/`)

| Date | Report |
|---|---|
| 2026-11-26 | [Overnight report](reports/2026-11-26-overnight.md), [approach audit](reports/2026-11-26-approach-audit.md), [audit fixes](reports/2026-11-26-audit-fixes.md) |
| 2026-11-27 | [Vision-to-steering audit](reports/2026-11-27-vision-to-steering-audit.md), [run plan and decisions](reports/2026-11-27-run-plan-and-decisions.md) |
| 2026-11-28 | [Results draft](reports/2026-11-28-results.md) |
| 2026-11-29 → | [Endgame results record](reports/2026-11-29-endgame-results.md) (current) |
| 2026-11-30 | [Repository audit](audit/2026-11-30-repo-audit.md): this hand-in's documentation and organisation audit |

### Issue trees (`issues/`)

Each tree is a README with a status table and one file per issue. In order of opening:

| Tree | Opened | State |
|---|---|---|
| [Dataset biases](issues/dataset-bias/README.md) | 2026-11-25 | Fixed |
| [Fly-brain audit](issues/fly-brain-audit/README.md) | 2026-11-26 | Historical: the model it audited was replaced |
| [Fly-brain approach](issues/fly-brain-approach/README.md) | 2026-11-26 | Superseded by the vision-to-steering tree, then the endgame |
| [Vision to steering](issues/fly-brain-vision-steering/README.md) | 2026-11-27 | Superseded by the endgame |
| [Navigation](issues/navigation/README.md) | 2026-11-28 | A done (ADR 0038); B–D not pursued |
| [Endgame](issues/endgame/README.md) | 2026-11-28 | **Current** |

### Plans and milestone findings

- **Project roadmap:** [the original phase plan](roadmap.md) (2026-10-22), with a status note.
- **honey-factory:** the [implementation roadmap](../packages/honey-factory/docs/roadmap.md)
  (milestones M0–M14) and one findings note per milestone:
  [M0](../packages/honey-factory/docs/m0-rendering-feasibility.md),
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
- **fly-vision:** the [v0 brief](../packages/fly-vision/docs/fly-vision-agent-brief.md) and its
  [plans](../packages/fly-vision/docs/plans/).
- **Implementation plans and specs (`superpowers/`),** written before implementing a milestone
  or slice. All are historical: each has been implemented or replaced, as its banner says.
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
