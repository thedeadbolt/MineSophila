# How-to guides

Steps for one task each, for a reader who already knows what the project does. Most guides
live next to the code they operate. This page lists them all.

## Develop

| Task | Guide |
|---|---|
| Set up the repository, test, commit and release | [Contributing](../../CONTRIBUTING.md) |
| Run the tests of one package, the integration tests or the end-to-end tests | [Test guide](../../tests/README.md) |
| Record a design decision | [ADR template](../adr/template.md) and the [ADR index](../adr/README.md) |
| Regenerate the C4 diagrams after changing the architecture data | [C4 views: how they are made](../explanation/c4/README.md#how-they-are-made) |

## Data

| Task | Guide |
|---|---|
| Generate, validate, inspect or replay a dataset | [Operating honey-factory](../../packages/honey-factory/docs/operating.md), sections 3–7 |
| Review a dataset in the browser inspector | [honey-factory-tools: inspecting and reviewing](../../packages/honey-factory-tools/README.md#inspecting-and-reviewing) |
| Drive the player from Python through the control server | [Operating honey-factory, section 8](../../packages/honey-factory/docs/operating.md#8-drive-the-player-from-python) |
| Convert an image, a panorama or a phone photo into fly-eye signals | [fly-vision README](../../packages/fly-vision/README.md#usage) |

## Experiments

| Task | Guide |
|---|---|
| Rerun a fly-brain experiment from its config | [Config map](../../packages/fly-brain/configs/README.md), then the run's command in the [results record](../records/reports/2026-11-29-endgame-results.md) |
| Run the final experiment's steps (caches, training, gate, live runs) | [fly-brain: main commands of the final experiment](../../packages/fly-brain/README.md#main-commands-of-the-final-experiment) |
