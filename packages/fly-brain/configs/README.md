# fly-brain configs

Every experiment is run from a versioned JSON config; the config is copied into the run's
checkpoint manifest and report, so a result can always be traced to the settings that made it.
A config is never edited after it has produced a reported result: a change gets a new version
suffix (`-v2`, `-v3`). Old versions are kept as the provenance of earlier results.

`tests/fly-brain/test_action_inputs.py` and `test_cli_inputs.py` parse every `*.json` here, and
`test_navigation_factory.py` builds every policy in `policies/`.

## Families

| Files | Command | Stage | Documented in |
|---|---|---|---|
| `policies/*.json` | `run-live --policy` | Endgame live runs (ADR 0038): a perception (CNN, connectome, oracle or composite) and a controller (rule navigator), or an end-to-end run. `*-final.json` are the frozen endgame policies. | [Endgame](../../../docs/records/issues/endgame/README.md), [ADR 0038](../../../docs/adr/0038-modular-navigation.md) |
| `connectome-perception-visual-v1` | `train-connectome-clips` | Endgame: the connectome's visual system as perception (photoreceptors to VPNs) | [Endgame E3](../../../docs/records/issues/endgame/E3.md) |
| `perception-cnn-*` | `train-perception` | Navigation A and endgame E2: the fly-eye CNN perception; `-curve-v1` is the learning curve | [Navigation A](../../../docs/records/issues/navigation/A.md), [Endgame E2](../../../docs/records/issues/endgame/E2.md) |
| `connectome-clips-staged-vision-*` | `train-connectome-clips` | Vision-to-steering issue 4: staged vision | [Issue 4](../../../docs/records/issues/fly-brain-vision-steering/04.md) |
| `connectome-clips-central-complex-actions-fb-threshold-*-v2`, `connectome-clips-check-b-*-v2` | `train-connectome-clips` | 2026-11-26: the end-to-end fb-threshold model and its arms | [Approach issues](../../../docs/records/issues/fly-brain-approach/README.md), decision log |
| `cnn-gru-actions-*`, `recurrent-actions-*` | `train-cnn-gru-actions`, `train-recurrent-actions` | End-to-end action imitation baselines | [Fly-brain audit](../../../docs/records/issues/fly-brain-audit/README.md) |
| `compass-integrator-fit-v1`, `goal-memory-fit-v1` | `fit-compass-integrator`, `fit-goal-memory` | Central-complex memory (ADRs 0028, 0030) | [Clip memory results](../../../docs/records/results/connectome-clip-memory-results.md) |
| `recurrent-localization-*` | `train-recurrent` | Temporal localisation, with and without the Kenyon-cell pathway | [Temporal learning](../../../docs/records/results/temporal-learning-results.md), [pathway ladder](../../../docs/records/results/pathway-information-ladder.md) |
| `connectome-localization-*` | `train-connectome` | First connectome model and its ablation arms | [First model](../../../docs/records/results/first-connectome-model.md), [ablations](../../../docs/records/results/connectome-ablation-results.md) |
| `spatial-coverage-*`, `image-cnn-*`, `image-mlp-*`, `spatial-eye-check-*`, `heatmap-*` | `train-spatial`, `train-image-cnn`, `train-image-mlp`, `eye-check`, `train-heatmap` | Static localisation baselines | [Per-level comparison](../../../docs/records/results/per-level-static-input-comparison.md), [overnight report](../../../docs/records/reports/2026-11-26-overnight.md) |
| `still-label-audit-v1` | `audit-stills` | Label audit of a still dataset and its cache | [Package README](../README.md) |
| `hybrid-level*`, `reactive-level3-*`, `student-level*` | `honey-factory-tools generate` (honey-factory dataset configs) | The clip datasets the models were trained on: hybrid teacher, reactive teacher, student-driven (ADR 0033) | [Operator guide](../../honey-factory/docs/operating.md), [ADR 0034](../../../docs/adr/0034-pathfinding-collision-pathway-and-reactive-teacher.md) |

## Paths

Run folders and dataset roots in these files are absolute paths on the author's data drive
(`/mnt/fastvault/minesophila/`, ADR 0025). To rerun elsewhere, copy the config and change the
paths; the commands accept their inputs as arguments.
