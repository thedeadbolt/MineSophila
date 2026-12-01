# Architecture Decision Records

Record design decisions and their reasons here. Copy
[`template.md`](template.md) to `NNNN-short-title.md` with the next number.
Preserve accepted decisions. To change one, write a new ADR that supersedes it.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-mixed-language-monorepo.md) | Mixed-language monorepo: uv workspace + Gradle | Accepted |
| [0002](0002-fabric-mod-loader.md) | Fabric for honey-factory | Accepted |
| [0003](0003-test-layout.md) | Isolated package tests + root integration/e2e tests | Superseded by 0004 |
| [0004](0004-centralized-tests.md) | Centralized tests by package | Accepted |
| [0005](0005-shared-depth-target-annotation.md) | Shared-depth target annotation for honey-factory masks | Accepted |
| [0006](0006-dataset-contract-and-algorithms.md) | honey-factory dataset contract and deterministic algorithms | Accepted |
| [0007](0007-dataset-world-and-environment-coordinator.md) | Dataset world ownership, arena reset and environment coordinator | Accepted |
| [0008](0008-capture-service-and-level1-generation.md) | Capture service, level-1 generation and dataset commit | Accepted |
| [0009](0009-dataset-runner-and-levels-2-3.md) | Dataset runner, levels 2–3 and the outside validator | Accepted |
| [0010](0010-panoramic-capture.md) | 310-degree panoramic capture | Accepted |
| [0011](0011-scene-recipes.md) | Scene recipes instead of per-level generators | Accepted |
| [0012](0012-natural-source-patches.md) | Natural source patches for level 5 | Accepted |
| [0013](0013-dataset-throughput.md) | Dataset throughput: batched viewpoints, parallel writes and patch preparation | Accepted |
| [0014](0014-movement-actions.md) | Movement actions through the player's own input and auto-jump | Accepted |
| [0015](0015-inspector-and-replay.md) | Local inspector, sidecar reviews and in-game replay | Accepted |
| [0016](0016-image-uniform-viewpoint-aim.md) | Image-uniform viewpoint aim | Accepted |
| [0017](0017-minimum-visible-target-pixels.md) | Minimum visible target pixels | Accepted |
| [0018](0018-lock-step-motor-control.md) | Lock-step motor control | Accepted |
| [0019](0019-fly-vision-v0-eye-model.md) | fly-vision v0 eye model | Accepted |
| [0020](0020-image-placement.md) | Image placement in the fly's visual field | Accepted |
| [0021](0021-spectral-remap.md) | Spectral remap of the fly's pigments into the visible | Accepted |
| [0022](0022-fast-parallel-generation.md) | Fast and parallel generation | Accepted |
| [0023](0023-motion-clips-and-teacher.md) | Motion clips and the first teacher | Accepted |
| [0024](0024-fly-brain-package-and-experiment-boundaries.md) | fly-brain package and experiment boundaries | Accepted |
| [0025](0025-local-dataset-and-artifact-storage.md) | Local dataset and large-artifact storage | Accepted |
| [0026](0026-jax-first-learning-backend.md) | JAX as the first learning backend | Accepted |
| [0027](0027-signed-resting-potential-connectome-dynamics.md) | Signed, resting-potential connectome dynamics | Accepted |
| [0028](0028-thresholded-release-and-fitted-compass-integrator.md) | Thresholded release per cell type and a fitted compass integrator | Superseded by 0038 |
| [0030](0030-fan-shaped-body-goal-memory.md) | Fan-shaped-body goal memory with a learned egocentric vector input | Superseded by 0038 |
| [0031](0031-whole-connectome-weights-and-two-ended-headings.md) | Whole-connectome input fractions and two-ended heading angles | Superseded by 0038 |
| [0032](0032-synaptic-goal-store-in-the-fan-shaped-body.md) | A synaptic goal store in the fan-shaped body | Superseded by 0038 |
| [0033](0033-student-driven-clips.md) | Student-driven clips from the dataset generator | Accepted |
| [0034](0034-pathfinding-collision-pathway-and-reactive-teacher.md) | Pathfinding through the collision pathway and a reactive teacher | Accepted; layers 2–3 superseded by 0038 |
| [0035](0035-search-labels-in-level-1-imitation.md) | Search labels in level-1 imitation | Accepted |
| [0036](0036-optic-lobe-columns.md) | Simulate the optic-lobe columns that feed the visual projection neurons | Accepted |
| [0037](0037-neuron-dynamics.md) | Neuron dynamics that carry the signal | Accepted |
| [0038](0038-modular-navigation.md) | Modular navigation: swappable perception and controller | Accepted |
| [0039](0039-eye-on-the-full-column-grid.md) | The eye on the connectome's full column grid | Accepted |
| [0040](0040-standard-perception-metrics.md) | One standard set of perception metrics | Accepted |

**Numbering notes.**
- **0029** (viewer workspaces for the eye and the brain) is accepted on the visualizer branch
  (PR #31) and is not on this branch yet; ADR 0033 refers to it.
- **0041** is reserved for the final evaluation (endgame [E7](../issues/endgame/E7.md)).
- ADRs 0028 and 0030–0034 were implemented while still marked Proposed. Their statuses were
  set on 2026-11-30: the central-complex work (0028, 0030–0032) and 0034's circuit layers are
  superseded by 0038, which steers with a rule navigator instead.
