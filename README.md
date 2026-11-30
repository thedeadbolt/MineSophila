# MineSophila

MineSophila asks whether a fruit fly's own visual system can serve as the eyes of a navigating
agent. A model of the *Drosophila melanogaster* compound eye looks at Minecraft scenes, and the
fly's visual circuit, wired as in the male central nervous system connectome (MaleCNS v1.0),
has to find honey blocks in them. It is compared, on the same input, labels, data and
evaluation, with conventional convolutional networks (CNNs).

## The pipeline

```
 Minecraft 26.3 ──▶ honey-factory ──▶ labelled scenes and motion clips (RGB panorama + honey mask)
  (Fabric mod)          │                  │
                        │ control          ▼
                        │ protocol    fly-vision: compound eye, 1,726 ommatidia,
                        │ (live)      R1–6 / R7 / R8 photoreceptor signals
                        │                  │
                        │                  ▼
                        │             fly-brain: perception ─────────────▶ rule navigator
                        │               · CNN on the fly-eye image          (same for both)
                        │               · connectome visual system               │
                        │                 (photoreceptors → lamina → medulla     │
                        │                  → columns → visual projection         │
                        │                  neurons → honey readout)              │
                        ◀──────────────── walk / turn / look commands ◀──────────┘
```

1. **honey-factory** (Java, Fabric mod) builds scenes of five difficulty levels, from an open
   platform to natural terrain with clutter, look-alike blocks and partial hiding. It captures
   310° panoramas with masks of the visible honey, records motion clips driven by a teacher, and
   exposes a lock-step control loop so an external program can drive the player one tick at a
   time.
2. **fly-vision** (Python) samples each panorama through a fixed lattice of ommatidia and turns
   it into photoreceptor signals. It has no learned parameters: it is the sensor.
3. **fly-brain** (Python, JAX) learns from those signals. Perception reports whether honey is
   in view, its bearing and distance; a rule-based navigator turns that into movement. The
   perception is either a CNN or the connectome's visual circuit, with the connectome's wiring
   fixed and only per-cell-type-pair strengths trained. The navigator is shared, so a
   difference in reaching the honey comes from perception (ADR 0038).
4. **honey-factory-tools** (Python) validates and inspects datasets outside Minecraft,
   orchestrates generation on several game instances and is the Python client of the control
   protocol.

## Where to start reading

| Question | Document |
|---|---|
| What the fly's eye receives, hands on (no game needed) | [Tutorial: see a scene through the fly's eye](docs/tutorials/first-fly-eye-frame.md) |
| How the packages fit together, and which modules do what | [Architecture](docs/architecture.md), with [C4 views](docs/diagrams/c4/README.md) |
| The final plan, its gates and their status | [Endgame issue tree](docs/issues/endgame/README.md) |
| Every final number and where it came from | [Endgame results record](docs/reports/2026-11-29-endgame-results.md) |
| Why each choice was made | [Decision log](docs/science/fly-brain-decision-log.md) and the [ADRs](docs/adr/README.md) |
| Every command of the three tools | [Command reference](docs/reference/commands.md) |
| Everything else, sorted into tutorials, how-to guides, reference, explanation and records | [Documentation index](docs/README.md) |

## Packages

| Package | Language | What it does |
|---|---|---|
| [`honey-factory`](packages/honey-factory) | Java 25 (Fabric mod) | Labelled Minecraft scenes (levels 1–5), panoramic capture, motion clips, lock-step control server |
| [`fly-vision`](packages/fly-vision) | Python | Virtual compound eye: panorama and honey mask to per-ommatidium R1_6/R7/R8 signals and labels |
| [`fly-brain`](packages/fly-brain) | Python (JAX) | MaleCNS connectome loading and simulation, CNN baselines, modular perception + navigation, live runs, evaluation |
| [`honey-factory-tools`](packages/honey-factory-tools) | Python | Dataset validation and inspection, multi-instance generation, control-protocol client |

`fly-vision` was written by a collaborator. See the [package overview](packages/README.md).

## Quick start

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/),
[pre-commit](https://pre-commit.com/) and Java 17+ to start the Gradle wrapper. Gradle downloads
Java 25 to build the mod.

```sh
uv tool install rust-just              # or run each recipe as: uvx --from rust-just just <recipe>
uv tool install pre-commit
just setup                             # install workspace, git hooks, commit template
just check                             # lint, typecheck, every Python suite, mod build + JUnit
just test fly-brain                    # one Python package, in a fresh environment
```

Run `just` to list every recipe. The [test guide](tests/README.md) lists the suites. The tests
need neither a running game nor the connectome: tests that need Minecraft are marked
`minecraft` and deselected by default.

**Data is not in git.** Datasets, caches, trained runs and the MaleCNS v1.0 release live under a
configurable root outside the repository
([ADR 0025](docs/adr/0025-local-dataset-and-artifact-storage.md)); on the author's machine that
is `/mnt/fastvault/minesophila/`, which is why configs and reports name it. The connectome files
and their checksums are listed in the [MaleCNS inspection note](docs/science/male-cns-v1-inspection.md).

## Repository layout

```
packages/
├── honey-factory/        # Gradle project (Fabric mod), not a uv member
├── fly-vision/           # uv workspace member
├── fly-brain/            # uv workspace member; configs/ holds every experiment config
└── honey-factory-tools/  # uv workspace member
schemas/honey-factory/    # language-neutral dataset contract (JSON Schema)
tests/
├── <package>/            # one suite per package (Java under honey-factory/java/)
├── integration/          # workspace checks and shared contract fixtures
└── e2e/                  # reserved for full product runs
docs/
├── README.md             # documentation index
├── architecture.md
├── adr/                  # architecture decision records
├── issues/               # issue trees, the endgame last
├── reports/              # dated run reports and results
├── science/              # biology notes, result notes, the decision log
├── presentation/         # the final presentation
├── audit/                # repository audits
└── superpowers/          # implementation plans and specs (historical)
```

## Contributing

See the [contributing guide](docs/contributing.md). Commits and PR titles follow
[Conventional Commits](https://www.conventionalcommits.org/). release-please updates
package versions and changelogs.

## License

[MIT](LICENSE)
