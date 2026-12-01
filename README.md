# MineSophila

**Can a fruit fly's own visual system be the eyes of an agent?**

We put a model of the fly's compound eye into Minecraft and asked the fly's real visual
circuit to find honey blocks. The circuit is wired exactly as in the male fruit-fly connectome
(MaleCNS v1.0). We compare it with ordinary convolutional networks (CNNs), which get the same
input, labels, data and evaluation.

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

1. **honey-factory** (Java, Fabric mod) builds the world.
   - Scenes of five levels, from an empty platform to natural terrain with clutter, look-alike
     blocks and hidden honey.
   - It captures 310° panoramas with a mask of the visible honey, and records motion clips
     driven by a teacher.
   - An external program can drive the player one tick at a time.
2. **fly-vision** (Python) is the eye.
   - It samples each panorama through 1,726 ommatidia and outputs photoreceptor signals.
   - It learns nothing: it is a fixed sensor.
3. **fly-brain** (Python, JAX) is the brain.
   - **Perception** says whether honey is in view, and where. It is either a CNN or the
     connectome's visual circuit. The connectome's wiring is fixed; only one strength per pair
     of cell types is trained.
   - **A rule-based navigator** turns that into movement. Both perception models share it, so
     any difference in reaching the honey comes from perception ([ADR 0038](docs/adr/0038-modular-navigation.md)).
4. **honey-factory-tools** (Python) works outside the game.
   - It validates datasets, runs generation on several game instances and talks to the game's
     control protocol.
   - It includes the **viewer**: one page that follows a clip through the scene, the fly's eye
     and the brain.

## Results at a glance

On held-out data. Levels get harder from 1 (open platform) to 4 (rooms and ruins). Full
tables, metric definitions and sources:
[reading the results](docs/reports/2026-11-30-reading-the-results.md).

**Seeing the honey (offline):** detection / false alarms.

| Model | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|
| CNN on the fly-eye image | 99% / 0.2% | 78% / 33% | 69% / 26% | 69% / 31% |
| CNN on the RGB image | 100% / 0.0% | 87% / 28% | 71% / 13% | 82% / 27% |
| Connectome visual system | 65% / 19% | 91% / 62% | 47% / 48% | 62% / 39% |

**Reaching the honey (live, in the game):** share of episodes.

| Policy | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|
| Perfect perception (the ceiling) | 100% | 100% | 88% | 72% |
| Fly-eye CNN + rules | 100% | 59% | 57% | 56% |
| Connectome + rules | 63% | 44% | 25% | 30% |
| No honey information (the floor) | 23% | 7% | 5% | 9% |

In short: the fly's eye carries enough to find the honey, since a CNN on the same signals does
well. The connectome's visual circuit learns some of it, but leans on the floor's brightness.

## Where to start reading

| Question | Document |
|---|---|
| What the fly's eye receives, hands on (no game needed) | [Tutorial: see a scene through the fly's eye](docs/tutorials/first-fly-eye-frame.md) |
| How the packages fit together | [Architecture](docs/architecture.md), with [C4 views](docs/diagrams/c4/README.md) |
| Every final number and where it came from | [Endgame results record](docs/reports/2026-11-29-endgame-results.md) |
| The final plan and its gates | [Endgame issue tree](docs/issues/endgame/README.md) |
| Why each choice was made | [Decision log](docs/science/fly-brain-decision-log.md) and the [ADRs](docs/adr/README.md) |
| Every command of the three tools | [Command reference](docs/reference/commands.md) |
| Everything else | [Documentation index](docs/README.md) |

## Packages

| Package | Language | What it does |
|---|---|---|
| [`honey-factory`](packages/honey-factory) | Java 25 (Fabric mod) | Minecraft scenes (levels 1–5), panoramic capture, motion clips, a lock-step control server |
| [`fly-vision`](packages/fly-vision) | Python | The compound eye: panorama and honey mask in, photoreceptor signals and labels out |
| [`fly-brain`](packages/fly-brain) | Python (JAX) | The connectome model, CNN baselines, perception + navigation, live runs, evaluation |
| [`honey-factory-tools`](packages/honey-factory-tools) | Python | Dataset checks, the viewer, multi-instance generation, the control-protocol client |

`fly-vision` was written by a collaborator. See the [package overview](packages/README.md).

## Quick start

You need Python 3.13+, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/),
[pre-commit](https://pre-commit.com/) and Java 17+ (Gradle then downloads Java 25 for the mod).

```sh
uv tool install rust-just              # or run each recipe as: uvx --from rust-just just <recipe>
uv tool install pre-commit
just setup                             # install the workspace, git hooks and commit template
just check                             # lint, types, every Python suite, mod build + JUnit
just test fly-brain                    # one package, in a fresh environment
```

- `just` on its own lists every recipe; the [test guide](tests/README.md) lists the suites.
- The tests need neither Minecraft nor the connectome. Tests that need a running game are
  marked `minecraft` and skipped by default.

### Where the data lives

Data is kept out of git: datasets, caches, trained runs and the connectome itself.

- They live under one data folder that you choose
  ([ADR 0025](docs/adr/0025-local-dataset-and-artifact-storage.md)).
- On the machine this was built on, that folder is `/mnt/fastvault/minesophila/`. You will see
  that path in configs and reports.
- The connectome files and their checksums are listed in the
  [MaleCNS inspection note](docs/science/male-cns-v1-inspection.md).

## Repository layout

```
packages/
├── honey-factory/        # Gradle project (Fabric mod), not a uv member
├── fly-vision/           # uv workspace member
├── fly-brain/            # uv workspace member; configs/ holds every experiment config
└── honey-factory-tools/  # uv workspace member; includes the viewer
schemas/honey-factory/    # the dataset contract (JSON Schema)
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
[Conventional Commits](https://www.conventionalcommits.org/); release-please updates package
versions and changelogs.

## License

[MIT](LICENSE)
