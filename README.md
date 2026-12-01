# MineSophila

Can a model of a fruit fly's visual system guide a player to a honey block in Minecraft?
In this Computer Vision course project, we built a benchmark to find out. A simulated
compound eye samples each game panorama. We then compare two ways to interpret those
signals: a convolutional neural network (CNN) and a network based on the fruit fly's
connectome, a map of connections between neurons.

**On the open platform, the CNN and the connectome model reach the honey in 60 of 60 and
38 of 60 test episodes, respectively.** Both use signals from the same simulated eye and
share the same movement rules. The result shows that the eye signals are sufficient for this
task. The connectome model also helps the player find honey compared with searching without
a honey signal, which succeeds in 14 of 60 episodes.

[Slides (PDF)](docs/presentation/minesophila-presentation.pdf) ·
[Course report (PDF)](docs/presentation/report/minesophila-report.pdf) ·
[Run the slides](docs/presentation/README.md) ·
[Results and limitations](docs/explanation/reading-the-results.md) ·
[Try the simulated eye](docs/tutorials/first-fly-eye-frame.md)

## From a Minecraft scene to a movement

![Wide Minecraft panorama of a rooms-and-ruins test scene](docs/presentation/deck/public/assets/level4-premise-s000015-c00-f000.png)

*In this rooms-and-ruins scene, a small orange honey block sits just left of centre. The mod
uses a separate depth-tested mask to mark the pixels where the honey is visible.*

![Compound-eye view of the same scene as two arrays of coloured facets](docs/presentation/deck/public/assets/fly-view-s000015-linear-rgb.png)

*The same frame after compound-eye sampling. Each dot is a facet, or ommatidium, which pools
light around one direction and contributes three simulated receptor responses. The colours
visualise those responses.*

1. **Record scenes.** The Minecraft mod builds seeded environments and records movement clips.
   It uses the game's renderer to capture the panorama and label visible honey.
2. **Estimate where the honey is.** We train the CNN and the connectome-based model to predict
   whether honey is in view and in which direction. An additional CNN trained on downsampled
   RGB panoramas gives us a reference for changing the input while keeping the CNN architecture.
3. **Test in the game.** We connect each trained honey detector to the same rule-based navigator.
   It turns, approaches and avoids obstacles while the game advances one tick at a time.

## What the experiments show

On held-out open-platform frames, the CNN detects **98.9%** of honey sightings from the
simulated eye, with **0.2%** false alarms. The connectome-based model detects **64.8%**, with
**18.9%** false alarms. In the more complex scenes, even the fly-eye CNN raises false alarms
on roughly one quarter to one third of frames without a qualifying sighting. Grouping the
live results by floor appearance suggests the connectome model relies partly on floor brightness.

The visual circuit uses wiring from the MaleCNS v1.0 reconstruction, with modelled
photoreceptors filling gaps in the reconstruction. It uses simplified neuron dynamics and
learned connection strengths. See the [complete comparison, scoring rules and limitations](docs/explanation/reading-the-results.md).

## What we implemented, and what we used

We built the Minecraft capture and labelling mod, the perception models and training code,
the navigation controller, and the evaluation and inspection tools. A collaborator wrote
the `fly-vision` compound-eye package. Minecraft and Fabric provide the game and rendering
environment, JAX provides automatic differentiation and numerical primitives, and MaleCNS
v1.0 provides the neuron and synapse data. The [implementation reference](docs/reference/implementation.md)
credits dependencies and links each major algorithm to its source.

## Quick start

You need Python 3.13+, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/),
[pre-commit](https://pre-commit.com/) and Java 17+ (Gradle then downloads Java 25 for the mod).

```sh
uv tool install rust-just              # or run each recipe as: uvx --from rust-just just <recipe>
uv tool install pre-commit
just setup                             # install the workspace, Git hooks and commit template
just check                             # lint, types, every Python suite, mod build + JUnit
just test fly-brain                    # one package, in a fresh environment
```

- `just` on its own lists every recipe; the [test guide](tests/README.md) lists the suites.
- The default Python tests use fixtures. Tests that need a running game are marked
  `minecraft` and skipped by default.

### Where the data lives

Data is kept out of git: datasets, caches, trained runs and the connectome itself.

- They live under one data folder that you choose
  ([ADR 0025](docs/adr/0025-local-dataset-and-artifact-storage.md)).
- On the machine this was built on, that folder is `/mnt/fastvault/minesophila/`. You will see
  that path in configs and reports.
- The connectome files and their checksums are listed in the
  [MaleCNS data reference](docs/reference/malecns-v1-data.md).

## Repository guide

- [Packages](packages/README.md) for the four components and their source directories.
- [Code walkthrough](docs/explanation/code-walkthrough.md) to trace a frame from capture to a prediction or a movement.
- [Documentation](docs/README.md) for experiments, references, guides and project records.
- [Contributing](CONTRIBUTING.md) for development setup, checks and conventions.

## License

[MIT](LICENSE)
