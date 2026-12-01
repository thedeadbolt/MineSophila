# Packages

Build and release each package with its own configuration and version.

| Package | Toolchain | Purpose | Current state |
|---|---|---|---|
| [fly-brain](fly-brain/) | Python / uv / JAX | Find honey from fly-vision signals with connectome-constrained and conventional models | MaleCNS loading and simulation, CNN and connectome perception, rule navigator (ADR 0038), live runs, standard perception metrics (ADR 0040) |
| [fly-vision](fly-vision/) | Python / uv | Model fruit-fly vision from images and scene metadata | v0 virtual eye: image and honey mask to per-ommatidium R1_6/R7/R8 activations and labels (`fly-vision convert`) |
| [honey-factory](honey-factory/) | Java / Gradle / Fabric | Generate and capture labelled Minecraft scenes | Milestones M0–M9, M11 and M12-1 passed, M12-2 motion clips in use: levels 1–5, panoramic capture, movement, replay, lock-step control server, teacher-driven clips |
| [honey-factory-tools](honey-factory-tools/) | Python / uv | Validate and inspect datasets outside Minecraft | Schema and dataset validation, independent contract algorithms, browser inspector, multi-instance generation, control-protocol client |

The root `pyproject.toml` and `uv.lock` manage the Python workspace. The mod uses its own
Gradle wrapper and build files under `honey-factory/`.

## Development

Run these commands from the repository root:

```sh
just test fly-brain
just test fly-vision   # Python package tests
just test honey-factory-tools
just mod-test         # Java package tests
just mod-build        # build and test the mod
just check            # Python checks and tests, then the mod build
```

Put production code inside each package and tests in [`tests/<package>/`](../tests/).
Follow the [test guide](../tests/README.md) for configuration and fixture scope.

See the [architecture](../docs/explanation/architecture.md) for how the packages fit together. See the [contributing guide](../CONTRIBUTING.md)
for the development workflow.
