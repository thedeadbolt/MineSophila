# C4 architecture views

Static exports of the architecture maps in the final presentation, drawn with
[C4](https://c4model.com/) notation: typed elements (`[Container: …]`, `[Component: …]`),
labelled relationships and dashed ownership boundaries. [`docs/explanation/architecture.md`](../architecture.md)
embeds them.

| File | View | Shows |
|---|---|---|
| [`system.svg`](system.svg) | Container | The running system: Minecraft with honey-factory, the Python agent (fly eye, perception models, navigation policy), the inspector and the recorded artifacts |
| [`packages.svg`](packages.svg) | Packages | The four packages and their declared dependencies |
| [`world.svg`](world.svg) | Component | honey-factory: recipes, scene generation, runtime, capture and dataset writing |
| [`see.svg`](see.svg) | Module | fly-vision: projection, lattice, spectral model, the `FlyEye` facade and its output |
| [`process.svg`](process.svg) | Module | fly-brain's connectome model: from the MaleCNS graph to a compiled JAX brain |
| [`act.svg`](act.svg) | Module | fly-brain's navigation: the `Policy` contract, `ModularPolicy` (perception + controller) and `EndToEndPolicy` |
| [`inspect.svg`](inspect.svg) | Component | The inspector server and UI, and the evaluation CLI |

Every class named in the views exists in the code (checked 2026-11-30).

## How they are made

The maps are defined once, in
[`docs/presentation/deck/components/architecture-data.ts`](../../presentation/deck/components/architecture-data.ts),
and drawn in the deck by `ArchitectureGraph.vue`. [`render.mts`](render.mts) draws the same data
the same way without Vue, so the slides and these files cannot drift apart unless the data
changes. After a change to the data, regenerate from the repository root (Node 22.6 or later):

```sh
node --experimental-strip-types docs/explanation/c4/render.mts
```
