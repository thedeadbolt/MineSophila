# Operating honey-factory: generate, validate, inspect, replay

This guide takes one dataset from configuration to a reviewed, reproducible result. It
assumes the repository is checked out and `just setup` has run. Commands in `text` blocks
are typed in the Minecraft chat; `sh` blocks run from the repository root. If `just` is
not installed, run the recipe's command from the [justfile](../../../justfile).

## 1. Build and start the client

```sh
just mod-build     # compile, run the JUnit tests and package the mod
just mod-client    # start a development Minecraft client with the mod
```

In the client, open *Options → Video Settings* and turn on *Improved Transparency*. The
target masks depend on it ([ADR 0005](../../../docs/adr/0005-shared-depth-target-annotation.md)),
and generation and replay refuse to start without it.

## 2. Create and claim a dataset world

Generation and replay only change worlds created for them. Create a new world with
**World Type: Honey Factory Dataset**, then claim it by typing its exact name:

```text
/honeyfactory world claim <world name>
/honeyfactory world status
```

Keep this world for level-5 datasets. Their terrain comes from its own Overworld, and
Minecraft decorates chunks differently in every new world, even with the same seed. So a
level-5 scene can only be replayed exactly in the world that generated it, or a copy of
it.

## 3. Generate

Write a configuration into the game directory (`packages/honey-factory/run/` for the
development client). Every setting and its default is listed in `ConfigResolver`;
`output.root` must be absolute.

```json
{
  "dataset": {"name": "honey-l3-pilot", "seed": 3, "difficulty": 3},
  "quotas": {"accepted_scenes": 100},
  "output": {"root": "/mnt/fastvault/minesophila/datasets", "free_space_reserve_bytes": 10737418240}
}
```

```text
/honeyfactory_dataset generate honey-l3-pilot.json
/honeyfactory_dataset status
/honeyfactory_dataset cancel          stop at the next safe point; the dataset is marked failed
```

The dataset is written to `<output root>/<dataset id>/`; the ID ends with the first 12
hex digits of the resolved configuration's hash. It is marked `complete` only when the
mod's own validation passes.

### Several game instances

One dataset can be generated on several game clients at once (M12-1, ADR 0022). From the
repository:

```sh
uv run --package honey-factory-tools honey-factory-tools generate \
  --instances 2 --root /mnt/fastvault/minesophila/datasets/<run> config.json
```

- Each instance generates a slice of the scene groups (scenes on a platform, source patches
  on natural terrain) in its own world, `<dataset name>-i<index>`, with its own game folder
  under `packages/honey-factory/build/run/instance-<index>/`.
- `<root>/jobs/` holds each instance's configuration, job file and log;
  `<root>/slices/` the slices; `<root>/worlds/` the worlds; `<root>/metrics/` the
  measurements.
- When every instance completes, the slices are merged into `<root>/<dataset id>/`, the
  dataset one run would write, and validated. The merged manifest's `worlds` lists each
  slice's world and scene slots. A level-5 scene replays only in its own world, copied under
  `worlds/`.
- If an instance fails, the command names its slice and stops. The finished slices stay
  for inspection, and nothing is merged.
- `merge-slices OUTPUT SLICE...` merges slices by hand. It links the images, so the slices
  stay as they are.
- Two or three instances fit the reference machine's 8 GB of VRAM. Each instance takes about
  20–30 s to start, so small datasets gain little.

### Motion clips

A configuration with a `clips` section generates motion clips instead of still samples
(M12-2, ADR 0023); the commands above are the same. For example,
`packages/honey-factory/configs/m12-2-pilot-level3.json`:

```json
{
  "dataset": {"name": "m12-2-pilot-l3", "seed": 2026103, "difficulty": 3},
  "quotas": {"accepted_scenes": 50, "scene_attempts_per_accepted_scene": 4},
  "clips": {"clips_per_scene": 4},
  "output": {"root": "/mnt/fastvault/minesophila/pilot/m12-2"}
}
```

- Clips capture the production panorama (2480 × 1280) by default, 3 frames per tick. Each
  clip's videos and frame records are under `clips/<split>/<shard>/<clip id>/`.
- `clips` settings, all optional: `frames_per_tick`, `clips_per_scene`, `ticks` per type,
  `mix`, `drift`, `teacher`, `motor`, and `codec` (`h264-lossless`, `ffv1`, or
  `{"name": "h264-lossy", "crf": 18}`).
- ffmpeg must be on the `PATH`; the run refuses to start without it.
- `drift.hazard_fraction` (default 0.3) is the share of drift episodes that push towards
  a nearby ledge or wall; the edge guard keeps the body from going over.
- `honey-factory-tools clip-report DATASET...` summarises clip datasets: reach by clip
  type and why the others missed, falls (`counts.clip_redraws`), realizability
  violations, ticks by driver and guarded ticks, search coverage, time per clip and disk
  use. Falls and teacher failures must be 0.
- To train a policy, use each tick's `tick_labels.teacher` command; `tick_labels.driver`
  says whether the executed command came from the teacher or a script.
- `honey-factory-tools inspect DATASET` plays clips: space plays and pauses, `,` and `.`
  step, `o` toggles the mask, `w` widens the player.
- `/honeyfactory_replay clip <clip id> <dataset>` replays a clip in the game and compares
  every frame.
- In Python, `honey_factory_tools.clips.iter_clips(dataset)` yields clips, and
  `clip.frames()` each frame's RGB image, mask and labels.

## 4. Validate outside the game

```sh
uv run honey-factory-tools validate-dataset /mnt/fastvault/minesophila/datasets/<dataset id>
```

This is an independent implementation of the contract. It checks the manifest and
indexes against the schemas, the cross-record rules and every image. Exit status 0 means
valid; every error is printed on its own line. For a clip dataset it also checks every
frame record, the teacher's realizability on every tick and every mask against its labels;
`--quick` decodes the masks of only one clip in twenty.

## 5. Inspect and review

```sh
uv run honey-factory-tools inspect /mnt/fastvault/minesophila/datasets/<dataset id> \
    --reviews /mnt/fastvault/minesophila/reviews --reviewer <your name>
```

A browser page opens on `127.0.0.1`; nothing leaves the machine. The page lets you:

- **Find** a scene or sample by typing its ID in the header (`s000123` or `s000123-v04`).
- **Filter** by split, target status, presence, visibility ratio, pixel count, distance,
  scene and viewpoint.
- **Order** samples by scene, or select them in `random` or `stratified` order with a seed and a count. The same settings
  always give the same samples. Stratified order takes absent, occluded, edge and seam,
  low-pixel, partial and full cases in turn.
- **View** RGB, mask and an overlay with adjustable opacity. Zoom uses nearest-neighbour
  scaling, so mask pixels are never blurred or shifted. *Box and centroid* draws the
  recorded mask statistics.
- **Browse the scene**: every viewpoint of the scene is shown in a grid, with
  previous/next buttons for samples and scenes.
- **Review**: choose pass, fail or uncertain, a reason and a note, and save the review for
  the sample or for its whole scene.

Samples whose files are missing, damaged or inconsistent show their errors instead of
images. A banner reports the background validation and any dataset-level errors.

Reviews are appended to `<review root>/<dataset id>/<manifest hash prefix>.jsonl`, never
inside the dataset. Summarize them with:

```sh
uv run honey-factory-tools reviews /mnt/fastvault/minesophila/datasets/<dataset id> \
    --reviews /mnt/fastvault/minesophila/reviews
```

`select` prints the same selections for scripts, such as an audit list:

```sh
uv run honey-factory-tools select --mode stratified --seed 2026 --count 200 --json <dataset directory>
```

## 6. Replay a scene in the game

Every sample page shows a command like this one. Copy it and type it in the game, in a
claimed dataset world (the generation world for level 5):

```text
/honeyfactory_replay load s000123-v04 /mnt/fastvault/minesophila/datasets/<dataset id>
/honeyfactory_replay viewpoint next          or previous, or a viewpoint index
/honeyfactory_replay capture                 compare this viewpoint with the stored images
/honeyfactory_replay verify                  compare every viewpoint of the scene
```

Loading rebuilds the scene from the recorded configuration and seeds and checks its
layout hash. It refuses a personal world, a level-5 scene in a world with another seed,
and any template, setting or algorithm version this build would resolve differently.
`verify` reports whether the replay is exact: the layout matches and every fresh mask
equals the stored mask. It also lists RGB differences and any render settings that
differ from the dataset's. Fresh images are written to `honey-factory-replay/` in the
game directory.

## 7. Acceptance runs

The specification's acceptance gates run from the repository as client game tests. They
write to `/mnt/fastvault/minesophila/acceptance/<label>/`, which must exist and be
writable; `-Dhoneyfactory.acceptanceRoot` changes the root. Nothing is overwritten.

```sh
just mod-build && just mod-gametest          # gate 1: every automated fixture
cd packages/honey-factory
./gradlew runClientGameTest -Dhoneyfactory.gametests=M9Matrix -Dhoneyfactory.acceptanceLabel=<label>
./gradlew runClientGameTest -Dhoneyfactory.gametests=M9Pilot -Dhoneyfactory.acceptanceLabel=<label>
```

- **The matrix** generates 10 scenes × 8 viewpoints for levels 1–5 in both modes, 800
  samples.
- **The pilot** generates one level-5 panorama dataset of 1,000 scenes and 8,000 samples.
- Each run writes its datasets, `metrics/<dataset>.json` (timings, percentiles, memory) and
  a copy of its dataset world under `worlds/`. Open that copy in the development client to
  replay level-5 scenes.
- Neither test runs in an ordinary `mod-gametest` run; each runs only when named.

Then audit 200 pilot samples. In the inspector, set **Mode** to *stratified*, enter the
seed and a count of 200, review every sample, and build the report:

```sh
uv run honey-factory-tools inspect <label>/pilot/<dataset id> --reviews <review root>
uv run honey-factory-tools acceptance-report --reviews <review root> --audit-seed <seed> \
    --output <label>/report <acceptance root>/<label>
```

The report:

- validates every dataset again;
- lists quotas, splits, hashes, PNG sizes, disk use, durations, percentiles, rejections
  and peak memory;
- checks that the audit selection covers every split, status, ratio range, low pixel
  counts, seams and several source patches.

It exits 0 only when every dataset is complete and valid and every audited sample passed.

## 8. Drive the player from Python

The control server lets an external program drive the player one frozen tick at a time,
as the fly brain later will. In a claimed dataset world:

```text
/honeyfactory_control start              student view: frame and body senses only
/honeyfactory_control start privileged   also masks, the true state and teacher commands
/honeyfactory_control status
/honeyfactory_control stop
```

The server listens on 127.0.0.1. It writes its port and a fresh token to
`honey-factory-control.json` in the game directory and accepts one connection at a time.
Then, from the repository:

```sh
uv run honey-factory-tools control-demo --connection packages/honey-factory/run/honey-factory-control.json \
    --steps 1000 --seed 11 --log /tmp/run.jsonl
```

The demo resets a level-1 scene and drives a reproducible mix of turns, walks, looks and
jumps. It logs each step's command, frame and mask hashes and senses. For your own
programs:

```python
from honey_factory_tools.control import Command, ControlClient

with ControlClient.connect(path) as client:
    observation = client.reset({"preset": "level1"}, seed=11, capture={"mode": "PERSPECTIVE_90", "width": 128, "height": 128})
    observation = client.step(Command(forward=1.0, turn_rate=3.0))
```

The world stays frozen while the program thinks. A paused game refuses steps, so turn off
*Options → Controls → Pause on Lost Focus* when the program runs in another window. While
the server holds the player, the mouse does not turn it. Leaving the world stops the server
and deletes its connection file. The protocol, for other languages, is
[control-protocol.md](control-protocol.md).

### Hands-off sessions

The `LiveControl` client game test sets up a session with no one at the keyboard:
- it creates and claims a dataset world;
- it pins the capture settings the datasets were rendered with;
- it turns off pause-on-lost-focus and starts the control server.

It then keeps the game running until a program writes `honey-factory-control.stop` into the game
directory, or until `honeyfactory.liveMinutes` (default 240) pass.

```sh
./gradlew runClientGameTest -Dhoneyfactory.gametests=LiveControl \
    -Dhoneyfactory.runDir=build/run/liveControl [-Dhoneyfactory.liveControl=student]
```

`fly-brain run-live --launch` runs this command, waits for the connection file, drives its
episodes and stops the game.

## 9. Clean up

`/honeyfactory world release` restores the game rules, time, weather and player state
that scenes changed. The arena stays claimed for the next run.
