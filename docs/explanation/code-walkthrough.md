# Follow a frame through the code

Imagine a player turning toward a honey block. Its camera produces a panorama, the
simulated eye samples the panorama, and a model estimates the direction to the honey.
During a live episode the navigator uses that estimate to choose the next movement.
During training and offline evaluation the game supplies labels for the recorded frame.

## Record the view and its labels

The Java mod places blocks using a scene recipe and a seed. In an approach clip, a
scripted driver called the *teacher* moves toward the honey along a planned route.
Other drivers record searches, occlusions and passes by the target. For each recorded
tick, the client projects six camera views into a panorama and renders a separate
honey mask using the scene depth. The mask marks which pixels show the visible target.
See the [clip drivers](../../packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/clip/)
and [capture code](../../packages/honey-factory/src/client/java/io/github/thedeadbolt/honeyfactory/client/capture/).

The mod writes the frames and labels according to the
[dataset schema](../../schemas/honey-factory/). The Python tools' `validate` command
checks the records and images. The training code uses the clip reader to load the
per-tick labels with the images. See the [dataset tools](../../packages/honey-factory-tools/README.md)
and [clip reader](../../packages/honey-factory-tools/src/honey_factory_tools/clip_dataset.py).

## Sample the panorama through the fly's eye

`FlyEye` maps each pixel to a direction and pools nearby light for each facet of the
compound eye. It produces three simulated receptor responses per facet. The sampling
weights are fixed, so the transformation is the same when preparing training clips
and processing a new frame in the game. See [FlyEye](../../packages/fly-vision/src/fly_vision/eye.py)
and [the simulated eye tutorial](../tutorials/first-fly-eye-frame.md).

During training we cache these signals with `fly-brain prepare-receptor-clips`.
For the CNN, `fly-brain derive-eye-image` arranges the signals on a small regular grid.
The connectome model maps each facet to its corresponding group of neurons in the
optic lobe. See the [cache commands](../../packages/fly-brain/src/fly_brain/cli/clips.py),
[eye-image conversion](../../packages/fly-brain/src/fly_brain/datasets/eye_image.py)
and [spatial alignment](../../packages/fly-brain/src/fly_brain/connectome/retinotopy.py).

## Make and score a prediction

- **CNN.** Convolutions extract features from the eye image. Output layers estimate
  honey visibility, direction, distance and clearance to walls and drops. The RGB
  reference uses the same architecture with a downsampled panorama. The training
  command is `fly-brain train-perception`. See [perception_cnn.py](../../packages/fly-brain/src/fly_brain/models/perception_cnn.py).
- **Connectome model.** The loader reads the MaleCNS reconstruction and the circuit
  compiler turns the selected neurons and connections into a sparse network. Template
  photoreceptors fill gaps in the reconstructed input. The model updates neuron
  activity over the clip, then reads visual projection neurons to predict the honey.
  The main model learns a shared connection strength for each pair of cell types.
  The training command is `fly-brain train-connectome-clips`. See the
  [data loader](../../packages/fly-brain/src/fly_brain/connectome/male_cns.py),
  [input mapping](../../packages/fly-brain/src/fly_brain/connectome/column_inputs.py),
  [circuit compiler](../../packages/fly-brain/src/fly_brain/connectome/compiler.py),
  [neuron dynamics](../../packages/fly-brain/src/fly_brain/connectome/dynamics.py)
  and [training and readout](../../packages/fly-brain/src/fly_brain/models/connectome_clips.py).

A [run configuration](../../packages/fly-brain/configs/README.md) records the model and
training settings. On held-out frames, `fly-brain perception-gate` measures detection,
false alarms and direction and compares them with the predefined thresholds. See the
[scoring code](../../packages/fly-brain/src/fly_brain/tasks/perception_score.py),
[pass criteria](../../packages/fly-brain/src/fly_brain/tasks/perception_gate.py)
and [results guide](reading-the-results.md).

## Turn the prediction into a movement

`fly-brain run-live --policy …` loads a policy configuration that selects the
perception model and controller. Python opens a local connection to the Minecraft mod
and resets the scene. The controller checks for obstacles, approaches the honey if it
has a sighting, and can explore or return toward a previous sighting. The two main policies
share these rules and a CNN for obstacle clearance. They differ in the source of the honey
estimate. See the [live command](../../packages/fly-brain/src/fly_brain/cli/live.py),
[policy factory](../../packages/fly-brain/src/fly_brain/navigation/factory.py),
[perception adapters](../../packages/fly-brain/src/fly_brain/navigation/perception.py)
and [navigation rules](../../packages/fly-brain/src/fly_brain/navigation/rules.py).

The Python episode loop sends a movement command. The mod applies it, advances the
game by one tick, and returns a new frame and body readings. The evaluator uses the
game's ground truth to record success when the player is close enough to visible
honey. Ground truth also supplies the honey signal for the oracle policy. See the
[episode loop](../../packages/fly-brain/src/fly_brain/live/episode.py),
[game runtime](../../packages/honey-factory/src/client/java/io/github/thedeadbolt/honeyfactory/client/runtime/EnvironmentRuntime.java)
and [reach check](../../packages/fly-brain/src/fly_brain/live/reach.py).

## Inspect an episode

The browser viewer can show the original scene, the compound-eye signals and activity
in the model. Start with the [inspector guide](../../packages/honey-factory-tools/README.md#inspecting-and-reviewing).
For other entry points, see the [command reference](../reference/commands.md),
[architecture diagrams](c4/README.md) and [test guide](../../tests/README.md).
