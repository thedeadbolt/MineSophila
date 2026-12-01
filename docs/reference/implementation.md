# Algorithms and implementation credits

MineSophila uses Minecraft and Fabric for the world and renderer. The project team wrote
the Java mod and the Python learning, navigation and evaluation code. A collaborator wrote
[`fly-vision`](../../packages/fly-vision/README.md), the compound-eye package. MaleCNS v1.0
supplies the neurons, cell types and synapse counts for the connectome model. See its
[release and licence details](malecns-v1-data.md).

| Method | Role in the project | Source |
|---|---|---|
| Procedural scene generation | Builds open platforms, cluttered scenes, partly occluded targets, rooms and ruins, and natural terrain. The final comparison covers the first four levels. | [Scene recipes](../../packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/scene/) and [world placement](../../packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/world/) |
| Panoramic projection | Resamples six cube faces into a 310° × 160° panorama using a precomputed lookup table. | [PanoramaSampling.java](../../packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/capture/PanoramaSampling.java), [PanoramicProjection.java](../../packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/capture/PanoramicProjection.java) |
| Target masks | Uses Minecraft's GPU pipeline to render the visible honey with scene depth, and the full target in isolation. | [TargetMaskRenderer.java](../../packages/honey-factory/src/client/java/io/github/thedeadbolt/honeyfactory/client/capture/TargetMaskRenderer.java) |
| Training clip routes | Uses A* with an octile heuristic to plan approach routes for the scripted teacher. | [PathPlanner.java](../../packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/teacher/PathPlanner.java) |
| Compound-eye sampling | Converts pixels to viewing directions, pools light with Gaussian weights and computes three receptor responses for each of 1,726 facets. | [Projection](../../packages/fly-vision/src/fly_vision/projection.py), [sampling](../../packages/fly-vision/src/fly_vision/sampler.py), [spectral model](../../packages/fly-vision/src/fly_vision/spectral.py) |
| Eye image | Places receptor responses on a regular 2D grid for the CNN. | [eye_image.py](../../packages/fly-brain/src/fly_brain/datasets/eye_image.py) |
| Perception CNN | Predicts honey visibility, direction, distance and clearance. The team implemented the architecture, loss and Adam updates, using JAX's convolution and automatic differentiation. | [perception_cnn.py](../../packages/fly-brain/src/fly_brain/models/perception_cnn.py) |
| Spatial alignment of the eye and connectome | Fits the eye lattice to the connectome's column grid, then uses SciPy's assignment solver to pair each facet with one column. | [retinotopy.py](../../packages/fly-brain/src/fly_brain/connectome/retinotopy.py), [column_inputs.py](../../packages/fly-brain/src/fly_brain/connectome/column_inputs.py) |
| Connectome perception | Simulates recurrent activity from photoreceptors to visual projection neurons and learns strengths shared by connections between the same pair of cell types. | [Circuit compiler](../../packages/fly-brain/src/fly_brain/connectome/compiler.py), [neuron dynamics](../../packages/fly-brain/src/fly_brain/connectome/dynamics.py), [training and readout](../../packages/fly-brain/src/fly_brain/models/connectome_clips.py) |
| Baselines | Includes linear and multilayer models, coverage-map predictors, a CNN on RGB, and a CNN with a gated recurrent unit (GRU). | [Models](../../packages/fly-brain/src/fly_brain/models/) |
| Evaluation | Computes detection, false alarms and direction errors and applies the criteria set before the comparison. | [Scoring](../../packages/fly-brain/src/fly_brain/tasks/perception_score.py), [pass criteria](../../packages/fly-brain/src/fly_brain/tasks/perception_gate.py) |
| Saliency and Grad-CAM | Computes input sensitivity maps for the CNN and connectome model, and a Grad-CAM map from the CNN's final convolution. | [Saliency metrics and CNN maps](../../packages/fly-brain/src/fly_brain/tasks/saliency.py), [experiment command](../../packages/fly-brain/src/fly_brain/cli/saliency.py) |
| Rule-based navigation | Prioritises recovery, obstacle avoidance, approach, wall following, movement toward the last sighting and exploration. | [rules.py](../../packages/fly-brain/src/fly_brain/navigation/rules.py) |

NumPy provides arrays. SciPy also provides neighbour search and sparse matrices for the
eye sampler, eigenvalue estimates for circuit stability and curve fitting for analysis.
JAX compiles numerical code and runs recurrent updates with `lax.scan`. Pillow reads and
writes images, PyArrow reads the connectome tables, jsonschema checks dataset records, and
Matplotlib draws plots.

See the [code walkthrough](../explanation/code-walkthrough.md) for the order in which the
components run and the [results guide](../explanation/reading-the-results.md) for what the
evaluation measures.
