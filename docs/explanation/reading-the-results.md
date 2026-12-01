# What the fly-eye experiments show

A convolutional neural network (CNN) can find honey from the simulated fly eye on an open
Minecraft platform. With the same receptor signals, the model based on the fruit fly's
connectome detects fewer sightings and reaches the target less often. Clutter and
look-alike blocks make the task harder for both models.

The [experiment record](../records/reports/2026-11-29-endgame-results.md) lists the runs,
configurations and evidence behind these comparisons.

## How well did the models see the honey?

The models get a score for each held-out video frame. The game labels honey as **in view**
when it is visible and appears at least 2.5° across. The models predict visibility and
direction from the image or receptor signals. The game's pixel mask helps generate labels
and serves as a reference for analysis. Training uses frame-level labels.

- **Detection** is the percentage of in-view frames where the model reports honey.
- **False alarms** are the percentage of other frames where the model reports honey.
- **Balanced accuracy** averages detection and the rate of correctly rejecting out-of-view
  frames. A classifier that guesses independently of the image averages 50%.

Each cell lists **detection / false-alarm rate**. The first two models use the same simulated
eye. The RGB reference uses the same CNN architecture as the fly-eye CNN and receives a
downsampled colour panorama. The CNN rows use a threshold of 0.5. The connectome row uses
thresholds selected on validation data. Each level has its own training runs and its own
train, validation and test splits. Splitting by scene keeps neighbouring frames from the
same clip together. The [learning-curve analysis](../records/reports/2026-11-29-endgame-results.md#e2-how-many-scenes-per-level-learning-curve)
checks how performance changes as the number of training scenes increases.

| Model | Level 1 · Open platform | Level 2 · Clutter | Level 3 · Partial occlusion | Level 4 · Rooms and ruins |
|---|---:|---:|---:|---:|
| Fly-eye CNN | 99% / 0.2% | 78% / 33% | 69% / 26% | 69% / 31% |
| Connectome model | 65% / 19% | 91% / 62% | 47% / 48% | 62% / 39% |
| RGB CNN | 100% / 0.0% | 87% / 28% | 71% / 13% | 82% / 27% |

The level-2 connectome result illustrates why both rates matter. The model detects 91% of
sightings and also reports honey on 62% of out-of-view frames. The 2.5° cutoff can count a
report of distant or partly hidden honey as a false alarm. In a separate check on frames
with zero visible honey, the CNNs still raised false alarms at similar rates on levels 2–4.
Look-alike blocks are a plausible source of these errors. The experiment compares whole
input representations, so differences between RGB and the fly eye may reflect both
colour and spatial sampling.

On level 1, the fly-eye CNN passed the criteria set before the comparison. The connectome
model met the horizontal direction criterion and missed the detection and false-alarm
criteria. See the [level-1 comparison](../records/reports/2026-11-29-endgame-results.md#e5-the-offline-gate-level-1-set-before-results)
and [scoring definitions](../adr/0040-standard-perception-metrics.md).

## How accurately did they point to the honey?

Direction error is the angle in 3D between the prediction and the true direction to the honey.
The table reports the median over every in-view frame, including missed detections. In many
approach clips the scripted player already faces the honey, so horizontal direction alone gives
a deceptively easy test. On level 1, always guessing straight ahead gives a median horizontal
error of 4.2°. Measuring elevation as well makes the comparison more informative.

| Level | Best single direction, ignoring the image | Connectome model | Fly-eye CNN | RGB CNN |
|---|---:|---:|---:|---:|
| 1 | 19.3° | 10.0° | 1.6° | 1.2° |
| 2 | 15.0° | 16.7° | 11.2° | 5.0° |
| 3 | 24.5° | 20.4° | 11.7° | 8.2° |
| 4 | 32.4° | 21.8° | 14.0° | 8.5° |

The connectome estimates direction better than the constant baseline on three levels.
Both CNNs improve on the baseline at every level. The
[direction analysis](../records/reports/2026-11-29-endgame-results.md#direction-in-3d-against-the-blind-baseline-the-headline-bearing-metric)
reports sample sizes and error relative to that baseline.

## Did the player reach the honey?

In the live test, the player's eye must come within 1.5 blocks of the visible target,
measured in 3D to the nearest point of the block. The two main policies share movement rules
and a CNN that estimates clearance to walls and drops. Their honey predictions come from
the fly-eye CNN or the connectome model. The same rules also run with perfect honey
information (the *oracle*) and with no honey information (the *blind* policy). A separate
end-to-end CNN with a gated recurrent unit (GRU) predicts movement directly.

| Policy | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---:|---:|---:|---:|
| Oracle + rules | 60/60 (100%) | 41/41 (100%) | 49/56 (88%) | 39/54 (72%) |
| Fly-eye CNN + rules | 60/60 (100%) | 24/41 (59%) | 32/56 (57%) | 30/54 (56%) |
| Connectome + rules | 38/60 (63%) | 18/41 (44%) | 14/56 (25%) | 16/54 (30%) |
| Blind + rules | 14/60 (23%) | 3/41 (7%) | 3/56 (5%) | 5/54 (9%) |
| End-to-end CNN + GRU | 57/60 (95%) | 18/41 (44%) | 19/56 (34%) | 33/54 (61%) |

The connectome's honey predictions improve on blind search at every level. The fly-eye CNN
with the same rules succeeds more often. The oracle also misses some targets on levels 3
and 4, so the movement rules and scene geometry limit success even with perfect honey
information. The table uses paired scenes on held-out seeds 1001–1003 and excludes scenes
that failed to initialise for every policy on the corresponding level. Walking out of the
arena counts as a miss. See the
[live run record](../records/reports/2026-11-29-endgame-results.md#navigation-all-levels-between-the-floor-and-the-ceiling-held-out-seeds-10011003).

## What might explain the errors?

Grouping live frames by floor appearance shows that the connectome's honey predictions
vary strongly with floor brightness. Within some groups it reports honey at similar rates
whether the target is visible or absent. On level 2, the CNN's live predictions also have
trouble distinguishing those cases on dark floors. This analysis suggests a brightness
shortcut. It measures an association across scenes and leaves open what would happen if
lighting alone were changed. See the
[floor analysis](../records/reports/2026-11-29-endgame-results.md#why-the-connectome-misses-floor-brightness-held-out-live-runs-pooled).

![Level-1 CNN sensitivity map with a concentrated response near the honey](../presentation/deck/public/assets/saliency/l1-frame-cnn.png)

![Connectome sensitivity map for the same example, with a more diffuse response across the lower visual field](../presentation/deck/public/assets/saliency/l1-frame-connectome.png)

*The cyan outline marks the honey. Brighter spots show where small changes to the
simulated eye signals affect the honey score most. The maps illustrate local sensitivity. The report also measures how much sensitivity
falls near the true target across test clips.*

The project used clustering to group floor appearances before comparing prediction rates.
It also used input gradients and Grad-CAM to examine trained models. Grad-CAM uses the CNN's
final convolutional feature map, which is only 4 × 8 here. See the
[saliency method and measurements](../records/reports/2026-11-29-endgame-results.md#saliency-where-each-model-looks-tp13-post-model-explanation).

## Two follow-up experiments

**Training more individual connection strengths.** On level 1, replacing shared strengths
with one strength per modelled synaptic connection increased trainable parameters from
46,061 to 1,212,831. Balanced accuracy rose from 72.9% to 76.9%. False alarms moved from
18.9% to 19.5%, and both policies reached 38 of 60 targets in the game. See the
[offline comparison](../records/reports/2026-11-29-endgame-results.md#per-edge-ablation-decision-19-level-1-offline)
and [live run](../records/reports/2026-11-29-endgame-results.md#per-edge-ablation-decision-19-level-1-live).

**Learning to steer with the expanded connectome model.** This model added central and
descending circuits to the visual circuit. With 2,000 training steps, it reached 84.5%
balanced accuracy on level-1 perception, up from 73.3% at 400 steps. Its turning predictions
still performed worse than a constant command at 2,000 steps. The longer-trained model
reached 5 of 60 targets in the game, compared with 1 of 60 at 400 steps and 14 of 60 with
blind search. The run kept the visual connection strengths frozen while allowing feedback
and the prediction layers to change together. Their individual contributions remain open. See the [offline run](../records/reports/2026-11-29-endgame-results.md#the-full-fly-connectome-trained-2000-steps-decision-21-level-1-offline)
and [live run](../records/reports/2026-11-29-endgame-results.md#the-full-fly-connectome-trained-2000-steps-decision-21-level-1-live).

These results describe a simulated sensor, a simplified neuron model and a Minecraft
benchmark. They establish what the tested models can do under those conditions. Stronger
spatial supervision from the existing masks, higher input resolution and controlled changes
to lighting are possible follow-up experiments.
