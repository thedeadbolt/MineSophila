# 0040: One standard set of perception metrics

- **Status:** Accepted
- **Date:** 2026-11-28
- **Issue:** [endgame E1d](../records/issues/endgame/E1d.md)

## Context

Each benchmark scored direction its own way, and none said so:

| Where | Statistic | Angle | Frames |
|---|---|---|---|
| Static input benchmark | mean | 3D angle | visible frames |
| Perception CNN (`perception_metrics`) | mean | horizontal | frames with any visible pixel |
| Connectome clip reports (`evaluate_localization`) | mean | from the 3D readout | visible or present frames |
| `diagnose-perception`, and the endgame E5 gate as first written | median | horizontal | **detected** frames only |

The numbers were not comparable. The last definition is also biased: a model that misses the
hard targets is scored only on the easy ones, so it looks more accurate.

## Decision

`fly_brain.tasks.perception_score.score_perception` is the one definition. Every model (the
fly-eye CNN, the connectome readout, any later one) and every report uses it:
- `train-perception`: `test.standard`;
- the connectome clip reports: `test_standard`;
- `diagnose-perception`;
- the endgame gates.

**Honey in view:** visible and at least 2.5°, the teacher's sighting rule, for every model
and label.

**Detection,** at threshold 0.5. The connectome reports also give it at the model's selected
threshold, side by side.
- `detection_rate`: seen, given in view;
- `false_alarm_rate`: seen, given not in view;
- `balanced_accuracy`: the mean of the detection rate and 1 minus the false-alarm rate.

Each rate has a 95% Wilson interval.

**Direction,** on **every in-view frame, detected or not**, so every model is scored on the
same frames. Directions are (forward, right, up) unit vectors:
- `azimuth_error_deg`: the horizontal angle, wrapped to 0–180°, which is what the navigator
  turns by;
- `elevation_error_deg`: the vertical angle;
- `angular_error_deg`: the 3D angle between the vectors.

Each is reported as `_mean`, `_median` and `_p90`. The medians have 95% intervals
bootstrapped over scenes, since frames within a scene are correlated.

**By distance:** the same metrics in each band: 0–6, 6–10, 10–16 and 16+ blocks.

**True direction:** the honey block's centre, as the mod labels clip frames
(`ClipLabels.bearing`):
- azimuth relative to the fly's yaw;
- elevation above the horizon, from the eye 1.62 blocks up.

Live traces compute it the same way (`live.reach.honey_bearing`).

**Supporting changes:**
- **The perception CNN predicts a 3D direction.** Runs from before this load with the
  bearing-only head; their elevation is 0, scored as level.
- **`Percept` carries elevation.** The navigator still steers by azimuth.
- **Live traces record** the reported and true elevation.

## Consequences

- **Numbers from before 2026-11-28 keep their old definitions.** Where they are quoted, they
  are labelled. New results use the standard only.
- **A model with no direction readout** is scored on detection only; its direction fields
  are None.
- **The endgame gates (E5) are stated in these terms.**
