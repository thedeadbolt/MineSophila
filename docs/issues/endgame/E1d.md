# E1d: One standard set of perception metrics

- **Status:** done (definitions confirmed by the user, 2026-11-28; ADR 0040)
- **Parent:** [index](README.md)

## Problem

Each benchmark defines direction error its own way, and none says so:

| Where | Statistic | Angle | Frames |
|---|---|---|---|
| Static benchmark (2026-11-2x) | mean | 3D angle | visible frames |
| Perception CNN (`perception_metrics`) | mean | horizontal only | all visible frames |
| Connectome reports (`evaluate_localization`) | mean | from the 3D readout | visible or present frames |
| E5 gate as written | median | horizontal only | **detected** frames only |

**The last is biased.** A model that misses the hard targets is scored only on the easy ones,
so it looks more accurate.

## Proposed standard

One module, `fly_brain.tasks.perception_score`, used by every model and every report:
`train-perception`, the connectome clip reports, `diagnose-perception`, the end-to-end models
and the E5 gate.

**Inputs:** per frame, from any model:
- the probability the honey is seen;
- the predicted direction as a **3D unit vector** (forward, right, up);
- the truth: honey in view, its 3D direction, its distance.

**Honey in view:** visible and at least 2.5°, the teacher's sighting rule, the same for
every model.

**Detection** (threshold 0.5 on a calibrated probability; each model's selected threshold
reported beside it):
- detection rate = seen, given in view;
- false-alarm rate = seen, given not in view;
- balanced accuracy.

**Direction**, on **every in-view frame, detected or not**, so every model is scored on the
same frames:
- **azimuth error** (horizontal, what the navigator turns by);
- **elevation error** (vertical);
- **3D angular error** (the angle between the vectors).

Each is reported as mean, median and 90th percentile, in degrees.

**Breakdowns:** the same metrics by distance band (0–6, 6–10, 10–16, 16+ blocks) and by
level. Wilson intervals for rates; intervals over scenes (bootstrap) for errors.

**Names are explicit:** `azimuth_error_deg_median`, `angular_error_deg_mean`, and so on. No
bare "bearing error".

## Consequences

- **The perception CNN gets a 3D direction head** (today it predicts azimuth only) and is
  retrained, 4.4 minutes per training.
- **`Percept`** carries azimuth and elevation. The navigator keeps steering by azimuth.
- **Old reports keep their numbers,** labelled with their old definitions. New numbers use
  the standard only.
- **E5's gate is restated** in these terms.

## Resolution (2026-11-28)

Built as proposed (commit 2b4f0c6, 476 tests), with these pieces:
- **`tasks.perception_score`** is the standard. A test fails if errors are scored on
  detected frames only.
- **`train-perception`** writes `test.standard`, and the old metrics as `test.legacy`.
- **The connectome clip reports** write `test_standard`, at 0.5 and at the selected
  threshold.
- **`diagnose-perception`** uses the standard per group.
- **The CNN has a 3D direction head.** Old runs load as bearing-only.
- **The live trace records elevation,** with the truth ported from the mod's
  `ClipLabels.bearing`.

E5's gate is restated in these terms.

