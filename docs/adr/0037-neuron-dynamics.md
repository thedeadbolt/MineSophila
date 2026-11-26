# 0037: Neuron dynamics that carry the signal: count weights, free gains, per-type neurons, calibration

- **Status:** Accepted
- **Date:** 2026-11-26

## Context

`probe-stage-signal` on the untrained model (fb-threshold v2 with the optic lobe, ADR 0036)
found activity falling about 200-fold from photoreceptors to the steering outputs:
- mean |a| 0.37 in the photoreceptors;
- 0.025 in the visual projection neurons;
- 0.003 in the ring neurons and the goal circuit;
- 0.0016 in the steering outputs.

The honey's side, linearly decodable at AUC 0.8 in the visual stages, fell to about 0.6 in
the central complex (fly-brain approach issue 7). The refit compass needed gains above the
cap of 4, and integrated yaw at 31% of the turn (audit 10).

The causes are in the modelling, not the connectome:
- **Sum-to-one inputs.** Each neuron's input weights are its synapse counts divided by its
  total input, so the drive is a signed weighted average of presynaptic release. With mixed
  signs and many silent inputs, every stage passes on only a fraction of its input.
- **Capped, saturating gains.** Type-pair gains are `4 · sigmoid(θ)`. They cannot go above
  4, and near 4 the gradient vanishes.
- **No operating points.** One time constant for every neuron, and no trained resting
  potentials (`train_neuron_bias: false`), so a type cannot sit where it responds.

The connectome-constrained model of the fly visual system by Lappalainen et al. (Nature 634,
2024; the flyvis code) avoids all three while keeping the connectome fixed:
- weights are sign × synapse count × a trained strength per type-to-type connection class
  (initialised at 0.01 × counts);
- each cell type has a trained time constant and resting potential.

The project's only hard constraint is the connectome mapping (which neurons exist, who
connects to whom, how many synapses, and with which sign). The neuron and synapse models
may change.

## Decision

Four changes, each a setting, so the old dynamics remain as an arm:

1. **`weight_normalization: "counts"`.** The weight is sign × synapse count × the type-pair
   scale, with no per-neuron normalisation (flyvis). The existing `"loaded"` and `"full"`
   stay.
2. **`gain_parameterization: "log"`.** The type-pair scale is exp(θ), positive and
   unbounded, with a usable gradient at any size. The `maximum_edge_gain` cap is not used.
3. **`type_parameters: true`.** One trained resting potential and one trained time constant
   per cell type, shared by its neurons (flyvis). The time constant is
   `dt + softplus(ρ)`, so it always exceeds the step.
4. **Activity calibration (`calibrate-dynamics`).** Before training, each target type's
   incoming scales are multiplied by one factor, set over several passes on real port
   values so that the type's mean |activity| reaches a target. This is the LSUV
   initialisation of deep networks (Mishkin and Matas, 2016), applied per cell type. The
   factors are written into the config (`type_input_scale`) and are the starting point for
   training, which keeps adjusting every type-pair scale. The compass and goal-circuit
   types, whose gains are fitted, are left out.

As implemented, and decided while doing it:
- **v2 keeps the per-neuron normalisation** (`"loaded"`). The compass and goal fitters work
  with gains of order 1, clipped below at 0.05. Raw counts would need gains of about 0.01,
  which those fitters cannot express. With per-type-pair scales, the normalisation acts as a
  fixed per-neuron input scaling. `"counts"` is implemented and tested, available as an arm.
- **Calibration scales only inputs from another stage** (component). Scaling the recurrent
  edges within a stage (ring onto ring, the goal circuit) tipped those attractor networks
  between silent and saturated on every pass, even with damped steps. Steps are damped
  anyway: the exponent and the bounds shrink with each pass.
- **No compass refit is needed.** The compass types are left out of calibration, and at the
  start the new parameters reproduce the old dynamics exactly: log gains at the same
  values, resting potentials 0, time constants 2.
- **Calibration sets a centre and a spread, not a mean level.** Tuning on 8 smoke clips,
  probed on 24 (side AUC, about ±0.05 between runs), five variants were tried:

  | Variant | Result |
  |---|---|
  | Mean \|state\| to 0.1 | Gated PFL3 (threshold 0.2) stayed below threshold |
  | Mean \|release\| to 0.1 | Rewarded constant offsets: steering state 0.57, PFN 0.84. Side AUC fell (lamina 0.82 to 0.64, steering outputs 0.63 to 0.50) |
  | Per type, the trained resting potential moves the mean state to the release threshold (gated) or rest (graded); input scales bring the frame-to-frame std to 0.1 | Best central-complex AUC, but 16–43% of frames saturated (visual stages, steering outputs) |
  | Plus: types more than 5% saturated are scaled down | Visual stages back to the old AUC (VPNs 0.84), compass 0.67 to 0.79. Steering outputs still 65% saturated: their neurons sit far apart within a type |
  | Plus: each neuron's offset from its type mean goes into the fixed neuron bias (per-neuron resting potentials, saved by neuron id) | Saturation at most 6%, steering outputs 11%. No silent stage. Std 0.05–0.12 everywhere except the compass |

  The last variant is the method. The steering outputs' side AUC stayed at 0.57–0.58 in every
  variant. That is not a dynamics problem: untrained, nothing routes the honey's bearing into
  the goal and steering neurons. Training has to, and Check B measures whether it does.
- The arm `…-fb-threshold-dynamics-v2` has these dynamics. Its `type_input_scale` comes from
  `calibrate-dynamics` on the level-1 port cache. Check B compares it with v2's old dynamics.

**Pilot (untrained; calibrated on 8 smoke clips, 10 passes to a mean |activity| of 0.1; probed on 24 clips, 2,610 frames):** every stage
ends at 0.08–0.11, except the compass (0.044, left out). The steering outputs rise from 0.0017
to 0.10. Side decodability barely moves in the visual stages (VPNs 0.79), and rises in the
goal circuit (0.61 to 0.69) and PFN vector inputs (0.60 to 0.66), but not in the steering
outputs (0.63 to 0.58). Calibration restores the signal's size, so the image and the gradients
reach the end. Routing the honey's bearing into steering is still training's job, and Check B
measures it.

## Training stability (added the same day)

**What went wrong.** The first steering run on level 1 trained on NaN from its first
logged step (loss NaN by step 50). The failure was traced, not guessed:
- `JAX_DEBUG_NANS` put the NaN in the backward pass, inside the scan over transitions.
- The non-finite gradients sat on the L1 and Mi1 types and their two connecting pairs
  (L1>Mi1, Mi1>L1): a recurrent loop in the medulla.
- The gradient norm grew with the truncation length (2.7 at 4 frames, 7 at 128 with NaN
  from 64). From the uncalibrated start it was flat (0.12 to 0.15).
- The leading eigenvalue of one transition's Jacobian was 1.96 calibrated, 0.99
  uncalibrated. Above 1 the forward pass stays bounded, because release saturates, but
  backpropagation multiplies by about the radius at every step and overflows. This is the
  exploding-gradient problem of recurrent networks (Pascanu, Mikolov and Bengio, 2013).
- The cause is the spread step: it raises gains until each type varies enough, and nothing
  kept the loops it built below 1. Without a stability step the radius reached 6.4.

**The corrections, and how standard each is:**

| Correction | Standing |
|---|---|
| Gradient clipping by global norm (`gradient_clip`, 1.0 in the dynamics config) | Standard for recurrent networks (Pascanu et al., 2013) |
| Skipping a batch whose loss or gradient is not finite (training stops after 10% skipped) | Standard (mixed-precision training skips such steps) |
| Centre each neuron and size each type's spread from data | Data-dependent initialisation (LSUV, Mishkin and Matas, 2016; batch normalisation at the start of training), here per cell type |
| Bring the leading eigenvalue below 0.98 before training | Standard for recurrent networks and echo-state networks (radius 0.9–0.99) |
| Which gains to lower: the eigenvalue's sensitivity `d lambda = u^T dJ v / (u^T v)`, and for the magnitude `Re(conj(lambda) d lambda) / abs(lambda)`, for every type-pair gain at once | Textbook first-order eigenvalue perturbation. Checked against the exact (dense) eigenvalues of small excitatory and inhibitory (oscillating) loops |
| The leading eigenvalue and its left and right eigenvectors, by subspace iteration with Rayleigh-Ritz on 4 vectors (Jacobian-vector and vector-Jacobian products) | Standard (Saad, *Numerical Methods for Large Eigenvalue Problems*). Plain power iteration finds the magnitude but not the eigenvector of a complex pair. The first version used it, read a wrong 0.28 where the radius was 1.14, and stopped early. Every estimate now uses one estimator, which fails loudly if the left and right estimates disagree |
| A Newton step on the radius along that sensitivity, with a bisection line search so it stops at the target (one full step overshot to 0.27) | Standard numerical optimisation |
| Over 8 clips at frames 32, 64 and 128 (the radius depends on the state: 0.27 on one clip, 1.14 on another) | Our choice |

What is **ours**:
- Applying these per cell type to a connectome model, combined into one calibration. The
  closest published model (flyvis, Lappalainen et al. 2024) starts from small gains and
  trains, without calibration.
- The radius is a local proxy, one transition at a few states. What decides explosion is the
  product of Jacobians along whole trajectories. The acceptance test is therefore direct:
  on clips the calibration did not see, the gradient norm must stay finite and level off
  from 4 to 128 frames of truncation.

**How it will be judged.** Calibration is a hypothesis, not a given. Train the calibrated
model and the uncalibrated start (with gradient clipping) on the same data and seeds, and
compare them on the shared action evaluation and live. If calibration gives better results,
that is a finding worth reporting. If not, the uncalibrated start is the method.

## Consequences

- The fade can be checked before any training: `probe-stage-signal` on the calibrated,
  untrained model must show no stage-to-stage collapse in activity. The honey-side
  decodability should hold into the central complex.
- The compass fit stays valid at the start (see above). After training under the new
  dynamics, `probe-compass` checks whether integration improved, and a refit follows if not.
- Check B as first run (old dynamics) becomes the "before" measurement.
- The neurons are still point rate neurons. Spiking, dendrites and gap junctions (absent
  from the flat tables) stay out of scope.
