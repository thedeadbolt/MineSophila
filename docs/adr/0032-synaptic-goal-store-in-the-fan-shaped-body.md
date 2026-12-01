# 0032: A synaptic goal store in the fan-shaped body

- **Status:** Superseded by [0038](0038-modular-navigation.md). Implemented and measured; the final design does not use the synaptic goal store.
- **Date:** 2026-11-23

## Context

ADR 0030 assumed the honey's direction could be held as FC2 activity. Three independent results
say the anatomy does not support that:
- the hand-picked circuit;
- the data-driven 865-neuron circuit with whole-connectome input fractions (ADR 0031): within the
  gain cap no persistent mode is first harmonic in FC2 (0.26), and 0.41 at gain 8;
- a neuron-level FlyWire analysis (arXiv:2607.18969), which finds no FC2 attractor and only
  partial latching upstream.

Memories do set the FC2 goal (Nature 2026, olfactory navigation). Insect central-complex models
store navigation vectors in fan-shaped-body synapses rather than in persistent activity (for
example Stone et al. 2017; Le Moël et al. 2019).

The MaleCNS facts this design rests on:
- **FB tangential → FC2:** 101 types, 4,875 edges of at least 5 synapses, 61% of FC2 input.
  Mostly glutamatergic (inhibitory under our sign rule), FB5A predicted GABA, FB5AB cholinergic.
  47 types cover 90% of those synapses.
- **PFL3 → output:** LAL121 8.5%, AOTU042 7.4%, AOTU019 6.4%, VES054 4.9%, LAL126 4.3%, LAL083,
  LAL040, LAL141, CRE041. These neurons turn goal-minus-heading into steering.
- No specific plasticity rule for writing FC2 goals has been reported.

## Decision

- **A data-driven circuit.** The goal circuit is every cell type giving at least 1% of the
  input to FC2, hΔ or PFL3. The steering readout is every type receiving at least 2% of PFL3's
  output. Both lists are computed from MaleCNS at load time and recorded in reports. The
  circuit uses `weight_normalization: "full"`.
- **Plastic tangential → FC2 synapses.** Every FB-tangential → FC2 edge carries a fast weight
  `f = tanh(u)` held in the recurrent state, so it is not a trained parameter. Its effective
  weight is `w · g · (1 + f)`. Each transition updates it:

  `u ← u + η_type · γ · (r_pre · (r_post − θ) − λ · u)`

  - `r` is release;
  - `γ ∈ (0, 1)` is a write gate: a learned sigmoid readout of visual-projection release, the
    model's own "honey here" estimate, standing in for the value route (MBON → FB5AB);
  - `η_type` (one per tangential type), `θ` and `λ` are learned.

  While honey is visible, the PFN → hΔ → FC2 vector path puts `heading + k · bearing` into FC2
  activity, and the gated rule shapes the tangential weights to that pattern. When the gate
  closes the weights persist, and the uniform tangential drive through them keeps producing the
  stationary FC2 goal bump. No activity attractor is needed.
- **Tonic tangential drive.** Most of the tangentials' own input is not modelled, so each
  tangential type gets a learned bias.
- **Readout through PFL3's targets.** Localisation reads the steering-output neurons, which see
  thresholded PFL3 release. That nonlinearity is needed to express goal minus heading.
- **Training.** Clip training truncates gradients at 16 frames, but occlusions last up to 100.
  Before clip training, a full-sequence operating-point fit on the goal sub-circuit (compass
  fixed) learns the plasticity rates, decay, threshold and gate scale. Clip training then
  fine-tunes everything.
- **Status labels.**
  - Anatomical: wiring and the choice of plastic synapses.
  - Approximation: the rule's form and the gate's visual source.
  - Learned: the rates, decay, threshold, gate and biases.

## Consequences

- The model gains about 800 neurons (the goal circuit and steering outputs) and per-clip fast
  state of about 4,900 values, plus roughly 9,300 learned parameters, mostly the gate readout.
- The model now learns within a clip. This brings the within-run plasticity of #29 into the
  central complex. The mushroom-body version (MBON/DAN, view memory) remains #29.
- Unresolved:
  - whether glutamatergic tangentials should be inhibitory (GluCl) or excitatory at these
    synapses (the rule can learn either sign of change);
  - whether hΔ inputs should also be plastic;
  - whether one gate suffices when honey reappears elsewhere.
