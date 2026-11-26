# 0036: Simulate the optic-lobe columns that feed the visual projection neurons

- **Status:** Accepted
- **Date:** 2026-11-26

## Context

With the frozen frontend removed, the brain sees raw receptor responses through a
retinotopic map (fly-brain audit 4). The model simulated photoreceptors, lamina L1–L5, ten
medulla relay types and the 9,201 visual projection neurons (VPNs). On MaleCNS v1.0 the VPNs
got 8% of their input from that simulated retinal pathway, and 76.5% from neurons not in the
model: mostly lobula and lobula-plate columns (T2, T3, T4, T5, Tm5Y, TmY, Y3). The
small-object types LC11 and LC18 got about 7%, and the anterior visual pathway into the
compass (MeTu1) 0.1% (approach issue 1). A honey patch that the receptors carry (check A)
would barely reach the brain through the connectome's own wiring.

Options:
- add the missing types from the connectome;
- put a learned local filter per column in front of the VPNs (outside the connectome);
- leave it and rely on the learned egocentric projection.

## Decision

Add a data-driven component, `optic_lobe_columns`: every cell type that gives at least
`optic_lobe_input_share` of the VPNs' pooled input (edges of at least 5 synapses) and is not
yet simulated. It is selected the way ADR 0032 selected the goal circuit.

| share | types | added neurons | model | edges | VPN input simulated | the added types' own input simulated |
|---|---|---|---|---|---|---|
| (none) | – | – | 43,355 | 377,758 | 23.5% | – |
| 0.5% (default) | 32 | 30,129 | 73,484 | 1.16 M | 63.7% | 69.3% |
| 0.2% (arm) | 92 | 40,473 | 83,828 | 1.78 M | 83.9% | 80.5% |

At 0.5% the 32 types are Dm2, LOLP1, LPi34, Li25, Li39, MeLo8, Mi15, PVLP011, Pm4, T2, T2a,
T3, T4a–d, T5a–d, Tm12, Tm24, Tm37, Tm5Y, TmY3, TmY5a, TmY15, TmY17, TmY18, TmY21, Y3 and Y11.

fb-threshold v2 and its arms include the component. `…-no-optic-lobe-v2` is the old graph,
and `…-optic-lobe-0p2-v2` the larger one.

## Consequences

- A training step on the RX 7600 takes about 7 s instead of 3–4 (batch 20, 128 frames, 4
  transitions), so a 400-step run is about 50 minutes. It fits in memory.
- The new types are trained only by type-pair gains, like the rest. Their dynamics are the
  same rate neurons (approach issue 7).
- Check B (localisation only) is run on the old and new graphs, so the effect of the optic
  lobe is measured, not assumed.
- Port caches do not change: the photoreceptor ports are the same.
