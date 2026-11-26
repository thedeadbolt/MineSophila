# Approach audit: can the fly find the honey honestly? (2026-11-26)

The question after the fly-brain audit fixes: with the shortcut gone, does the connectome model
recognise the honey, go to it, find a way round obstacles, and find honey it cannot see? This
audit reads the model under test (`connectome-clips-central-complex-actions-fb-threshold-v2`),
the teachers and the evaluation, and measures the wiring on MaleCNS v1.0. Nothing was trained.

## Summary

- **The eye barely reaches the brain in the model.** The visual projection neurons (VPNs),
  the only route from the optic lobe to the rest of the brain, get 8% of their synaptic input
  from the simulated retinal pathway (A1). The anterior visual pathway into the compass gets
  0.1% (MeTu1).
- **The working route from vision to steering is therefore a learned map outside the
  connectome**, the egocentric projection, with 18,402 weights (A2, audit 5).
- **The fly's own route for steering toward objects is not modelled.** That route runs from
  visual projection neurons to descending neurons. The obstacle model (ADR 0034) is not part
  of the model under test, and its configs were removed with the frontend (A3, A4).
- **The teacher plans with a map the fly cannot have** when it is trapped behind obstacles
  (A4).
- **Hidden honey** rests on the compass refit (in progress) and a goal memory never fitted on
  new data (A5).
- **What to do next:** run Check B first (connectome localisation only, on raw receptors).
  These numbers predict it fails at the optic lobe, and that changes what to build next.

## Findings

### A1. The simulated optic lobe carries little to the visual projection neurons (critical)

The model simulates photoreceptors, lamina L1–L5, ten medulla relay types (Mi1, Mi4, Mi9, Tm1,
Tm2, Tm3, Tm4, Tm6, Tm9, Tm20) and all 9,201 VPNs. VPN input synapses (10.8 million) come:

| from | share |
|---|---|
| medulla relays (simulated) | 8.0% |
| photoreceptors and lamina (simulated) | 0.6% |
| other VPNs (simulated, recurrent) | 14.9% |
| **neurons not in the model** | **76.5%** |

The largest missing inputs are T2a (3.1%), T3 (2.0%), Tm5Y (2.0%), T2 (1.9%), TmY5a (1.8%), T5d,
Y3, T4d and T5b: the lobula and lobula-plate columnar cells that build object, motion and
looming features. Per VPN type, the input from medulla relays is:

| type | role in the fly | from simulated neurons | of it from medulla relays |
|---|---|---|---|
| LC11 | small objects | 14.6% | 7.8% |
| LC18 | small objects | 16.3% | 7.0% |
| LC10a | object tracking | 39.1% | 4.5% |
| LC4 | looming | 32.8% | 22.0% |
| LPLC2 | looming | 20.8% | 6.1% |
| MeTu1 | eye to the compass (anterior visual pathway) | 17.2% | 0.1% |

**Effect.** A small honey patch changes a few ommatidia. Check A shows that this information
is in the receptors (97.8% recall at 10–16 blocks). The connectome's own wiring then passes
it to the VPNs through under a tenth of their input, and edges below 5 synapses are dropped
on top of that (`minimum_synapse_count: 5`). Before audit 4 the image was also scrambled at the
first synapse. If Check B fails, this is the likely cause, not the training.

**Fix options**, in order of cost:
1. **Measure before building.** Run Check B, and a cheaper pre-check: a linear probe of honey
   presence and bearing on untrained VPN activity (`probe-clip-features` on
   `prepare-connectome-clips` output), against the same probe on raw receptors.
2. **Add the missing columnar types** (T2, T2a, T3, T4, T5, Tm5Y, TmY*, Y3, Li*, and the
   medulla Dm and Pm interneurons) as a component, built the way ADR 0032 selected the goal
   circuit: the types that give at least x% of the input of the chosen VPNs. This grows the
   graph by thousands of neurons per eye, so it needs a cost estimate first.
3. **Fall back to an honest hybrid:** a small learned, retinotopic optic-lobe model (a few
   shared local filters per column, trained, outside the connectome) feeding the real VPNs,
   reported as an approximation. It is still outside the connectome, but local and shared, so
   it cannot encode "honey at bearing θ" the way the old heatmap did.

### A2. Vision reaches steering through the learned egocentric map, not the circuit (high)

The central complex is well covered: ring neurons get 81% of their input from simulated
neurons, the compass 77% and TuBu 74%, but almost none of it is visual. Ring neurons and the
compass get 0.0% directly from VPNs, and TuBu's VPN input comes from MeTu, which (A1) barely
sees the eye. The PFN vector inputs (50% covered) and the goal circuit (54%) get vision only
through the learned egocentric projection (all 9,201 VPNs to a 2-D vector, 18,402 weights) and
the write gate (9,202). The steering outputs get 15% of their input straight from VPNs.

**Effect.** Even with a perfect optic lobe, "go to the honey" would be carried by a linear
readout of VPNs, an approximation of the noduli route, unless the arms of audit 5 show
otherwise. Those arms are the no-egocentric arm, the routed arm (998 VPNs, mostly MeTu), the
knockouts and the parameter split (inside 7,202, outside 27,952).

**Fix.** Report every result with those arms. Treat a success that disappears without the
egocentric projection as "the learned map steers", not "the fly circuit steers".

### A3. The fly's own object-steering route is missing (high)

In the fly, steering toward a small object or away from a looming one runs mostly from LC and
LPLC neurons to descending neurons (DNa01, DNa02 and others), partly bypassing the central
complex, which mostly keeps goals and headings. fb-threshold v2 has no descending neurons. Its
action head reads the 36 "steering output" neurons of the central complex.

**Effect.** Approaching visible honey has to go through the goal and steering circuit and the
learned map. The fly's direct visuomotor route (ADR 0034 added it for obstacles) is not
available.

**Fix.** Rebuild the ADR 0034 arm on raw receptors (collision relays, descending steering,
bridges, touch, and an action head on the descending neurons) as
`…-fb-threshold-descending-v2`. Its old configs were spatial-coverage configs and were
removed today. Compare it with v2 on level 1 too, not only on obstacles.

### A4. Obstacles: no obstacle senses in the model, and an unrealizable teacher (high)

- The model under test has no touch, clearance readout, collision relays or descending
  neurons (all `None` in v2), so it cannot learn to avoid walls except through vision of
  them, which A1 limits.
- The hybrid teacher steers reactively, but after 25 ticks without progress it follows A*
  over its seen map in arena coordinates (`HybridTeacher`, `PathPlanner`). A fly has no such
  map. Those ticks are labels no fly brain can reproduce, much like the search labels
  (ADR 0035).

**Fix.**
- Measure the share of planned ticks (`teacher_mode` in the tick labels) on level-3 and
  level-4 data, and report imitation on them separately.
- Train obstacle arms with the reactive teacher (purely local, rays only), or mask planned
  ticks, as an arm.
- The obstacle levels need the descending arm (A3).

### A5. Hidden honey depends on fits that are not yet on new data (medium)

Finding honey it saw and then lost relies on the compass integrating yaw and on the
fan-shaped-body goal memory (FC2 and tangential plasticity, ADR 0032). The compass refit on
new data is running (audit 10). The goal store has no fitted operating point in v2, and its
earlier fits were archived. Honey it has never seen relies on search, whose labels come from
the teacher's map (ADR 0035).

**Fix.**
- Refit or probe the goal store (`probe-goal-store`) on new clips before steering training.
- Score the `behind` and `no_honey` live start modes separately, because they test memory
  and search, not vision.

### A6. Tests a non-seeing brain cannot pass (medium)

Imitation scores and turned-90° live runs can be passed without recognising honey, through
body senses, start-pose habits or arena shape. The tests that need vision:
- **Blind control:** the same model with photoreceptor input zeroed. Every score must
  collapse. This is not in the code yet, and is one config field away.
- **Scrambled control:** the rank map (exists, `…-rank-map-v2`).
- **Senses-only baseline:** exists in every action report.
- **Look-alikes:** level 1b and 2 put honey-coloured blocks near the honey. Going to a
  look-alike means colour without shape.
- **No-honey scenes:** does it walk to nothing (`--start-mode no_honey`).
- **Random and behind starts**, so the honey's bearing is not tied to the start.

### A7. Dynamics (medium, the user's point)

The fitted compass gains hit the cap (audit 10), which suggests the threshold-rate neurons
respond more weakly than real ones. With four transitions a frame and about eight synapses
from photoreceptor to steering output, a frame's image reaches the output about two frames
later. That is fine for walking, but weak per-synapse transmission compounds over eight steps.
There is no time to tune the neuron model now. Report it as a limit, and check the signal
reaching each stage on a probe frame (the activity of each component for a honey and a
no-honey frame).

## Recommended order

1. **Check B now, in two steps.**
   - A linear probe on untrained VPN activity, against the same probe on receptors: cheap,
     and it tells whether A1 bites.
   - Then the planned localisation-only training on raw receptors.
2. **If the VPNs do not carry the honey, work on the optic lobe:** A1 option 2 if its size is
   affordable, otherwise option 3. Steering training waits.
3. **If they do,** level-1 steering with v2 and its arms (rank map, no egocentric, blind) and
   the two controls, three seeds each, live with every start mode.
4. **Obstacles:** the descending arm on raw receptors, the reactive teacher or masked planned
   ticks, and levels 3 and 4.
5. **Hidden honey:** the goal store probed and fitted on new data, then the `behind` start
   mode and level-3 occlusion.

## Measurements

Scripts in the session scratchpad, on `/mnt/fastvault/minesophila/connectomes/male-cns-v1.0`:
VPN input shares by presynaptic type (all synapses), and the input share of each compiled
component of fb-threshold v2 from simulated neurons and directly from VPNs.
