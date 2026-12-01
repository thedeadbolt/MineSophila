# 0031: Whole-connectome input fractions and two-ended heading angles

- **Status:** Superseded by [0038](0038-modular-navigation.md). Implemented (`weight_normalization: "full"`, two-ended headings) for the central-complex work; no final config uses it.
- **Date:** 2026-11-23

## Context

Two representation errors surfaced while testing the fan-shaped-body goal memory (ADR 0030).

1. **Loaded-only normalisation inflates truncated circuits.** Incoming weights summed to one over
   the *loaded* network. A neuron whose real input mostly comes from cells we do not model has
   the remainder rescaled up. FC2 gets 61% of its MaleCNS input from FB tangentials, yet in the
   hand-picked fan-shaped-body circuit 96% of its modelled input came from inside that circuit.
   Loop gains, eigenvalues and any persistence test were therefore overstated.
2. **One angle per neuron misdescribes two-ended cells.** hΔ neurons read in one
   fan-shaped-body column and write in another. Their output-side heading, from their targets,
   differs from their input-side heading by a median of 117°, and by more than 120° for 44% of
   them. Scored on output-side angles, hΔ → hΔ preserves a first-harmonic pattern with fidelity
   0.42, against 0.02 on input-side angles.

## Decision

- **`weight_normalization: "full"`** (`SynapseCountPolicy`, `ConnectomeModelConfig`) divides
  each edge by the target's total input in the release: edges at or above the threshold, from
  any neuron. `MaleCNSLoader(input_totals=True)` reports this as
  `NeuronTable.input_synapse_counts`. The default stays `"loaded"`, so existing graphs, hashes
  and checkpoints are unchanged. New circuit work, starting with the fan-shaped body, uses
  `"full"`.
- **Two headings per neuron.** The input-side heading comes from bridge glomeruli and from
  `connectivity_angles` over inputs. The output-side heading (`output_angles`) is the circular
  mean of the neuron's targets' input-side headings. Kicks target input sides; decoders of what
  a population sends use output sides. `trace-clip` writes both (`pb_angle`, `output_angle`).

## Consequences

- Data-driven fan-shaped-body circuit:
  - every type giving at least 1% of the input to FC2, hΔ or PFL3: 64 types, 865 neurons;
  - coverage of real input: 72% for FC2, 50% for hΔ, 89% for PFL3.
- Under full normalisation its leading loop eigenvalue is 0.49 at gain 1. Within the gain cap
  of 4 only two modes persist, and their FC2 part is not first harmonic (0.26). At gain 8 the
  best is 0.41. The sign of FB5A makes no difference.
- The compass operating points (ADR 0028) were fitted under loaded normalisation. They need
  re-measuring under `"full"` before the compass runs with it.
- Unresolved: whether neuron-level (rather than type-pair) gains change the persistence result.
  A neuron-level FlyWire analysis (arXiv:2607.18969) reports only partial latching.
