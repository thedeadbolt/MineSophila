# E1c: One pale/yellow map for the eye and the connectome

- **Status:** done (2026-11-28; ADR 0039 amendment 2)
- **Parent:** [index](README.md), after [E1b](E1b.md)

## Problem

fly-vision draws each ommatidium's subtype at random: 30% pale, 70% yellow, with dorsal
yellow in the dorsal third and the dorsal rim by elevation. The reconstruction has this fly's
own pattern, in its R7p, R7y, R8p and R8y cells. As a result:
- only 53% of the real R7/R8 sit on an ommatidium of their own subtype, which is chance;
- about half of them receive the signal of the other subtype's opsin (Rh3 against Rh4, Rh5
  against Rh6).

## Fix

fly-vision's code is unchanged: `FlyEye` takes a `Lattice`, and the lattice holds the
subtypes.

1. **`derive-eye-subtypes`** builds the column map (ADR 0039) and, for each ommatidium matched
   to a column with a reconstructed R7 or R8 of known subtype, sets the subtype from that
   cell:
   - **pale** for R7p or R8p;
   - **yellow** for R7y or R8y: `dorsal_yellow` in fly-vision's dorsal zone, `yellow` below
     it;
   - **conflicts** (the column's R7 and R8 disagree): the R7's subtype, counted;
   - **the dorsal rim** stays as fly-vision places it, by elevation, since it fixes the
     alignment;
   - **all other ommatidia** keep fly-vision's draw.
   
   It writes the map, with its provenance and counts, to
   `packages/fly-brain/src/fly_brain/eye_maps/male-cns-v1-subtypes.json`.
2. **One lattice provider,** `fly_brain.eye.fly_lattice()`: fly-vision's default lattice with
   that map applied.
   - Every place fly-brain builds an eye or a layout (11 call sites of `default_lattice()`)
     uses it.
   - The layout ID includes the lattice hash, so caches built with the old map no longer
     match and cannot be mixed in.
3. **Template photoreceptors follow automatically:** they take their ommatidium's subtype,
   now this fly's.

## Gate

- Tests:
  - the map follows the reconstructed cells;
  - conflicts and the rim are handled as above;
  - every call site uses the provider.
- On MaleCNS v1.0, the subtype agreement goes from 53% to the share of real R7/R8 not in
  conflict.
- ADR 0039 is amended, and the decision is logged.
- Receptor caches are regenerated with E2's data.

## Resolution (2026-11-28)

Done (commits cc69b63 and the map in `eye_maps/`, 466 tests).
- **Agreement:** 53% → 94% (1,611 of 1,713 real R7/R8).
- **The map:** 809 ommatidia set, 374 changed; 3 conflicts.
- **The remaining 102 mismatches are at the dorsal rim,** kept as fly-vision places it
  because it anchors the alignment.
- **The model build checks out on MaleCNS v1.0:** agreement left 780 of 827 and right 831 of
  886; coverage and drive parity unchanged.
- **Caches** are regenerated with E2's data.

