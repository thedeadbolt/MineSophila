# 0039: The eye on the connectome's full column grid

- **Status:** Accepted
- **Date:** 2026-11-28
- **Issue:** [endgame E1](../issues/endgame/E1.md)

## Context

**The current map** (`receptor_map: retinotopic`, fly-brain audit 4) reached the eye through
the photoreceptors:
- each photoreceptor took the column of its strongest partner;
- each column took its nearest ommatidium.

**Its result on MaleCNS v1.0:**
- only 1,236 of the 1,726 ommatidia drove the connectome: left 569, right 667;
- the eyes were lopsided: 1,107 R1–6 driven on the left against 2,237 on the right;
- 202 photoreceptors had no column.

Every connectome run so far used this map. The coverage was printed in each run report and
was not acted on until the user found it.

**The cause.** The retina is outside the reconstructed volume, so only part of the
photoreceptors exist: 3,377 R1–R6 against about 6 per column. The column grid itself is
complete:

| Columnar type | Left: cells / with a column | Right: cells / with a column |
|---|---|---|
| L1 | 884 / 875 | 892 / 892 |
| L2 | 886 / 874 | 893 / 893 |
| L5 | 889 / 875 | 898 / 898 |
| Mi1 | 886 / 875 | 887 / 887 |
| C3 | 887 / 878 | 892 / 892 |
| T1 | 885 / 872 | 892 / 892 |
| **Distinct columns** | **879** | **892** |

The eye has 863 ommatidia per side, so there is about one column per ommatidium, as in the fly.

## Decision

A new map, `receptor_map: column_template`
(`connectome/column_inputs.py`, `retinotopy.build_column_input_map`):

1. **The grid** is every column per side, from all columnar cells' `assignedOlHex1/2`.
2. **Alignment** is as before: hex symmetries, the dorsal-rim check, the outline fit and the
   left/right mirror.
3. **Matching is one to one:** a minimum-total-distance assignment
   (`scipy.optimize.linear_sum_assignment`) replaces nearest neighbour. Each ommatidium
   drives exactly one column. The 16 left and 29 right columns at the rim are left without
   one.
4. **Template photoreceptors** bring each column to the fly's set: 6 R1–R6, 1 R7 and 1 R8.
   - **Types:** the real ones. `R1-R6`; `R7_unclear` and `R8_unclear`, since a missing one's
     subtype is unknown.
   - **Wiring:** the mean synapse counts measured on the reconstructed photoreceptors of the
     same channel:
     - onto their own column's cells: R1–6 → L1 31, L2 32; R8 → L1 10, Mi1 9, Mi4 14,
       Tm20 11;
     - onto the multi-column cell covering the nearest column with a real photoreceptor of
       that channel: R7 → Dm8a 21, Dm8b 18, Dm9 15, MeTu3c 11, Tm5a 5; R8 → Dm9 34, Mi15 13,
       Tm5c 6, Dm2 5.
   - **Everything else** is copied from the real photoreceptors: class, transmitter and side.
     Clamping, normalisation, signs and cell-type-pair gains therefore treat template and
     real photoreceptors alike.
5. **A new component, `r7_pathway`** (Dm8a, Dm8b, Dm9, Tm5a–c): R7's partners span several
   columns and were not in the model, so R7 barely reached it before.

This follows Lappalainen et al. 2024, where every column receives its own photoreceptor
inputs with connectome-derived weights.

**Result on MaleCNS v1.0,** with the staged-vision components plus `r7_pathway`:

| | Left | Right |
|---|---|---|
| Ommatidia driving the connectome | 863 / 863 | 863 / 863 |
| R1–6 / R7 / R8 driven | 5,183 / 872 / 866 | 5,237 / 869 / 863 |
| Template photoreceptors (R1–6 / R7 / R8) | 4,172 / 346 / 258 | 3,174 / 211 / 194 |

## Consequences

- **The connectome now sees the whole eye,** evenly on both sides. Its comparison with the
  CNN is like for like at the input.
- **The cells are inferred, not reconstructed.** Their wiring is measured, and they are
  marked as an approximation. That is a stated limitation.
- **Earlier connectome results used the old map.** `retinotopic` is kept so they stay
  reproducible; new runs use `column_template`.
- **The network changed** (13,896 photoreceptor neurons and 3,273 R7-pathway cells). ADR
  0037's calibration has to be rerun, and the port caches rebuilt, before any training
  (endgame E3).
