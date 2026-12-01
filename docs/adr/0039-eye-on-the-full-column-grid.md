# 0039: The eye on the connectome's full column grid

- **Status:** Accepted
- **Date:** 2026-11-28
- **Issue:** [endgame E1](../records/issues/endgame/E1.md)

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
   - **Types:** the real ones. `R1-R6`; for R7 and R8, the subtype of the ommatidium their
     column is matched to (E1b): pale → R7p/R8p, yellow and dorsal yellow → R7y/R8y, dorsal
     rim → R7d/R8d. (First version: `R7_unclear` / `R8_unclear`.)
   - **Wiring (first version; per subtype since the amendment below):** the mean synapse
     counts measured on the reconstructed photoreceptors of the same channel:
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

## Amendment: photoreceptor identity (2026-11-28, endgame E1b)

Reviewing the first version with the user surfaced simplifications that had not been stated.
The fixes (commit 8b6396b):

1. **Column assignment by all partners.**
   - A real photoreceptor takes the column that receives most of its synapses, summed over
     all partners with a column. The first version used its single strongest partner.
   - Each column keeps at most the fly's 6 R1–R6, 1 R7 and 1 R8, those with most synapses
     into it. **95** reconstructed photoreceptors were over capacity; they are counted and
     not driven.
2. **No inert cells.** The grid is matched to the eye before templates are added, so the 45
   columns with no ommatidium get no template photoreceptors.
3. **Template subtypes from the eye, with per-subtype wiring.** Each subtype has at least 20
   reconstructed cells, so no channel fallback was needed. The measured wiring reproduces the
   known pathways:

   | Template | Own column | Multi-column (covering) |
   |---|---|---|
   | R1–R6 | L1 31, L2 32 | — |
   | R7y | — | Dm8a 46, Tm5a 13, Dm9 12, MeTu3c 9 |
   | R7p | — | Dm8b 36, Dm9 17, MeTu3c 16, Tm5b 8, Dm8a 6 |
   | R7d (rim) | — | MeTu2a 23, Dm9 23, Dm2 6, MeTu2b 5, Mi15 5 |
   | R8y | L1 9, Mi1 8, Mi4 13, Tm20 11 | Dm9 34, Mi15 21, Tm5c 12 |
   | R8p | L1 11, Mi1 11, Mi4 17, Tm20 12 | Dm9 36, Mi15 11, Dm2 8 |
   | R8d (rim) | L1 6 | Dm9 41, L3 5 |

**Result on MaleCNS v1.0** (staged-vision components plus `r7_pathway`):

| | Left | Right |
|---|---|---|
| Ommatidia driving the connectome | 863 / 863 | 863 / 863 |
| R1–6 / R7 / R8 driven | 5,160 / 863 / 863 | 5,178 / 863 / 863 |
| Real / template R1–6 | 1,079 / 4,081 | 2,149 / 3,029 |
| Real / template R7 | 530 / 333 | 673 / 190 |
| Real / template R8 | 617 / 246 | 689 / 174 |

R1–6 is one short of 6 × 863 in a few columns: those missing L1 or L2 in the reconstruction
have no partner for a template.

**Drive parity:** photoreceptor synapses into each cell, cells fed only by real
photoreceptors against cells fed only by templates.

| Pathway | Real only: median (IQR), cells | Template only: median, cells |
|---|---|---|
| R1–6 → L1 | 208 (168–242), 297 | 186, 941 |
| R1–6 → L2 | 219 (174–260), 295 | 192, 930 |
| R8 → Mi1 | 11 (8–13), 1,098 | 8, 399 |
| R8 → Mi4 | 16 (11–21), 1,163 | 13, 388 |

- Every template value lies within the real columns' spread.
- Templates drive about 10–15% below the real median, because the measured mean includes
  photoreceptors whose partners are truncated in the reconstruction. A small, stated
  under-drive.
- The input-share part of the check could not be measured: this config normalises by loaded
  synapses, so there are no full-release totals. Template synapses are counted in that
  normalisation automatically.

**Subtype agreement:**
- **Only 53% of the real R7/R8** (left 435 of 827, right 465 of 886) sit on an ommatidium of
  their own subtype. That is chance against fly-vision's random pale/yellow draw (30/70
  gives 58%).
- **Consequence:** until the eye's pale/yellow map is taken from the connectome, about half
  of the real R7/R8 receive the signal of the other subtype's opsin. Templates always match.
- Taking the map from the connectome means changing fly-vision and regenerating the receptor
  caches. It is open, and the user's call.

## Approximations

These are kept and stated:
- **Identical R1–R6 values.** The six R1–R6 of a cartridge receive the same value, the Rh1
  catch along its direction. Under neural superposition they look at the same point
  (Kirschfeld 1967); in the fly they are six independent noisy samples. Photon noise is not
  modelled (decision, 2026-11-28).
- **R1–R6 wiring is averaged over R1…R6.** MaleCNS v1.0 types them only as "R1-R6".
- **Template cells are inferred,** with measured wiring:
  - their multi-column partner is the nearest real photoreceptor's;
  - counts are means, rounded, with partners under the model's 5-synapse threshold dropped.
- **The dorsal rim boundary** (amendment 2): 6% of real R7/R8 sit on an ommatidium of the
  other subtype.
- **Not modelled:**
  - true UV: the game renders RGB, and fly-vision's default spectral mode warps the opsin
    curves onto visible light;
  - polarisation;
  - photoreceptor temporal filtering (under one 50 ms tick);
  - eye movements;
  - the ocelli (Rh2), the Hofbauer-Buchner eyelet (Rh6; its photoreceptors are in the
    connectome's photoreceptor list but receive no input), and Rh7 (central brain).

## Amendment 2: one pale/yellow map for the eye and the connectome (2026-11-28, endgame E1c)

**Problem.** fly-vision draws each ommatidium's subtype at random, so only 53% of the
reconstructed R7/R8 sat on an ommatidium of their own subtype. Half received the other
opsin's signal.

**Decision.**
- `derive-eye-subtypes` applies, to each ommatidium matched to a column holding a
  reconstructed R7 or R8 of known subtype, that subtype:
  - p → pale;
  - y → dorsal yellow in fly-vision's dorsal zone, yellow below it;
  - if the column's R7 and R8 disagree, the R7's.
- **The dorsal rim stays as fly-vision places it.** It anchors the column alignment, and
  moving it would make the model's matching differ from the one the map was derived from.
- **fly-vision's code is unchanged.** Every eye and layout in fly-brain comes from
  `fly_brain.eye.fly_lattice()` (fly-vision's lattice with the map), and the map ships in
  `fly_brain/eye_maps/male-cns-v1-subtypes.json`.
- The layout ID includes the lattice hash, so caches built with the old map no longer match.

**Result on MaleCNS v1.0:**

| | Count |
|---|---:|
| Ommatidia set from reconstructed cells | 809 (374 changed) |
| R7/R8 conflicts within a column | 3 |
| Real R7/R8 on their own subtype, before → after | 900 of 1,713 (53%) → **1,611 of 1,713 (94%)** |

- **The remaining 102 mismatches are at the dorsal rim:** 49 real rim cells (R7d/R8d) sit
  just outside fly-vision's rim, and 39 of its rim ommatidia hold non-rim cells.
- **Template photoreceptors follow the map,** so they always match. Coverage and drive parity
  are unchanged.

**Consequence.** Receptor and eye-image caches must be regenerated with the fly lattice. They
are, with E2's data. Earlier caches and results used fly-vision's random map.
