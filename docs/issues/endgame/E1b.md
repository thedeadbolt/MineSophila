# E1b: Photoreceptor identity: subtypes, column assignment, no inert cells

- **Status:** done, except fix 5 (2026-11-28; ADR 0039 amendment)
- **Parent:** [index](README.md), after [E1](E1.md)

E1 mapped every ommatidium to its own column (ADR 0039). Reviewing it with the user surfaced
simplifications that were made without being stated. This issue fixes those that the data
allows, and documents the rest.

## The model, light to connectome

| Stage | What is modelled | Basis |
|---|---|---|
| Optics (fly-vision, unchanged) | 863 ommatidia per eye, one viewing direction each. R1_6 (Rh1), R7 (Rh3 pale, Rh4 yellow) and R8 (Rh5 pale, Rh6 yellow) catches along that direction | Neural superposition: the six R1–R6 feeding one cartridge look at the same point (Kirschfeld 1967). Sampling each rhabdomere separately would give the same values |
| Retina to lamina and medulla | One connectome column per ommatidium, matched one to one (E1). Per column, 6 R1–R6 → the lamina cartridge, R7 and R8 → the medulla column and the multi-column cells covering it | Anatomy. Wiring from MaleCNS v1.0 |
| Photoreceptors present in the reconstruction | Real cells, each clamped to its column's value in its channel | — |
| Photoreceptors missing from it | Template cells of the real type, wired with counts measured on real cells of the same subtype | Lappalainen et al. 2024 |
| Downstream | Wiring fixed; strengths per cell-type pair trained; readout from the VPNs | ADR 0036, 0037, 0039 |

## Fixes

Each is test-first.

1. **Column assignment by all partners.** A real photoreceptor takes the column that gets
   most of its synapses (summed over all partners with a column), not its single strongest
   partner's.
   - Each column holds at most the fly's count: 6 R1–R6, 1 R7, 1 R8. If more are assigned,
     those with the most synapses into it stay; the rest are reported, not driven.
2. **No inert cells.** Columns are matched to ommatidia before templates are added. The 45
   columns with no ommatidium (16 left, 29 right, at the rim) get no template photoreceptors.
3. **Template subtypes from the eye.** A template R7 or R8 takes the subtype of the ommatidium
   its column is matched to: pale → R7p/R8p, yellow and dorsal yellow → R7y/R8y, dorsal
   rim → R7d/R8d.
   - **Wiring per subtype:** measured on real cells of that subtype (R7p, R7y, R7d, R8p, R8y,
     R8d), not averaged across subtypes.
   - **Fallback:** a subtype with fewer than 20 real cells with a column uses its channel's
     mean, and that is reported.
4. **Subtype agreement, measured.** Report how many real R7 and R8 land on an ommatidium of
   their own subtype. fly-vision draws pale and yellow at random, while the reconstruction has
   its own pattern.
5. **One pale/yellow map for eye and brain** (step 2; needs the user's call if fly-vision has
   to change):
   - the eye's subtype at each column with a reconstructed R7/R8 is set from that cell's
     type, so every photoreceptor's opsin matches the signal it receives;
   - the other columns keep fly-vision's draw;
   - receptor caches are regenerated (with E2's data).
6. **Drive-parity check (gate):** R1–6 drive into L1/L2, and R7/R8 drive into Dm8, Dm9 and Mi1,
   compared between fully reconstructed and template-built columns. They must agree within
   the spread between reconstructed columns.

## Approximations, stated

- **Identical R1–R6 values.** The six R1–R6 of a cartridge receive the same value: the catch
  along the cartridge's direction. In the fly they are six independent, noisy samples of that
  point; photon noise is not modelled (decision, 2026-11-28).
- **R1–R6 wiring is averaged over R1…R6.** MaleCNS v1.0 types them only as "R1-R6". Per-cell
  R1…R6 data replaces the average if provided.
- **Template cells are inferred,** with measured wiring. Multi-column partners are taken from
  the nearest column with a real photoreceptor of the same channel.
- **Not modelled:**
  - true UV: the game renders RGB, and fly-vision's default spectral mode warps the opsin
    curves onto visible light;
  - polarisation;
  - photoreceptor temporal filtering (under one 50 ms tick);
  - eye movements.

## Gate

- Tests pass.
- The coverage table and the subtype-agreement table are reported.
- The drive-parity check passes.
- ADR 0039 is amended with the fixes and the approximations above, and logged.

## Resolution (2026-11-28)

Fixes 1–4 and 6 are done (commit 8b6396b, 461 tests). The numbers are in the ADR 0039
amendment:
- **Coverage:** 863/863 ommatidia per eye; R7 and R8 driven 863/863; R1–6 5,160 / 5,178.
- **Over capacity:** 95 reconstructed photoreceptors.
- **Channel fallbacks:** none.
- **Drive parity passes:** templates lie within the spread of reconstructed columns, about
  10–15% below their median.
- **Subtype agreement:** 53%, which is chance.

**Fix 5 (one pale/yellow map for eye and brain) is open:** it needs fly-vision changed and the
receptor caches regenerated. It is the user's call; until then, the mismatch is a stated
approximation.

