# Endgame: the fly's connectome as its eyes (issue tree)

Opened on 2026-11-28, with two days left before the presentation. This is the last plan:
- every step below is done in order;
- **each step starts only on the user's explicit go;**
- each step ends with a logged decision (evidence, consequence) in the decision log;
- nothing outside the plan is started.

## The question

**Can the fly's own visual system, wired as in the male connectome, serve as the eyes of a
navigating fly?** It is compared, like for like, with a conventional CNN on the same input.

The design (ADR 0038) splits the fly into perception and control:
- **Perception (the experiment):** connectome visual system *or* CNN. Same input, the fly-eye
  receptor image; same labels; same data; same evaluation.
- **Control (fixed, shared):** the rule navigator (subsumption, Brooks 1986; wall following,
  Bug2, Lumelsky and Stepanov 1987; path-integrated goal memory). It is identical for both
  eyes, so any difference in reaching the honey comes from perception.

This follows published practice:
- **Lappalainen et al., *Nature* 2024:** connectome-constrained models of the fly visual system,
  with connectivity fixed from the connectome and only per-cell-type parameters trained on a
  visual task.
- **NeuroMechFly v2 (Wang-Chen et al., *Nature Methods* 2024):** such a visual system as the
  perception of an embodied fly, with a separate controller.

## Where we are (evidence, 2026-11-28)

| Level 1, live, 20 scenes, seed 777 | Reached |
|---|---|
| CNN eyes + rules | 20/20; detects 100% of in-view honey at 0–16 blocks, bearing error 1° |
| Connectome eyes (staged-vision stage 2) + rules | 8/20; detects 62% at 0–6 blocks, 20% at 10–16 |
| End-to-end CNN + GRU | 19/20 |

The CNN result shows the honey is visible in the fly-eye image at every distance on level 1,
so the connectome's misses are not the eye's acuity.

**Why the connectome perception failed:** these are the development errors this tree corrects.
1. **Wrong training target.** The connectome was trained toward the teacher's belief, which
   includes remembered honey, not "honey in view". The training code offers only `belief` or
   `truth` (honey anywhere in the scene).
2. **Trained for another job.** The staged-vision runs trained the visual system as part of
   the whole brain model, for steering: 400 steps against the CNN's 15,000, with the central
   circuits simulated on every step.
3. **The wrong model in the perception slot.** Stage 2, presence 0.82, rather than stage 1,
   0.85.
4. **The wrong threshold.** Live used 0.5; the model's own selected threshold was 0.33.
5. **Collapses on some scenes.** Through the live code path on its own test clips, the
   readout says "no honey" with the honey filling the view (scene s000060: 0% after tick 20).
6. **Only 72% of the eye reaches it.** The eye-to-connectome map drives the connectome from
   1,236 of the 1,726 ommatidia, and lopsidedly between the eyes (E1). The CNN sees all
   1,726.
7. **Dataset sizes no one derived:** level 1 has 297 scenes (an interrupted generation),
   level 3 has 600 (picked to finish that evening), and levels 2 and 4 have none (E2).

## Design choices and why

| Choice | Justification |
|---|---|
| **The eye (optics and photoreceptors) is a fixed model** (fly-vision) | It is the sensor, as a camera is; both perceptions get the same receptor image. |
| **Connectome wiring fixed; strengths per cell-type pair trained** | Lappalainen et al. 2024. The connectome supplies the architecture; training sets what the connectome does not measure. |
| **Visual circuit only:** photoreceptors → lamina → medulla → optic-lobe columns → visual projection neurons (VPNs); readout from the VPNs | Perception is the question. VPNs are the optic lobe's output to the central brain, so a readout there is what the brain receives. Dropping the central circuits leaves the visual computation unchanged and makes each step cheaper. |
| **Label "honey in view":** visible, at least 2.5° (the teacher's sighting rule); bearing and distance on those frames | The same labels the CNN is trained on, so the two compete like for like. |
| **Walls and drops** from the CNN's clearance output, for both eyes | Not the research question; it holds the navigator's inputs equal. Stated as a limitation. |
| **Data:** levels 1–4, as many scenes per level as a learning curve says the task needs (E2); the same splits for both models | A measured size, not an arbitrary one. The scene, not the frame, is the unit. |
| **Input:** every ommatidium drives its own connectome column, one to one (E1) | The reconstruction has one column per ommatidium (879 and 892 against 863). Where its photoreceptors are missing, the column's own cells are driven with measured-average weights (Lappalainen et al. 2024). The input is then like for like with the CNN's. |
| **The threshold** is selected on the validation split | It is never tuned on live runs. |
| **Final numbers come from held-out live seeds** (1001–1003), never used in development | Development uses seed 777. Reporting on scenes the method was tuned on would overstate it. |

**The last 48 hours:** priorities and the GPU schedule are in [DEADLINE.md](DEADLINE.md).

## Issues, in order

Each issue has a gate. A failed gate triggers the fallback named in the issue, logged as a
decision; no issue is skipped.

| # | Issue | Gate | Status |
|---|---|---|---|
| [E1](E1.md) | **Map the eye onto the connectome's full column grid:** 879 and 892 columns against 863 ommatidia per side; one-to-one matching; every column driven, with measured-average weights where the photoreceptors are not reconstructed | 1,726 of 1,726 ommatidia drive the connectome; tests | **done** (ADR 0039) |
| [E1b](E1b.md) | **Photoreceptor identity:** column assignment by all partners, capped at 6/1/1; no inert edge cells; template subtypes (pale, yellow, rim) from the eye with per-subtype wiring; one pale/yellow map for eye and brain; approximations stated | Tests; subtype agreement reported; drive parity between template and real columns | **done** except one pale/yellow map (open, user's call) |
| [E1c](E1c.md) | **One pale/yellow map for eye and connectome:** the eye's subtypes from this fly's reconstructed R7/R8 (fly-vision code unchanged; one lattice provider for all 11 call sites) | Agreement from 53% to the non-conflicting share; tests | **done**: 94% (the rest at the rim boundary) |
| [E1d](E1d.md) | **One standard set of perception metrics:** detection, azimuth, elevation and 3D angle errors on every in-view frame, mean/median/p90, by distance; used by every model and report | Definitions confirmed by the user; every report uses the module | **done** (ADR 0040) |
| [E2](E2.md) | **How many scenes per level (1–4):** a learning curve on the CNN, then generation in batches | N per level, from the curve's stopping rule set in advance | open |
| [E3](E3.md) | Build the connectome perception: the visible label, the visual-only model, the merged cache, perception-only live wiring, live-path parity | Tests; parity between the training path and the live path | open |
| [E4](E4.md) | Train it: a pilot for the step cost, then the full budget | Loss falls; no saturation | open |
| [E5](E5.md) | Offline gate against the CNN, plus the hold test | Standard metrics (ADR 0040): detection ≥ 0.95 per distance band 0–16, false alarms ≤ 5%, median azimuth error ≤ 10° on all in-view frames, no collapse | open |
| [E6](E6.md) | Live development runs (seed 777): level 1, then levels 2–4 | Level 1 ≥ 19/20, aiming for 20/20 | open |
| [E7](E7.md) | Final evaluation on held-out seeds, then the write-up | Every condition with intervals; ADR 0041, results, presentation | open |
| [E8](E8.md) | Could, only after E7 | — | open |

## Already done and kept

- **#52 reach rule:** the eye within 1.5 blocks of the honey block, honey in view (48f92a5).
- **The modular design (ADR 0038):** `ReadoutPerception` (adapter), `CompositePerception`
  (honey from one perception, walls from another), the factory (c411bb1).
- **`diagnose-perception`:** detection by floor, distance and size, coverage, failure frames
  (19e82e4).
