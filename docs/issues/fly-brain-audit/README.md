# Fly-brain audit (issue tree)

> **Historical (2026-11-26).** The fixes below were made; the fb-threshold model this audit
> examined was later replaced (see the [approach tree](../fly-brain-approach/README.md) and the
> [endgame](../endgame/README.md)). Line numbers refer to the commit named below.

An audit of the fly-brain connectome model on 2026-11-26, after the hard reset of 2026-11-25
(`docs/science/fly-brain-decision-log.md`). The agreed plan: the fb-threshold connectome
(`configs/connectome-clips-central-complex-actions-fb-threshold-v1.json`) with raw receptor
input (`input_transform: "receptor"`), a CNN + GRU ceiling from raw pixels, a GRU control on raw
receptors, body senses only, and new hybrid-teacher clip datasets, level 1 first.

The audit asked where the honey's position, or the teacher's command, can still reach a model;
whether the receptor path works end to end; whether the objective, the evaluation and the
comparisons are fair; and how faithful the connectome is. Nothing was changed or run, apart from
reading the new level-1 smoke dataset (`/mnt/fastvault/minesophila/datasets/hybrid-l1-smoke4`)
for issue 1. No archived data was used.

Line numbers refer to commit `aff3890`. Python paths are under `packages/fly-brain/src/fly_brain/`,
Java paths under `packages/honey-factory/src/main/java/io/github/thedeadbolt/honeyfactory/`
(the control server under `src/client/java/…/client/control/`).

Each child issue gives the problem, where it is in the code, its effect, the proposed fix and
when it is done. They are kept here until they are mirrored on GitHub.

| # | Issue | Severity | Status | GitHub |
|---|---|---|---|---|
| [1](01.md) | Clip targets are paired with the frame and senses recorded after the command ran | high | fixed | not yet |
| [2](02.md) | The receptor input path cannot run: caches, live runs and both controls are missing | high | fixed | not yet |
| [3](03.md) | Nothing stops a spatial-coverage cache from training a "receptor" model | high | fixed | not yet |
| [4](04.md) | The eye is wired to the photoreceptors by body-ID order, so the image is scrambled | high | fixed | not yet |
| [5](05.md) | Learned maps outside the connectome carry vision to steering | medium | fixed | not yet |
| [6](06.md) | Body senses predict the teacher's turn, and the GRU control still gets the last command | medium | fixed | not yet |
| [7](07.md) | Training targets ask for what the fly cannot know | medium | fixed | not yet |
| [8](08.md) | Level-1 imitation is mostly no-honey search frames | medium | fixed | not yet |
| [9](09.md) | Connectome and GRU reports do not compare like with like | medium | fixed | not yet |
| [10](10.md) | The compass gains were fitted on archived data and are stuck at the cap | medium | fixed | not yet |
| [11](11.md) | Far honey is below one ommatidium, and detectability has not been measured | medium | fixed | not yet |
| [12](12.md) | Live evaluation tests one easy case and its report leaves out how it was run | medium | fixed | not yet |
| [13](13.md) | Training frames are lossy video, live frames are not | low | wontfix | not yet |
| [14](14.md) | Required inputs and config paths still point at archived data | low | fixed | not yet |

What was checked and found clean:

- The connectome's clip batch adds only the PEN yaw-rate port and the touch port to the eye's
  port values (`cli.py:4136-4178`). It does not get `last_command`, the honey's position, or the
  presence and bearing labels.
- Live, the eye mask is always empty (`live/encoder.py:85-87`). The truth only scores the episode
  and turns the body before the start (`live/episode.py:157-190`, `193-229`).
- `ActionMapper` only clips commands to the motor limits (`live/actions.py`). The avoidance
  reflex is off by default and needs a clearance head, which fb-threshold does not have.
- Splits are by scene, set by the generator (`ClipGenerator.java:671`, `811`).
