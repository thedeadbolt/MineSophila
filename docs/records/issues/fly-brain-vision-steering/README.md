# Fly-brain vision to steering (issue tree)

> **Superseded (2026-11-28).** The statuses below are as last recorded. Staged vision (issue 4)
> was trained; the end-to-end steering model these issues served was then replaced by modular
> navigation ([ADR 0038](../../../adr/0038-modular-navigation.md), [navigation A](../navigation/A.md))
> and the [endgame](../endgame/README.md), whose "why the connectome perception failed" section reviews this tree's
> runs.

Opened on 2026-11-27 from [the vision-to-steering audit](../../reports/2026-11-27-vision-to-steering-audit.md).
The first level-1 steering runs see the honey (detection 0.92 balanced accuracy) but steer at
chance (turn agreement 0.56 on visible frames, below the blind model's 0.73). Each issue ends
with a **Resolution** section when it is fixed. The run plan is GitHub #50.

| # | Issue | Severity | Status | GitHub |
|---|---|---|---|---|
| [1](01.md) | The egocentric map saturates the PFNs and is not biological | critical | config applied, awaiting the trained run | not yet |
| [2](02.md) | Steering reads only the central complex, not the descending neurons | high | config applied, awaiting the trained run | not yet |
| [3](03.md) | The honey readout on the steering neurons drives a shortcut | high | config applied, awaiting the trained run | not yet |
| [4](04.md) | The honey's side is lost between the eye and the VPNs: staged vision | high | implemented, stage 1 next | not yet |
| [5](05.md) | Head pitch is learned without a sense of head angle | medium | fixed | #35 |
| [6](06.md) | No saturation monitor during training | medium | fixed | not yet |
| [7](07.md) | The stage probe's random projection dilutes large stages | low | fixed | not yet |

**Order.** 6 first (so later runs are watched), then 1, 2 and 3 together (configuration),
then 4 (stage 1, then stage 2), then 5. 7 improves the measurements and is not blocking.
