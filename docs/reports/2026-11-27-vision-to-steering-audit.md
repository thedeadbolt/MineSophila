# Vision to steering: why the fly brain does not steer yet (2026-11-27)

The first two level-1 steering runs of the fly brain (issue #50, runs 1 and 2) see the honey
but do not steer toward it. This report gathers what the runs measured, what NeuroMechFly v2,
fly biology and machine learning say about it, and audits our model against all three. The
fixes are tracked in [the issue tree](../issues/fly-brain-vision-steering/README.md).

## What the runs measured

Level 1, test split. Turn agreement is the share of turning frames where the model turns the
same way as the teacher. Reversals are turning frames whose turn has the other sign from the
clip's previous turn.

| Model | All frames | Honey visible | Visible, reversals | Approach clips |
|---|---|---|---|---|
| Fly brain, calibrated (run 1) | 0.62 | 0.56 | 0.50 | 0.57 |
| Fly brain, uncalibrated (run 2) | 0.59 | 0.51 | 0.53 | 0.51 |
| Blind GRU (3 seeds) | 0.78 | 0.73 | 0.57 | 0.90 |
| Receptor GRU (3 seeds) | 0.71 | 0.83 | 0.56 | 0.76 |
| CNN + GRU on the fly-eye image (3 seeds) | 0.84 | 0.96 | 0.81 | 0.94 |
| CNN + GRU on the RGB panorama (3 seeds) | 0.87 | 0.98 | 0.91 | 0.97 |

- **The fly brain sees.** Run 1's honey readout detects the honey at a balanced accuracy of
  0.92, with a mean bearing error of 36°.
- **It does not steer.** Its turn agreement is at chance, below the blind model.
- **The CNN on the fly-eye image reaches 0.96.** The fly's eye carries enough to steer by,
  and a convolution-like architecture uses it. The fly's optic-lobe columns share one gain
  per cell-type pair across columns, which is the same weight sharing.

### Diagnosis

The cause was traced, not guessed:
1. `probe-stage-signal` on the trained run found the PFN vector inputs at a mean |state|
   of 10.6. They began at about 0.1. Release saturates at 0.5, so the honey-side AUC was
   0.51 there, and 0.56 at the steering outputs.
2. Training clips show it too: PFN mean |state| went from 0.08 at the start to 8.1 after
   training. The test clips are not the cause.
3. Training moved every connectome parameter by under 5%. Resetting one parameter group at
   a time to its start value:
   - resetting the **egocentric weights** alone brings the PFNs back to 0.18;
   - applying only the trained egocentric weights to the start brain pushes the PFNs to 5.2;
   - resetting the plasticity, the gains, the release thresholds or the type parameters
     changes nothing.
4. The egocentric projection (audit 5) is a learned map outside the connectome. Each
   transition it reads all 9,201 VPNs into a 2-vector, the honey's bearing, and adds it to
   every PFN as a sine pattern over the columns. Nothing bounds it. Its weights grew about
   20-fold, from at most 0.004 to 0.083.
5. The honey readout also reads the steering neurons, downstream of the PFNs. A saturated
   PFN layer carries "honey present" (presence AUC 0.83–0.91 at the end of the circuit) but
   not "which side". Training found that shortcut. The readout's weights grew from at most
   0.34 to 44, compensating for near-constant features.

On the same 24 test clips, untrained against trained:

| Stage | Side AUC untrained | Side AUC trained |
|---|---|---|
| Photoreceptors | 0.74 | 0.74 |
| Optic-lobe columns | 0.57 | 0.61 |
| VPNs | 0.54 | 0.54 |
| PFN vector inputs | 0.68 | 0.51 |
| Steering outputs | 0.69 | 0.56 |

Training does not degrade the optic lobe. The honey's side is lost between the eye and the
VPNs even untrained (the honey is small and often far on level 1). Training then destroys
it in the central complex. Caveat: the probe compresses each stage to 256 random
projections, which dilutes large stages.

## NeuroMechFly v2 and vision

From the paper (Wang-Chen et al., Nature Methods 2024), pages 5–10:
- **Eye:** a colour camera per eye, binned into 721 ommatidia per eye on a hexagonal grid,
  270° combined field with 17° of binocular overlap. Yellow and pale ommatidia take the green
  and blue channels.
- **Object tracking:** a hand-written rule. The object's centroid azimuth on each retina is
  mapped linearly and capped to a 2-number descending turn command for the leg controller.
  No learning.
- **Obstacle and odour task:** a hexagonal CNN, trained supervised, extracts object direction,
  distance and size. An MLP trained with reinforcement learning outputs the descending
  command.
- **Fly following:** the pretrained, connectome-constrained optic-lobe model (flyvis,
  Lappalainen et al. 2024), frozen. Activity of T1–T5, all Tm and all TmY types is decoded
  into the leading fly's position, which sets the descending turn signal. It also worked
  with the subset feeding LC9 and LC10.
- **Head stabilisation was crucial** for following over rough terrain.
- **The central brain is not modelled.** The gap between the optic lobe and the descending
  neurons is a decoder and a rule.

No one has published vision driving goal-directed behaviour through a whole-brain
connectome. The Eon Systems demo (2026; company-reported) and FlyGM (2026) drive a virtual
fly body from the connectome without vision.

## Biology

- **Orienting to a seen object is direct.** In courtship pursuit, LC10a visual projection
  neurons drive turning toward the female, through the lateral accessory lobe to descending
  neurons (Hindmarsh Sten et al., Nature 2021). Object information is distributed across many
  LC types (Cowley et al., Nature 2024).
- **DNa02 is the main fast-steering descending neuron.** Its inputs come from the
  head-direction system and from sensory pathways (Rayshubskiy et al., eLife).
- **The central complex steers to a goal held in memory.** FC2 holds the goal, and PFL3
  compares it with the heading from EPG to steer through DNa02 (Mussells Pires et al.;
  Westeinde et al.; Nature 2024).
- **PFNs carry the fly's own movement,** in body coordinates (Lu et al., Nature 2024; Lyu et
  al., Nature 2022), not the position of a seen object. Our egocentric map put a seen
  object's bearing into the PFNs, which is not biological.
- **Flies hold their heads fairly level.**

## Machine learning

Three textbook problems stacked:
1. **Shortcut learning through an unconstrained side path.** The honey readout's easiest
   win was to drive the PFNs hard whenever the honey was visible. That met the auxiliary goal
   and destroyed what steering needed (Geirhos et al. 2020). An auxiliary loss can help early
   and hurt later; one fix is to gate it on agreement with the main task's gradient.
2. **Saturation kills gradients** (Glorot and Bengio 2010).
3. **A readout compensating for broken features:** its weights grew 100-fold.

The standard fixes:
- bound or normalise side inputs, or remove them;
- constrain free parameters (weight decay, max-norm, a separate learning rate);
- balance auxiliary losses;
- read from a richer layer;
- monitor saturation during training;
- with little data, pretrain the perception stage and keep it fixed.

## Audit

| Part | Ours | Verdict | Issue |
|---|---|---|---|
| Eye | 1,726 ommatidia × R1–6/R7/R8 | Comparable to NeuroMechFly and the real fly | — |
| Optic lobe | Connectome columns, trained end to end | Not degraded by training. The honey's side is weak at the VPNs on level 1 | [4](../issues/fly-brain-vision-steering/04.md) |
| Vision to steering | Egocentric map into PFNs → central complex → 36 steering outputs | Not biological. It saturates the PFNs | [1](../issues/fly-brain-vision-steering/01.md) |
| Steering head | Reads the 36 central-complex output neurons | Misses the direct visual route to the descending neurons | [2](../issues/fly-brain-vision-steering/02.md) |
| Honey readout | Reads the steering neurons | Drives the shortcut | [3](../issues/fly-brain-vision-steering/03.md) |
| Head pitch | Learned without any head-angle sense | Drifts (#35). NeuroMechFly and biology hold the head steady | [5](../issues/fly-brain-vision-steering/05.md) |
| Monitoring | Problems found only after 2.5 h | No saturation monitor in training | [6](../issues/fly-brain-vision-steering/06.md) |
| Stage probe | 256 random projections per stage | Dilutes large stages | [7](../issues/fly-brain-vision-steering/07.md) |
| Dynamics | Calibrated, stable (radius 0.98), clipped gradients | Fine | — |
| Comparisons | Blind, receptor GRU, CNN on fly-eye, CNN on panorama, 3 seeds | Fine. The CNN on the fly-eye image is close to NeuroMechFly's approach | — |

## Sources

- [NeuroMechFly v2 (PubMed)](https://pubmed.ncbi.nlm.nih.gov/39533006/);
  [postprint](https://epfl.ch/labs/ramdya-lab/wp-content/uploads/2024/08/NMF2_postprint.pdf)
- [FlyGM (arXiv 2602.17997)](https://arxiv.org/abs/2602.17997);
  [The Register on the Eon Systems demo](https://www.theregister.com/2026/03/16/digital_fruit_fly_brain_model/)
- [Hindmarsh Sten et al. 2021](https://www.nature.com/articles/s41586-021-03714-w);
  [Cowley et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11136655)
- [Rayshubskiy et al., eLife](https://elifesciences.org/articles/102230)
- [Mussells Pires et al. 2024](https://pubmed.ncbi.nlm.nih.gov/38326612/);
  [Westeinde et al. 2024](https://www.nature.com/articles/s41586-024-07039-2.pdf)
- [Lu et al. 2024](https://pubmed.ncbi.nlm.nih.gov/34912123/);
  [Lyu, Abbott and Maimon](https://www.biorxiv.org/content/10.1101/2020.12.22.423967.full.pdf)
- [Adapting auxiliary losses using gradient similarity](https://arxiv.org/pdf/1812.02224)
