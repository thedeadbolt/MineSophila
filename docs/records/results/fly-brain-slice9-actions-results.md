# Slice 9: action imitation and component knockouts

The connectome model imitates the teacher's motor commands from the release of its
steering-output neurons. This closes Slice 9's exit criterion: offline memory and action
imitation, with documented ablations.

Memory results (compass integrator, goal store) are in `connectome-clip-memory-results.md`.
Decisions are in `fly-brain-decision-log.md` (2026-11-24).

## Setup

- **Data:** level 3, batch B, slice 1. The test split has 48 clips, with 1,511 visible and
  1,861 hidden frames carrying a teacher command. The teacher keeps acting on the honey's true
  position while it is hidden, so hidden frames test memory.
- **Model:** the 9i model (v5: fitted compass, fan-shaped-body goal circuit, release readout)
  plus an action head.
  - The head is a linear map from the z-scored release of the 36 steering-output neurons
    (DNa02, DNb01, LAL…) to `forward`, `turn_rate` and `pitch_rate`.
  - It stands in for the ventral nerve cord.
  - It is trained jointly with localisation (weight 1) on visible and hidden frames.
  - Training uses the GPU, batch 20, 400 steps, starting from the level-1 checkpoint.
- **Scores:**
  - mean absolute error per command;
  - **turn-direction agreement**, the fraction of frames where the teacher turns faster than
    1°/tick and the prediction has the same sign;
  - a constant baseline that always predicts the mean.
- **Controls:** a GRU (64 units) trained on the same frames, three seeds each.
  - "With motion" also sees egocentric motion. The teacher turns smoothly, so this control can
    mostly repeat its last turn, which flatters it.
  - "Vision only" is the fair comparison.

## Results, level 3 test

Turn MAE is in degrees per tick.

| Model | Hidden / visible bearing | Turn right way, visible / hidden | Turn MAE, visible / hidden | Forward MAE, visible |
|---|---:|---:|---:|---:|
| Constant baseline | – | – | 4.72 / 6.12 | 0.385 |
| GRU, vision only | – | **80% / 69%** | **3.74 / 5.09** | 0.292 |
| GRU + motion (flattered) | – | 89% / 88% | 2.12 / 2.62 | 0.126 |
| Connectome, graded | 54.0° / 43.2° | 76% / 61% | 4.28 / 5.97 | 0.379 |
| Connectome, threshold steering outputs | 58.3° / 43.1° | 75% / 61% | 4.17 / 5.83 | 0.371 |
| Connectome, spiking steering outputs | 71.6° / 43.8° | 49% / 48% | 4.67 / 6.10 | 0.393 |
| Action head on visual projection (shortcut) | 55.3° / 43.1° | 64% / 63% | 4.99 / 5.98 | 0.377 |
| **Connectome, threshold FB goal circuit + steering outputs** | **51.9° / 38.4°** | 73% / **69%** | 4.16 / 5.56 | 0.378 |

- **Best model: `fb-threshold`.** It has threshold neurons in the fan-shaped-body goal circuit
  and the steering outputs (`runs/actions-v2-fb-threshold/`).
  - On hidden frames it matches the vision-only GRU on turn direction (69%).
  - It gives the best connectome bearing so far: 51.9° hidden and 38.4° visible, against 54.0°
    and 43.2° for the 9i model.
- **The central-complex route steers better than a shortcut.** An action head reading the 9,201
  visual-projection neurons directly turns the right way less often on visible frames (64%
  against 73–76%).
- **Spiking failed for a known reason.** The thresholds start at −0.1, below rest, and
  steering-output activity moves only about 1e-4. So every spiking neuron fires on every
  transition and its release is constant. The spiking run for the fan-shaped body was skipped
  for the same reason. Fixing it needs the circuit's activity rescaled and is deferred.
- **Forward and pitch are barely learned.** Forward speed is mostly near constant in these
  clips, and pitch follows the honey's elevation, which the steering outputs do not carry.
  Turning is the command that matters for search.
- **The scale fix was needed.** Without z-scoring, the head stayed at the constant baseline
  (49% turn agreement) because descending release varies by only about 1e-4 (7d4e3ff).

## Knockouts, level 3 test (`knockout-actions`)

Silenced neurons release nothing, so they reach no synapse, readout or action head. They are
silenced at evaluation in the trained `fb-threshold` model.

| Silenced | Neurons | Hidden / visible bearing | Turn right way, visible / hidden | Turn MAE, visible / hidden |
|---|---:|---:|---:|---:|
| none | – | 51.9° / 38.4° | 73% / 69% | 4.16 / 5.56 |
| PFL3 | 24 | 58.5° / 42.8° | 74% / 70% | 4.17 / 5.50 |
| PFL1–3 | 50 | 68.8° / 33.4° | **57% / 51%** | **6.19 / 7.97** |
| FC2 (goal) | 92 | 70.0° / 61.5° | 68% / 69% | 5.07 / 5.87 |
| EPG (compass) | 46 | 69.5° / 34.8° | **55% / 51%** | **6.87 / 7.73** |
| DNa02 | 2 | 52.4° / 37.6° | 74% / 68% | 4.16 / 5.56 |

- **Steering is causally carried by the compass and the PFL comparison neurons.** Silencing
  either drops hidden-frame turning to chance, with errors above the constant baseline. This
  is the route the fly uses: EPG heading and the FC2 goal, compared by PFL, sent to the
  steering outputs.
- **PFL3 alone is not necessary.** PFL1 and PFL2 carry the steering signal without it, which
  matches the redundancy of the real PFL population.
- **FC2 matters for bearing (hidden error up 18°) and visible turning,** but not for hidden
  turning. The goal store itself is still unused (9i).
- **Odd effect:** silencing EPG or PFL *improves* visible bearing (to about 33–35°). The heading
  signal seems to interfere with the readout's egocentric bearing while the honey is in view.
- The graded model shows the same pattern, less strongly (decision log, 2026-11-24).

## Levels 1 and 2

Running now with `fb-threshold`. Results will be added here with the GRU controls.

## Deferred

- Spiking components: rescale activity, re-fit the thresholds above rest.
- Threshold or spiking compass (needs an integrator re-fit) and visual projection (needs a
  level-1 retrain).
- Goal-store write-path fit.
- Outcome-weighted imitation.
- One GPU result checked against the CPU.
