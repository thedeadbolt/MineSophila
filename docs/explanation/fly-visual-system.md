# The *Drosophila* visual system

A fruit fly's compound eye samples the world through many small facets called
*ommatidia*. Each facet pools light from a small region of the visual field. MineSophila
uses this arrangement to turn a Minecraft panorama into 1,726 sets of three receptor
signals. Those signals feed the models compared in the [experiments](reading-the-results.md).

The values below give approximate biological context. For the exact simulation settings,
see the [eye model assumptions](../../packages/fly-vision/docs/assumptions.md).

## Compound eye

- About 750–800 **ommatidia** per eye in a hexagonal lattice, covering a wide field of view.
- Interommatidial angle is about 5°, so spatial resolution is very low compared with
  human vision.
- Each ommatidium has 8 photoreceptors, **R1–R8**.

## Photoreceptors

| Receptor | Rhodopsin | Peak sensitivity | Role |
|---|---|---|---|
| R1–R6 (outer) | Rh1 | ~480 nm (broadband, blue-green) | Achromatic, motion vision |
| R7 pale | Rh3 | ~345 nm (UV) | Colour vision |
| R8 pale | Rh5 | ~440 nm (blue) | Colour vision |
| R7 yellow | Rh4 | ~375 nm (UV) | Colour vision |
| R8 yellow | Rh6 | ~510 nm (green) | Colour vision |
| R7/R8 dorsal rim area | Rh3 | UV | Polarised-light detection (skylight) |

- About 30% of ommatidia are *pale* and about 70% are *yellow*, with a random distribution.
- R7 and R8 share an optical path and provide paired signals for colour comparison.

## Ocelli

- Three simple eyes on top of the head, expressing **Rh2** (~420 nm).
- Low spatial resolution. Proposed roles include flight stability and detection of the
  horizon or light levels.

## From game colours to receptor signals

Minecraft renders red, green and blue values. The simulation treats those colours as
light from three modelled display primaries. By default, the eye shifts the pigment
curves from the 300–600 nm range to 420–650 nm so that the R7 channel can respond
to the rendered image. Its response mainly reflects the blue primary, and the remap
also makes the simulated eye sensitive to red. The `--spectral physical` option instead
evaluates the curves at their measured peaks. The image remains an RGB render in both
modes. This experiment models neither skylight polarisation nor the ocelli. See the
[spectral remapping decision](../adr/0021-spectral-remap.md).

## From the eye to a circuit model

The eye model describes what light the facets sample. A connectome describes which
neurons connect to each other. MineSophila uses the male fruit-fly reconstruction
MaleCNS v1.0 to build the circuit that processes the simulated receptor signals. The
separate FlyWire dataset maps the brain of a female fly and appears below as background
reading. See the [MaleCNS data reference](../reference/malecns-v1-data.md) and
[eye-to-circuit alignment](../adr/0039-eye-on-the-full-column-grid.md).

## Background reading

- Salcedo et al., 1999, *Journal of Neuroscience*, on fruit-fly pigment sensitivity.
- Dorkenwald et al., 2024, *Nature*, on the FlyWire whole-brain connectome.
- Matsliah et al., 2024, *Nature*, on optic lobe cell types and wiring.
- [FlyWire](https://flywire.ai/)
