---
theme: default
title: MineSophila
author: Rafael Correia and João Moutinho
colorSchema: dark
aspectRatio: 16/9
canvasWidth: 1200
---

<main class="title-slide">
  <HiveWingFrame />
  <section class="title-lockup">
    <h1>Mine<span>Sophila</span></h1>
    <div class="authors">
      <span class="authors-label">Authors</span>
      <div class="author-names">
        <span>Rafael Correia</span>
        <span>João Moutinho</span>
      </div>
    </div>
  </section>
  <div class="mark-stage"><HoneyOrbit /></div>
</main>

<!--
MineSophila started with a simple idea: put a fly in Minecraft and ask whether it could find honey.
-->

---
title: The Premise
---

<main class="premise-slide">
  <img
    class="premise-scene"
    src="/assets/level4-premise-s000015-c00-f000.png"
    alt="Generated Level 4 Minecraft courtyard with a partially enclosed honey target"
  />
  <div class="premise-shade" aria-hidden="true"></div>

  <section class="premise-copy">
    <span class="premise-kicker">The premise</span>
    <h2>Can a <em>fly</em> find<br>honey in Minecraft?</h2>
    <p>We model the fly’s eye and test how much two vision models can recover from it.</p>
  </section>

  <div v-click="1" class="target-callout" aria-label="The generated scene's honey target">
    <span class="target-ring"></span>
    <span class="target-line"></span>
    <span class="target-label"><small>TARGET</small>Honey block</span>
  </div>

  <section v-click="2" class="premise-system" aria-label="Presentation sections">
    <header>
      <small>PROJECT PATH</small>
    </header>
    <div class="premise-rail">
      <div class="premise-stage is-biology">
        <span class="stage-dot"></span>
        <small>BIOLOGY</small>
        <strong>Eye and wiring</strong>
      </div>
      <div class="premise-stage is-world">
        <span class="stage-dot"></span>
        <small>WORLD</small>
        <strong>Minecraft scene</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>SEE</small>
        <strong>Compound eye</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>PROCESS</small>
        <strong>CNN and MaleCNS</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>ACT</small>
        <strong>Navigation tests</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>INSPECT</small>
        <strong>Matched replay</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>ANNEX</small>
        <strong>Reference slides</strong>
      </div>
    </div>
  </section>

  <span class="scene-provenance">LEVEL 4 · S000015-C00 · RAW RGB</span>
</main>

<!--
Reveal the honey block in the Level 4 scene. We ask how much the fly-eye image
tells us about the target, then compare a CNN and a model built from the fly’s
visual wiring. The replay at the end shows how the predictions affect movement.
-->

---
title: Section · Biology
---

<SectionDivider section="biology" />

---
title: The Compound Eye
---

<main class="biology-slide">
  <header class="biology-heading">
    <span class="section-kicker">01 · Biology</span>
    <h2>Each facet samples light<br>from a <em>different direction</em></h2>
  </header>
  <section class="eye-anatomy" aria-label="Compound-eye field of view and ommatidium anatomy">
    <article class="field-card">
      <div class="fov-visuals" aria-hidden="true">
        <div class="field-ring">
          <div class="field-head">
            <span class="field-eye left"><i v-for="n in 15" :key="`l${n}`"></i></span>
            <span class="field-eye right"><i v-for="n in 15" :key="`r${n}`"></i><i class="selected-facet"></i></span>
            <span class="field-wing left"></span>
            <span class="field-wing right"></span>
            <span class="field-body"></span>
          </div>
          <span class="facet-definition">ONE FACET = ONE OMMATIDIUM</span>
          <span class="field-forward">FRONT</span>
          <span class="field-rear">SMALL REAR BLIND REGION</span>
          <span class="field-angle">≈310°</span>
        </div>
        <div class="vertical-ring">
          <span class="vertical-head"></span>
          <b>≈160°</b>
          <i class="vertical-up">+90°</i>
          <i class="vertical-down">−70°</i>
          <small>VERTICAL</small>
        </div>
      </div>
      <div class="field-copy">
        <small>THE COMPOUND EYE</small>
        <strong>The lens is the visible facet</strong>
        <span>Together the two eyes cover a wide field with a gap behind the fly.</span>
      </div>
    </article>
    <span class="facet-zoom" aria-hidden="true"><i></i></span>
    <article class="ommatidium-card ommatidium-simple">
      <div class="ommatidium-visual" aria-hidden="true">
        <svg class="ommatidium-cutaway" viewBox="0 0 240 330">
          <path class="cutaway-lens" d="M42 49 Q120 -8 198 49 L188 74 Q120 48 52 74 Z" />
          <path class="cutaway-cone" d="M60 77 Q120 52 180 77 L160 122 Q120 101 80 122 Z" />
          <path class="cutaway-pigment" d="M51 73 L79 121 L91 271 L68 286 L37 110 Z" />
          <path class="cutaway-pigment" d="M189 73 L161 121 L149 271 L172 286 L203 110 Z" />
          <path class="cutaway-cell cell-left-outer" d="M79 112 L98 119 L101 273 L84 284 Z" />
          <path class="cutaway-cell cell-left-inner" d="M99 116 L112 120 L113 273 L102 280 Z" />
          <path class="cutaway-cell cell-right-inner" d="M141 116 L128 120 L127 273 L138 280 Z" />
          <path class="cutaway-cell cell-right-outer" d="M161 112 L142 119 L139 273 L156 284 Z" />
          <rect class="rhabdomere outer-rhabdomere" x="88" y="126" width="7" height="137" rx="3" />
          <rect class="rhabdomere outer-rhabdomere" x="145" y="126" width="7" height="137" rx="3" />
          <rect class="rhabdomere r7-rhabdomere" x="116" y="126" width="9" height="62" rx="4" />
          <rect class="rhabdomere r8-rhabdomere" x="116" y="190" width="9" height="73" rx="4" />
          <path class="cutaway-axon" d="M89 280 C89 306 89 313 88 329 M106 278 C106 306 108 313 108 329 M132 278 C132 306 130 313 130 329 M151 280 C151 306 151 313 152 329" />
        </svg>
        <div class="ommatidium-section">
          <i v-for="n in 6" :key="n" class="section-r16"></i>
          <i class="section-r7">7</i>
          <i class="section-r8">8</i>
        </div>
      </div>
      <div class="ommatidium-copy">
        <small>ONE OMMATIDIUM</small>
        <strong>One lens · eight photoreceptors</strong>
        <div class="receptor-key">
          <span class="key-r16"><b>R1–6</b>contrast · motion</span>
          <span class="key-r7"><b>R7</b>ultraviolet</span>
          <span class="key-r8"><b>R8</b>blue · green</span>
        </div>
        <div class="phototransduction">
          <b>Phototransduction</b>
          <span>Light activates rhodopsin, opening ion channels and changing the cell’s voltage.</span>
        </div>
      </div>
    </article>
  </section>
  <section class="eye-facts" aria-label="Key compound-eye quantities">
    <div><strong>≈750–800</strong><span>ommatidia per eye</span></div>
    <div><strong>≈5°</strong><span>inter-ommatidial angle</span></div>
    <div><strong>≈310° H · ≈160° V</strong><span>combined field of view</span></div>
    <div><strong>8</strong><span>photoreceptors per ommatidium</span></div>
  </section>
  <footer class="biology-source">
    Biological values are approximate · Zhao et al., Nature 2025 · eLife 2015
  </footer>
</main>

<!--
This is the bridge from the camera model taught in computer vision. A conventional camera uses one
lens to form one image plane. A compound eye distributes the optics across hundreds of lenslets,
each aimed in a different direction. Zoom into one facet: its corneal lens directs light onto eight
photoreceptors. In the rhabdomere, absorbed light activates rhodopsin and a Gq/PLC cascade.
TRP and TRPL channels open and depolarize the cell, producing a graded voltage response.
R1–6 mainly support broad-band contrast and motion; the central R7/R8 pair carries spectral
information. The See section replaces the phototransduction cascade with a pigment catch and
explains what neural superposition lets us approximate.

Sources:
- https://elifesciences.org/articles/10721
- https://pmc.ncbi.nlm.nih.gov/articles/PMC12488493/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC5472182/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4646663/
-->

---
title: The Fly Connectome
---

<main class="eye-encoding-slide connectome-intro">
  <header class="eye-encoding-heading">
    <span class="section-kicker">01 · Biology</span>
    <h2>How we represent <em>the fly’s wiring</em></h2>
  </header>
  <section class="connectome-intro-body">
    <figure class="connectome-anatomy">
      <div class="connectome-anatomy-image">
        <img src="/assets/malecns-frontal.webp" alt="Frontal reconstruction of the adult male fly central nervous system, with the optic lobes flanking the central brain and the ventral nerve cord below" />
        <span class="connectome-optic-label">Optic lobe</span>
        <span class="connectome-central-label">Central brain</span>
        <span class="connectome-cord-label">Ventral nerve cord</span>
      </div>
      <figcaption>MaleCNS reconstruction · FlyEM and collaborators · CC BY 4.0</figcaption>
    </figure>
    <div class="connectome-data">
      <div class="connectome-scale">
        <div><b>166k</b><span>neurons</span></div>
        <div><b>124M</b><span>synaptic contacts</span></div>
      </div>
      <div>
        <h3>From electron microscopy to a directed graph</h3>
        <p>MaleCNS v1.0 maps one adult male fruit fly. Each arrow records synapses from a source neuron to a target neuron.</p>
      </div>
      <div class="connectome-edge" aria-label="Example structure of a directed edge">
        <span>Source neuron</span><span><small>synapse count</small><b>⟶</b></span><span>Target neuron</span>
      </div>
      <div>
        <h3>Data used by our model</h3>
        <p>Neuron IDs, cell types, neurotransmitter predictions and synapse counts for directed connections.</p>
      </div>
    </div>
  </section>
  <aside class="connectome-boundary">
    <strong>Wiring and activity</strong>
    <span>MaleCNS tells us which cells connect. Our model specifies how their activity changes over time.</span>
  </aside>
</main>

<!--
The adult male dataset covers the central brain, both optic lobes and the ventral nerve cord.
Electron microscopy allows the project to reconstruct individual cells and identify pre- and
postsynaptic sites. The flat files we use provide annotations and aggregated counts between
neurons. The scale figures are rounded publication estimates for the reconstruction, not counts
for our selected circuits or the raw flat-file rows. We select and simulate circuits later.
The gallery image shows the cord pivoted down for visibility. The image was cropped and resized.
Sources:
- https://doi.org/10.1016/j.cell.2026.08.015
- https://male-cns.janelia.org/download/
- https://male-cns.janelia.org/media/
- https://creativecommons.org/licenses/by/4.0/
-->

---
title: Section · World
---

<SectionDivider section="world" />

---
title: Why Minecraft?
---

<main class="eye-encoding-slide world-story-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">02 · World</span>
    <h2>Why we use <em>Minecraft</em></h2>
  </header>
  <section class="world-control-loop" aria-label="Tick-by-tick demo and why we chose Minecraft">
    <figure>
      <video controls loop muted playsinline preload="metadata" poster="/assets/world-tick-poster.webp" aria-label="Slowed Level 4 replay showing one observation per tick and the recorded forward and turn commands">
        <source src="/assets/world-tick-replay.mp4" type="video/mp4">
      </video>
      <figcaption><strong>Level 4 · recorded rollout</strong><span>One frame per tick · slowed 4×</span></figcaption>
    </figure>
    <div class="world-engine">
      <div><h3>Controlled scenes</h3><p>Vary obstacles and lighting, then use the same renderer and collision rules for each policy.</p></div>
      <div><h3>One observation per tick</h3><p>Honey Factory sends a command, advances the game one tick, then captures the settled view.</p></div>
      <div class="world-action-cycle">
        <strong>Send motor input</strong><span aria-hidden="true">↓</span>
        <strong>Advance one Minecraft tick</strong><span aria-hidden="true">↓</span>
        <strong>Get the next observation <b aria-hidden="true">↺</b></strong>
      </div>
    </div>
  </section>
</main>

<!--
The reason to simulate is that actions change the next observation. Fabric lets us reuse Minecraft's
working renderer, block geometry and collision physics while controlling what the game does and when
it advances. The lock-step controller sends one motor input per step, advances one server tick and
one player tick, then waits for the corresponding observation. Forward is a normalized input and
turn is a requested rate in degrees per tick. The replay comes from a recorded Level 4 rollout,
m12-2e pilot s000015-c00, ticks 100–138. It uses one settled frame per tick, displayed at 5 fps
instead of the nominal 20 game ticks per second. The on-screen values are the executed motor
commands recorded in the clip metadata.
-->

---
title: How We Generate Difficulty Levels
---

<main class="eye-encoding-slide world-story-slide world-level-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">02 · World</span>
    <h2>Four levels test <em>different visual challenges</em></h2>
  </header>
  <WorldLevelPicker />
</main>

<!--
The in-game generator reads JSON. Select a thumbnail to show a compact example configuration
for its preset. To try an example, save it with the name shown in the command and run the command
in a claimed dataset world. The examples demonstrate the presets used by their levels.
Difficulty selects a preset. For platform arenas, the JSON can set the arena dimensions and floor
blocks, and swap layout parts such as walls, clutter and look-alikes. Part settings control counts
and distance from the honey. These settings share the same capture and labeling pipeline. The
configuration can also set target balance, capture settings and, with a clips section, motion
generation. Weather and time of day can vary independently of the difficulty preset.
Seeds reproduce the layout, while moving weather particles can vary across captures.
Repeatable scenes let us compare models on matched conditions.
Level 1 and 2 thumbnails are crops from clips s000205-c00 and s000013-c03.
The Level 3 and 4 demo thumbnails are crops from actual Honey Factory panoramas, both using
dataset and world seed 2026103. Level 3 is s000001-v03 at tick 16000 in clear weather.
Level 4 is s000001-v00 at tick 6000 with rain. The Level 4 demo used a temporary plains biome
override in the arena world preset because the default void biome renders no rain particles.
-->

---
title: How We Capture and Label a View
---

<main class="eye-encoding-slide world-story-slide world-data-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">02 · World</span>
    <h2>From six views to <em>a panorama and a mask</em></h2>
  </header>
  <section class="world-data-flow" aria-label="Check the viewpoint, render six faces, and export a panorama and visibility mask">
    <article class="world-rays">
      <h3>Check line of sight</h3>
      <div class="world-ray-demo" aria-hidden="true">
        <i class="world-ray-origin"></i><i class="world-ray-wall"></i><i class="world-ray-target"></i>
        <i class="world-ray-clear"></i><i class="world-ray-blocked"></i>
        <span class="world-ray-camera-label">Camera</span><span class="world-ray-wall-label">Wall</span><span class="world-ray-honey-label">Honey</span>
      </div>
      <p><b>Ray casts</b> check whether a wall blocks the path from camera to honey.</p>
    </article>
    <span class="world-data-arrow" aria-hidden="true">→</span>
    <article class="world-faces">
      <h3>Render six cube faces</h3>
      <div class="world-cube-net" role="img" aria-label="Six cube face previews with hatching to mark the areas omitted during stitching">
        <img src="/assets/world-cube-illustration.webp" alt="" loading="eager" decoding="sync" />
        <span>Up</span><span>Left</span><span>Front</span><span>Right</span><span>Back</span><span>Down</span>
      </div>
      <p><b>90° per face</b><br><span class="world-face-key">Hatched areas are left out when stitching.</span></p>
    </article>
    <div class="world-data-arrow world-data-reproject"><span>Reproject<br>and stitch</span><b aria-hidden="true">→</b><small>Cover both eyes on one angular grid</small></div>
    <article class="world-data-output">
      <div>
        <h3>310° × 160° panorama</h3>
        <div class="world-output-panorama">
          <img src="/assets/level4-premise-s000015-c00-f000.png" alt="The same Level 4 view reprojected to a wide equirectangular panorama, with the honey marked." />
          <i class="eye-sample-ring" aria-hidden="true"></i>
        </div>
      </div>
      <div class="world-mask-pair">
        <img src="/assets/world-visible-mask.webp" alt="Detail of the actual target mask, with gold marking the visible honey pixels." />
        <div>
          <strong>88% of the honey is visible</strong>
          <small>3,735 visible pixels ÷ 4,254 pixels with occluders ignored</small>
          <small>Gold marks pixels that survive the depth test</small>
        </div>
      </div>
    </article>
  </section>
  <aside class="world-capture-note">
    <b>Visible fraction</b>
    <span>100% · fully visible</span><span>Between 0 and 100% · partly hidden</span><span>0% with target pixels behind an obstacle · fully occluded</span>
  </aside>
</main>

<!--
We know the target block's coordinates, so cheap ray casts screen candidate views and validate
occlusion fixtures. We draw the honey twice on the GPU. The visible mask depth-tests against the
scene. The unoccluded mask ignores scene occluders. Count the pixels in each mask and divide the
visible count by the unoccluded count. The example has 3,735 / 4,254 = 87.8%. Fully occluded means
zero visible pixels with a positive unoccluded count. The metadata also distinguishes an absent
target, an out-of-view target and a subpixel target. When the unoccluded count is zero, the ratio
is undefined. The masks are aligned with the 2,480 × 1,280 RGB panorama for training and testing.
The renderer takes six full square, 90-degree views from one position and frozen tick. The cube
previews use image content from the finished panorama, with hatching added to show what the
stitch leaves out. To stitch the views, we lay out the output over 310° horizontally and 160°
vertically. Each output pixel
represents a viewing direction, and a cached lookup finds where that ray hits a cube face.
RGB uses bilinear sampling; masks use nearest-neighbour sampling.
The measured 35 ms is for reprojection of RGB and masks, excluding GPU readback, rendering and
PNG encoding. The mask inset is a tinted crop of the matching visible-mask frame from the pilot clip.
Repo sources: packages/honey-factory/docs/m4-dataset-runner.md, m5-panoramic-capture.md,
m8-inspector-and-replay.md, m11-animal-like-control.md and spec.md.
-->

---
title: Section · See
---

<SectionDivider section="see" />

---
title: Spatial Encoding
---

<main class="eye-encoding-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">03 · See / spatial sampling</span>
    <h2>Which pixels feed <em>one ommatidium?</em></h2>
  </header>
  <section class="eye-sampling-flow" aria-label="From panorama pixels to samples on the compound eye">
    <figure class="eye-sampling-input">
      <figcaption><strong>Minecraft panorama</strong><small>2,480 × 1,280 · equirectangular</small></figcaption>
      <div class="eye-input-image">
        <img src="/assets/level4-premise-s000015-c00-f000.png" alt="Level 4 panorama with the centre of the sampled region marked in gold" />
        <i class="eye-sample-ring" aria-hidden="true"></i>
      </div>
      <p>Decode sRGB to <b>linear light</b> so the average reflects light intensity. Map each pixel to a viewing ray.</p>
    </figure>
    <div class="eye-sampling-link" aria-hidden="true"><span>Gaussian<br>weights</span><b>→</b><span>5° FWHM</span></div>
    <figure class="eye-sampling-output">
      <figcaption><strong>Samples on the compound eye</strong><small>same frame</small></figcaption>
      <div class="eye-output-image">
        <img src="/assets/fly-view-s000015-linear-rgb.png" alt="Left and right eye lattices with the corresponding sample circled on the right eye" />
        <i class="eye-sample-ring" aria-hidden="true"></i>
      </div>
      <p><b>One hexagon = one linear RGB triplet.</b><br>Shown in sRGB for display.</p>
    </figure>
  </section>
  <aside class="eye-sampling-math">
    <div>
      <strong>Weight nearby rays</strong>
      <span class="eye-equation">W<sub>ij</sub> ∝ e<sup>−θ<sub>ij</sub>² / (2σ²)</sup> ΔΩ<sub>j</sub></span>
      <p>Give more weight to rays near the facet’s direction. ΔΩ accounts for the angular area of each pixel.</p>
    </div>
    <div>
      <strong>Average the input pixels</strong>
      <span class="eye-equation">X<sub>eye</sub> = W X<sub>linear RGB</sub></span>
      <p>Each facet in view gets a weighted average. Reuse the weights for frames with the same camera and eye geometry.</p>
    </div>
  </aside>
</main>

<!--
Follow one real right-eye sample from this Level 4 frame. The rings mark its direction in the
panorama and the corresponding output facet. The panorama ring is a locator. The 5° figure is the
full width at half maximum of the angular Gaussian. Each valid row of W averages the nearby
linear-RGB pixels, correcting for the solid angle of each pixel. Geometry is cached by projection,
lattice and sampling settings. Each hexagon still carries RGB. Next we calculate its receptor catches.
-->

---
title: The Spectral Approximation
---

<main class="eye-encoding-slide eye-receptor-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">03 · See / spectral encoding</span>
    <h2>From linear RGB to <em>photoreceptor responses</em></h2>
  </header>
  <section class="eye-receptor-flow" aria-label="One linear RGB sample, its spectral calculation and three stored receptor responses">
    <article class="eye-triplet">
      <h3>One ommatidium</h3>
      <p>Linear RGB from the marked facet.</p>
      <div class="eye-sample-hex" aria-hidden="true"></div>
      <div class="eye-rgb-values" aria-label="Linear RGB values">
        <span>R <b>0.167</b></span><span>G <b>0.093</b></span><span>B <b>0.033</b></span>
      </div>
    </article>
    <span class="eye-flow-arrow" aria-hidden="true">→</span>
    <article class="eye-spectral-model">
      <h3>Estimate how much light each pigment absorbs</h3>
      <p>Model RGB as three Gaussian spectra, peaking at <b>610 / 545 / 465 nm</b>.</p>
      <div class="eye-equation">C<sub>kb</sub> ∝ ∫ S<sub>k</sub>(λ) P<sub>b</sub>(λ) dλ</div>
      <p>Multiply each pigment sensitivity <b>S</b> by each primary spectrum <b>P</b> and integrate.</p>
      <div class="eye-equation">a = C<sub>yellow</sub> x<sub>linear RGB</sub></div>
      <p>Use three rows of C for the pigments in this yellow facet.</p>
    </article>
    <span class="eye-flow-arrow" aria-hidden="true">→</span>
    <article class="eye-receptor-results">
      <h3>Three receptor responses</h3>
      <p>Yellow ommatidium</p>
      <dl>
        <div><dt>R1–6 <small>one Rh1 catch</small></dt><dd>0.090</dd></div>
        <div><dt>R7 <small>Rh4</small></dt><dd>0.021</dd></div>
        <div><dt>R8 <small>Rh6</small></dt><dd>0.108</dd></div>
      </dl>
    </article>
  </section>
  <aside class="eye-superposition" aria-label="Biological neural superposition and the model's single Rh1 catch">
    <div>
      <strong>Neural superposition</strong>
      <span>Six Rh1 cells in different facets view the same direction and feed one lamina cartridge.</span>
    </div>
    <span class="superposition-arrow" aria-hidden="true">→</span>
    <div>
      <strong>One Rh1 catch per direction</strong>
      <span>We treat those six catches as equal and store one value.</span>
    </div>
  </aside>
  <aside class="eye-uv-remap">
    <div>
      <strong>Minecraft RGB contains no UV band</strong>
      <p>We remap the pigment axis from <b>300–600 nm</b> to <b>420–650 nm</b>. The RGB primaries stay fixed.</p>
      <p>The remap changes this facet’s R7 response from <b>0.00005 to 0.021</b>.</p>
    </div>
    <figure class="eye-remap-plots">
      <div class="eye-remap-headings"><strong>Physical pigments</strong><strong>Visible remap</strong></div>
      <img src="/assets/pigment-remap.png" alt="Two wavelength plots with the same filled RGB primaries. The highlighted Rh4 sensitivity curve shifts from 375 nm in the physical model to 478 nm after remapping, overlapping the blue primary." />
      <figcaption>Wavelength (nm) · Lines show relative pigment sensitivity. Shaded peaks show the RGB primaries.</figcaption>
    </figure>
  </aside>
</main>

<!--
This is the same real right-eye sample as on the sampling slide. Yellow is the biological subtype
assigned by the lattice, independent of the displayed swatch colour. The full catch matrix has five
rhodopsin rows and three RGB columns. The coefficients share one normalization that makes the Rh1
catch of white equal to one. The yellow subtype selects Rh1, Rh4 and Rh6. Pale uses Rh1, Rh3 and Rh5.
The default pigment remap is affine, and the modeled RGB primaries stay fixed. This gives R7 a
visible-light proxy at the cost of departing from the biological sensitivity curves.
In the fly, the six converging cells come from six different ommatidia. Each is a
separate noisy measurement of the same direction. The eye encoder computes one Rh1
catch in that direction; it does not average six separately rendered samples or simulate
the ion-channel cascade. In the MaleCNS input map, the same catch can drive each of the
column's R1–R6 cells. The encoder handles R7 and R8 as separate pigment channels.
Source for neural superposition: https://elifesciences.org/articles/17421
-->

---
title: One Fly Eye, Two Camera Formats
---

<CapabilitySlide view="camera" />

<!--
Switch panorama and perspective. The perspective view is ray-reprojected in linear light from the same source capture, not cropped. Both inputs go through the actual FlyEye with identical lattice and spectral settings. Panorama covers 1,724 of 1,726 sample directions; the 100-degree perspective covers 360. FlyFrame remains (1726, 3). Hollow hexagons are invalid directions. These are precomputed encoder outputs, not a browser reimplementation.
-->

---
title: Section · Process
---

<SectionDivider section="process" />

---
title: Three Vision Models
---

<LocalizationModels />

<!--
This chapter compares vision before the fly has to act. The RGB CNN is the RGB
control, on a 64 x 124 x 3 panorama area-averaged by a factor of 20. The fly-eye CNN
uses the same CNN design on a 64 x 128 x 3 raster of R1–6, R7 and R8 responses.
RGB versus fly-eye CNN tests the encoding under the same architecture. Fly-eye CNN
versus MaleCNS compares two readers of the same receptor samples. Input dimensions,
angular grids and resampling differ: RGB spans 310° horizontally; the fly-eye raster
spans 320° with a margin. Confirm final run shapes from their artifacts when available.
The fly-eye raster shown is generated from the same
Level 4 capture using the repository eye encoder. CNN design: four stride-2 3x3
convolutions with SAME padding and ReLU; 128 features; 325,751 parameters with all
current 3D heads. The first feature map is 32 x 62 for RGB and 32 x 64 for fly-eye;
both become 16 x 32, then 8 x 16 and 4 x 8, so the parameter counts match.
The MaleCNS model uses the receptor samples as inputs to the biological graph.
The fly-eye grid is an equirectangular 2.5-degree raster. Give a cell the nearest
ommatidium within 3°, or leave it black. The marked facet supplies four cells in
this raster. The preview uses the raster's stored orientation. This is an image
representation for the fly-eye CNN. The separate MaleCNS model takes the original
three values per facet.
-->

---
title: How the CNN Finds Honey
clicks: 1
---

<HoneyCnn :advanced="$clicks > 0" />

<!--
Point to the yellow box. It covers nine pixels, each with three receptor values.
The filter multiplies those 27 values by 27 learned weights, adds them up with
the bias, and applies ReLU. The blue cell marks where that result goes. Click
to move the box two pixels. That distance is the stride, and the next result
goes in the neighbouring cell. We reuse all 27 weights, so we look for the
same pattern at both positions. The highlights mark positions in the calculation.

The benchmark CNN stacks four of these layers. Each layer takes the previous
layer's maps as input. After the fourth layer we flatten the 4 × 8 maps, which
lets the dense layer weight the same feature differently at different locations.
We train the visibility output with binary cross-entropy on every frame. We
train the direction output only when the target is in view, using one minus
the dot product of the predicted and true unit vectors. This gives a smaller
loss when the two directions line up.

The benchmark perception CNN takes one image at a time. Video means applying
it independently to each frame. The end-to-end CNN + GRU shown later is a
different policy and does carry state across frames.

Convolution reference: https://cs231n.stanford.edu/slides/2025/lecture_5.pdf
Benchmark model: packages/fly-brain/src/fly_brain/models/perception_cnn.py
-->

---
title: Selected Connectome Circuits and Neuron Dynamics
clicks: 1
---

<ConnectomeVisionModel :training="$clicks > 0" />

<!--
Start with the benchmark's visual model. Each of the 863 ommatidia per eye maps
to a unique optic-lobe column, a group of visual cells that processes input from
one direction. A receptor template is a simulated cell that takes the place of
a missing reconstructed receptor. Its connections use synapse counts measured
for that receptor type elsewhere in MaleCNS.
The image shows representative reconstructed cells. The benchmark population
of 83,284 includes the templates. The two eyes together drive 5,178 distinct
receptor values per frame.
The compiled model has 46,881 trainable parameters. The slide after the
offline benchmark breaks down that count.

The rate model computes a bounded, signed output from each cell's old activity v
using ½ tanh(2v). For each target, sum the outgoing signals of the connected
cells, using signed, synapse-count-based weights scaled by learned gains.
The update is v′ = v + (Δt / τ)(summed input + bias − v). The input cells receive
the frame's receptor values directly. Training shares a gain across each
directed pair of cell types, so one gain scales every L2 → Tm1 connection.
Cells of the same type share a bias and time constant. The graph and the signs
estimated from neurotransmitter predictions stay fixed.
After four updates the projection cells supply release values to a linear readout
for visibility and direction. A standalone image is a one-frame sequence from
zero cell activity. For video, keep the activity and hand it to the next frame,
so earlier frames can affect later predictions. The benchmark evaluates the
connectome on clips. Click to show that training takes gradients back through the updates
inside 128-frame windows. Activity carries forward at window boundaries while
the gradient stops there. Source: configs/connectome-perception-visual-v1.json,
connectome/compiler.py and models/connectome_clips.py. Counts: E3 results record.

The All selected circuits button opens the atlas for questions.

ATLAS NOTES
One registered anatomical view of every selected circuit family across the two shown
configurations: current perception and earlier staged action. This is their UNION,
not a claim that a single benchmark run uses all these components simultaneously.
The grey is the official neuropil surface context. Dots are every selected reconstructed
cell with a curated soma location; missing coordinates are not imputed. The bright
cables are representative actual skeletons from every named component, not all cables.
Selection counts exclude generated template photoreceptors. See the figure's generated
metadata for exact counts, body IDs, group assignments, hashes and coverage.

INPUTS: Receptor catches are continuous, clamped onto photoreceptor state each
transition. Their downstream release is graded. Yaw into PEN and touch into ascending
cells are additive continuous drives, not incoming spike trains.
STATE: v_next = v + dt/tau * (drive + bias - v); per-type tau and bias may be learned.
GRADED: r(v) = 0.5*tanh(2*v), a signed change from tonic release at rest.
THRESHOLD: softplus_k(v-theta), followed by 0.5*tanh(2*x), minus the value at rest;
k=20 in the shown action config. This is continuous release behind a smooth gate.
The perception config has no threshold gates. The staged action config gates the
union of explicitly named types and all types in goal_circuit and steering_outputs.
Components overlap: a type retains its same gate everywhere. In the displayed
examples, EPG and DNa02 inherit thresholding via these selections, as do the goal-chain
cells. The labels beneath every node are generated from the actual type membership.

SPIKING OPTION: implemented separately: all-or-none threshold, 0.5 release amplitude
in the compiled brain, reset to rest, fast-sigmoid surrogate gradient for training.
Neither shown configuration enables spiking. Do not call the smooth threshold a spike.
Config defaults for other historical arms include ReLU/tanh, but these two use graded.

Sources: connectome/dynamics.py; compiler.py (_release, step); cli/build.py
(_release_settings); configs/connectome-perception-visual-v1.json and
configs/connectome-clips-staged-vision-stage2-v1.json. Generated evidence:
public/assets/connectome-selection.json and connectome-overview.json.
-->

---
title: Real Cells and Connected Visual Pathways
---

<ConnectomeVisualCircuit />

<!--
These figures use real MaleCNS v1.0 skeletons and real directed edges, not a schematic
of hypothetical connections. Colours identify circuit stages and repeat on corresponding cell types across
R/L. Body IDs distinguish the actual cells; each drawn skeleton matches its graph node. Numbers above arrows are measured synapse counts, not trained gains.
The anatomy is a frontal EM x-z projection with faint official MaleCNS neuropil surfaces.
All panels use the same view and scale. Mesh vertices are in nm and divided by eight to
register with the SWCs. Long descending axons below the brain surface extent are cropped
from the plot, not from the source skeletons. The grey background is anatomical context.

Each visual example overlays actual R and L chains of the same cell-type sequence.
Colours identify circuit stages and are repeated on both sides; R/L are labels only. In this frontal view, anatomical R is on the image left.
The chains are independently selected within each side, not paired by retinotopic
column and not an asymmetry measurement. No skeleton has been mirrored.
R1–6: R1-R6 81286 → L2 22973 → Tm1 51627 → Pm4 23885 → TmY14 27411
(78, 133, 71, 104 synapses). R7: R7y 161375 → Dm8a 112003 → Tm5Y 58597 →
LT79 10250 (33, 22, 57). R8: R8y 131289 → Mi1 43705 → Pm4 26457 →
TmY14 26688 (19, 104, 97). The additional L-side body IDs, skeleton hashes and
connection counts are in paired_paths in the generated provenance JSON.
These are connected EXAMPLES of the selected circuit families, not the entire network.
The script selects the maximum product of counts along each named stage sequence.
The selected column types follow the code's ≥0.5% pooled VPN input rule.
TmY14 and LT79 have the visual_projection superclass in this release.
R7's wider implemented partner set includes Dm8, Dm9 and Tm5. The row shows one chain. Both eyes remain active in the model: separate
863-site maps drive the corresponding optic lobe. The virtual lattice and column
orientation use a mirror approximation; reconstructed cell IDs and edges are not copied
from one side to the other. Side labels identify soma/root annotations, not whole-arbor
extent. A large displayed arbor is one of these chosen cells’ actual morphology,
not the entire colour pathway or evidence that the other lobe lacks that circuit. The decision examples retain genuine links between cells of different sides.

The current perception model reads VPN release to predict visibility and 3D direction.
The fixed anatomical scaffold and neurotransmitter-derived signs constrain the model;
we supply rate dynamics, fitted/learned strengths and operating points, and readouts.
The model's synaptic gains are not these raw synapse-count labels.

The full-eye mapping drives 863/863 facets per side, previously 569/863 left and
667/863 right. Missing reconstructed receptors use templates based on measured
connections. Only real reconstructed receptors are shown in these figures.
Coverage is a mapping result; do not infer prediction performance from it.

Data: https://male-cns.janelia.org/download/ (CC BY 4.0, FlyEM and collaborators).
Annotations match the checksum pinned in connectome/male_cns.py. The connection file
is sorted by descending count: the pipeline downloaded every Arrow batch through the
first below-cutoff batch, retaining all 7,622,864 edges with at least 5 synapses.
This avoids downloading the weaker-edge tail. The full-file weight checksum was not
computed; source batch hashes and skeleton hashes are recorded separately.
Reproduce with docs/presentation/scripts/render_connectome_pathways.py and the
source-download companion. Full evidence: public/assets/connectome-pathways-provenance.json.
Object assembly and JAX compilation belong on the Process implementation slide.
-->

---
title: Visibility and 3D Direction
---

<LocalizationOutputs />

<!--
The revised perception CNN defaults to a 3D direction head. Older CNN checkpoints
predict forward and right only. MaleCNS decodes the 3D direction from visual projection
neuron activity. Azimuth is atan2(right, forward). Elevation is
atan2(up, sqrt(forward² + right²)). The rule navigator steers by azimuth.
We score direction as the 3D angle, not azimuth: the honey is usually ahead, so a blind
"always ahead" guess already gets 4–21° azimuth error, but 15–32° in 3D.
The score and predicted direction are illustrative. The current standard scorer
defaults to a cutoff of 0.50. Earlier localization runs selected a cutoff on validation
by balanced accuracy, the average of the detection and correct rejection rates.
-->

---
title: Ground Truth and Vision Scoring
---

<main class="eye-encoding-slide vision-example-slide ground-truth-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">04 · Process / ground truth</span>
    <h2>How we score <em>the prediction</em></h2>
  </header>
  <section class="vision-example" aria-label="Compare the worked prediction with the real visible mask and 3D direction">
    <LocalizationExampleFrame truth />
    <dl class="vision-example-readout">
      <div>
        <dt>Ground-truth visibility</dt>
        <dd><strong>Visible</strong> <span>→ correct detection</span></dd>
        <small>3,735 visible pixels · target spans at least 2.5°</small>
      </div>
      <div>
        <dt>Ground-truth 3D direction</dt>
        <dd><strong>15.1° right · 7.4° down</strong></dd>
        <small>From the fly’s eye to the honey block’s centre</small>
        <div class="vision-bearing-gap"><b>9.5°</b> angle between the two direction vectors</div>
      </div>
    </dl>
  </section>
  <aside class="vision-scoring" aria-label="Aggregate scores on held-out frames">
    <div class="direction-scoring-rule"><strong>Score direction on every in-view frame, including missed detections.</strong><span>In view = visible honey spanning at least 2.5°.</span></div>
    <section><h3>Detection</h3><div>Share of in-view frames detected, overall and by distance. Read with false alarms: balanced accuracy = (detection + 1 − false alarms) ÷ 2.</div></section>
    <section><h3>False alarms</h3><div>Share of frames without honey in view called visible. Most fall in scenes with no honey at all, so they are not near-misses on tiny honey.</div></section>
    <section><h3>Direction error</h3><div>3D angle: acos(û<sub>pred</sub> · û<sub>true</sub>), against a blind “always ahead” guess.</div></section>
  </aside>
</main>

<!--
The frame and mask come from Level 4 clip s000015-c00, frame 0. The mask supplies
visibility, while the clip's recorded bearing points to the centre of the honey block
(azimuth 15.1432°, elevation −7.4238°). Cyan marks the illustrative prediction from the
previous slide. The 3D angular difference is 9.4532° before rounding. The target counts
as in view when visible and at least 2.5° across by the project's sighting rule.
Score directions on the same in-view frames for every model, including missed detections.
The standard scorer reports 3D angular error, azimuth error and elevation error.
E5 uses standard all-in-view median azimuth (at most 10°), detection of at least 95%
in each of the 0–6, 6–10 and 10–16 block bands, and at most 5% false alarms.
Detected-only yaw is a separate diagnostic, not the E5 direction gate. The panorama spans
310° horizontally and 160° vertically.
-->

---
title: Does It Generalize? · TP7
routeAlias: vision-generalization
---

<VisionGeneralization />

<!--
Explain the partition before the curve. Adjacent video frames or different
clips from the same scene can share the geometry, floor and target placement.
Keeping a whole scene in one partition means test scores reflect new scenes.
We fit the model on training data and choose the connectome visibility cutoff
on validation. The benchmark CNN uses a cutoff of 0.5. Score both on held-out
scenes. Balanced accuracy gives equal weight to the in-view and negative cases.

E2 trains the fly-eye CNN on nested whole-scene subsets and tests on the same
scenes within each level. Balanced error is one minus balanced accuracy.
Levels 1 and 3 use three seeds per size and the older random pale/yellow map.
Their bars show the standard deviation across runs. Levels 2 and 4 use one seed
per size and this fly’s map. The map changes the R7/R8 subtype of 374 out of
1,726 ommatidia. The scenes stay the same. The horizontal scale is logarithmic.

We fit a power law for each error rate to project the gain from doubling the
number of training scenes. Stop when both projected gains are below the
larger of one percentage point and the half-width of the 95% detection
interval from resampling held-out scenes. Detection error is the miss rate
on in-view frames.

The registered Level 1 power-law fit projected about 812 scenes and missed the
observed endpoint. The top-up check on this fly’s map gained 0.6 points from
203 to 414 training scenes, supporting the plateau. E2 is closed for Level 1.
Level 2’s 46.7% error at 100 scenes is a single-seed outlier. The reported
Level 3 projection was a gain of 2.9 points from doubling, below the
4.5-point test-set uncertainty used in the stopping rule.

Source: the supplied E2 four-level export, saved as
figure-data/tp7-learning-curves.json. The chart uses its reported means and
seed variation. Level 1’s follow-up doubling check is reported separately
because it used this fly’s eye map.
-->

---
title: Offline Vision Benchmark
routeAlias: offline-vision-benchmark
---

<BenchmarkFigure figure="offline" />

<!--
The chart uses the held-out distance breakdown in the endgame results record.
n counts in-view frames in each band. Within a level, all models use the same
frames and labels. The CNN cutoff is 0.5. MaleCNS uses the validation-selected
cutoff for that level. On Level 1, start at 10–16 blocks: fly-eye CNN 95.1% versus
MaleCNS 41.9% from the same receptor samples. This shows that the eye retained
usable input for the CNN in this setting. On Level 3, both CNNs drop as distance
increases. The curves report detections among in-view frames. The annex table
also gives false alarms, balanced accuracy and azimuth errors.
-->

---
title: How Much Could the Connectome Learn?
routeAlias: connectome-learning-limits
---

<ConnectomeLearningLimits />

<!--
Both models take receptor samples from the same fly-eye encoder, represented
as a raster for the CNN and mapped to anatomical columns for MaleCNS.
A convolutional filter ties its coefficients across image locations. Within
the filter, each coefficient is free to change, including its sign. The
diagram shows one of the three input channels of a first-layer filter. There
are 325,751 trainable parameters in the benchmark CNN: 60,512 convolution
parameters, 262,272 in the dense feature layer, and 2,967 across all outputs.
The MaleCNS vision model has 46,881 trainable parameters: 9,253 directed
cell-type-pair gains, 410 cell-type baselines, 410 cell-type time constants,
and 36,808 readout parameters (9,201 cells × 4 outputs, plus four biases).
The fixed per-neuron bias array does not count toward the trainable total.
These counts come from the initialized parameter arrays of the benchmark CNN
and the compiled visual-only configuration on the checksum-verified MaleCNS
v1.0 release. The compiled model matches E3's recorded cell, edge, and readout
counts. No training is needed to measure the sizes of these arrays.
Counting parameters alone would miss how the models use them. In the CNN,
different coefficients can shape a filter's response to spatial contrast
independently. The diagram illustrates a possible update.

In the MaleCNS benchmark, we chose to scale the fixed signed, count-based weight of each
connection by one positive gain for its directed pair of cell types. This keeps
the same signs and relative strengths within that group. Learning can also
change cell-type baselines and time constants, the rest of the circuit can
change its activity, and the linear readout fits the selected projection-cell
outputs. The pictured lines are schematic. The same increase in gain scales
every connection in that cell-type pair, preserving their relative strengths.
The compiler also supports one gain per connection or one gain for the
entire network. We used the middle setting to limit how much each repeated
connection pattern could change while retaining more flexibility than a
single global gain. We then ran that follow-up: the per-edge ablation (decision 19) gives every synapse its own gain, starting from E4's calibrated gains, with the same data, seed and steps. Balanced accuracy rose from 72.9% to 76.9%, all from detection; false alarms stayed at about 19%; live it reached the same 38 of 60. Its saliency (2.1x chance) and floor diagnosis show the brightness shortcut survives.

The CNN backpropagates each frame's loss through the layers for that frame.
MaleCNS backpropagates through recurrent updates, so earlier activity can
affect the prediction and how a parameter is trained. Recurrence can retain
useful temporal evidence. The training procedures and objectives also differ.
The Level 1 balanced accuracies compare the frozen
models on the same 57 test scenes at their benchmark cutoffs. They do not
isolate gain sharing, recurrence or the readout as the cause of the gap.
Compare a model with fewer restrictions to test each constraint.

Sources: E5 in docs/reports/2026-11-29-endgame-results.md, perception_cnn.py,
and configs/connectome-perception-visual-v1.json. See also Stanford CS231n
Lecture 5 (https://cs231n.stanford.edu/slides/2025/lecture_5.pdf) and
Lappalainen et al. 2024 (https://pmc.ncbi.nlm.nih.gov/articles/PMC11525180/).
That study used related anatomical constraints to learn optic flow.
-->

---
title: Section · Act
---

<SectionDivider section="act" />

---
title: Four Live Navigation Policies
---

<NavigationLineup />

<!--
The oracle is an Act control: give the same rules simulator target and clearance
information to see what the controller can do with privileged perception. In the
learned modular comparison the MaleCNS readout supplies honey estimates and shares
the fly-eye CNN's wall/drop clearance. Keep other controller inputs, including
distance handling, matched where possible and record differences. The CNN + GRU
policy uses its own learned actions. The RGB CNN stays in the offline vision study.
Use matched scenes and starting poses within each reported level. Reach requires visible
honey and a three-dimensional eye-to-block distance of at most 1.5 blocks.
The two frames show ticks 109 and 110 from the recorded Level 4 rollout used in
World. The tick-109 command is forward 1.0 and turn −8.4 degrees.
-->

---
title: Close the Control Loop
---

<CapabilitySlide view="loop" />

<!--
These are adjacent frames from a recorded Level 4 rollout. The learned fly-eye path encodes the RGB observation before the controller selects a command. The policy can also use body senses. In the pictured transition, the command moves forward and turns left. Minecraft returns tick 110 as the next observation. The ≈110 ms callout is a separate local estimate for FlyEye.sample_arrays on cached 2,480 × 1,280 panoramas. The median was 106.41 ms across 20 warm calls on an Intel Core i7-13700H, using the two Level 4 panoramas from the See reveal and a zero mask. Model inference, command handling and simulator capture are outside this timing.
-->

---
title: Live Navigation Benchmark
routeAlias: live-navigation-benchmark
---

<BenchmarkFigure figure="live" />

<!--
The held-out runs use seeds 1001–1003, the same scene and starting pose for
each policy, and a 200-tick budget. A reach requires visible honey and the eye
within 1.5 blocks of the nearest point on the honey block. Scoring is paired: a scene
that failed setup for any of the five policies is dropped for all, leaving 60, 41, 56
and 54 scenes on Levels 1–4 (Level 2 lost 19). Leaving the arena counts as a miss.
The fly-eye CNN, MaleCNS and blind policies share the CNN clearance estimates and the
rule navigator; the blind floor gets no honey information, so it shows what the
controller finds by wandering. The oracle gives the navigator simulator labels. The
CNN + GRU is a separate policy. The bars are per-policy 95% Wilson intervals,
not intervals for paired differences. Source: E7, P3 and decision 16 (the floor) in the
results record; data rebuilt from the runs by scripts/build_new_results.py.
-->

---
title: Can the Whole Fly Brain Steer?
routeAlias: full-brain-steering
---

<FullBrainSteering />

<!--
The full brain is E4's visual system, frozen and transferred exactly (all 9,253 cell-type-pair
gains, 83,284 neurons, 410 types' calibrated dynamics), plus stage 2's central circuits:
anterior visual pathway, ring neurons, compass, central-complex steering, goal circuit,
collision relays, 12 descending steering neurons (the action head) and a 224-neuron clearance
readout. Trained on Level 1 v1 at batch 6, seed 0: 400 steps, then 2,000 steps from the same
start (decisions 20 and 21).
Steering is scored against the teacher on 25,084 test frames. The constant baseline always
gives the mean command. Where the teacher switches turn direction, the full brain follows 50%
of the time: chance.
Live: held-out seeds 1001–1003, turned 90°, 200 steps. The blind floor reached 14/60.
Source: the results record, "The full fly connectome steering the fly" and "trained 2,000 steps".
-->

---
title: Section · Inspect
---

<SectionDivider section="inspect" />

---
title: What Changes the Honey Score? · Saliency
routeAlias: honey-saliency
---

<SaliencyPlaceholder />

<!--
Insert matched exports when available. Specify which honey score is differentiated
and the normalization used for displaying the input gradients. Align both models
to the same scene, frame and comparable eye coordinates. Document whether the
MaleCNS gradients vary the current frame alone or include earlier inputs in the
clip. Use the saliency maps as evidence of sensitivity to small input changes.
If the exports are unavailable at rehearsal, advance to the paired replay.
-->

---
title: What Does MaleCNS Follow? · Floor Brightness
routeAlias: floor-shortcut
---

<BenchmarkFigure figure="floors" />

<!--
A pre-model explanation (TP13): before looking inside the model, group the test ticks by what
the scene looks like and see where the model's answers change. k-means on the floor colour gives
eight floor groups per level. For MaleCNS, the share of ticks called "honey" barely depends on
whether honey is in view; it depends on the floor. On Level 1 the darkest floor is called honey
on every tick (100% / 100%) and the brighter floors almost never. Levels 3 and 4 flip it.
The per-edge ablation keeps the same pattern (Level 1 brightest floor: 4% detected).
Source: the results record, "Why the connectome misses: floor brightness" (levels 1-4).
-->

---
title: Inspect · Paired Replay
routeAlias: paired-replay
---

<main class="inspect-plan">
  <span class="section-kicker">06 · Inspect / paired replay</span>
  <h2>Two policies from the <em>same starting pose</em></h2>
  <div class="inspect-pair-grid replay-pair">
    <figure><h3>Fly-eye CNN + rules</h3><video src="/assets/replay/l1-cnn-s1001-scene4.mp4" autoplay muted loop playsinline aria-label="The fly-eye CNN policy turns toward the honey and reaches it" /><figcaption><b class="reached">Reaches the honey</b> in 79 steps</figcaption></figure>
    <figure><h3>MaleCNS + rules</h3><video src="/assets/replay/l1-connectome-s1001-scene4.mp4" autoplay muted loop playsinline aria-label="The MaleCNS policy wanders and does not reach the honey" /><figcaption><b class="missed">Times out</b> at 200 steps</figcaption></figure>
  </div>
  <p class="inspect-trace-note">The same Level 1 scene and start: honey 15.8 blocks away, the fly turned 90°. Same clearance model and navigator; only the honey estimate differs. Played at half speed.</p>
</main>

<!--
Held-out Level 1 episode: seed 1001, scene 4. Both policies use the CNN clearance and the same rule navigator; only the honey estimate comes from different models. The CNN policy reaches the honey in 79 steps; MaleCNS + rules wanders and times out at 200. Videos: runs/live-final/l1-{cnn,connectome}-s1001/videos/s1001-scene4.mp4, slowed to half speed. Matching pairs for Levels 2–4 are in public/assets/replay/. The detailed Inspect architecture is in the Annex.
-->

---
title: What We Learned
routeAlias: what-we-learned
---

<WhatWeLearned />

<!--
1. Offline: the fly-eye CNN detects 98.9% on Level 1 with 0.2% false alarms; its 3D direction
   skill against the blind "always ahead" guess is +0.92, +0.25, +0.52, +0.57 on Levels 1–4.
2. MaleCNS: the floor tables (k-means floor clusters) and saliency (1.3–1.8× chance on the honey
   against the CNN's 3–7×). The per-edge ablation: 72.9% → 76.9% balanced, the same 38/60 live,
   the shortcut intact.
3. The full brain: 84.5% balanced accuracy and 4.3% false alarms at 2,000 steps, but turn error
   3.77 against 3.59 for a constant command; 5/60 live against the blind floor's 14/60.
Next steps match the "what would we try next" list in the results reading note.
-->

---
title: Section · Annex
routeAlias: annex-map
---

<AnnexNavigation />

---
title: Annex · Architecture Maps
routeAlias: annex-architecture
---

<ArchitectureDiagram />

<AnnexNavigation destination="annex-architecture" />

<!--
Select a module card to zoom into its architecture. The × button returns to the running system. Packages shows the Java mod and the three Python packages, including their dependencies and local TCP link.

The running-system view shows the Python application expanded into modules. Local control uses TCP with framed JSON headers and binary image payloads. Browser inspection uses HTTP. Dataset inspection and CLI evaluation are separate tools. Run artifacts retain configuration, code revision and input hashes.

Sources: honey_factory_tools/{control,catalog,inspector,reviews}.py; fly_brain/live/episode.py, tasks/perception_score.py, and experiments/runs.py. Package dependencies are declared in the package manifests. Diagram notation follows https://c4model.com/diagrams/notation .
-->

---
title: Compose a Scene Recipe
routeAlias: annex-scene-recipe
---

<CapabilitySlide view="recipe" />

<AnnexNavigation destination="annex-scene-recipe" />

<!--
For this first reveal, three capabilities:

- Configurable levels: a level is a starting recipe whose parts and settings we can change.
- Composition and reuse: parts share the LayoutPart interface, so we can combine them across presets—like adding nearby geometry to Level 3.
- Extensibility: implement and register a new LayoutPart to introduce a new kind of scene content.

The main message is: we can construct the visual challenges we want to test.
-->

---
title: Reuse a Scene Part
routeAlias: annex-scene-part
---

<CapabilitySlide view="part" />

<AnnexNavigation destination="annex-scene-part" />

<!--
This adds NearAimBlocksPart from the Level 4 preset to a Level 3 recipe. The same LayoutPart interface lets RecipeGenerator use it.
-->

---
title: Generate Seeded Scenes
routeAlias: annex-seeded-scenes
---

<CapabilitySlide view="seed" />

<AnnexNavigation destination="annex-seeded-scenes" />

<!--
One fixed recipe branches into three illustrated scene variants. SceneSeeds derives layout, target and viewpoint streams from the dataset seed, scene index and attempt index. The labels contain actual seed-v1 values. Voxel previews use a deterministic presentation schematic driven by layout/target seeds; they do not reproduce Minecraft's RecipeGenerator. The message is different seeds produce different scenes from the same recipe. Repeatability also requires fixed configuration and software/render setup. Seed derivation and rejected-attempt isolation can be explained aloud if useful. No browser seed-check controls are shown.
-->

---
title: Reuse the Eye Sampling Matrix
routeAlias: annex-eye-matrix
---

<CapabilitySlide view="cache" />

<AnnexNavigation destination="annex-eye-matrix" />

<!--
Choose captured frames A and B. They are different recorded scenes, not a temporal sequence. Both were encoded with the same FlyEye SamplingMatrix object; the generation script asserts reuse. The matrix glyph bins actual nonzero positions. Changing camera format selects different geometry and a different matrix key. No speed benchmark or GPU acceleration is claimed for this NumPy/SciPy encoder. Keep GPU execution for fly-brain.
-->

---
title: Connectome Heading Goal and Action Pathways
routeAlias: annex-action-pathways
---

<ConnectomeVisualCircuit decision />

<AnnexNavigation destination="annex-action-pathways" />

<!--
This is the earlier end-to-end model's central-brain and descending extension, not
an assertion that the current perception-only endgame model chooses actions here.
In modular navigation the rule navigator chooses actions and CNN supplies clearance.

Both sides are now overlaid for each decision pathway, with the same circuit-stage
colours repeated in both graphs and skeletons. R/L lane labels identify the starting
cell’s side. Each subsequent cell keeps its actual soma/root-side suffix, so crossings
remain visible. The opposite example follows the same cell-type sequence with the
opposite side-annotation pattern, using real measured edges, not mirrored geometry.
These are independently selected examples, not matched heading columns or an
asymmetry measurement. The canonical chains below remain in the provenance alongside
their added counterparts under paired_paths.

Follow the named pathways using measured connected examples:
Anterior visual → compass: MeTu2a 79514 → TuBu01 117471 → ER4m 14308 → EPG 513284
(54, 130, 72 synapses). The full heading circuit also includes PEN1/PEN2, PEG and
Delta7, with recurrent connections; the model injects yaw into PEN as an approximation.
Goal → steering: PFNa 66841 → hDeltaJ 27926 → FC2A 36201 → PFL3 523032 →
AOTU019 10005 → DNa02 523769 (21, 68, 67, 83, 297 synapses).
Collision: LC4 518439 → PVLP122 11927 → DNp06 10228 (43, 201).
Other implemented collision anchors are LPLC1 and LPLC2; descending selections include
DNa01, DNa02, MDN, DNp03 and DNp06. Steering bridges are selected by measured input/output
shares. Ascending touch proxies feed MDN. These rows show connected examples, not all
those cells or the whole circuit. Body IDs and counts match the anatomy at left.

Goal memory adds fast tangential-to-FC2 synaptic state. Its write rule, visual gate,
self-motion drive and touch proxy are model assumptions, not anatomical findings.
This slide's solid arrows show only measured connections, not the added write gate.
The staged configuration disables the optional direct egocentric projection.

The learned action readout takes descending-neuron release to forward and turn.
Showing a measured anatomical chain does not establish that training uses it causally
or that the model navigates successfully. Keep prior pilots separate from final held-out
performance. Both anatomy figures are cropped to brain, so the long descending axons
are not shown in full.

Source selections: connectome/central_complex.py, connectome/pathways.py;
configs/connectome-clips-staged-vision-stage2-v1.json; cli/build.py;
models/connectome_clips.py. Actual source data and per-cell evidence:
public/assets/connectome-pathways-provenance.json. Same data license as preceding slide.
-->

---
title: Assemble Connectome Circuits
routeAlias: annex-circuit-assembly
---

<CapabilitySlide view="assembly" />

<AnnexNavigation destination="annex-circuit-assembly" />

<!--
The six buttons group the 18 named NetworkComponent selections from the perception and earlier staged-action library. Vision is the base for the perception I/O example. Layers contain actual reconstructed soma positions and saved representative skeletons in one registered bilateral anatomical view; colours are unchanged. Component selections can overlap. Counters use unique neuron IDs and the complete measured connection prefix at >=5 synapses. They exclude model-added receptor templates. Cross-component connectivity is retained in the edge count. This is an assembly library, not a claim that every circuit is present in the final perception benchmark.
-->

---
title: Configure Circuit Dynamics and Learning
routeAlias: annex-circuit-config
---

<CapabilitySlide view="configuration" />

<AnnexNavigation destination="annex-circuit-config" />

<!--
Model configuration. Compare visual projection and goal circuit side by side in the earlier staged vision setup. Visual projection uses graded release in this illustration, and its component is listed in frozen_components. Goal circuit requests a smooth threshold. The build resolves threshold and spiking declarations to cell types, and the curves illustrate the requested rules. Shared types can inherit settings from other components. Gain grouping applies to the whole network. The example uses one gain per directed cell-type pair. Global and per-edge grouping are also supported. Freezing holds groups that reach frozen neurons at their starting values, including groups shared with other components. Readouts stay trainable. See cli/build.py, cli/connectome_clips.py and models/connectome_clips.py.
-->

---
title: Execute the Connectome on CPU or GPU
routeAlias: annex-circuit-execution
---

<CapabilitySlide view="execution" />

<AnnexNavigation destination="annex-circuit-execution" />

<!--
Execution. BrainCompiler converts graph IDs and ports to indexed arrays. JAX JIT compiles execution and training functions for CPU or GPU. The slide uses the presenter's estimate of roughly 10× longer CPU runtime. The E4 pilot report records GPU training, and a matched CPU timing is unavailable. The tiny ID table uses the selected graph's first three sorted neuron IDs.
-->

---
title: Choose a Rule by Priority
routeAlias: annex-rule-priority
---

<CapabilitySlide view="rules" />

<AnnexNavigation destination="annex-rule-priority" />

<!--
The Act highlight opens on RuleNavigator's default behaviour order. Compare the Clear path and Wall ahead diagrams on the left. Matching colours identify the winning rule for each situation. Assume honey is visible and the fly is free to move. With a clear route, ApproachHoney supplies the command. With a wall in range between the fly and the visible target, AvoidCollision supplies a stop-and-turn command before ApproachHoney is considered. The diagram illustrates the rule choice. It does not run the policy in the browser.
-->

---
title: Inspect · Four Views of a Run
routeAlias: annex-inspect-views
---

<main class="inspect-plan">
  <span class="section-kicker">06 · Inspect / replay gallery</span>
  <h2>Four recordings of <em>a run</em></h2>
  <div class="inspect-clip-grid view-loops">
    <figure><h3>Scene</h3><video src="/assets/inspect/1-scene-clean.mp4" autoplay muted loop playsinline aria-label="Clips on Levels 1 to 3 at night, in rain and behind structures, with the honey mask" /><figcaption>Levels 1–3 at night, in rain and behind structures; the mask follows the honey.</figcaption></figure>
    <figure><h3>Fly Eye</h3><video src="/assets/inspect/2-fly-eye-clean.mp4" autoplay muted loop playsinline aria-label="The same frames through the compound eye: receptor channels, honey coverage and the eye globe" /><figcaption>Receptor channels, honey per ommatidium, the eye globe, night with auto gain.</figcaption></figure>
    <figure><h3>Brain</h3><video src="/assets/inspect/3-brain-clean.mp4" autoplay muted loop playsinline aria-label="The connectome replayed on a clip: activity by cell type, the circuit, the 3D brain and the compass" /><figcaption>MaleCNS replayed on a clip: activity, circuit, 3D brain, the compass bump.</figcaption></figure>
    <figure><h3>Live run</h3><video src="/assets/inspect/4-live-clean.mp4" autoplay muted loop playsinline aria-label="The trained brain drives the fly while the game records the honey mask, then its activity during the run" /><figcaption>The brain drives; the game records the truth; its activity, replayed.</figcaption></figure>
  </div>
  <p class="inspect-trace-note">Recorded from our viewer with real data. Captioned versions: <code>public/assets/inspect/*-captioned.mp4</code>.</p>
</main>

<AnnexNavigation destination="annex-inspect-views" />

<!--
Four muted loops cut from the viewer demo takes (runs/visualizer/demo/; recorder demo.py and takes.py). Scene, Fly Eye and Brain use Level 1–3 test clips; Brain replays E4 (and the full brain for the compass). Live: brain-driven clips from student datasets (fly-brain drive-student, so the game records the real masks and truth), then a full-brain live run traced with fly-brain trace-live. Nothing is synthetic.
-->

---
title: Annex · Offline Benchmark
routeAlias: annex-offline-results
---

<LocalizationBenchmark />

<AnnexNavigation destination="annex-offline-results" />

<!--
Reported values and protocols are in docs/reports/2026-11-29-endgame-results.md.
-->

---
title: Annex · Live Benchmark
routeAlias: annex-live-results
---

<NavigationBenchmark />

<AnnexNavigation destination="annex-live-results" />

<!--
Reported values and protocols are in docs/reports/2026-11-29-endgame-results.md.
-->
