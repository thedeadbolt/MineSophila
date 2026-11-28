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
      <span class="authors-label">Work done by</span>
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
    <h2>Putting a <em>fly</em><br>in Minecraft was<br>the easy part.</h2>
    <p>Could it <strong>see</strong> — and <strong>act</strong> — like a fly?</p>
  </section>

  <div v-click="1" class="target-callout" aria-label="The generated scene's honey target">
    <span class="target-ring"></span>
    <span class="target-line"></span>
    <span class="target-label"><small>OBJECTIVE</small>Reach the honey</span>
  </div>

  <section v-click="2" class="premise-system" aria-label="Presentation map from biological grounding to conclusions">
    <header>
      <small>PROJECT PATH</small>
    </header>
    <div class="premise-rail">
      <div class="premise-stage is-biology">
        <span class="stage-dot"></span>
        <small>BIOLOGY</small>
        <strong>Starting constraints</strong>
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
        <strong>Models + connectome</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>ACT</small>
        <strong>Closed-loop results</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>INSPECT</small>
        <strong>Visualizer</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>LEARNED</small>
        <strong>Conclusions</strong>
      </div>
    </div>
  </section>

  <span class="scene-provenance">LEVEL 4 · S000015-C00 · RAW RGB</span>
</main>

<!--
MineSophila began with a fairly unserious idea: put a fly in Minecraft and teach it to find
honey. But we did not want a conventional vision agent wearing a fly skin. First click: reveal
the target. Second click: the question becomes the project — biological grounding, a controllable
world, a fly-inspired eye, neural circuits, and finally behaviour. The map establishes
the order of the presentation and will return as section navigation. This generated Level 4 scene
shows the task in its intended form: reaching the honey requires the complete system.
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
    <h2>A fly sees through hundreds<br>of small <em>directional lenses.</em></h2>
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
        <strong>Hundreds of repeated optical units</strong>
        <span>Each visible facet is the lens of one ommatidium.</span>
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
    <h2>What does a <em>connectome</em> tell us?</h2>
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
        <h3>What we load</h3>
        <p>Neuron IDs, cell types, neurotransmitter predictions and synapse counts for directed connections.</p>
      </div>
    </div>
  </section>
  <aside class="connectome-boundary">
    <strong>The wiring constrains our model.</strong>
    <span>Synapse counts describe anatomy. We supply the activity dynamics separately.</span>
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
    <h2>Minecraft gives us <em>a world the fly can act in.</em></h2>
  </header>
  <section class="world-control-loop" aria-label="Tick-by-tick demo and why we chose Minecraft">
    <figure>
      <video controls loop muted playsinline preload="metadata" poster="/assets/world-tick-poster.webp" aria-label="Slowed Level 4 replay showing one observation per tick and the recorded forward and turn commands">
        <source src="/assets/world-tick-replay.mp4" type="video/mp4">
      </video>
      <figcaption><strong>Level 4 · recorded rollout</strong><span>One frame per tick · slowed 4×</span></figcaption>
    </figure>
    <div class="world-engine">
      <div><h3>Minecraft provides the world</h3><p>Block geometry, lighting, rendering and collision physics.</p></div>
      <div><h3>Fabric lets us control it</h3><p>Honey Factory places the camera, applies motor inputs and steps the simulation.</p></div>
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
    <h2>We can set up <em>the arena we want to test.</em></h2>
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
    <h2>How do we capture <em>what the fly can see?</em></h2>
  </header>
  <section class="world-data-flow" aria-label="Check the viewpoint, render six faces, and export a panorama and visibility mask">
    <article class="world-rays">
      <h3>Screen the viewpoint</h3>
      <div class="world-ray-demo" aria-hidden="true">
        <i class="world-ray-origin"></i><i class="world-ray-wall"></i><i class="world-ray-target"></i>
        <i class="world-ray-clear"></i><i class="world-ray-blocked"></i>
        <span class="world-ray-camera-label">Camera</span><span class="world-ray-wall-label">Wall</span><span class="world-ray-honey-label">Honey</span>
      </div>
      <p><b>Ray casts</b> test line of sight before rendering.</p>
    </article>
    <span class="world-data-arrow" aria-hidden="true">→</span>
    <article class="world-faces">
      <h3>Take six square screenshots</h3>
      <div class="world-cube-net" role="img" aria-label="Six cube face previews with hatching to mark the areas omitted during stitching">
        <span>Up</span><span>Left</span><span>Front</span><span>Right</span><span>Back</span><span>Down</span>
      </div>
      <p><b>90° per face</b><br><span class="world-face-key">Hatched areas are left out when stitching.</span></p>
    </article>
    <div class="world-data-arrow world-data-reproject"><span>Reproject<br>and stitch</span><b aria-hidden="true">→</b><small>Apply the fly’s field of view here</small></div>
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
          <small>GPU masks · gold shows the visible pixels</small>
        </div>
      </div>
    </article>
  </section>
  <aside class="world-capture-note">
    <b>Label from the pixel counts</b>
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
title: How the Simulator and Models Fit Together
layout: center
---

# PLACEHOLDER - INSERT DIAGRAM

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
      <p>Decode sRGB to <b>linear light</b> before averaging. Map each pixel to a viewing ray.</p>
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
      <p>θ is angular offset, ΔΩ is pixel solid angle. Normalize each valid row.</p>
    </div>
    <div>
      <strong>Reuse the same geometry</strong>
      <span class="eye-equation">X<sub>eye</sub> = W X<sub>linear RGB</sub></span>
      <p>Cache W in compressed sparse row (CSR) format. Reuse it across frames and for mask coverage.</p>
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
    <h2>What do its <em>photoreceptors</em> respond to?</h2>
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
      <h3>Calculate spectral overlap</h3>
      <p>Model RGB as three Gaussian spectra, peaking at <b>610 / 545 / 465 nm</b>.</p>
      <div class="eye-equation">C<sub>kb</sub> ∝ ∫ S<sub>k</sub>(λ) P<sub>b</sub>(λ) dλ</div>
      <p>Multiply each pigment sensitivity <b>S</b> by each primary spectrum <b>P</b> and integrate.</p>
      <div class="eye-equation">a = C<sub>yellow</sub> x<sub>linear RGB</sub></div>
      <p>Precompute the weights. Select three rows for this yellow subtype.</p>
    </article>
    <span class="eye-flow-arrow" aria-hidden="true">→</span>
    <article class="eye-receptor-results">
      <h3>Three stored values</h3>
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
      <p>At this facet, R7 goes from <b>0.00005 → 0.021</b>, driven by visible light.</p>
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
title: See · Implementation Diagram
layout: center
---

# PLACEHOLDER - INSERT DIAGRAM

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
control. The fly-eye CNN uses the same CNN design on a 64 x 128 x 3 raster of
R1–6, R7 and R8 responses. Same architecture, input dimensions, supervision and
data are the proposed controlled comparison. Match the view directions and document
the resampling at the boundaries. The fly-eye raster shown is generated from the same
Level 4 capture using the repository eye encoder. CNN design: four stride-2 3x3
convolutions with ReLU; 128 features; 325,622 parameters with all current heads.
The MaleCNS model uses the receptor samples as inputs to the biological graph.
The fly-eye grid is an equirectangular 2.5-degree raster. Give a cell the nearest
ommatidium within 3°, or leave it black. The marked facet supplies four cells in
this raster. The preview uses the raster's stored orientation. This is an image
representation for the fly-eye CNN. The separate MaleCNS model takes the original
three values per facet.
-->

---
title: The MaleCNS Visual Circuit
---

<ConnectomeVisualCircuit />

<!--
This is the architecture of the third vision model. Follow the three receptor
channels into a matched column, through the selected optic-lobe circuit, and out
through a learned readout of the VPN activity. The next slide shows how to read
the same two predictions from all three models.
The new MaleCNS input map matches all 863 samples per eye to distinct optic-lobe
columns by minimizing distance after alignment (ADR 0039). There are 879 left and
892 right columns in the reconstruction. The 16 and 29 excess columns are at the
rim. Templates cover missing photoreceptors using average measured synapse counts
by receptor subtype where available. The eye's pale and yellow assignments use
the same reconstructed fly's subtype map where it is known (ADR 0039 amendment 2).
The planned vision-only circuit includes mapped photoreceptors, lamina L1–L5,
selected medulla relays, optic-lobe columns and visual projection neurons (VPNs).
The revised graph includes the R7 multicolumn pathway.
Fixed directed MaleCNS connections supply the topology. The staged configuration
uses ≥5 synapses per edge and adds cell types supplying ≥0.5% of pooled VPN input.
It fits gains per presynaptic/postynaptic cell-type pair. The VPN activity feeds the
honey readout. This tests the part of the circuit that sends visual information to
the central brain before we evaluate navigation. Confirm the exact configuration
used for the final runs, including retained regions and trainable parameter counts.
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
    <h2>Where was the <em>honey?</em></h2>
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
    <section><h3>Detection by distance</h3><div>Correct visible calls ÷ positive frames in each band.</div></section>
    <section><h3>False alarms</h3><div>Incorrect visible calls ÷ negative frames.</div></section>
    <section><h3>3D angular error</h3><div>acos(û<sub>pred</sub> · û<sub>true</sub>) on all in-view frames.</div></section>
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
E5's correct-detections-only gate is a separate diagnostic. The panorama spans
310° horizontally and 160° vertically.
-->

---
title: Offline Vision Benchmark
---

<LocalizationBenchmark />

<!--
This is the planned matched held-out study. Populate each level from the final reports
for RGB CNN, fly-eye CNN and revised MaleCNS vision. Use identical scene splits and
frame labels within each level. E5 also calls for a Level 1 fixed-frame hold test.
The earlier static benchmark and seed-777 live development runs are separate experiments.
Bridge to Act: use the visual predictions to guide movement in Minecraft.
-->

---
title: Process · Implementation Diagram
layout: center
---

# PLACEHOLDER - INSERT DIAGRAM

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
Run all four policies on matched held-out Level 1–4 scenes. Reach requires visible
honey and a three-dimensional eye-to-block distance of at most 1.5 blocks.
The two frames show ticks 109 and 110 from the recorded Level 4 rollout used in
World. The tick-109 command is forward 1.0 and turn −8.4 degrees.
-->

---
title: Live Navigation Benchmark
---

<NavigationBenchmark />

<!--
List the oracle first because it measures the shared navigator under privileged
perception. The cells are for final held-out runs at seeds 1001, 1002 and 1003,
20 scenes per seed and level. Report reaches out of all episodes with a 95% Wilson
interval. Keep seed-777 development scores separate. Under the current reach rule
the target must be visible and the eye within 1.5 blocks of the nearest point on
the honey block. Use the same starting poses and tick budget across policies.
The Level 3 thumbnail is the nighttime demo from World. The benchmark uses its own held-out scenes.
Source: docs/issues/endgame/E7.md and packages/fly-brain/src/fly_brain/live/reach.py.
-->

---
title: Section · Inspect
---

<SectionDivider section="inspect" />

---
title: Inspect · Implementation Diagram
layout: center
---

# PLACEHOLDER - INSERT DIAGRAM

---
title: Section · Learned
---

<SectionDivider section="learned" />

---
title: Learned · Implementation Diagram
layout: center
---

# PLACEHOLDER - INSERT DIAGRAM

---
title: Complete System · Combined Diagram
layout: center
---

# PLACEHOLDER - INSERT DIAGRAM
