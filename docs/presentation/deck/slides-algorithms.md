---
theme: default
title: MineSophila · Algorithms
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
- Can a fly find honey in Minecraft?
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
    <p>A computer vision task: detect the honey and estimate its direction, from a fly’s compound eye.</p>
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
        <small>CAPTURE</small>
        <strong>Projection · masks</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>SAMPLE</small>
        <strong>Filtering · colour</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>LEARN</small>
        <strong>CNN · recurrent net</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>DETECT</small>
        <strong>Detection · evaluation</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>EXPLAIN</small>
        <strong>Saliency · k-means</strong>
      </div>
      <div class="premise-stage">
        <span class="stage-dot"></span>
        <small>ACT</small>
        <strong>Closed-loop demo</strong>
      </div>
    </div>
  </section>

  <span class="scene-provenance">LEVEL 4 · S000015-C00 · RAW RGB</span>
</main>

<!--
- Reveal the honey block.
- A detection task: is the honey in view, and in which direction?
- The talk follows the pipeline of a computer vision system.
-->

---
title: Section · Biology
---

<AlgoDivider section="biology" />

<!--
- **~0:40** · The sensor and the wiring the models start from.
-->

---
title: The Compound Eye
---

<main class="biology-slide">
  <header class="biology-heading">
    <span class="section-kicker">01 · Biology / our sensor</span>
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
- Each facet samples a different direction.
- R1–6 carry contrast and motion cues. R7 and R8 sample different wavelengths.
-->

---
title: The Fly Connectome
---

<main class="eye-encoding-slide connectome-intro">
  <header class="eye-encoding-heading">
    <span class="section-kicker">01 · Biology / the wiring data</span>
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
- Point out the optic lobes and central brain.
- MaleCNS supplies measured wiring. The model supplies neuron dynamics.
-->

---
title: Section · Capture
---

<AlgoDivider section="capture" />

<!--
- **~1:45** · How a labelled view is formed.
-->

---
title: How We Generate Difficulty Levels
---

<main class="eye-encoding-slide world-story-slide world-level-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">02 · Capture / dataset design</span>
    <h2>Four levels test <em>different visual challenges</em></h2>
  </header>
  <WorldLevelPicker />
</main>

<!--
- Open target → look-alikes → occlusion → structured arenas.
- Seeds let us reuse the same layouts across policies.
- Controlled difficulty: clutter, look-alikes, occlusion, layout. Test scenes are never trained on.
-->

---
title: How We Capture and Label a View
---

<main class="eye-encoding-slide world-story-slide world-data-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">02 · Capture / projection and segmentation</span>
    <h2>Six perspective views to <em>a spherical panorama and a mask</em></h2>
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
      <p><b>90° perspective (pinhole) per face</b><br><span class="world-face-key">Hatched areas are left out when stitching.</span></p>
    </article>
    <div class="world-data-arrow world-data-reproject"><span>Reproject<br>and stitch</span><b aria-hidden="true">→</b><small>Equirectangular: one pixel per (azimuth, elevation)</small></div>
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
          <small>Ground-truth segmentation: pixels that pass the depth test</small>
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
- Each face is a 90° perspective render; a pinhole projects onto a plane and cannot cover 310°.
- Resample all six onto a sphere: equirectangular, one pixel per angle pair.
- Depth-tested honey pixels give a ground-truth segmentation mask.
- The mask and RGB share the same coordinates.
-->

---
title: Section · Sample
---

<AlgoDivider section="sample" />

<!--
- **~3:15** · From pixels to receptor signals: filter, sample, colour.
-->

---
title: Spatial Encoding
---

<main class="eye-encoding-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">03 · Sample / filtering</span>
    <h2>Which pixels feed <em>one ommatidium?</em></h2>
  </header>
  <section class="eye-sampling-flow" aria-label="From panorama pixels to samples on the compound eye">
    <figure class="eye-sampling-input">
      <figcaption><strong>Minecraft panorama</strong><small>2,480 × 1,280 · equirectangular</small></figcaption>
      <div class="eye-input-image">
        <img src="/assets/level4-premise-s000015-c00-f000.png" alt="Level 4 panorama with the centre of the sampled region marked in gold" />
        <i class="eye-sample-ring" aria-hidden="true"></i>
      </div>
      <p>Point operation: undo the sRGB gamma to get <b>linear light</b>, so averages reflect light intensity. Map each pixel to a viewing ray.</p>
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
      <strong>A Gaussian point-spread function</strong>
      <span class="eye-equation">W<sub>ij</sub> ∝ e<sup>−θ<sub>ij</sub>² / (2σ²)</sup> ΔΩ<sub>j</sub></span>
      <p>A low-pass filter: rays near the facet’s direction weigh more. ΔΩ is each pixel’s solid angle.</p>
    </div>
    <div>
      <strong>Average the input pixels</strong>
      <span class="eye-equation">X<sub>eye</sub> = W X<sub>linear RGB</sub></span>
      <p>Each facet in view gets a weighted average. Reuse the weights for frames with the same camera and eye geometry.</p>
    </div>
  </aside>
</main>

<!--
- Trace the marked direction from the panorama to one facet.
- Average nearby pixels in linear light.
-->

---
title: Sampling · The Honey Fades with Distance
routeAlias: sampling-aliasing
---

<main class="eye-encoding-slide acuity-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">03 · Sample / resolution and aliasing</span>
    <h2>Through 5° facets, <em>the honey fades with distance</em></h2>
  </header>
  <section class="acuity-grid">
    <span class="row-label">Camera</span>
    <figure><img src="/assets/acuity/camera-15.png" alt="Camera crop: honey at 15 blocks" /></figure>
    <figure><img src="/assets/acuity/camera-10.png" alt="Camera crop: honey at 10 blocks" /></figure>
    <figure><img src="/assets/acuity/camera-5.png" alt="Camera crop: honey at 5 blocks" /></figure>
    <span class="row-label">Fly eye</span>
    <figure><img src="/assets/acuity/eye-15.png" alt="Fly eye at 15 blocks: one faint facet" /></figure>
    <figure><img src="/assets/acuity/eye-10.png" alt="Fly eye at 10 blocks: one orange facet" /></figure>
    <figure><img src="/assets/acuity/eye-5.png" alt="Fly eye at 5 blocks: a blob of several facets" /></figure>
    <span></span>
    <b class="distance">15 blocks · 3.9°</b>
    <b class="distance">10 blocks · 5.7°</b>
    <b class="distance">5 blocks · 11.3°</b>
  </section>
  <aside class="acuity-why">
    <strong>Why blur before sampling?</strong>
    <figure><img src="/assets/acuity/eye-15-point.png" alt="Point sampling at 15 blocks: one fully orange facet" /><figcaption><b>Sample only</b> hit or miss: flickers as the fly moves</figcaption></figure>
    <figure><img src="/assets/acuity/eye-15.png" alt="Gaussian sampling at 15 blocks: one faint facet" /><figcaption><b>Blur, then sample</b> faint but stable</figcaption></figure>
  </aside>
  <footer class="acuity-foot">
    <strong>Nyquist: a pattern survives only with more than 2 samples per cycle · facets 5° apart lose anything finer than 10°</strong>
    <svg viewBox="0 0 1180 132" class="nq-svg" role="img" aria-label="Nyquist: a 20 degree stripe pattern sampled every 5 degrees comes out the same; a 6 degree pattern comes out as a false 30 degree pattern"><text x="0" y="17" class="nq-side">world</text><text x="0" y="51" class="nq-side">eye</text><g transform="translate(78 0)"><rect x="0.00" y="2" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="6.33" y="2" width="6.73" height="20" fill="rgb(238,238,230)"/><rect x="12.67" y="2" width="6.73" height="20" fill="rgb(234,234,226)"/><rect x="19.00" y="2" width="6.73" height="20" fill="rgb(228,228,220)"/><rect x="25.33" y="2" width="6.73" height="20" fill="rgb(219,219,211)"/><rect x="31.67" y="2" width="6.73" height="20" fill="rgb(209,209,201)"/><rect x="38.00" y="2" width="6.73" height="20" fill="rgb(196,196,188)"/><rect x="44.33" y="2" width="6.73" height="20" fill="rgb(182,182,174)"/><rect x="50.67" y="2" width="6.73" height="20" fill="rgb(167,167,159)"/><rect x="57.00" y="2" width="6.73" height="20" fill="rgb(151,151,143)"/><rect x="63.33" y="2" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="69.67" y="2" width="6.73" height="20" fill="rgb(118,118,110)"/><rect x="76.00" y="2" width="6.73" height="20" fill="rgb(102,102,94)"/><rect x="82.33" y="2" width="6.73" height="20" fill="rgb(87,87,79)"/><rect x="88.67" y="2" width="6.73" height="20" fill="rgb(73,73,65)"/><rect x="95.00" y="2" width="6.73" height="20" fill="rgb(60,60,52)"/><rect x="101.33" y="2" width="6.73" height="20" fill="rgb(50,50,42)"/><rect x="107.67" y="2" width="6.73" height="20" fill="rgb(41,41,33)"/><rect x="114.00" y="2" width="6.73" height="20" fill="rgb(35,35,27)"/><rect x="120.33" y="2" width="6.73" height="20" fill="rgb(31,31,23)"/><rect x="126.67" y="2" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="133.00" y="2" width="6.73" height="20" fill="rgb(31,31,23)"/><rect x="139.33" y="2" width="6.73" height="20" fill="rgb(35,35,27)"/><rect x="145.67" y="2" width="6.73" height="20" fill="rgb(41,41,33)"/><rect x="152.00" y="2" width="6.73" height="20" fill="rgb(50,50,42)"/><rect x="158.33" y="2" width="6.73" height="20" fill="rgb(60,60,52)"/><rect x="164.67" y="2" width="6.73" height="20" fill="rgb(73,73,65)"/><rect x="171.00" y="2" width="6.73" height="20" fill="rgb(87,87,79)"/><rect x="177.33" y="2" width="6.73" height="20" fill="rgb(102,102,94)"/><rect x="183.67" y="2" width="6.73" height="20" fill="rgb(118,118,110)"/><rect x="190.00" y="2" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="196.33" y="2" width="6.73" height="20" fill="rgb(151,151,143)"/><rect x="202.67" y="2" width="6.73" height="20" fill="rgb(167,167,159)"/><rect x="209.00" y="2" width="6.73" height="20" fill="rgb(182,182,174)"/><rect x="215.33" y="2" width="6.73" height="20" fill="rgb(196,196,188)"/><rect x="221.67" y="2" width="6.73" height="20" fill="rgb(209,209,201)"/><rect x="228.00" y="2" width="6.73" height="20" fill="rgb(219,219,211)"/><rect x="234.33" y="2" width="6.73" height="20" fill="rgb(228,228,220)"/><rect x="240.67" y="2" width="6.73" height="20" fill="rgb(234,234,226)"/><rect x="247.00" y="2" width="6.73" height="20" fill="rgb(238,238,230)"/><rect x="253.33" y="2" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="259.67" y="2" width="6.73" height="20" fill="rgb(238,238,230)"/><rect x="266.00" y="2" width="6.73" height="20" fill="rgb(234,234,226)"/><rect x="272.33" y="2" width="6.73" height="20" fill="rgb(228,228,220)"/><rect x="278.67" y="2" width="6.73" height="20" fill="rgb(219,219,211)"/><rect x="285.00" y="2" width="6.73" height="20" fill="rgb(209,209,201)"/><rect x="291.33" y="2" width="6.73" height="20" fill="rgb(196,196,188)"/><rect x="297.67" y="2" width="6.73" height="20" fill="rgb(182,182,174)"/><rect x="304.00" y="2" width="6.73" height="20" fill="rgb(167,167,159)"/><rect x="310.33" y="2" width="6.73" height="20" fill="rgb(151,151,143)"/><rect x="316.67" y="2" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="323.00" y="2" width="6.73" height="20" fill="rgb(118,118,110)"/><rect x="329.33" y="2" width="6.73" height="20" fill="rgb(102,102,94)"/><rect x="335.67" y="2" width="6.73" height="20" fill="rgb(87,87,79)"/><rect x="342.00" y="2" width="6.73" height="20" fill="rgb(73,73,65)"/><rect x="348.33" y="2" width="6.73" height="20" fill="rgb(60,60,52)"/><rect x="354.67" y="2" width="6.73" height="20" fill="rgb(50,50,42)"/><rect x="361.00" y="2" width="6.73" height="20" fill="rgb(41,41,33)"/><rect x="367.33" y="2" width="6.73" height="20" fill="rgb(35,35,27)"/><rect x="373.67" y="2" width="6.73" height="20" fill="rgb(31,31,23)"/><rect x="380.00" y="2" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="386.33" y="2" width="6.73" height="20" fill="rgb(31,31,23)"/><rect x="392.67" y="2" width="6.73" height="20" fill="rgb(35,35,27)"/><rect x="399.00" y="2" width="6.73" height="20" fill="rgb(41,41,33)"/><rect x="405.33" y="2" width="6.73" height="20" fill="rgb(50,50,42)"/><rect x="411.67" y="2" width="6.73" height="20" fill="rgb(60,60,52)"/><rect x="418.00" y="2" width="6.73" height="20" fill="rgb(73,73,65)"/><rect x="424.33" y="2" width="6.73" height="20" fill="rgb(87,87,79)"/><rect x="430.67" y="2" width="6.73" height="20" fill="rgb(102,102,94)"/><rect x="437.00" y="2" width="6.73" height="20" fill="rgb(118,118,110)"/><rect x="443.33" y="2" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="449.67" y="2" width="6.73" height="20" fill="rgb(151,151,143)"/><rect x="456.00" y="2" width="6.73" height="20" fill="rgb(167,167,159)"/><rect x="462.33" y="2" width="6.73" height="20" fill="rgb(182,182,174)"/><rect x="468.67" y="2" width="6.73" height="20" fill="rgb(196,196,188)"/><rect x="475.00" y="2" width="6.73" height="20" fill="rgb(209,209,201)"/><rect x="481.33" y="2" width="6.73" height="20" fill="rgb(219,219,211)"/><rect x="487.67" y="2" width="6.73" height="20" fill="rgb(228,228,220)"/><rect x="494.00" y="2" width="6.73" height="20" fill="rgb(234,234,226)"/><rect x="500.33" y="2" width="6.73" height="20" fill="rgb(238,238,230)"/><rect x="506.67" y="2" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="513.00" y="2" width="6.73" height="20" fill="rgb(238,238,230)"/><rect x="519.33" y="2" width="6.73" height="20" fill="rgb(234,234,226)"/><rect x="525.67" y="2" width="6.73" height="20" fill="rgb(228,228,220)"/><rect x="532.00" y="2" width="6.73" height="20" fill="rgb(219,219,211)"/><rect x="538.33" y="2" width="6.73" height="20" fill="rgb(209,209,201)"/><rect x="544.67" y="2" width="6.73" height="20" fill="rgb(196,196,188)"/><rect x="551.00" y="2" width="6.73" height="20" fill="rgb(182,182,174)"/><rect x="557.33" y="2" width="6.73" height="20" fill="rgb(167,167,159)"/><rect x="563.67" y="2" width="6.73" height="20" fill="rgb(151,151,143)"/><rect x="570.00" y="2" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="576.33" y="2" width="6.73" height="20" fill="rgb(118,118,110)"/><rect x="582.67" y="2" width="6.73" height="20" fill="rgb(102,102,94)"/><rect x="589.00" y="2" width="6.73" height="20" fill="rgb(87,87,79)"/><rect x="595.33" y="2" width="6.73" height="20" fill="rgb(73,73,65)"/><rect x="601.67" y="2" width="6.73" height="20" fill="rgb(60,60,52)"/><rect x="608.00" y="2" width="6.73" height="20" fill="rgb(50,50,42)"/><rect x="614.33" y="2" width="6.73" height="20" fill="rgb(41,41,33)"/><rect x="620.67" y="2" width="6.73" height="20" fill="rgb(35,35,27)"/><rect x="627.00" y="2" width="6.73" height="20" fill="rgb(31,31,23)"/><rect x="633.33" y="2" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="639.67" y="2" width="6.73" height="20" fill="rgb(31,31,23)"/><rect x="646.00" y="2" width="6.73" height="20" fill="rgb(35,35,27)"/><rect x="652.33" y="2" width="6.73" height="20" fill="rgb(41,41,33)"/><rect x="658.67" y="2" width="6.73" height="20" fill="rgb(50,50,42)"/><rect x="665.00" y="2" width="6.73" height="20" fill="rgb(60,60,52)"/><rect x="671.33" y="2" width="6.73" height="20" fill="rgb(73,73,65)"/><rect x="677.67" y="2" width="6.73" height="20" fill="rgb(87,87,79)"/><rect x="684.00" y="2" width="6.73" height="20" fill="rgb(102,102,94)"/><rect x="690.33" y="2" width="6.73" height="20" fill="rgb(118,118,110)"/><rect x="696.67" y="2" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="703.00" y="2" width="6.73" height="20" fill="rgb(151,151,143)"/><rect x="709.33" y="2" width="6.73" height="20" fill="rgb(167,167,159)"/><rect x="715.67" y="2" width="6.73" height="20" fill="rgb(182,182,174)"/><rect x="722.00" y="2" width="6.73" height="20" fill="rgb(196,196,188)"/><rect x="728.33" y="2" width="6.73" height="20" fill="rgb(209,209,201)"/><rect x="734.67" y="2" width="6.73" height="20" fill="rgb(219,219,211)"/><rect x="741.00" y="2" width="6.73" height="20" fill="rgb(228,228,220)"/><rect x="747.33" y="2" width="6.73" height="20" fill="rgb(234,234,226)"/><rect x="753.67" y="2" width="6.73" height="20" fill="rgb(238,238,230)"/><line x1="0.0" y1="22" x2="0.0" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="0.0" cy="22" r="2.6" fill="#e0a100"/><line x1="63.3" y1="22" x2="63.3" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="63.3" cy="22" r="2.6" fill="#e0a100"/><line x1="126.7" y1="22" x2="126.7" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="126.7" cy="22" r="2.6" fill="#e0a100"/><line x1="190.0" y1="22" x2="190.0" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="190.0" cy="22" r="2.6" fill="#e0a100"/><line x1="253.3" y1="22" x2="253.3" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="253.3" cy="22" r="2.6" fill="#e0a100"/><line x1="316.7" y1="22" x2="316.7" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="316.7" cy="22" r="2.6" fill="#e0a100"/><line x1="380.0" y1="22" x2="380.0" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="380.0" cy="22" r="2.6" fill="#e0a100"/><line x1="443.3" y1="22" x2="443.3" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="443.3" cy="22" r="2.6" fill="#e0a100"/><line x1="506.7" y1="22" x2="506.7" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="506.7" cy="22" r="2.6" fill="#e0a100"/><line x1="570.0" y1="22" x2="570.0" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="570.0" cy="22" r="2.6" fill="#e0a100"/><line x1="633.3" y1="22" x2="633.3" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="633.3" cy="22" r="2.6" fill="#e0a100"/><line x1="696.7" y1="22" x2="696.7" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="696.7" cy="22" r="2.6" fill="#e0a100"/><line x1="760.0" y1="22" x2="760.0" y2="36" stroke="#e0a100" stroke-width="1.6"/><circle cx="760.0" cy="22" r="2.6" fill="#e0a100"/><rect x="0.0" y="36" width="31.7" height="20" fill="rgb(240,240,232)" stroke="#090b0a" stroke-width="1"/><rect x="31.7" y="36" width="63.3" height="20" fill="rgb(135,135,127)" stroke="#090b0a" stroke-width="1"/><rect x="95.0" y="36" width="63.3" height="20" fill="rgb(30,30,22)" stroke="#090b0a" stroke-width="1"/><rect x="158.3" y="36" width="63.3" height="20" fill="rgb(134,134,126)" stroke="#090b0a" stroke-width="1"/><rect x="221.7" y="36" width="63.3" height="20" fill="rgb(240,240,232)" stroke="#090b0a" stroke-width="1"/><rect x="285.0" y="36" width="63.3" height="20" fill="rgb(135,135,127)" stroke="#090b0a" stroke-width="1"/><rect x="348.3" y="36" width="63.3" height="20" fill="rgb(30,30,22)" stroke="#090b0a" stroke-width="1"/><rect x="411.7" y="36" width="63.3" height="20" fill="rgb(134,134,126)" stroke="#090b0a" stroke-width="1"/><rect x="475.0" y="36" width="63.3" height="20" fill="rgb(240,240,232)" stroke="#090b0a" stroke-width="1"/><rect x="538.3" y="36" width="63.3" height="20" fill="rgb(135,135,127)" stroke="#090b0a" stroke-width="1"/><rect x="601.7" y="36" width="63.3" height="20" fill="rgb(30,30,22)" stroke="#090b0a" stroke-width="1"/><rect x="665.0" y="36" width="63.3" height="20" fill="rgb(135,135,127)" stroke="#090b0a" stroke-width="1"/><rect x="728.3" y="36" width="31.7" height="20" fill="rgb(240,240,232)" stroke="#090b0a" stroke-width="1"/></g><text x="865" y="24" class="nq-lab">20° per cycle</text><text x="865" y="48" class="nq-verdict" fill="#9fd6a6">same pattern → kept</text><text x="0" y="87" class="nq-side">world</text><text x="0" y="121" class="nq-side">eye</text><g transform="translate(78 0)"><rect x="0.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="6.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="12.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="19.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="25.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="31.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="38.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="44.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="50.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="57.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="63.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="69.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="76.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="82.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="88.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="95.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="101.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="107.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="114.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="120.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="126.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="133.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="139.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="145.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="152.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="158.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="164.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="171.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="177.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="183.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="190.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="196.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="202.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="209.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="215.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="221.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="228.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="234.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="240.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="247.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="253.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="259.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="266.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="272.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="278.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="285.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="291.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="297.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="304.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="310.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="316.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="323.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="329.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="335.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="342.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="348.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="354.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="361.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="367.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="373.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="380.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="386.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="392.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="399.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="405.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="411.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="418.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="424.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="430.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="437.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="443.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="449.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="456.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="462.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="468.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="475.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="481.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="487.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="494.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="500.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="506.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="513.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="519.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="525.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="532.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="538.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="544.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="551.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="557.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="563.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="570.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="576.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="582.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="589.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="595.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="601.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="608.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="614.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="620.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="627.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="633.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="639.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="646.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="652.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="658.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="665.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="671.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="677.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="684.00" y="72" width="6.73" height="20" fill="rgb(240,240,232)"/><rect x="690.33" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><rect x="696.67" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="703.00" y="72" width="6.73" height="20" fill="rgb(135,135,127)"/><rect x="709.33" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="715.67" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="722.00" y="72" width="6.73" height="20" fill="rgb(30,30,22)"/><rect x="728.33" y="72" width="6.73" height="20" fill="rgb(44,44,36)"/><rect x="734.67" y="72" width="6.73" height="20" fill="rgb(82,82,74)"/><rect x="741.00" y="72" width="6.73" height="20" fill="rgb(134,134,126)"/><rect x="747.33" y="72" width="6.73" height="20" fill="rgb(187,187,179)"/><rect x="753.67" y="72" width="6.73" height="20" fill="rgb(225,225,217)"/><line x1="0.0" y1="92" x2="0.0" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="0.0" cy="92" r="2.6" fill="#e0a100"/><line x1="63.3" y1="92" x2="63.3" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="63.3" cy="92" r="2.6" fill="#e0a100"/><line x1="126.7" y1="92" x2="126.7" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="126.7" cy="92" r="2.6" fill="#e0a100"/><line x1="190.0" y1="92" x2="190.0" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="190.0" cy="92" r="2.6" fill="#e0a100"/><line x1="253.3" y1="92" x2="253.3" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="253.3" cy="92" r="2.6" fill="#e0a100"/><line x1="316.7" y1="92" x2="316.7" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="316.7" cy="92" r="2.6" fill="#e0a100"/><line x1="380.0" y1="92" x2="380.0" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="380.0" cy="92" r="2.6" fill="#e0a100"/><line x1="443.3" y1="92" x2="443.3" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="443.3" cy="92" r="2.6" fill="#e0a100"/><line x1="506.7" y1="92" x2="506.7" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="506.7" cy="92" r="2.6" fill="#e0a100"/><line x1="570.0" y1="92" x2="570.0" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="570.0" cy="92" r="2.6" fill="#e0a100"/><line x1="633.3" y1="92" x2="633.3" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="633.3" cy="92" r="2.6" fill="#e0a100"/><line x1="696.7" y1="92" x2="696.7" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="696.7" cy="92" r="2.6" fill="#e0a100"/><line x1="760.0" y1="92" x2="760.0" y2="106" stroke="#e0a100" stroke-width="1.6"/><circle cx="760.0" cy="92" r="2.6" fill="#e0a100"/><rect x="0.0" y="106" width="31.7" height="20" fill="rgb(240,240,232)" stroke="#090b0a" stroke-width="1"/><rect x="31.7" y="106" width="63.3" height="20" fill="rgb(187,187,179)" stroke="#090b0a" stroke-width="1"/><rect x="95.0" y="106" width="63.3" height="20" fill="rgb(82,82,74)" stroke="#090b0a" stroke-width="1"/><rect x="158.3" y="106" width="63.3" height="20" fill="rgb(30,30,22)" stroke="#090b0a" stroke-width="1"/><rect x="221.7" y="106" width="63.3" height="20" fill="rgb(82,82,74)" stroke="#090b0a" stroke-width="1"/><rect x="285.0" y="106" width="63.3" height="20" fill="rgb(187,187,179)" stroke="#090b0a" stroke-width="1"/><rect x="348.3" y="106" width="63.3" height="20" fill="rgb(240,240,232)" stroke="#090b0a" stroke-width="1"/><rect x="411.7" y="106" width="63.3" height="20" fill="rgb(187,187,179)" stroke="#090b0a" stroke-width="1"/><rect x="475.0" y="106" width="63.3" height="20" fill="rgb(82,82,74)" stroke="#090b0a" stroke-width="1"/><rect x="538.3" y="106" width="63.3" height="20" fill="rgb(30,30,22)" stroke="#090b0a" stroke-width="1"/><rect x="601.7" y="106" width="63.3" height="20" fill="rgb(82,82,74)" stroke="#090b0a" stroke-width="1"/><rect x="665.0" y="106" width="63.3" height="20" fill="rgb(187,187,179)" stroke="#090b0a" stroke-width="1"/><rect x="728.3" y="106" width="31.7" height="20" fill="rgb(240,240,232)" stroke="#090b0a" stroke-width="1"/></g><text x="865" y="94" class="nq-lab">6° per cycle</text><text x="865" y="118" class="nq-verdict" fill="#f08a6a">false 30° pattern → aliased</text></svg>
  </footer>
</main>

<style>
.acuity-slide { grid-template-columns: 1fr 14rem; grid-template-rows: auto 1fr auto; column-gap: 1.6rem; row-gap: .8rem; padding: 2.4rem 5.8rem 1.5rem; }
.acuity-slide header, .acuity-foot { grid-column: 1 / -1; }
.acuity-grid { display: grid; grid-template-columns: 1.6rem repeat(3, 1fr); gap: .45rem .6rem; align-items: center; align-self: center; max-width: 50rem; }
.acuity-grid figure { margin: 0; }
.acuity-grid img, .acuity-why img { display: block; width: 100%; border: 1px solid #35443a; }
.row-label { writing-mode: vertical-rl; transform: rotate(180deg); justify-self: center; color: #b7c3b4; font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
.distance { justify-self: center; color: var(--honey); font-size: 1rem; }
.acuity-why { align-self: center; display: grid; gap: .7rem; border-left: 1px solid #3a4538; padding-left: 1.2rem; }
.acuity-why strong { color: #f1efe6; font-size: .95rem; }
.acuity-why figure { margin: 0; }
.acuity-why figcaption { margin-top: .3rem; color: #b7c3b4; font-size: .76rem; line-height: 1.3; }
.acuity-why figcaption b { display: block; color: var(--honey); font-size: .82rem; }
.acuity-foot { border-top: 1px solid #3a4538; padding-top: .5rem; }
.acuity-foot strong { display: block; margin-bottom: .3rem; color: #f1efe6; font-size: .88rem; }
.nq-svg { display: block; width: 70%; }
.nq-side { fill: #b7c3b4; font-size: 15px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; font-family: inherit; }
.nq-lab { fill: #f1efe6; font-size: 17px; font-weight: 650; font-family: inherit; }
.nq-verdict { font-size: 16px; font-weight: 600; font-family: inherit; }
</style>

<!--
- One real Level 1 approach clip (validation scene s000105, clip 02), frames 0, 24, 47.
- Top: the camera. Bottom: the same 32° × 19° window through the fly eye. Dashed box = the honey's true size.
- 15 blocks: 3.9°, smaller than one facet spacing: one faint facet. 5 blocks: 11.3°: a clear blob.
- Sampling theorem: sample at more than twice the highest frequency. Facets 5° apart → nothing finer than 10° per cycle.
- Bottom strip: 20° stripes, sampled every 5° (4 samples per cycle), come out the same. 6° stripes (fewer than 2 samples per cycle) come out as a false 30° pattern.
- Right: without the blur (point sampling) the honey is all-or-nothing in one facet and flickers as the fly moves: aliasing.
  The 5° Gaussian (σ ≈ 2.1°) is the low-pass filter applied before sampling: faint but stable.
-->

---
title: The Spectral Approximation
---

<main class="eye-encoding-slide eye-receptor-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">03 · Sample / colour sensing</span>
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
      <p>A linear colour-space change, like RGB → XYZ: three rows of C for this yellow facet.</p>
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
- Map RGB to three receptor signals per facet.
- Minecraft RGB gives R7 a visible-light proxy for ultraviolet.
-->

---
title: Section · Learn
---

<AlgoDivider section="learn" />

<!--
- **~5:45** · Two feature extractors on the same receptor signals.
-->

---
title: Three Vision Models
---

<AlgoLocalizationModels />

<!--
- Hand-made vs learned features: the sensor is fixed, the features are learned.
- RGB CNN vs fly-eye CNN tests the encoding.
- Fly-eye CNN vs MaleCNS vision compares readers of the same receptor signals.
-->

---
title: How the CNN Finds Honey
clicks: 1
---

<AlgoHoneyCnn :advanced="$clicks > 0" />

<!--
- Show one filter step: a weighted sum plus bias, then ReLU. The same weights scan the image.
- Stride 2, no pooling: pooling would throw away where the honey is.
- Each frame yields a visibility score and a 3D direction.
-->

---
title: Training · Same Frame, Before and After
routeAlias: training
---

<main class="eye-encoding-slide train-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">04 · Learn / training</span>
    <h2>Training moves the guess <em>onto the honey</em></h2>
  </header>
  <section class="train-pair">
    <figure>
      <div class="train-frame">
        <img src="/assets/training/frame.png" alt="A held-out fly-eye frame with the honey in view" />
        <i class="mark truth" style="left: 50.4%; top: 51.0%"></i>
        <i class="mark guess bad" style="left: 13.3%; top: 9.0%"></i>
      </div>
      <figcaption><b>Before training</b><span>honey seen? <em>0.46</em> · loss <em>1.79</em></span></figcaption>
    </figure>
    <div class="train-arrow"><span>15,000 steps</span>→</div>
    <figure>
      <div class="train-frame">
        <img src="/assets/training/frame.png" alt="The same frame" />
        <i class="mark truth" style="left: 50.4%; top: 51.0%"></i>
        <i class="mark guess good" style="left: 50.5%; top: 51.2%"></i>
      </div>
      <figcaption><b>After training</b><span>honey seen? <em>1.00</em> · loss <em>≈ 0</em></span></figcaption>
    </figure>
  </section>
  <section class="train-loop" aria-label="One training step">
    <span>frames</span><i>→</i><span>network</span><i>→</i><span>guess</span><i>↔</i><span>label</span><i>→</i><span class="hot">loss</span><i class="back">←</i><span class="back">backpropagation</span><i class="back">←</i><span class="back">Adam update</span>
  </section>
  <section class="train-time" aria-label="The recurrent connectome unrolled over frames">
    <b>MaleCNS is recurrent:</b>
    <div class="unroll">
      <img src="/assets/training/clip-0.png" alt="" /><i>→</i>
      <img src="/assets/training/clip-1.png" alt="" /><i>→</i>
      <img src="/assets/training/clip-2.png" alt="" /><i>→</i>
      <img src="/assets/training/clip-3.png" alt="" /><span class="back">← the error flows back through earlier frames</span>
    </div>
  </section>
  <footer class="train-legend"><span><i class="mark truth"></i> honey</span><span><i class="mark guess bad"></i> untrained guess</span><span><i class="mark guess good"></i> trained guess</span><span class="note">held-out test frame · written from scratch in JAX</span></footer>
</main>

<style>
.train-slide { grid-template-rows: auto auto auto auto auto; gap: .9rem; padding: 2.4rem 5.8rem 1.5rem; }
.train-pair { display: grid; grid-template-columns: 1fr 5rem 1fr; align-items: center; gap: .6rem; }
.train-pair figure { margin: 0; }
.train-frame { position: relative; }
.train-frame img { display: block; width: 100%; image-rendering: pixelated; border: 1px solid #35443a; }
.mark { position: absolute; display: inline-block; width: 1.25rem; height: 1.25rem; transform: translate(-50%, -50%); border-radius: 50%; }
.train-legend .mark { position: relative; transform: none; width: .8rem; height: .8rem; margin-right: .3rem; vertical-align: -.1rem; }
.mark.truth { border: 2.5px solid #5fe3f0; }
.mark.guess { width: .75rem; height: .75rem; }
.mark.bad { background: #f06a5a; box-shadow: 0 0 0 3px rgba(240,106,90,.35); }
.mark.good { background: #8fe39a; box-shadow: 0 0 0 3px rgba(143,227,154,.35); }
.train-pair figcaption { display: flex; justify-content: space-between; margin-top: .35rem; font-size: .9rem; }
.train-pair figcaption b { color: #f1efe6; }
.train-pair figcaption span { color: #b7c3b4; }
.train-pair figcaption em { color: var(--honey); font-style: normal; font-weight: 700; }
.train-arrow { text-align: center; color: var(--honey); font-size: 2rem; line-height: 1; }
.train-arrow span { display: block; color: #b7c3b4; font-size: .72rem; margin-bottom: .2rem; }
.train-loop { display: flex; justify-content: center; align-items: center; gap: .45rem; }
.train-loop span { border: 1px solid #5a6656; border-radius: .25rem; padding: .28rem .6rem; color: #f1efe6; font-size: .86rem; background: #121611; }
.train-loop i { color: #8e978b; font-style: normal; }
.train-loop .hot { border-color: var(--honey); }
.train-loop .back { color: var(--honey); border-color: #6b5a2a; }
.train-time { display: flex; align-items: center; gap: 1rem; }
.train-time b { color: #f1efe6; font-size: .88rem; white-space: nowrap; }
.unroll { display: flex; align-items: center; gap: .4rem; }
.unroll img { height: 3.4rem; image-rendering: pixelated; border: 1px solid #35443a; }
.unroll i { color: #8e978b; font-style: normal; }
.unroll .back { color: var(--honey); font-size: .82rem; margin-left: .4rem; }
.train-legend { display: flex; gap: 1.4rem; align-items: center; color: #b7c3b4; font-size: .76rem; border-top: 1px solid #3a4538; padding-top: .4rem; }
.train-legend .note { margin-left: auto; }
</style>

<!--
- One held-out test frame (scene s000030, honey 7.9 blocks away), the same CNN before and after training.
- Before (random weights, seed 0): honey seen 0.46, a coin flip; direction 117° left, 74° up. After 15,000 steps: 1.00, and 1.6° right, 6.1° up; truth 1.2° right, 6.4° up.
- Loss: binary cross-entropy on the sigmoid for "seen", plus 1 − cos for the direction.
- Backpropagation: the chain rule gives ∂L/∂w for every weight. Adam: m ← β₁m + (1−β₁)g, v ← β₂v + (1−β₂)g², w ← w − η m̂/(√v̂+ε). 64 frames per batch, η = 10⁻³.
- MaleCNS is recurrent: unroll it over the clip and backpropagate through time, truncated at 128 updates; gradients clipped.
-->

---
title: The Connectome as a Recurrent Network
clicks: 1
---

<AlgoConnectomeVisionModel :training="$clicks > 0" />

<!--
- Map each facet to an optic-lobe column.
- A leaky recurrent network: activity carries across frames along measured connections.
- Cell-type gains are shared like convolution weights.
- Read visibility and direction from visual projection neurons.
-->

---
title: Real Cells and Connected Visual Pathways
---

<AlgoConnectomeVisualCircuit />

<!--
- Trace one receptor-to-projection pathway.
- The arrows show measured synapse counts.
-->

---
title: Model Capacity
routeAlias: connectome-learning-limits
---

<AlgoConnectomeLearningLimits />

<!--
- MaleCNS vision shares gains by directed cell-type pair.
- Separate edge gains raised balanced accuracy from 72.9% to 76.9%.
- Live reach stayed at 38/60.
-->

---
title: Section · Detect
---

<AlgoDivider section="detect" />

<!--
- **~9:30** · Detection, scoring and generalisation.
-->

---
title: Detection: Confidence and Direction
---

<AlgoLocalizationOutputs />

<!--
- Detection = a confidence plus a location, as in YOLO; here the location is a direction.
- Compare direction against an always-ahead guess.
-->

---
title: Ground Truth and Vision Scoring
---

<main class="eye-encoding-slide vision-example-slide ground-truth-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">05 · Detect / scoring</span>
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
- Use the mask for visibility and the block position for direction.
- Score 3D direction on every visible target, including missed detections.
-->

---
title: Does It Generalize?
routeAlias: vision-generalization
---

<AlgoVisionGeneralization />

<!--
- Split by whole scene to keep related clips together.
- Overfitting: no augmentation, dropout or weight decay; the guards are the scene-wise hold-out and the validation-chosen threshold.
- Choose the MaleCNS vision cutoff on validation. Score on held-out scenes.
- Doubling Level 1 training scenes gained just 0.6 points.
-->

---
title: Offline Vision Benchmark
routeAlias: offline-vision-benchmark
---

<AlgoBenchmarkFigure figure="offline" />

<!--
- Show detection and false alarms together. Wider gaps are better.
- Level 1 fly-eye CNN: 98.9% detection, 0.2% false alarms.
- Level 2 MaleCNS vision: 91% detection, 62% false alarms.
-->

---
title: Section · Explain
---

<AlgoDivider section="explain" />

<!--
- **~12:00** · Why the models answer as they do.
-->

---
title: What Changes the Honey Score? · Saliency and Grad-CAM
routeAlias: honey-saliency
---

<AlgoSaliency />

<!--
- Same frame, two maps of what changes the honey score.
- CNN gradients concentrate on the target. MaleCNS vision spreads across the floor and pillar.
- Grad-CAM is coarse: it only has the 4 × 8 resolution of the last convolution layer.
- Three kinds of explanation: pre-, in- and post-model.
-->

---
title: What Does MaleCNS Vision Follow? · k-means on Floors
routeAlias: floor-shortcut
---

<AlgoBenchmarkFigure figure="floors" />

<!--
- k-means, k = 8, on floor colours: k-means++ seeding, then assign and re-centre until stable.
- Group test frames by floor colour and compare honey-present and honey-absent calls.
- MaleCNS vision calls dark floors honey on Levels 1–2 and bright floors on Levels 3–4.
-->

---
title: Section · Act
---

<AlgoDivider section="act" />

<!--
- **~13:15** · The prototype in a closed loop.
-->

---
title: Act · Close the Control Loop
---

<AlgoCapabilitySlide view="loop" />

<!--
- Point to the left turn and the next captured view.
- Repeat the loop until the fly reaches honey or the run ends.
-->

---
title: Act · Live Navigation Benchmark
routeAlias: live-navigation-benchmark
---

<AlgoBenchmarkFigure figure="live" />

<!--
- Match scenes and start poses across policies.
- Fly-eye CNN + rules reached 100% on Level 1 and 56–59% on Levels 2–4.
- MaleCNS vision + rules reached 25–30% on Levels 3–4.
-->

---
title: Vision Results Recap
routeAlias: conclusion
---

<main class="eye-encoding-slide end-slide">
  <header class="eye-encoding-heading">
    <span class="section-kicker">Vision results</span>
    <h2>The eye carries the honey; <em>the wiring reads the floor</em></h2>
  </header>
  <section class="end-row">
    <figure>
      <span class="end-step">02 · Capture</span>
      <div class="end-pic"><img src="/assets/world-visible-mask.webp" alt="The depth-tested honey mask" /></div>
      <p>Depth test → pixel-exact labels</p>
    </figure>
    <figure>
      <span class="end-step">03 · Sample</span>
      <div class="end-pic end-split"><img src="/assets/acuity/camera-15.png" alt="Camera at 15 blocks" /><img src="/assets/acuity/eye-15.png" alt="Fly eye at 15 blocks" /></div>
      <p>5° facets: far honey fades</p>
    </figure>
    <figure>
      <span class="end-step">04 · Learn</span>
      <div class="end-pic end-numbers">
        <div><b>99%</b><small>0.2% false alarms</small><span>Fly-eye CNN</span></div>
        <div class="brain"><b>65%</b><small>19% false alarms</small><span>MaleCNS</span></div>
      </div>
      <p>Same eye · Level 1 detection</p>
    </figure>
    <figure>
      <span class="end-step">06 · Explain</span>
      <div class="end-pic end-split"><img src="/assets/saliency/l1-frame-cnn.png" alt="CNN saliency on the honey" /><img src="/assets/saliency/l1-frame-connectome.png" alt="MaleCNS saliency on the floor" /></div>
      <p>CNN: honey · MaleCNS: floor</p>
    </figure>
  </section>
  <footer class="end-next"><b>Next</b> what changed when we trained the whole brain?</footer>
</main>

<style>
.end-slide { grid-template-rows: auto 1fr auto; }
.end-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.2rem; align-self: center; }
.end-row figure { margin: 0; display: grid; gap: .45rem; align-content: start; }
.end-step { color: #8f938d; font-size: .62rem; font-weight: 750; letter-spacing: .18em; text-transform: uppercase; }
.end-pic { height: 14rem; border: 1px solid #35443a; background: #121611; overflow: hidden; }
.end-pic img { display: block; width: 100%; height: 100%; object-fit: cover; image-rendering: pixelated; }
.end-split { display: grid; grid-template-rows: 1fr 1fr; gap: 2px; background: #090b0a; }
.end-split img { height: 100%; min-height: 0; }
.end-numbers { display: grid; grid-template-columns: 1fr 1fr; gap: 2px; background: #090b0a; }
.end-numbers > div { display: flex; flex-direction: column; justify-content: center; align-items: center; background: #121611; }
.end-numbers b { color: #ffc769; font-size: 2.7rem; font-weight: 750; letter-spacing: -.04em; line-height: 1; }
.end-numbers .brain b { color: #d3b7ff; }
.end-numbers small { color: #b7c3b4; font-size: .7rem; margin-top: .3rem; }
.end-numbers span { color: #f1efe6; font-size: .8rem; margin-top: .45rem; font-weight: 650; }
.end-row p { margin: 0; color: #e6ecdf; font-size: .95rem; font-weight: 600; }
.end-next { color: #c4cdc0; font-size: .85rem; border-top: 1px solid #3a4538; padding-top: .45rem; }
.end-next b { color: var(--honey); margin-right: .4rem; }
</style>

<!--
- Capture: perspective faces → spherical panorama; the depth test gives pixel-exact labels.
- Sample: the eye low-pass filters and samples every 5°; far honey fades before any model sees it.
- Learn: on the same eye signals, the CNN detects 99% of Level 1 in-view frames with 0.2% false alarms; MaleCNS 65% with 19%.
- Explain: gradient saliency and k-means show MaleCNS follows the floor's brightness, not the honey.
- Use the whole-brain experiment to close the talk.
-->

---
title: Whole-Brain Training Improved Honey Detection
routeAlias: full-brain-steering
---

<FullBrainSteering closing />

<!--
- We kept MaleCNS vision frozen and trained the central and descending circuits.
- The longer run reached 84.5% balanced accuracy on Level 1, with 4.3% false alarms.
- Steering remained near the constant-command baseline. Next, compare models with and without central-brain feedback using the same readout training.
- Close by 14:45.
-->

---
title: Section · Annex
routeAlias: annex-map
---

<AlgoAnnexNavigation />

<!--
- Open a reference slide if asked.
-->

---
title: Connectome Heading Goal and Action Pathways
routeAlias: annex-action-pathways
---

<ConnectomeVisualCircuit decision />

<AnnexNavigation destination="annex-action-pathways" />

<!--
- Trace the measured links for heading, goal steering and collision.
- These pathways belong to the extended model. The modular policy uses rules.
-->

---
title: Why Minecraft?
routeAlias: annex-why-minecraft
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


<AlgoAnnexNavigation destination="annex-why-minecraft" />

<!--
- Same geometry, lighting and collision rules for every policy.
- One command → one tick → the next view.
-->

---
title: Compose a Scene Recipe
routeAlias: annex-scene-recipe
---

<CapabilitySlide view="recipe" />

<AnnexNavigation destination="annex-scene-recipe" />

<!--
- Start with a level preset and change the layout parts.
-->

---
title: Reuse a Scene Part
routeAlias: annex-scene-part
---

<CapabilitySlide view="part" />

<AnnexNavigation destination="annex-scene-part" />

<!--
- Add Level 4’s nearby obstacles to the Level 3 recipe.
-->

---
title: Generate Seeded Scenes
routeAlias: annex-seeded-scenes
---

<CapabilitySlide view="seed" />

<AnnexNavigation destination="annex-seeded-scenes" />

<!--
- One recipe, three seeds. Layout, target and viewpoint have separate seed streams.
- The previews are schematic.
-->

---
title: One Fly Eye, Two Camera Formats
routeAlias: annex-camera-formats
---

<CapabilitySlide view="camera" />


<AlgoAnnexNavigation destination="annex-camera-formats" />

<!--
- Same eye geometry for panorama and perspective.
- Hollow facets fall outside the camera view.
-->

---
title: Reuse the Eye Sampling Matrix
routeAlias: annex-eye-matrix
---

<CapabilitySlide view="cache" />

<AnnexNavigation destination="annex-eye-matrix" />

<!--
- Two frames reuse one matrix with the same camera and eye geometry.
-->

---
title: Assemble Connectome Circuits
routeAlias: annex-circuit-assembly
---

<CapabilitySlide view="assembly" />

<AnnexNavigation destination="annex-circuit-assembly" />

<!--
- Select a circuit family and point out its reconstructed cells.
- The atlas combines selections across the vision and action models.
-->

---
title: Configure Circuit Dynamics and Learning
routeAlias: annex-circuit-config
---

<CapabilitySlide view="configuration" />

<AnnexNavigation destination="annex-circuit-config" />

<!--
- Compare graded visual release with the smooth threshold in the goal circuit.
- Freezing visual gains still allows readout training.
-->

---
title: Execute the Connectome on CPU or GPU
routeAlias: annex-circuit-execution
---

<CapabilitySlide view="execution" />

<AnnexNavigation destination="annex-circuit-execution" />

<!--
- Compile graph IDs into indexed arrays and run with JAX.
-->

---
title: Annex · Offline Benchmark
routeAlias: annex-offline-results
---

<LocalizationBenchmark />

<AnnexNavigation destination="annex-offline-results" />

<!--
- Use the table for exact scores. Compare models within the same level.
-->

---
title: Inspect · Four Views of a Run
routeAlias: annex-inspect-views
---

<main class="inspect-videos" aria-label="Recorded views of the simulator and models">
  <figure>
    <figcaption>Scene</figcaption>
    <video src="/assets/inspect/1-scene-clean.mp4" autoplay muted loop playsinline controls aria-label="Recorded Minecraft scenes showing the honey mask in different lighting and through occlusion" />
  </figure>
  <figure>
    <figcaption>Fly eye</figcaption>
    <video src="/assets/inspect/2-fly-eye-clean.mp4" autoplay muted loop playsinline controls aria-label="Compound-eye receptor channels, honey coverage and the 3D eye globe" />
  </figure>
  <figure>
    <figcaption>Brain</figcaption>
    <video src="/assets/inspect/3-brain-clean.mp4" autoplay muted loop playsinline controls aria-label="A walkthrough of the Brain workspace showing 3D activity, the measured circuit, the readout and the compass" />
  </figure>
  <figure>
    <figcaption>Live run</figcaption>
    <video src="/assets/inspect/4-live-clean.mp4" autoplay muted loop playsinline controls aria-label="A closed-loop episode showing the camera, path, the 12 descending neurons alongside recorded motor commands, and 3D brain activity" />
  </figure>
</main>

<AnnexNavigation destination="annex-inspect-views" />

<!--
- Point out the honey mask, receptor channels and connectome activity.
- Point out the 12 descending neurons and the recorded forward and turn commands.
- The fly did not reach the honey in this episode.
-->

---
title: Four Live Navigation Policies
routeAlias: annex-live-policies
---

<NavigationLineup />


<AlgoAnnexNavigation destination="annex-live-policies" />

<!--
- Oracle and blind runs bracket what the same rules can do.
- Fly-eye CNN and MaleCNS vision share the rule navigator and CNN clearance.
- CNN + GRU learns its own actions.
-->

---
title: Choose a Rule by Priority
routeAlias: annex-rule-priority
---

<CapabilitySlide view="rules" />

<AnnexNavigation destination="annex-rule-priority" />

<!--
- Clear path: approach honey. Blocked path: avoid collision first.
-->

---
title: Annex · Live Benchmark
routeAlias: annex-live-results
---

<NavigationBenchmark />

<AnnexNavigation destination="annex-live-results" />

<!--
- Use the table for paired reach counts and episode totals.
-->

---
title: Annex · Architecture Maps
routeAlias: annex-architecture
---

<ArchitectureDiagram />

<AnnexNavigation destination="annex-architecture" />

<!--
- Zoom into a module or switch to the package view.
- The Fabric mod drives Minecraft. Python handles the eye, models and evaluation.
-->

---
title: Annex · What we learned
routeAlias: annex-what-we-learned
---

<WhatWeLearned />


<AlgoAnnexNavigation destination="annex-what-we-learned" />

<!--
- **13:15 elapsed** · Close by **14:20**.
- Against MaleCNS vision, whole-brain training lifted Level 1 balanced accuracy from 72.9% to 84.5%.
- False alarms fell from 18.9% to 4.3%. We learned this too late to follow it up.
- Next test: toggle central-brain feedback with matched readout training.
-->
