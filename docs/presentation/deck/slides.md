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
- Reveal the honey block.
- Two tests: recover the target from vision, then navigate to it.
-->

---
title: Section · Biology
---

<SectionDivider section="biology" />

<!--
- **0:40 elapsed** · Introduce the eye and the wiring.
-->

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
- Each facet samples a different direction.
- R1–6 carry contrast and motion cues. R7 and R8 sample different wavelengths.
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
- Point out the optic lobes and central brain.
- MaleCNS supplies measured wiring. The model supplies neuron dynamics.
-->

---
title: Section · World
---

<SectionDivider section="world" />

<!--
- **1:55 elapsed** · Show how we control the task and get ground truth.
-->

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
- Same geometry, lighting and collision rules for every policy.
- One command → one tick → the next view.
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
- Open target → look-alikes → occlusion → structured arenas.
- Seeds let us reuse the same layouts across policies.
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
- Six views from one tick become one panorama.
- Depth-tested honey pixels give us a visibility mask.
- The mask and RGB share the same coordinates.
-->

---
title: Section · See
---

<SectionDivider section="see" />

<!--
- **3:25 elapsed** · Turn the panorama into receptor signals.
-->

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
- Trace the marked direction from the panorama to one facet.
- Average nearby pixels in linear light.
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
- Map RGB to three receptor signals per facet.
- Minecraft RGB gives R7 a visible-light proxy for ultraviolet.
-->

---
title: One Fly Eye, Two Camera Formats
---

<CapabilitySlide view="camera" />

<!--
- Same eye geometry for panorama and perspective.
- Hollow facets fall outside the camera view.
-->

---
title: Section · Process
---

<SectionDivider section="process" />

<!--
- **4:55 elapsed** · Compare what the three models recover.
-->

---
title: Three Vision Models
---

<LocalizationModels />

<!--
- RGB CNN vs fly-eye CNN tests the encoding.
- Fly-eye CNN vs MaleCNS vision compares readers of the same receptor signals.
-->

---
title: How the CNN Finds Honey
clicks: 1
---

<HoneyCnn :advanced="$clicks > 0" />

<!--
- Show one filter step. The same weights scan the image.
- Each frame yields a visibility score and a 3D direction.
-->

---
title: Selected Connectome Circuits and Neuron Dynamics
clicks: 1
---

<ConnectomeVisionModel :training="$clicks > 0" />

<!--
- Map each facet to an optic-lobe column.
- Activity carries across frames along measured connections.
- Read visibility and direction from visual projection neurons.
-->

---
title: Real Cells and Connected Visual Pathways
---

<ConnectomeVisualCircuit />

<!--
- Trace one receptor-to-projection pathway.
- The arrows show measured synapse counts.
-->

---
title: Visibility and 3D Direction
---

<LocalizationOutputs />

<!--
- Show the two outputs: honey in view and direction in 3D.
- Compare direction against an always-ahead guess.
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
- Use the mask for visibility and the block position for direction.
- Score 3D direction on every visible target, including missed detections.
-->

---
title: Does It Generalize? · TP7
routeAlias: vision-generalization
---

<VisionGeneralization />

<!--
- Split by whole scene to keep related clips together.
- Choose the MaleCNS vision cutoff on validation. Score on held-out scenes.
- Doubling Level 1 training scenes gained just 0.6 points.
-->

---
title: Offline Vision Benchmark
routeAlias: offline-vision-benchmark
---

<BenchmarkFigure figure="offline" />

<!--
- Show detection and false alarms together. Wider gaps are better.
- Level 1 fly-eye CNN: 98.9% detection, 0.2% false alarms.
- Level 2 MaleCNS vision: 91% detection, 62% false alarms.
-->

---
title: How Much Could the Connectome Learn?
routeAlias: connectome-learning-limits
---

<ConnectomeLearningLimits />

<!--
- MaleCNS vision shares gains by directed cell-type pair.
- Separate edge gains raised balanced accuracy from 72.9% to 76.9%.
- Live reach stayed at 38/60.
-->

---
title: Section · Act
---

<SectionDivider section="act" />

<!--
- **9:05 elapsed** · Test whether perception gets the fly to the target.
-->

---
title: Four Live Navigation Policies
---

<NavigationLineup />

<!--
- Oracle and blind runs bracket what the same rules can do.
- Fly-eye CNN and MaleCNS vision share the rule navigator and CNN clearance.
- CNN + GRU learns its own actions.
-->

---
title: Close the Control Loop
---

<CapabilitySlide view="loop" />

<!--
- Point to the left turn and the next captured view.
- Repeat the loop until the fly reaches honey or the run ends.
-->

---
title: Live Navigation Benchmark
routeAlias: live-navigation-benchmark
---

<BenchmarkFigure figure="live" />

<!--
- Match scenes and start poses across policies.
- Fly-eye CNN + rules reached 100% on Level 1 and 56–59% on Levels 2–4.
- MaleCNS vision + rules reached 25–30% on Levels 3–4.
-->

---
title: Can the Whole Fly Brain Steer?
routeAlias: full-brain-steering
---

<FullBrainSteering />

<!--
- Keep MaleCNS vision frozen and add central and descending circuits.
- After 2,000 steps, honey detection reached 84.5% balanced accuracy.
- Show the turn away. Whole brain reached 5/60, blind rules reached 14/60.
-->

---
title: Section · Inspect
---

<SectionDivider section="inspect" />

<!--
- **11:50 elapsed** · Look at what drove the vision-only model’s guesses.
-->

---
title: What Changes the Honey Score? · Saliency
routeAlias: honey-saliency
---

<SaliencyPlaceholder />

<!--
- Same frame, two maps of what changes the honey score.
- CNN gradients concentrate on the target. MaleCNS vision spreads across the floor and pillar.
-->

---
title: What Does MaleCNS Vision Follow? · Floor Brightness
routeAlias: floor-shortcut
---

<BenchmarkFigure figure="floors" />

<!--
- Group test frames by floor colour and compare honey-present and honey-absent calls.
- MaleCNS vision calls dark floors honey on Levels 1–2 and bright floors on Levels 3–4.
-->

---
title: What We Learned
routeAlias: what-we-learned
---

<WhatWeLearned />

<!--
- **13:15 elapsed** · Close by **14:20**.
- Against MaleCNS vision, whole-brain training lifted Level 1 balanced accuracy from 72.9% to 84.5%.
- False alarms fell from 18.9% to 4.3%. We learned this too late to follow it up.
- Next test: toggle central-brain feedback with matched readout training.
-->

---
title: Section · Annex
routeAlias: annex-map
---

<AnnexNavigation />

<!--
- Open a reference slide if asked.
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
title: Reuse the Eye Sampling Matrix
routeAlias: annex-eye-matrix
---

<CapabilitySlide view="cache" />

<AnnexNavigation destination="annex-eye-matrix" />

<!--
- Two frames reuse one matrix with the same camera and eye geometry.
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
title: Choose a Rule by Priority
routeAlias: annex-rule-priority
---

<CapabilitySlide view="rules" />

<AnnexNavigation destination="annex-rule-priority" />

<!--
- Clear path: approach honey. Blocked path: avoid collision first.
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
title: Annex · Offline Benchmark
routeAlias: annex-offline-results
---

<LocalizationBenchmark />

<AnnexNavigation destination="annex-offline-results" />

<!--
- Use the table for exact scores. Compare models within the same level.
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
