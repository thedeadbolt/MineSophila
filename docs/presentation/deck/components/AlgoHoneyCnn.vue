<script setup lang="ts">
// Algorithm deck copy of HoneyCnn.vue: names the convolution, stride versus pooling and
// learned features. The original stays in the presentation deck.
defineProps<{ advanced: boolean }>()

const raster = '/assets/level4-receptor-raster.png'
</script>

<template>
  <main class="eye-encoding-slide honey-cnn">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Learn / convolutional neural network</span>
      <h2>How the CNN <em>finds honey</em></h2>
    </header>

    <section class="convolution" aria-label="One filter moves by two pixels to fill adjacent cells in a response map">
      <figure class="source">
        <figcaption><b>Fly-eye input</b><small>R1–6, R7 and R8 values on a 64 × 128 grid</small></figcaption>
        <svg viewBox="0 0 128 64" role="img" aria-label="Real fly-eye raster with the detail region outlined">
          <image :href="raster" width="128" height="64" />
          <rect x="56" y="22" width="14" height="8" fill="none" stroke="#ffcc70" stroke-width=".75" />
        </svg>
      </figure>

      <span class="cnn-arrow" aria-hidden="true">↗</span>

      <figure class="detail">
        <figcaption><b>One 3 × 3 patch</b><small>The filter has a weight for each of the 27 values.</small></figcaption>
        <svg viewBox="0 0 14 8" role="img" aria-label="Magnified raster patch with each pixel outlined and a moving three by three window">
          <defs>
            <pattern id="honey-cnn-pixel-grid" width="1" height="1" patternUnits="userSpaceOnUse">
              <path d="M 1 0 H 0 V 1" fill="none" stroke="#fff" stroke-opacity=".43" stroke-width=".075" />
            </pattern>
          </defs>
          <image :href="raster" x="-56" y="-22" width="128" height="64" />
          <rect width="14" height="8" fill="url(#honey-cnn-pixel-grid)" />
          <rect v-if="advanced" x="4" y="2" width="3" height="3" fill="none" stroke="#ffcc70" stroke-opacity=".6" stroke-width=".075" stroke-dasharray=".19 .14" />
          <g class="filter-window" :class="{ 'filter-shift': advanced }">
            <rect x="4" y="2" width="3" height="3" fill="#ffcc70" fill-opacity=".19" stroke="#ffcc70" stroke-width=".12" />
            <path d="M 5 2 V 5 M 6 2 V 5 M 4 3 H 7 M 4 4 H 7" stroke="#ffcc70" stroke-opacity=".8" stroke-width=".07" />
          </g>
        </svg>
        <small class="scan-caption">{{ advanced ? 'Move two pixels and reuse the same weights.' : 'y = ReLU(Σ w·x + b): 27 weights and one bias. ReLU sets negative results to zero.' }}</small>
      </figure>

      <span class="cnn-arrow" aria-hidden="true">→</span>

      <figure class="response">
        <figcaption><b>One feature map</b><small>One map per filter</small></figcaption>
        <div class="response-map" aria-hidden="true">
          <i class="response-cell" :class="{ 'response-previous': advanced }"></i>
          <i class="response-cell" :class="{ 'response-next': advanced }"></i>
        </div>
        <small class="scan-caption">{{ advanced ? 'The next patch fills the cell to the right.' : 'The blue cell holds the result for the outlined patch.' }}</small>
      </figure>
    </section>

    <section class="cnn-readout" aria-label="Four convolution layers and the benchmark prediction heads">
      <div class="encoder">
        <b>Four convolution layers</b>
        <small>Stride 2 halves the grid · no pooling, so position survives.</small>
        <div class="feature-grids" aria-label="Channel counts: 16, 32, 64 and 64">
          <span>16</span><span>32</span><span>64</span><span>64</span><small>channels</small>
        </div>
      </div>
      <span class="cnn-arrow" aria-hidden="true">→</span>
      <div class="features">
        <b>128 features for both predictions</b>
        <small>Flatten the final 4 × 8 maps so the dense layer can use each location.</small>
      </div>
      <span class="cnn-arrow" aria-hidden="true">→</span>
      <div class="outputs">
        <div class="output">
          <b>Honey visibility</b>
          <small>Score from 0 to 1. Train against the visibility label on every frame.</small>
        </div>
        <div class="output">
          <b>Direction to honey</b>
          <small>Unit vector (forward, right, up). Train on in-view frames.</small>
        </div>
      </div>
    </section>
    <footer class="cnn-frame-use" aria-label="How the perception CNN handles still images and video">
      <p><strong>Learned features</strong> Trained end to end, not hand-made.</p>
      <p><strong>From scratch</strong> In JAX, no framework. One frame at a time.</p>
    </footer>
  </main>
</template>

<style scoped>
.honey-cnn {
  --map-blue: #a3d9f2;
  --patch-gold: #ffcc70;
  grid-template-rows: auto 1fr auto auto;
  gap: 1rem;
  padding: 2.75rem 4.4rem 2rem;
}

.convolution {
  display: grid;
  grid-template-columns: minmax(0, 1.2fr) 1.7rem minmax(0, 1.35fr) 1.7rem minmax(0, .85fr);
  gap: .65rem;
  align-items: center;
}
.convolution figure { margin: 0; }
.convolution figcaption { margin-bottom: .65rem; }
.honey-cnn b { display: block; color: var(--ink); font-size: 1.1rem; line-height: 1.2; }
.honey-cnn small { display: block; margin-top: .24rem; color: #b4bfac; font-size: .8rem; line-height: 1.3; }
.convolution svg { display: block; width: 100%; border: 1px solid #4a5043; border-radius: .2rem; }
.convolution image { image-rendering: pixelated; }
.convolution .detail svg { border-color: #9c7840; }
.convolution .detail b { color: var(--patch-gold); }
.convolution .response b { color: var(--map-blue); }
.cnn-arrow { color: var(--patch-gold); font-size: 1.45rem; text-align: center; }
.filter-window { transition: transform .38s ease; }
.filter-shift { transform: translateX(2px); }
.honey-cnn .scan-caption { min-height: 2.6em; margin-top: .5rem; font-size: .74rem; }
.response-map {
  position: relative;
  width: 100%;
  aspect-ratio: 1.75;
  border: 1px solid #45606a;
  border-radius: .2rem;
  background-color: #101a1d;
  background-image: linear-gradient(90deg, #2d4249 1px, transparent 1px), linear-gradient(#2d4249 1px, transparent 1px);
  background-size: calc(100% / 7) 25%;
}
.response-cell {
  position: absolute;
  inset: 25% auto auto calc(200% / 7);
  width: calc(100% / 7);
  height: 25%;
  border: 1px solid var(--map-blue);
  background: #a3d9f244;
  transition: background .25s ease, opacity .25s ease;
}
.response-cell + .response-cell { left: calc(300% / 7); opacity: 0; }
.response-cell.response-previous { background: #a3d9f212; }
.response-cell.response-next { opacity: 1; }

.cnn-readout {
  display: grid;
  grid-template-columns: minmax(0, 1.02fr) 1.7rem minmax(0, .97fr) 1.7rem minmax(0, 1.47fr);
  align-items: center;
  gap: .65rem;
  padding: 1rem 0 .35rem;
  border-top: 1px solid #3a493d;
}
.feature-grids { display: flex; align-items: center; gap: .35rem; margin-top: .55rem; }
.feature-grids small { margin: 0 0 0 .12rem; }
.feature-grids span {
  padding: .15rem .38rem;
  border: 1px solid #415b65;
  background: #17242a;
  color: var(--map-blue);
  font: .72rem/1.4 ui-monospace, monospace;
}
.outputs { display: grid; gap: .65rem; }
.output { padding-left: .65rem; border-left: 2px solid var(--map-blue); }
.output b { color: var(--map-blue); }
.cnn-frame-use {
  display: grid;
  grid-template-columns: 1fr 1.55fr;
  gap: 1rem;
  padding-top: .55rem;
  border-top: 1px solid #3a493d;
}
.cnn-frame-use p { margin: 0; color: #b4bfac; font-size: .75rem; line-height: 1.35; }
.cnn-frame-use strong { margin-right: .4rem; color: var(--map-blue); }

@media (prefers-reduced-motion: reduce) {
  .filter-window, .response-cell { transition: none; }
}
</style>
