<script setup lang="ts">
// Algorithm deck copy of LocalizationModels.vue: frames the comparison as sensors versus feature extractors. The original stays in the presentation deck.
const layers = [
  { grid: '32 × 62 / 64', channels: 16, width: '4.3rem' },
  { grid: '16 × 32', channels: 32, width: '3.7rem' },
  { grid: '8 × 16', channels: 64, width: '3.1rem' },
  { grid: '4 × 8', channels: 64, width: '2.5rem' },
]
</script>

<template>
  <main class="eye-encoding-slide vision-models">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Learn / hand-made versus learned</span>
      <h2>Three ways to estimate <em>where the honey is</em></h2>
    </header>

    <section class="cnn-comparison" aria-label="RGB and fly-eye rasters use the same CNN architecture">
      <div class="cnn-inputs">
        <article class="rgb-input">
          <h3>RGB CNN</h3>
          <figure class="input-picture rgb-picture">
            <img src="/assets/level4-premise-s000015-c00-f000.png" alt="RGB panorama with the selected patch marked" />
            <i aria-hidden="true"></i>
          </figure>
          <div><strong>64 × 124 × 3 · RGB</strong><small>Average 20 × 20 blocks of panorama pixels to form the RGB input.</small></div>
        </article>
        <article class="fly-input">
          <h3>Fly-eye CNN</h3>
          <figure class="input-picture eye-picture">
            <LocalizationEyePatch />
            <span class="raster-arrow" aria-hidden="true">→</span>
            <div class="eye-raster">
              <img src="/assets/level4-receptor-raster.png" alt="The same receptor samples placed on the CNN grid, with the corresponding cells marked" />
              <i aria-hidden="true"></i>
            </div>
          </figure>
          <div><strong>64 × 128 × 3 · receptors</strong><small>Resampled: 2.5° bins · nearest facet within 3°; otherwise black.<br>Channels R1–6, R7 and R8</small></div>
        </article>
      </div>

      <span class="cnn-join" aria-hidden="true">→</span>

      <article class="cnn-stack">
        <header><h3>Same CNN architecture</h3><span>Grid sizes: RGB / fly-eye</span></header>
        <div class="cnn-layers">
          <figure v-for="layer in layers" :key="layer.grid">
            <i :style="{ width: layer.width }" aria-hidden="true"></i>
            <figcaption><b>{{ layer.grid }}</b><small>{{ layer.channels }} channels</small></figcaption>
          </figure>
        </div>
        <p>Four <b>3 × 3</b> convolutions, stride <b>2</b>, with ReLU.</p>
        <footer><b>Flatten → 128 features → readout</b><span>325,751 parameters</span></footer>
      </article>
    </section>

    <section class="male-vision-row" aria-labelledby="malecns-model-heading">
      <h3 id="malecns-model-heading">MaleCNS vision</h3>
      <div class="male-vision-path">
        <figure>
          <img class="male-receptors" src="/assets/fly-view-s000015-false-colour.png" alt="The same scene sampled by the two compound eyes" />
          <figcaption><strong>Receptor values</strong><small>1,726 facets × 3 channels</small></figcaption>
        </figure>
        <span class="male-arrow" aria-hidden="true">→</span>
        <figure>
          <img class="male-brain" src="/assets/malecns-frontal.webp" alt="MaleCNS reconstruction" />
          <figcaption><strong>MaleCNS circuit</strong><small>Match facets to columns. Simulate activity along the measured connections.</small></figcaption>
        </figure>
        <span class="male-arrow" aria-hidden="true">→</span>
        <div class="male-readout">
          <strong>Readout from projection neurons</strong>
          <small>Honey visibility and 3D direction</small>
        </div>
      </div>
    </section>

    <aside class="model-comparisons" aria-label="The two experimental comparisons">
      <div><strong>RGB CNN ↔ Fly-eye CNN</strong><span>Same learned features, different sensor: tests the input representation.</span></div>
      <div><strong>Fly-eye CNN ↔ MaleCNS</strong><span>Same sensor, different features: filters learned freely vs a fixed anatomical wiring.</span></div>
    </aside>
  </main>
</template>

<style scoped>
.vision-models { grid-template-rows: auto auto auto auto; align-content: center; gap: .85rem; }
.model-comparisons { display: grid; grid-template-columns: 1fr 1.3fr; gap: .8rem; }
.model-comparisons > div { padding: .4rem .65rem; border-top: 1px solid #615032; background: #17160e; }
.model-comparisons strong, .model-comparisons span { display: block; }
.model-comparisons strong { color: #efc56a; font-size: .8rem; }
.model-comparisons span { margin-top: .15rem; color: #c0c2ba; font-size: .73rem; }
.cnn-comparison { display: grid; grid-template-columns: minmax(0, 1fr) 1.5rem minmax(0, 1.06fr); align-items: stretch; gap: .6rem; }
.cnn-inputs { display: grid; gap: .5rem; }
.cnn-inputs article, .cnn-stack {
  border: 1px solid #3a3c32;
  border-radius: .3rem;
  background: #111310;
}
.cnn-inputs article {
  --series: #a3d9f2;
  display: grid;
  grid-template-columns: minmax(0, 1.16fr) minmax(0, 1fr);
  grid-template-rows: auto 1fr;
  align-items: center;
  gap: .4rem .65rem;
  padding: .56rem .7rem .65rem;
  border-left: 3px solid var(--series);
}
.cnn-inputs .fly-input { --series: #ffc44c; }
.cnn-inputs h3, .cnn-stack h3, .male-vision-row h3 { margin: 0; font-size: 1rem; font-weight: 700; }
.cnn-inputs h3 { grid-column: 1 / -1; color: var(--series); }
.cnn-inputs strong { display: block; color: var(--ink); font-size: .83rem; }
.cnn-inputs small, .cnn-stack small { display: block; margin-top: .18rem; color: #c0c2ba; font-size: .71rem; line-height: 1.35; }
.input-picture { position: relative; margin: 0; }
.rgb-picture { width: min(100%, 9.3rem); }
.rgb-picture img, .eye-raster img { display: block; width: 100%; }
.rgb-picture i, .eye-raster i { position: absolute; aspect-ratio: 1; border: 1px solid var(--series); transform: translate(-50%, -50%); box-shadow: 0 0 0 1px #13150f; }
.rgb-picture i { left: 55.68%; top: 59.41%; width: .72rem; }
.eye-picture { display: flex; align-items: center; gap: .32rem; }
.eye-picture :deep(.localization-eye-patch) { --patch-width: 4.05rem; flex: none; }
.raster-arrow { color: #ffc44c; }
.eye-raster { position: relative; width: 7rem; }
.eye-raster img { image-rendering: pixelated; }
.eye-raster i { left: 44.53%; top: 57.81%; width: .55rem; }
.cnn-join { align-self: center; color: #efc56a; text-align: center; font-size: 1.45rem; }
.cnn-stack { display: grid; align-content: center; gap: .6rem; padding: .8rem 1rem; background: #151a18; }
.cnn-stack header, .cnn-stack footer { display: flex; align-items: baseline; justify-content: space-between; gap: .55rem; }
.cnn-stack header span, .cnn-stack footer span { color: #bfc2b8; font-size: .73rem; white-space: nowrap; }
.cnn-stack p { margin: .12rem 0; color: #c0c2ba; font-size: .8rem; }
.cnn-stack footer { padding-top: .52rem; border-top: 1px solid #364039; color: #e9eadf; font-size: .78rem; }
.cnn-layers { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .46rem; margin-top: .25rem; }
.cnn-layers figure { display: grid; justify-items: center; grid-template-rows: 2.9rem auto; align-items: center; margin: 0; position: relative; text-align: center; }
.cnn-layers figure + figure::before { content: '→'; position: absolute; left: -.5rem; top: .62rem; color: #9ed4ec; font-size: .82rem; }
.cnn-layers i {
  display: block; aspect-ratio: 2; border: 1px solid #9ed4ec; border-radius: .12rem;
  background: linear-gradient(#9ed4ec38 1px, transparent 1px), linear-gradient(90deg, #9ed4ec38 1px, transparent 1px), #25424a;
  background-size: .4rem .4rem;
  box-shadow: .16rem -.15rem #476879, .32rem -.29rem #2c4653;
}
.cnn-layers figcaption b { font-size: .79rem; }
.cnn-layers small { margin-top: 0; }
.male-vision-row {
  padding: .58rem .8rem .7rem; border: 1px solid #4b4255; border-left: 3px solid #d3b7ff;
  border-radius: .3rem; background: #17141b;
}
.male-vision-row h3, .male-arrow { color: #d3b7ff; }
.male-vision-path {
  display: grid; grid-template-columns: minmax(0, 1fr) 1.3rem minmax(0, 1.15fr) 1.3rem minmax(0, .94fr);
  align-items: center; gap: .65rem; margin-top: .42rem;
}
.male-vision-path figure { display: flex; align-items: center; gap: .55rem; margin: 0; }
.male-vision-path strong { display: block; color: var(--ink); font-size: .83rem; }
.male-vision-path small { display: block; margin-top: .16rem; color: #c0c2ba; font-size: .73rem; line-height: 1.25; }
.male-receptors { width: 7.25rem; }
.male-brain { width: 2.2rem; height: 3.08rem; object-fit: contain; }
.male-arrow { font-size: 1.2rem; text-align: center; }
.male-readout { padding: .5rem .6rem; border-radius: .22rem; background: #241d2c; }
</style>
