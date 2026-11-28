<template>
  <main class="eye-encoding-slide localization-models">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / models</span>
      <h2>Two models for <em>finding honey.</em></h2>
    </header>

    <section class="model-flow" aria-label="Two models process different representations of the same Minecraft frame">
      <figure class="model-input">
        <div class="model-image"><img src="/assets/level4-premise-s000015-c00-f000.png" alt="The RGB panorama" /></div>
        <figcaption>RGB panorama <small>124 × 64 pixels + viewing rays</small></figcaption>
      </figure>
      <span class="model-arrow" aria-hidden="true">→</span>
      <article class="model-lane rgb-lane">
        <h3>RGB CNN</h3>
        <div class="model-stages">
          <div><strong>Three convolutions</strong><p>Learn filters on the pixel grid.</p></div>
          <span class="model-arrow" aria-hidden="true">→</span>
          <div><strong>Mean and max pooling</strong><p>Summarize the feature maps for a linear readout.</p></div>
        </div>
      </article>

      <figure class="model-input">
        <div class="model-image"><img src="/assets/fly-view-s000015-false-colour.png" alt="False-colour receptor responses for the same panorama" /></div>
        <figcaption>Compound-eye view <small>Three receptor values per ommatidium</small></figcaption>
      </figure>
      <span class="model-arrow" aria-hidden="true">→</span>
      <article class="model-lane fly-lane">
        <h3>Fly-eye spatial model</h3>
        <div class="model-stages">
          <div><strong>Graph from viewing angles</strong><p>Each site uses up to six angular neighbours within the same eye.</p></div>
          <span class="model-arrow" aria-hidden="true">→</span>
          <div><strong>Honey coverage per site</strong><p>Pool site scores for visibility. Weight the viewing rays for direction.</p></div>
        </div>
      </article>
    </section>
    <footer class="model-caption">Both models process one captured frame at a time. The camera stays fixed.</footer>
  </main>
</template>

<style scoped>
.localization-models { grid-template-rows: auto auto auto; align-content: center; gap: 1.35rem; }

.model-flow {
  display: grid;
  grid-template-columns: minmax(0, .8fr) 1.5rem minmax(0, 2fr);
  grid-template-rows: repeat(2, 1fr);
  gap: .85rem .75rem;
}

.model-input,
.model-lane {
  margin: 0;
  overflow: hidden;
  border: 1px solid #393b32;
  border-radius: .3rem;
  background: #111310;
}

.model-image { background: #090b0a; }
.model-image img { display: block; width: 100%; height: 7.15rem; object-fit: contain; }
.model-input figcaption { padding: .45rem .7rem; font-size: .91rem; font-weight: 640; }
.model-input small { display: block; margin-top: .1rem; color: #c0c2ba; font-size: .75rem; font-weight: 400; }
.model-arrow { align-self: center; color: #9b9e92; font-size: 1.35rem; text-align: center; }

.model-lane { display: grid; align-content: center; gap: .65rem; padding: .85rem 1.2rem; }
.model-lane h3 { margin: 0; font-size: 1.15rem; font-weight: 700; }
.rgb-lane h3 { color: #9ed4ec; }
.fly-lane h3 { color: #ffc44c; }

.model-stages {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 1.3rem minmax(0, 1fr);
  gap: .75rem;
}

.model-stages > div { padding: .6rem .75rem; border-radius: .25rem; background: #1b1e18; }
.model-stages strong { color: var(--ink); font-size: .94rem; }
.model-stages p { margin: .2rem 0 0; color: #d0d2c8; font-size: .83rem; line-height: 1.35; }
.model-caption { color: #c0c2ba; font-size: .89rem; }
</style>
