<template>
  <main class="eye-encoding-slide vision-example-slide">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / predictions</span>
      <h2>One visibility score and <em>one direction</em></h2>
    </header>

    <section class="vision-example" aria-label="A worked prediction on a real Minecraft frame">
      <LocalizationExampleFrame />
      <dl class="vision-example-readout">
        <div>
          <dt>Example visibility score</dt>
          <dd><strong>0.78</strong> <span>→ called visible at a cutoff of 0.50</span></dd>
          <div class="visibility-scale" role="img" aria-label="Example score 0.78 on a scale from zero to one, above a cutoff of 0.50">
            <i class="visibility-cutoff"></i><i class="visibility-marker"></i>
            <span>0</span><span>1</span>
          </div>
        </div>
        <div>
          <dt>Example 3D prediction</dt>
          <dd class="direction-angles">
            <div><strong>24.0° right</strong><small>Azimuth</small></div>
            <div><strong>4.0° down</strong><small>Elevation</small></div>
          </dd>
          <small>Camera-frame unit vector <code>(0.911, 0.406, −0.070)</code></small>
        </div>
      </dl>
    </section>
    <aside class="prediction-method">
      <div><strong>Visibility</strong><span>Apply a sigmoid to get a score from 0 to 1. A score at or above the cutoff counts as visible.</span></div>
      <div><strong>Direction</strong><span>A unit vector: forward, right and up. We score it by its 3D angle to the true direction. The navigator steers by its horizontal part, the azimuth.</span></div>
    </aside>
  </main>
</template>

<style scoped>
.visibility-scale { position: relative; height: .43rem; margin: .66rem .4rem 1.2rem 0; border-radius: .22rem; background: linear-gradient(90deg, #383c31 50%, #4a6571 50%); }
.visibility-scale i { position: absolute; top: 50%; transform: translate(-50%, -50%); }
.visibility-cutoff { left: 50%; height: .82rem; border-left: 1px dashed #e1e4d8; }
.visibility-marker { left: 78%; width: .63rem; aspect-ratio: 1; background: #9bdaef; border-radius: 50%; }
.visibility-scale span { position: absolute; top: .54rem; color: #c0c2ba; font-size: .66rem; }
.visibility-scale span:last-child { right: 0; }
.direction-angles { display: grid; grid-template-columns: 1fr 1fr; gap: .65rem; }
.direction-angles > div + div { padding-left: .65rem; border-left: 1px solid #373b31; }
.direction-angles small { margin-top: .06rem; }
.prediction-method { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
.prediction-method > div { padding: .65rem .75rem; border-top: 1px solid #4a5654; background: #131a19; }
.prediction-method strong { display: block; color: #a3d9f2; font-size: .9rem; }
.prediction-method span { display: block; margin-top: .22rem; color: #deddd5; font-size: .76rem; line-height: 1.35; }
</style>
