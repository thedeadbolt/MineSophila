<template>
  <main class="eye-encoding-slide vision-example-slide">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / predictions</span>
      <h2>What does the model <em>predict?</em></h2>
    </header>

    <section class="vision-example" aria-label="A worked prediction on a real Minecraft frame">
      <LocalizationExampleFrame />
      <dl class="vision-example-readout">
        <div>
          <dt>Visibility score</dt>
          <dd><strong>0.78</strong> <span>→ visible at a 0.55 cutoff</span></dd>
          <div class="visibility-scale" role="img" aria-label="Example score 0.78 on a scale from zero to one, above a cutoff of 0.55">
            <i class="visibility-cutoff"></i><i class="visibility-marker"></i>
            <span>0</span><span>1</span>
          </div>
        </div>
        <div>
          <dt>Predicted bearing</dt>
          <dd><strong>24.0° right</strong></dd>
          <small>Horizontal angle from the camera’s forward axis</small>
        </div>
      </dl>
    </section>
    <aside class="prediction-method">
      <div><strong>Visibility</strong><span>Threshold the sigmoid score. On validation, pick the cutoff that maximizes the average of detection and correct rejection rates.</span></div>
      <div><strong>Bearing</strong><span>atan2(right, forward). The CNN predicts a direction pair. MaleCNS decodes a vector from visual projection neurons.</span></div>
    </aside>
  </main>
</template>

<style scoped>
.visibility-scale { position: relative; height: .43rem; margin: .66rem .4rem 1.2rem 0; border-radius: .22rem; background: linear-gradient(90deg, #383c31 55%, #4a6571 55%); }
.visibility-scale i { position: absolute; top: 50%; transform: translate(-50%, -50%); }
.visibility-cutoff { left: 55%; height: .82rem; border-left: 1px dashed #e1e4d8; }
.visibility-marker { left: 78%; width: .63rem; aspect-ratio: 1; background: #9bdaef; border-radius: 50%; }
.visibility-scale span { position: absolute; top: .54rem; color: #c0c2ba; font-size: .66rem; }
.visibility-scale span:last-child { right: 0; }
.prediction-method { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
.prediction-method > div { padding: .65rem .75rem; border-top: 1px solid #4a5654; background: #131a19; }
.prediction-method strong { display: block; color: #a3d9f2; font-size: .9rem; }
.prediction-method span { display: block; margin-top: .22rem; color: #deddd5; font-size: .76rem; line-height: 1.35; }
</style>
