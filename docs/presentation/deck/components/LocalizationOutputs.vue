<template>
  <main class="eye-encoding-slide localization-outputs">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / model outputs</span>
      <h2>What does <em>each model return?</em></h2>
    </header>

    <div class="prediction-panels">
      <section class="prediction-panel">
        <h3>Visibility score</h3>
        <p>A continuous sigmoid score from <strong>0 to 1</strong>. Higher scores indicate stronger evidence of visible honey.</p>
        <figure class="score-example">
          <figcaption>Example</figcaption>
          <div class="score-scale" role="img" aria-label="A score of 0.78 is above the example threshold of 0.60">
            <i class="score-marker"><b>0.78</b></i>
            <i class="score-threshold"><span>0.60 threshold</span></i>
            <span class="score-zero">0</span><span class="score-one">1</span>
          </div>
        </figure>
        <div class="score-decisions">
          <div><small>Below threshold</small><strong>Not visible</strong></div>
          <div><small>At or above threshold</small><strong>Visible</strong></div>
        </div>
      </section>

      <section class="prediction-panel">
        <h3>Direction</h3>
        <p>A normalized <strong>3D vector</strong> in camera coordinates.</p>
        <figure class="direction-example" role="img" aria-label="A predicted bearing plotted against the camera's forward, right and up axes">
          <div class="direction-rays" aria-hidden="true">
            <i class="axis-up"><span>Up</span></i>
            <i class="axis-right"><span>Right</span></i>
            <i class="axis-forward"><span>Forward</span></i>
            <i class="prediction-ray"><span>Predicted direction</span></i>
          </div>
        </figure>
        <div class="direction-coordinates">(forward, right, up)</div>
      </section>
    </div>
  </main>
</template>

<style scoped>
.localization-outputs { grid-template-rows: auto auto; align-content: center; gap: 1.45rem; }
.prediction-panels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.3rem; }

.prediction-panel {
  display: flex;
  flex-direction: column;
  padding: 1.2rem 1.35rem;
  border: 1px solid #3a3a30;
  border-radius: .35rem;
  background: #111310;
}

.prediction-panel h3 { margin: 0; color: var(--ink); font-size: 1.35rem; font-weight: 700; }
.prediction-panel p { margin: .45rem 0 0; color: #d0d2c8; font-size: .94rem; line-height: 1.35; }
.prediction-panel p strong { color: var(--ink); }
.score-example, .direction-example { margin: 0; }
.score-example { min-height: 10.5rem; padding: 1rem .2rem 0; }
.score-example figcaption { color: #bfc2b8; font-size: .78rem; }

.score-scale {
  position: relative;
  height: .55rem;
  margin-top: 2.75rem;
  border-radius: .35rem;
  background: linear-gradient(90deg, #3b4036 60%, #9d772a 60%);
}

.score-scale i { position: absolute; top: 50%; font-style: normal; }
.score-marker { left: 78%; width: .8rem; height: .8rem; border-radius: 50%; background: #ffc44c; transform: translate(-50%, -50%); }
.score-marker b { position: absolute; bottom: 1rem; left: 50%; color: #ffc44c; font-size: 1.42rem; transform: translateX(-50%); }
.score-threshold { left: 60%; height: 1.15rem; border-left: 1px dashed var(--ink); transform: translateY(-50%); }
.score-threshold span,
.score-zero, .score-one { position: absolute; top: 1.35rem; color: #d0d2c8; font-size: .8rem; white-space: nowrap; }
.score-threshold span { transform: translateX(-50%); }
.score-zero { left: 0; }
.score-one { right: 0; }

.score-decisions {
  display: grid;
  grid-template-columns: 3fr 2fr;
  padding-top: .7rem;
  border-top: 1px solid #3a3a30;
}

.score-decisions small { display: block; color: #c0c2ba; font-size: .8rem; }
.score-decisions strong { display: block; color: var(--ink); font-size: 1.06rem; }
.score-decisions > div:last-child strong { color: #ffc44c; }
.direction-example { display: grid; flex: 1; align-items: center; min-height: 10.5rem; }
.direction-rays { position: relative; width: 100%; height: 10rem; }
.direction-rays i {
  position: absolute;
  bottom: 2.3rem;
  left: 26%;
  height: 1px;
  width: var(--ray-length);
  color: #b7bcb2;
  background: currentColor;
  transform: rotate(var(--ray-angle));
  transform-origin: left center;
}

.direction-rays i span {
  position: absolute;
  left: calc(100% + .36rem);
  top: 0;
  font-size: .78rem;
  font-style: normal;
  white-space: nowrap;
  transform: rotate(calc(-1 * var(--ray-angle))) translateY(-50%);
  transform-origin: left top;
}

.direction-rays .axis-up { --ray-angle: -90deg; --ray-length: 5rem; }
.direction-rays .axis-right { --ray-angle: 19deg; --ray-length: 7rem; }
.direction-rays .axis-forward { --ray-angle: -13deg; --ray-length: 8.3rem; }
.direction-rays .prediction-ray { --ray-angle: -37deg; --ray-length: 8rem; height: 2px; color: #ffc44c; }
.prediction-ray::after {
  position: absolute;
  right: 0;
  top: 50%;
  content: '';
  border-block: .24rem solid transparent;
  border-left: .42rem solid currentColor;
  transform: translateY(-50%);
}
.direction-coordinates { padding-top: .7rem; border-top: 1px solid #3a3a30; font: .95rem/1.2 ui-monospace, monospace; color: #ffc44c; }
</style>
