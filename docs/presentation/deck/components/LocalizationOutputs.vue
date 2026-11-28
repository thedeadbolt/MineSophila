<template>
  <main class="eye-encoding-slide vision-outputs">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / predictions</span>
      <h2>Can it see honey? <em>Which way?</em></h2>
    </header>

    <div class="prediction-panels">
      <section>
        <h3>Visibility</h3>
        <p>Each model returns a continuous score between 0 and 1.</p>
        <div class="score-scale" role="img" aria-label="A higher example score is above the selected threshold and is classified as visible">
          <span class="scale-start">0</span><span class="scale-end">1</span>
          <span class="score-threshold">Cutoff</span>
          <span class="score-marker">Model score</span>
        </div>
        <div class="score-decisions"><span>Below cutoff · <b>not visible</b></span><span>At or above · <b>visible</b></span></div>
        <p>Choose the cutoff by balanced accuracy on validation. Use it unchanged on test scenes.</p>
        <div class="score-formula">Balanced accuracy = (detection rate + correct rejection rate) / 2</div>
      </section>

      <section>
        <h3>Horizontal bearing</h3>
        <p>An angle relative to the fly’s forward direction.</p>
        <div class="bearing-diagram" role="img" aria-label="A camera with a forward ray at zero degrees and a predicted ray pointing right">
          <i class="bearing-origin"></i><i class="bearing-forward"></i><i class="bearing-predicted"></i>
          <span class="bearing-axis-label">Forward · 0°</span>
          <span class="bearing-ray-label">Predicted direction</span>
        </div>
        <div class="bearing-sources">
          <span><b>CNNs</b> · angle from the predicted direction pair</span>
          <span><b>MaleCNS</b> · direction decoded from projection neurons</span>
        </div>
      </section>
    </div>

    <footer class="vision-output-note">The fly-eye CNN also estimates target distance and 18 wall/drop clearances for navigation.</footer>
  </main>
</template>

<style scoped>
.vision-outputs { grid-template-rows: auto auto auto; align-content: center; gap: 1.2rem; }
.prediction-panels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.2rem; }
.prediction-panels section { padding: 1.05rem 1.25rem; border: 1px solid #3b3d33; border-radius: .3rem; background: #111310; }
.prediction-panels h3 { margin: 0; font-size: 1.35rem; font-weight: 700; }
.prediction-panels p, .vision-output-note { margin: .38rem 0 0; color: #c0c2ba; font-size: .88rem; line-height: 1.4; }
.score-scale { position: relative; height: .5rem; margin: 4.05rem .2rem 3.05rem; border-radius: .4rem; background: linear-gradient(90deg, #48493d 54%, #b58b37 54%); }
.score-scale span { position: absolute; color: #c0c2ba; font-size: .77rem; white-space: nowrap; }
.scale-start, .scale-end { top: .8rem; }
.scale-start { left: 0; }
.scale-end { right: 0; }
.score-scale .score-threshold, .score-scale .score-marker { transform: translateX(-50%); }
.score-threshold { left: 54%; top: .9rem; }
.score-threshold::before { position: absolute; bottom: 100%; left: 50%; height: .65rem; border-left: 1px dashed #f4f1e9; content: ''; }
.score-scale .score-marker { left: 78%; bottom: 1.1rem; color: #ffc44c; font-weight: 700; }
.score-marker::after { position: absolute; top: calc(100% + .15rem); left: 50%; width: .74rem; aspect-ratio: 1; border-radius: 50%; background: currentColor; content: ''; transform: translateX(-50%); }
.score-decisions, .bearing-sources { display: grid; gap: .4rem; padding: .65rem 0 .35rem; border-top: 1px solid #3a3a30; color: #c0c2ba; font-size: .8rem; }
.score-decisions { grid-template-columns: 1fr 1fr; }
.score-decisions b, .bearing-sources b { color: var(--ink); }
.score-decisions span:last-child b { color: #ffc44c; }
.score-formula { margin-top: .48rem; color: #efc56a; font-size: .74rem; }
.bearing-diagram { position: relative; height: 7.6rem; margin: .45rem 0 0; }
.bearing-origin, .bearing-forward, .bearing-predicted { position: absolute; left: 27%; bottom: 1.1rem; }
.bearing-origin { width: .45rem; aspect-ratio: 1; border-radius: 50%; background: #f4f1e9; transform: translate(-50%,50%); }
.bearing-forward, .bearing-predicted { height: 1px; width: 5rem; transform-origin: left; }
.bearing-forward { transform: rotate(-90deg); border-top: 1px dashed #d0d2c8; }
.bearing-predicted { transform: rotate(-38deg); background: #ffc44c; }
.bearing-predicted::after { position: absolute; right: 0; top: 50%; border-left: .4rem solid #ffc44c; border-block: .2rem solid transparent; transform: translateY(-50%); content: ''; }
.bearing-diagram span { position: absolute; font-size: .78rem; white-space: nowrap; }
.bearing-axis-label { left: 27%; bottom: 6.2rem; transform: translateX(-50%); }
.bearing-ray-label { left: calc(27% + 4.3rem); bottom: 4.15rem; color: #ffc44c; }
</style>
