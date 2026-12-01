<template>
  <main class="eye-encoding-slide saliency-slide">
    <header class="eye-encoding-heading">
      <span class="section-kicker">06 · Inspect / input gradients · TP13</span>
      <h2>Which inputs change <em>the honey score?</em></h2>
    </header>
    <div class="saliency-views">
      <section>
        <h3>Scene and honey mask</h3>
        <div class="map-slot">Matched frame pending</div>
        <p>Mark the visible honey so we can compare the maps with the target’s location.</p>
      </section>
      <section>
        <h3>Fly-eye CNN</h3>
        <div class="map-slot">CNN saliency pending</div>
        <p>Measure how changing each receptor value affects the score for this frame.</p>
      </section>
      <section>
        <h3>MaleCNS vision</h3>
        <div class="map-slot">MaleCNS saliency pending</div>
        <p>Hold the clip history fixed and measure how receptor values affect the score at the same tick.</p>
      </section>
    </div>
    <footer>Both maps use the same eye coordinates. A bright region marks a larger change in the score for a small change in input.</footer>
  </main>
</template>

<style scoped>
.saliency-slide { grid-template-rows: auto 1fr auto; gap: 1.05rem; padding: 2.45rem 4.25rem 2rem; }
.saliency-views { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .85rem; align-items: center; }
.saliency-views section { --slot-colour: #a7bab1; }
.saliency-views section:nth-child(2) { --slot-colour: #ffc769; }
.saliency-views section:nth-child(3) { --slot-colour: #d3b7ff; }
.saliency-views h3 { margin: 0 0 .45rem; color: var(--slot-colour); font-size: 1.05rem; }
.map-slot { display: grid; place-items: center; aspect-ratio: 1.72; border: 1px dashed #647467; color: #bac6bb; background: #151d17; font-size: .78rem; }
.saliency-views p { margin: .55rem 0 0; min-height: 3.2em; color: #c4cdc0; font-size: .78rem; line-height: 1.35; }
.saliency-slide footer { border-top: 1px solid #465346; padding-top: .55rem; color: #c4cdc0; font-size: .81rem; }
</style>
