<script setup lang="ts">
// Algorithm deck: post-model explanations, gradient saliency and Grad-CAM side by side.
// Source: runs/saliency/l<level>/saliency.json via new-results.json → saliency; panels cropped
// from runs/saliency/l1/saliency.png (row 2; l1-frame-gradcam.png is that row's Grad-CAM panel).
const levels = [
  { level: 'Level 1', cnn: 6.6, gradcam: 1.0, connectome: 1.8 },
  { level: 'Level 2', cnn: 3.4, gradcam: 1.8, connectome: 1.7 },
  { level: 'Level 3', cnn: 3.9, gradcam: 2.6, connectome: 1.3 },
  { level: 'Level 4', cnn: 3.3, gradcam: 1.8, connectome: 1.4 },
]
</script>

<template>
  <main class="eye-encoding-slide saliency-slide">
    <header class="eye-encoding-heading">
      <span class="section-kicker">06 · Explain / post-model</span>
      <h2>Which inputs change <em>the honey score?</em></h2>
    </header>
    <div class="saliency-views">
      <section>
        <h3>Fly-eye input</h3>
        <img src="/assets/saliency/l1-frame-eye.png" alt="A Level 1 test frame in the fly-eye image, with the honey outlined in cyan above a pillar" />
        <p>Level 1 test frame, honey outlined.</p>
      </section>
      <section>
        <h3>CNN · gradient saliency</h3>
        <img src="/assets/saliency/l1-frame-cnn.png" alt="The CNN gradient: the brightest inputs sit inside the honey outline" />
        <p><b>∂ score / ∂ input</b>: peaks on the honey.</p>
      </section>
      <section>
        <h3>CNN · Grad-CAM</h3>
        <img src="/assets/saliency/l1-frame-gradcam.png" alt="The CNN Grad-CAM map: a coarse 4 by 8 grid of the last convolution layer, upsampled" />
        <p>Last conv layer: only <b>4 × 8</b> cells.</p>
      </section>
      <section>
        <h3>MaleCNS · gradient</h3>
        <img src="/assets/saliency/l1-frame-connectome.png" alt="The MaleCNS vision input gradient: spread over the floor and the pillar below the honey, little inside the outline" />
        <p>Through time to each receptor: on the floor.</p>
      </section>
    </div>
    <section class="saliency-numbers" aria-label="Share of saliency within 10 degrees of the honey, as a multiple of chance">
      <strong>Saliency within 10° of the honey, × chance</strong>
      <table>
        <thead><tr><th scope="col"></th><th v-for="row in levels" :key="row.level" scope="col">{{ row.level }}</th></tr></thead>
        <tbody>
          <tr class="cnn"><th scope="row">CNN gradient</th><td v-for="row in levels" :key="row.level">{{ row.cnn.toFixed(1) }}×</td></tr>
          <tr class="gradcam"><th scope="row">CNN Grad-CAM</th><td v-for="row in levels" :key="row.level">{{ row.gradcam.toFixed(1) }}×</td></tr>
          <tr class="brain"><th scope="row">MaleCNS gradient</th><td v-for="row in levels" :key="row.level">{{ row.connectome.toFixed(1) }}×</td></tr>
        </tbody>
      </table>
    </section>
    <section class="saliency-kinds" aria-label="Three kinds of explanation: pre-, in- and post-model">
      <div><b>Pre-model</b><span>k-means on the data (next slide)</span></div>
      <div><b>In-model</b><span>MaleCNS: every unit is a named cell</span></div>
      <div><b>Post-model</b><span>gradients and Grad-CAM (this slide)</span></div>
    </section>
    <footer>Gradient saliency: Simonyan et al., 2014. Grad-CAM: Selvaraju et al., 2017; its resolution is that of the last convolution layer, so it scores lower on a small target. 24 test approach clips per level, at the last frame with honey in view. Chance = the share of the eye within 10° (about 0.8%).</footer>
  </main>
</template>

<style scoped>
.saliency-slide { grid-template-rows: auto auto auto auto 1fr; gap: .7rem; padding: 2.3rem 4.25rem 1.4rem; }
.saliency-views { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .75rem; }
.saliency-views section { --slot-colour: #a7bab1; }
.saliency-views section:nth-child(2) { --slot-colour: #ffc769; }
.saliency-views section:nth-child(3) { --slot-colour: #f39a5a; }
.saliency-views section:nth-child(4) { --slot-colour: #d3b7ff; }
.saliency-views h3 { margin: 0 0 .35rem; color: var(--slot-colour); font-size: .95rem; }
.saliency-views img { display: block; width: 100%; image-rendering: pixelated; border: 1px solid #35443a; }
.saliency-views p { margin: .35rem 0 0; color: #c4cdc0; font-size: .74rem; line-height: 1.3; }
.saliency-views p b { color: #ecf0e6; }
.saliency-numbers { display: grid; grid-template-columns: auto 1fr; gap: 1.2rem; align-items: center; border-top: 1px solid #465346; padding-top: .45rem; }
.saliency-numbers strong { color: #e6ecdf; font-size: .84rem; }
.saliency-numbers table { width: 100%; border-collapse: collapse; font-size: .8rem; font-variant-numeric: tabular-nums; }
.saliency-numbers th, .saliency-numbers td { padding: .18rem .5rem; text-align: right; border-bottom: 1px solid #2e3930; }
.saliency-numbers thead th { color: #b9c4b5; font-weight: 400; }
.saliency-numbers tbody th { text-align: left; font-weight: 600; }
.saliency-numbers .cnn th, .saliency-numbers .cnn td { color: #ffc769; }
.saliency-numbers .gradcam th, .saliency-numbers .gradcam td { color: #f39a5a; }
.saliency-numbers .brain th, .saliency-numbers .brain td { color: #d3b7ff; }
.saliency-kinds { display: grid; grid-template-columns: repeat(3, 1fr); gap: .75rem; }
.saliency-kinds div { border-left: 2px solid #ffc769; padding: .15rem 0 .15rem .6rem; }
.saliency-kinds b { display: block; color: #ffc769; font-size: .84rem; }
.saliency-kinds span { color: #d3ddce; font-size: .76rem; line-height: 1.3; }
.saliency-slide footer { color: #b7c3b4; font-size: .66rem; line-height: 1.35; align-self: end; }
</style>
