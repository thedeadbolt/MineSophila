<script setup lang="ts">
// Post-model explanation (TP13). Source: runs/saliency/l<level>/saliency.json via
// new-results.json → saliency; panels cropped from runs/saliency/l1/saliency.png (row 2).
const levels = [
  { level: 'Level 1', cnn: 6.6, connectome: 1.8 },
  { level: 'Level 2', cnn: 3.4, connectome: 1.7 },
  { level: 'Level 3', cnn: 3.9, connectome: 1.3 },
  { level: 'Level 4', cnn: 3.3, connectome: 1.4 },
]
</script>

<template>
  <main class="eye-encoding-slide saliency-slide">
    <header class="eye-encoding-heading">
      <span class="section-kicker">06 · Inspect / input gradients · TP13</span>
      <h2>Which inputs change <em>the honey score?</em></h2>
    </header>
    <div class="saliency-views">
      <section>
        <h3>Fly-eye input</h3>
        <img src="/assets/saliency/l1-frame-eye.png" alt="A Level 1 test frame in the fly-eye image, with the honey outlined in cyan above a pillar" />
        <p>A Level 1 test frame, the honey outlined in cyan.</p>
      </section>
      <section>
        <h3>Fly-eye CNN</h3>
        <img src="/assets/saliency/l1-frame-cnn.png" alt="The CNN gradient: the brightest inputs sit inside the honey outline" />
        <p>The inputs that move its honey score sit on the honey.</p>
      </section>
      <section>
        <h3>MaleCNS vision</h3>
        <img src="/assets/saliency/l1-frame-connectome.png" alt="The MaleCNS vision input gradient: spread over the floor and the pillar below the honey, little inside the outline" />
        <p>Its gradient spreads over the floor and the pillar, not the honey.</p>
      </section>
    </div>
    <section class="saliency-numbers" aria-label="Share of saliency within 10 degrees of the honey, as a multiple of chance">
      <strong>Saliency within 10° of the honey, × chance</strong>
      <table>
        <thead><tr><th scope="col"></th><th v-for="row in levels" :key="row.level" scope="col">{{ row.level }}</th></tr></thead>
        <tbody>
          <tr class="cnn"><th scope="row">Fly-eye CNN</th><td v-for="row in levels" :key="row.level">{{ row.cnn.toFixed(1) }}×</td></tr>
          <tr class="brain"><th scope="row">MaleCNS vision</th><td v-for="row in levels" :key="row.level">{{ row.connectome.toFixed(1) }}×</td></tr>
        </tbody>
      </table>
    </section>
    <section class="saliency-finding">
      <strong>The CNN looks at the honey. MaleCNS vision barely does.</strong>
      <p>On every level the CNN puts 3–7× chance on the honey; MaleCNS vision stays at 1.3–1.8×. What it follows instead is the floor (next slide).</p>
    </section>
    <footer>Gradient of the honey score with respect to every input (Simonyan et al., 2014); for MaleCNS vision, back through its recurrent dynamics to each photoreceptor. 24 test approach clips per level, at the last frame with honey in view. Chance = the share of the eye within 10° (about 0.8%).</footer>
  </main>
</template>

<style scoped>
.saliency-slide { grid-template-rows: auto auto auto auto 1fr; gap: .8rem; padding: 2.3rem 4.25rem 1.6rem; }
.saliency-views { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .85rem; }
.saliency-views section { --slot-colour: #a7bab1; }
.saliency-views section:nth-child(2) { --slot-colour: #ffc769; }
.saliency-views section:nth-child(3) { --slot-colour: #d3b7ff; }
.saliency-views h3 { margin: 0 0 .4rem; color: var(--slot-colour); font-size: 1.05rem; }
.saliency-views img { display: block; width: 100%; image-rendering: pixelated; border: 1px solid #35443a; }
.saliency-views p { margin: .4rem 0 0; color: #c4cdc0; font-size: .8rem; line-height: 1.35; }
.saliency-numbers { display: grid; grid-template-columns: auto 1fr; gap: 1.2rem; align-items: center; border-top: 1px solid #465346; padding-top: .55rem; }
.saliency-numbers strong { color: #e6ecdf; font-size: .86rem; }
.saliency-numbers table { width: 100%; border-collapse: collapse; font-size: .84rem; font-variant-numeric: tabular-nums; }
.saliency-numbers th, .saliency-numbers td { padding: .25rem .5rem; text-align: right; border-bottom: 1px solid #2e3930; }
.saliency-numbers thead th { color: #b9c4b5; font-weight: 400; }
.saliency-numbers tbody th { text-align: left; font-weight: 600; }
.saliency-numbers .cnn th, .saliency-numbers .cnn td { color: #ffc769; }
.saliency-numbers .brain th, .saliency-numbers .brain td { color: #d3b7ff; }
.saliency-finding strong { color: #ffc769; font-size: .95rem; }
.saliency-finding p { margin: .17rem 0 0; color: #d3ddce; font-size: .85rem; }
.saliency-slide footer { color: #b7c3b4; font-size: .72rem; line-height: 1.4; align-self: end; }
</style>
