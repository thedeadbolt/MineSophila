<script setup lang="ts">
// Closing slide. Every number is in docs/records/reports/2026-11-29-endgame-results.md.
const points = [
  {
    head: 'Whole-brain training improved honey detection.',
    body: 'On Level 1, balanced accuracy rose from 72.9% to 84.5% and false alarms fell from 18.9% to 4.3% compared with MaleCNS vision.',
  },
  {
    head: 'The fly’s eye carries the honey.',
    body: 'A CNN on the same 1,726 ommatidia finds it: 99% detection on Level 1, and 3D direction far better than a blind guess on every level.',
  },
  {
    head: 'The connectome learned a shortcut.',
    body: 'MaleCNS vision follows the floor’s brightness more than the honey; its attention sits off the honey. One gain per synapse (26× the parameters) did not change that.',
  },
]
const next = [
  'We found this gain too late in the project. We should have pursued whole-brain training earlier and tested the role of central-brain feedback.',
  'Use the recorded honey masks as training targets.',
  'Normalise contrast at the input, to take away the brightness shortcut.',
  'Train perception, memory and steering on targeted tasks before combining them.',
]
</script>

<template>
  <main class="eye-encoding-slide learned">
    <header class="eye-encoding-heading">
      <span class="section-kicker">07 · Learned</span>
      <h2>What we <em>learned</em></h2>
    </header>
    <ol class="learned-points">
      <li v-for="(point, index) in points" :key="point.head">
        <span class="learned-index">{{ index + 1 }}</span>
        <div><strong>{{ point.head }}</strong><p>{{ point.body }}</p></div>
      </li>
    </ol>
    <section class="learned-next">
      <strong>What we would try next</strong>
      <ul><li v-for="item in next" :key="item">{{ item }}</li></ul>
    </section>
  </main>
</template>

<style scoped>
.learned { grid-template-rows: auto auto 1fr; gap: 1.3rem; padding: 2.6rem 4.5rem 2.2rem; }
.learned h2 { font-size: 2.4rem; }
.learned-points { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.learned-points li { display: grid; grid-template-columns: auto 1fr; gap: .85rem; padding: 1.4rem 1.3rem 1.6rem; background: #141b15; border: 1px solid #35443a; border-top: 2px solid #e6b85c; }
.learned-index { color: #e6b85c; font-size: 2.1rem; font-weight: 700; line-height: 1; }
.learned-points strong { display: block; color: #f1ead6; font-size: 1.32rem; line-height: 1.28; }
.learned-points p { margin: .7rem 0 0; color: #c9d2c5; font-size: 1.02rem; line-height: 1.5; }
.learned-next { align-self: end; border-top: 1px solid #465346; padding-top: .7rem; }
.learned-next strong { color: #ffc769; font-size: .95rem; }
.learned-next ul { margin: .4rem 0 0; padding-left: 1.1rem; color: #d3ddce; font-size: .95rem; line-height: 1.6; }
</style>
