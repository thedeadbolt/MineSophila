<script setup lang="ts">
const levels = [
  { name: 'Level 1', image: 'world-level-1.webp' },
  { name: 'Level 2', image: 'world-level-2.webp' },
  { name: 'Level 3', image: 'world-level-3-night.webp', caption: 'Night demo' },
  { name: 'Level 4', image: 'world-loop-start.webp' },
]

interface LiveResult {
  reached: number
  episodes: number
  interval: readonly [number, number]
}

const policies: {
  name: string
  detail: string
  colour: string
  results: readonly (LiveResult | null)[]
}[] = [
  { name: 'Oracle + rules', detail: 'Controller reference', colour: '#a9d9e9', results: [null, null, null, null] },
  { name: 'Fly-eye CNN + rules', detail: 'Learned perception', colour: '#ffc44c', results: [null, null, null, null] },
  { name: 'MaleCNS + rules', detail: 'Connectome honey readout', colour: '#d3b7ff', results: [null, null, null, null] },
  { name: 'End-to-end CNN + GRU', detail: 'Direct-action reference', colour: '#b7dbae', results: [null, null, null, null] },
]
</script>

<template>
  <main class="eye-encoding-slide live-benchmark">
    <header class="eye-encoding-heading">
      <span class="section-kicker">05 · Act / benchmark</span>
      <h2>How often does it <em>reach the honey?</em></h2>
    </header>

    <section class="live-results" aria-label="Final held-out navigation benchmark">
      <table>
        <thead>
          <tr>
            <th scope="col"><strong>Successful episodes</strong><small>Planned: 60 per policy per level</small></th>
            <th v-for="level in levels" :key="level.name" scope="col">
              <img :src="`/assets/${level.image}`" alt="" />
              <span>{{ level.name }}</span>
              <small v-if="level.caption">{{ level.caption }}</small>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(policy, index) in policies" :key="policy.name" :class="{ 'oracle-row': index === 0 }" :style="{ '--series': policy.colour }">
            <th scope="row"><strong>{{ policy.name }}</strong><small>{{ policy.detail }}</small></th>
            <td v-for="(result, level) in policy.results" :key="level">
              <template v-if="result">
                <strong>{{ result.reached }} / {{ result.episodes }}</strong>
                <small>95% CI {{ result.interval[0] }}–{{ result.interval[1] }}%</small>
              </template>
              <span v-else>Pending</span>
            </td>
          </tr>
        </tbody>
      </table>
    </section>

    <footer class="live-footnotes">
      <div><strong>Same test conditions</strong><span>Held-out seeds 1001–1003 · paired scenes and starts</span></div>
      <div><strong>What counts as a reach</strong><span>Honey visible and the eye within 1.5 blocks of the honey block in 3D</span></div>
    </footer>
  </main>
</template>

<style scoped>
.live-benchmark { grid-template-rows: auto auto auto; align-content: center; gap: 1.14rem; }
.live-results { border: 1px solid #40443b; border-radius: .3rem; overflow: hidden; background: #111411; }
.live-results table { width: 100%; table-layout: fixed; border-collapse: collapse; }
.live-results :is(th, td) { padding: .55rem .61rem; text-align: center; }
.live-results tr > :first-child { width: 27%; padding-left: .85rem; text-align: left; }
.live-results thead { background: #1a1e17; }
.live-results thead th { vertical-align: top; font-size: .85rem; }
.live-results thead th:first-child { vertical-align: bottom; }
.live-results thead img { display: block; width: 5.6rem; height: 2.65rem; object-fit: cover; margin: 0 auto .2rem; border-radius: .16rem; }
.live-results td strong, .live-results small { display: block; }
.live-results small { margin-top: .12rem; color: #c0c2ba; font-size: .68rem; font-weight: 400; }
.live-results tbody tr { border-top: 1px solid #33372e; }
.live-results tbody th { color: var(--series); font-size: .9rem; }
.live-results td { color: #b1b6aa; font-size: .78rem; }
.live-results td strong { color: var(--ink); font-size: 1rem; }
.live-results .oracle-row { background: #19262b; }
.live-footnotes { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.live-footnotes > div { padding: .58rem .7rem; border-top: 1px solid #615032; background: #18170f; }
.live-footnotes strong { display: block; color: #efc56a; font-size: .88rem; }
.live-footnotes span { display: block; margin-top: .15rem; color: #d0d2c8; font-size: .75rem; }
</style>
