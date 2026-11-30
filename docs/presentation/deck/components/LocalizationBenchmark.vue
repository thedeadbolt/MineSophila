<script setup lang="ts">
const models = [
  { name: 'RGB CNN', colour: '#a3d9f2' },
  { name: 'Fly-eye CNN', colour: '#ffc44c' },
  { name: 'MaleCNS vision', colour: '#d3b7ff' },
]
</script>

<template>
  <main class="eye-encoding-slide vision-benchmark">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / offline benchmark</span>
      <h2>Vision performance on <em>held-out scenes</em></h2>
    </header>

    <section class="benchmark-grid">
      <header><strong>Held-out clips</strong><span>Compare models on the same labelled frames within each level.</span></header>
      <table aria-label="Offline perception benchmark status for all models and levels">
        <thead>
          <tr><th scope="col">Vision model</th><th v-for="level in 4" :key="level" scope="col">Level {{ level }}</th></tr>
        </thead>
        <tbody>
          <tr v-for="model in models" :key="model.name" :style="{ '--series': model.colour }">
            <th scope="row"><i aria-hidden="true"></i>{{ model.name }}</th>
            <td v-for="level in 4" :key="level" aria-label="Run pending">Pending</td>
          </tr>
        </tbody>
      </table>
    </section>

    <div class="benchmark-questions">
      <div><strong>Detection by distance</strong><small>0–6 / 6–10 / 10–16 blocks</small></div>
      <div><strong>False alarms</strong><small>Share of negative frames called visible</small></div>
      <div><strong>Median direction errors</strong><small>3D angle, azimuth and elevation on all in-view frames</small></div>
    </div>
  </main>
</template>

<style scoped>
.vision-benchmark { grid-template-rows: auto auto auto; align-content: center; gap: 1.3rem; }
.benchmark-grid { border: 1px solid #393b32; border-radius: .32rem; background: #111310; overflow: hidden; }
.benchmark-grid header { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; padding: .78rem 1rem; border-bottom: 1px solid #393b32; }
.benchmark-grid header strong { font-size: 1.1rem; }
.benchmark-grid header span { color: #c0c2ba; font-size: .78rem; }
.benchmark-grid table { width: 100%; border-collapse: collapse; table-layout: fixed; }
.benchmark-grid :is(td, th) { padding: .86rem .7rem; text-align: center; font-size: .88rem; }
.benchmark-grid tr > :first-child { width: 25%; padding-left: 1rem; text-align: left; }
.benchmark-grid thead th { background: #1b1e16; color: #deddd5; font-weight: 650; }
.benchmark-grid tbody tr { border-top: 1px solid #2e3028; }
.benchmark-grid tbody th { color: var(--series); }
.benchmark-grid tbody i { display: inline-block; width: .44rem; aspect-ratio: 1; margin-right: .45rem; border-radius: 50%; background: currentColor; vertical-align: .1em; }
.benchmark-grid td { color: #aeb1a5; font-size: .8rem; }
.benchmark-questions { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; }
.benchmark-questions > div { padding: .72rem .8rem; border-top: 1px solid #615032; background: #17160e; }
.benchmark-questions strong { display: block; color: #efc56a; font-size: .91rem; }
.benchmark-questions small { color: #c0c2ba; font-size: .76rem; }
</style>
