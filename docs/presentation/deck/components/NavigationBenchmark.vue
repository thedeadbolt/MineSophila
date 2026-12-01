<script setup lang="ts">
import data from '../figure-data/benchmarks.json'

const levels = Object.entries(data.live.levels)
</script>

<template>
  <main class="eye-encoding-slide live-table">
    <header class="eye-encoding-heading">
      <span class="section-kicker">Annex / live benchmark</span>
      <h2>Reaches <em>by seed</em></h2>
    </header>
    <table aria-label="Held-out navigation benchmark by seed">
      <thead>
        <tr><th scope="col">Level</th><th scope="col">Policy</th><th scope="col">Seeds 1001 · 1002 · 1003</th><th scope="col">Total</th><th scope="col">95% Wilson interval</th><th scope="col">Left arena</th></tr>
      </thead>
      <tbody v-for="[level, { episodes, rows }] in levels" :key="level">
        <tr v-for="(row, index) in rows" :key="data.live.policies[index]">
          <th v-if="index === 0" :rowspan="rows.length" scope="rowgroup">{{ level }}</th>
          <th scope="row">{{ data.live.policies[index] }}</th>
          <td>{{ row.perSeed }}</td><td>{{ row.reached }}/{{ episodes }}</td>
          <td>{{ row.interval[0] }}–{{ row.interval[1] }}%</td><td>{{ row.leftArena }}</td>
        </tr>
      </tbody>
    </table>
    <footer>Leaving the arena counts as a miss. Four Level 3 scenes failed setup for every policy. Live results for Levels 2 and 4 are pending.</footer>
  </main>
</template>

<style scoped>
.live-table { grid-template-rows: auto 1fr auto; gap: .7rem; padding: 2.4rem 4.25rem 2.4rem; }
table { width: 100%; border-collapse: collapse; text-align: right; align-self: center; font-size: .81rem; font-variant-numeric: tabular-nums; }
thead { color: #e6ecdf; background: #222c23; }
tbody { border-top: 1px solid #536054; }
td, th { padding: .45rem .5rem; border-bottom: 1px solid #2e3930; }
th { text-align: left; }
thead th:nth-child(n + 3) { text-align: right; }
tbody th[scope="rowgroup"] { color: #b9c9b4; vertical-align: top; }
tbody tr:nth-child(odd) { background: #151d16; }
footer { color: #b7c3b4; font-size: .75rem; }
</style>
