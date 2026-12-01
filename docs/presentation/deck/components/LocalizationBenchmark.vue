<script setup lang="ts">
import data from '../figure-data/benchmarks.json'

const levels = Object.entries(data.offline.levels)
const colours: Record<string, string> = {
  'RGB CNN': '#a3d9f2', 'Fly-eye CNN': '#ffc769', MaleCNS: '#d3b7ff',
}
const percent = (value: number) => value.toFixed(1) + '%'
type Direction = Record<string, { blind: number, rows: { model: string, skill: number }[] }>
const skill = (level: string, model: string) => {
  const value = (data.direction3d as Direction)[level].rows.find((r) => r.model === model)!.skill
  return (value >= 0 ? '+' : '−') + Math.abs(value).toFixed(2)
}
</script>

<template>
  <main class="eye-encoding-slide offline-table">
    <header class="eye-encoding-heading">
      <span class="section-kicker">Annex / offline benchmark</span>
      <h2>Offline vision <em>by level</em></h2>
    </header>
    <table aria-label="Offline benchmark on held-out frames">
      <thead>
        <tr><th scope="col">Level</th><th scope="col">Model</th><th scope="col">Detection</th><th scope="col">Detection at 0–6 / 6–10 / 10–16 blocks</th><th scope="col">False alarms</th><th scope="col">Balanced accuracy</th><th scope="col">Median 3D error (skill)</th></tr>
      </thead>
      <tbody v-for="[level, { rows }] in levels" :key="level">
        <tr v-for="(row, index) in rows" :key="row.model">
          <th v-if="index === 0" :rowspan="rows.length" scope="rowgroup">{{ level }}</th>
          <th scope="row" :style="{ color: colours[row.model] }">{{ row.model }}</th>
          <td>{{ percent(row.detection) }}</td><td>{{ row.byDistance.map(percent).join(' / ') }}</td><td>{{ percent(row.falseAlarms) }}</td>
          <td>{{ percent(row.balanced) }}</td><td>{{ row.direction3d.toFixed(1) }}° ({{ skill(level, row.model) }})</td>
        </tr>
      </tbody>
    </table>
    <footer>3D error covers every in-view frame, including misses. Skill = 1 − error ÷ the blind “always ahead” guess (19.3°, 15.0°, 24.5°, 32.4° on Levels 1–4). CNN cutoff 0.5; MaleCNS at its validation cutoff.</footer>
  </main>
</template>

<style scoped>
.offline-table { grid-template-rows: auto 1fr auto; gap: .55rem; padding: 2.4rem 4.25rem 2.3rem; }
table { width: 100%; border-collapse: collapse; text-align: right; align-self: center; font-size: .81rem; font-variant-numeric: tabular-nums; }
thead { color: #e6ecdf; background: #222c23; }
tbody { border-top: 1px solid #536054; }
td, th { padding: .35rem .5rem; border-bottom: 1px solid #2e3930; }
th { text-align: left; }
thead th:nth-child(n + 3) { text-align: right; }
tbody th[scope="rowgroup"] { color: #b9c9b4; vertical-align: top; }
tbody tr:nth-child(odd) { background: #151d16; }
footer { color: #b7c3b4; font-size: .75rem; }
</style>
