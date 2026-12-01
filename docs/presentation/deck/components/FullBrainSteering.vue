<script setup lang="ts">
// Decisions 20–21: the full fly connectome (E4's frozen vision + central complex + descending
// neurons), level 1. Source: new-results.json → ablations.fullBrain400 / fullBrain2000.
const rows = [
  { label: 'Honey: balanced accuracy', short: '73.3%', long: '84.5%', note: 'best connectome result' },
  { label: 'Honey: false alarms', short: '35.1%', long: '4.3%', note: '' },
  { label: 'Wall or drop ahead (AUC)', short: '0.997', long: '0.998', note: '' },
  { label: 'Turn error vs a constant command', short: '3.59 vs 3.59', long: '3.77 vs 3.59', note: 'no better' },
  { label: 'Live: reached the honey', short: '1/60', long: '5/60', note: 'blind floor: 14/60' },
  { label: 'Live: left the arena', short: '38/60', long: '16/60', note: '' },
]
</script>

<template>
  <main class="eye-encoding-slide full-brain">
    <header class="eye-encoding-heading">
      <span class="section-kicker">05 · Act / the whole brain</span>
      <h2>Can the whole fly brain <em>steer?</em></h2>
    </header>
    <section class="full-brain-body">
      <div class="full-brain-model">
        <p class="full-brain-what">85,217 MaleCNS neurons: E4’s visual system, <b>frozen</b>, plus the central complex (compass, steering, goal circuit), 12 descending neurons that give the command, and a readout of walls and drops from its own circuits. Level 1.</p>
        <table aria-label="The full brain after 400 and 2,000 training steps">
          <thead><tr><th scope="col"></th><th scope="col">400 steps</th><th scope="col">2,000 steps</th><th scope="col"></th></tr></thead>
          <tbody>
            <tr v-for="row in rows" :key="row.label">
              <th scope="row">{{ row.label }}</th><td>{{ row.short }}</td><td class="long">{{ row.long }}</td><td class="note">{{ row.note }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <figure class="full-brain-clip">
        <video src="/assets/full-brain-compass.mp4" autoplay muted loop playsinline aria-label="The full brain replayed on a scan clip: the fly's view, the compass ring and activity by cell type" />
        <figcaption>Replayed on a test clip: the fly’s view, its compass ring (amber: the activity bump; dashed: the true heading) and activity by cell type.</figcaption>
      </figure>
    </section>
    <footer class="full-brain-finding">
      <strong>It sees, but it does not steer.</strong>
      <p>Longer training made its honey readout the best connectome result, with the same frozen vision, so the information was already there. Its steering never beat a constant command, so it mostly stays in the arena but wanders. That is why the main test pairs the connectome with a fixed controller.</p>
    </footer>
  </main>
</template>

<style scoped>
.full-brain { grid-template-rows: auto minmax(0, 1fr) auto; gap: .8rem; padding: 2.45rem 4.25rem 1.85rem; }
.full-brain h2 { font-size: 2.2rem; }
.full-brain-body { display: grid; grid-template-columns: 1.15fr 1fr; gap: 1.4rem; min-height: 0; align-items: start; }
.full-brain-what { margin: 0 0 .7rem; color: #c9d3c5; font-size: .82rem; line-height: 1.45; }
.full-brain-what b { color: #ffc769; }
table { width: 100%; border-collapse: collapse; font-size: .82rem; font-variant-numeric: tabular-nums; }
thead { color: #e6ecdf; background: #222c23; }
td, th { padding: .42rem .5rem; border-bottom: 1px solid #2e3930; white-space: nowrap; }
th { text-align: left; font-weight: 400; color: #d3ddce; }
thead th { font-weight: 600; text-align: right; }
td { text-align: right; color: #c6d0c2; }
td.long { color: #d3b7ff; font-weight: 700; }
td.note { color: #9aa59c; font-size: .74rem; text-align: left; }
tbody tr:nth-child(odd) { background: #151d16; }
.full-brain-clip { margin: 0; display: grid; gap: .45rem; padding: .5rem; background: #111612; border: 1px solid #35443a; }
.full-brain-clip video { width: 100%; display: block; }
.full-brain-clip figcaption { color: #b7c3b4; font-size: .72rem; line-height: 1.4; }
.full-brain-finding { border-top: 1px solid #465346; padding-top: .55rem; }
.full-brain-finding strong { color: #ffc769; font-size: .95rem; }
.full-brain-finding p { margin: .17rem 0 0; color: #d3ddce; font-size: .85rem; }
</style>
