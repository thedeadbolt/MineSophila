<script setup lang="ts">
// Decisions 20–21: the full fly connectome (E4's frozen vision + central complex + descending
// neurons), level 1. Source: new-results.json → ablations.fullBrain400 / fullBrain2000.
// Clip: scripts/render_full_brain_episode.py from runs/live-final/l1-full-brain-long-s1003,
// scene 6 (real held-out episode).
defineProps<{ closing?: boolean }>()

const rows = [
  { label: 'Sees honey (balanced accuracy)', short: '73.3%', long: '84.5%' },
  { label: 'False alarms', short: '35.1%', long: '4.3%' },
  { label: 'Wall or drop ahead (AUC)', short: '0.997', long: '0.998' },
  { label: 'Turn error · constant command = 3.59', short: '3.59', long: '3.77' },
  { label: 'Live: reached the honey', short: '1/60', long: '5/60' },
  { label: 'Live: left the arena', short: '38/60', long: '16/60' },
]
</script>

<template>
  <main class="eye-encoding-slide full-brain">
    <header class="eye-encoding-heading">
      <span class="section-kicker">{{ closing ? 'Conclusion / the whole brain' : '05 · Act / the whole brain' }}</span>
      <h2 v-if="closing">Whole-brain training improved <em>honey detection</em></h2>
      <h2 v-else>Can the whole fly brain <em>steer?</em></h2>
      <p class="full-brain-what">85,217 MaleCNS neurons: E4’s vision <b>frozen</b>, plus the central complex and 12 descending neurons that give the command.</p>
    </header>
    <section class="full-brain-body">
      <figure class="full-brain-clip">
        <video src="/assets/full-brain-episode.mp4" autoplay muted loop playsinline controls aria-label="A held-out live episode: the full brain sees the honey a few blocks away, turns away from it and drives off" />
        <figcaption v-if="closing">The crosshair marks the brain’s estimate of the honey, about 3 blocks away in this held-out episode. Drag the bar to scrub.</figcaption>
        <figcaption v-else>One held-out live episode, replayed from its log. The crosshair is where the brain says the honey is (red: a false alarm). It finds the honey 3 blocks away, then turns away and drives off. Drag the bar to scrub.</figcaption>
      </figure>
      <div class="full-brain-table">
        <table aria-label="The full brain after 400 and 2,000 training steps, Level 1">
          <thead><tr><th scope="col">Level 1</th><th scope="col">400 steps</th><th scope="col">2,000</th></tr></thead>
          <tbody>
            <tr v-for="row in rows" :key="row.label">
              <th scope="row">{{ row.label }}</th><td>{{ row.short }}</td><td class="long">{{ row.long }}</td>
            </tr>
          </tbody>
        </table>
        <p class="full-brain-floor">Blind floor, live: 14/60 reached.</p>
        <p v-if="closing" class="full-brain-method">The longer run used a stricter detection cutoff (0.36 → 0.79). Steering error stayed near the constant-command baseline.</p>
        <p v-else class="full-brain-method"><b>Methodology note.</b> Only the full brain was first run at 400 steps; the other connectome models had 1,500–2,000 and the CNNs 15,000. Longer training cut its false alarms, partly through a stricter cutoff (0.36 → 0.79), but never improved its steering.</p>
      </div>
    </section>
    <footer v-if="closing" class="full-brain-finding">
      <strong>Next test: does central-brain feedback improve vision?</strong>
      <p>Train the same readout with and without feedback to measure what the central brain contributes.</p>
    </footer>
    <footer v-else class="full-brain-finding">
      <strong>It sees, but it does not steer.</strong>
      <p>With the same frozen vision, longer training gave the best connectome perception, but steering no better than a constant command. That is why the main test pairs the connectome with a fixed controller.</p>
    </footer>
  </main>
</template>

<style scoped>
.full-brain { grid-template-rows: auto minmax(0, 1fr) auto; gap: .9rem; padding: 2.3rem 4.25rem 1.7rem; }
.full-brain h2 { font-size: 2.2rem; }
.full-brain-what { margin: .35rem 0 0; color: #c9d3c5; font-size: .86rem; }
.full-brain-what b { color: #ffc769; }
.full-brain-body { display: grid; grid-template-columns: 1.5fr 1fr; gap: 1.5rem; min-height: 0; align-items: center; }
.full-brain-clip { margin: 0; display: grid; gap: .45rem; }
.full-brain-clip video { width: 100%; display: block; border: 1px solid #35443a; }
.full-brain-clip figcaption { color: #b7c3b4; font-size: .76rem; line-height: 1.4; }
table { width: 100%; border-collapse: collapse; font-size: .84rem; font-variant-numeric: tabular-nums; }
thead { color: #e6ecdf; background: #222c23; }
td, th { padding: .5rem .5rem; border-bottom: 1px solid #2e3930; white-space: nowrap; }
th { text-align: left; font-weight: 400; color: #d3ddce; }
thead th { font-weight: 600; }
thead th:not(:first-child), td { text-align: right; }
td { color: #b9c4b5; }
td.long { color: #d3b7ff; font-weight: 700; }
tbody tr:nth-child(odd) { background: #151d16; }
.full-brain-floor { margin: .5rem 0 0; color: #9aa59c; font-size: .76rem; }
.full-brain-method { margin: .6rem 0 0; padding: .45rem .6rem; border-left: 2px solid #e6b85c; background: #1a1f17; color: #c4cdc0; font-size: .72rem; line-height: 1.4; }
.full-brain-method b { color: #ffc769; }
.full-brain-finding { border-top: 1px solid #465346; padding-top: .55rem; }
.full-brain-finding strong { color: #ffc769; font-size: .95rem; }
.full-brain-finding p { margin: .17rem 0 0; color: #d3ddce; font-size: .85rem; }
</style>
