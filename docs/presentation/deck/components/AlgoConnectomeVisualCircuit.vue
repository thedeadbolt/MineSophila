<script setup lang="ts">
// Algorithm deck copy of ConnectomeVisualCircuit.vue: the kicker names the Learn section.
import { computed } from 'vue'

const props = defineProps<{ decision?: boolean }>()
const rows = computed(() => props.decision ? [
  { key: 'heading', title: 'Anterior visual pathway → heading compass', detail: 'Compass: EPG · PEN · PEG · Δ7' },
  { key: 'goal', title: 'Fan-shaped body → steering', detail: 'PFN · hΔ · FC2 · PFL3 · descending pathway' },
  { key: 'collision', title: 'Collision pathway → descending neurons', detail: 'LPLC / LC looming signals → relays → body output' },
] : [
  { key: 'rh1', title: 'R1–6 → lamina → medulla → visual output', detail: 'Broadband receptor pathway' },
  { key: 'r7', title: 'R7 → colour pathway → visual output', detail: 'Dm8 · Dm9 · Tm5 partners' },
  { key: 'r8', title: 'R8 → medulla → visual output', detail: 'Mi1 · Mi4 · Tm20 relays' },
])
</script>

<template>
  <main class="eye-encoding-slide connectome-figures" :class="{ 'is-decision': decision }">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Learn / MaleCNS {{ decision ? 'decision circuits' : 'visual circuits' }}</span>
      <h2 v-if="decision">How heading and goal signals <em>reach motor pathways</em></h2>
      <h2 v-else>From photoreceptors <em>to visual output cells</em></h2>
      <div class="figure-legend"><span>MaleCNS · matched cell types on both sides</span><span><i></i> Circuit colours preserved across R / L</span><span>Front view: R at left</span><span>Arrows = measured synapses</span></div>
    </header>

    <section class="pathway-figures" aria-label="Connected examples extracted from the model's selected circuit families">
      <figure v-for="(row, i) in rows" :key="row.key" class="pathway-figure">
        <figcaption><span class="pathway-number">0{{ i + 1 }}</span><strong>{{ row.title }}</strong><small>{{ row.detail }}</small></figcaption>
        <div class="pathway-images">
          <img class="cell-anatomy" :src="`/assets/connectome-${row.key}-cells.png`" :alt="`Real neuron skeletons in shared EM coordinates for the ${row.title}`" />
          <img class="measured-path" :src="`/assets/connectome-${row.key}-path.svg`" :alt="`Connected neuron IDs, cell types and measured synapse counts for the ${row.title}`" />
        </div>
      </figure>
    </section>

    <footer class="circuit-footer">
      <div v-if="decision" class="readout action-readout"><b>Learned action readout</b><span>Descending activity → forward speed + turn rate</span></div>
      <div v-else class="readout"><b>Learned perception readout</b><span>VPN activity → honey visibility + 3D direction</span></div>
      <p v-if="decision" class="model-note">R/L marks the side where each example starts. Some connections cross to the other side.</p>
      <p v-else class="model-note">Receptor values set the input cells’ activity. Where the reconstruction misses receptors, we use templates based on measured wiring.</p>
      <small>Example paths through the selected circuits · ≥5 synapses per edge · FlyEM and collaborators · CC BY 4.0</small>
    </footer>
  </main>
</template>

<style scoped>
.connectome-figures { grid-template-rows: auto auto auto; gap: .6rem; align-content: center; padding-top: 2.8rem; padding-bottom: 2.3rem; }
.eye-encoding-heading h2 { font-size: 2.35rem; }
.figure-legend { display: flex; align-items: center; gap: 1rem; margin-top: .55rem; color: #aeb5a3; font-size: .69rem; }
.figure-legend i { display: inline-block; width: .45rem; height: .45rem; margin-right: .25rem; border-radius: 50%; background: #d3b7ff; box-shadow: .12rem 0 #ffc44c; }
.pathway-figures { display: grid; gap: .15rem; }
.pathway-figure { margin: 0; padding-top: .45rem; border-top: 1px solid #363c2e; }
.pathway-figure figcaption { display: flex; align-items: baseline; gap: .55rem; }
.pathway-number { color: #d3b7ff; font-size: .66rem; letter-spacing: .06em; }
.pathway-figure strong { color: #e5e7dc; font-size: .87rem; font-weight: 650; }
.pathway-figure figcaption small { margin-left: auto; color: #9ba38e; font-size: .65rem; }
.pathway-images { display: grid; grid-template-columns: 15rem minmax(0, 1fr); align-items: center; gap: .7rem; height: 7.2rem; }
.cell-anatomy { display: block; width: 100%; height: 7.2rem; object-fit: contain; }
.measured-path { display: block; width: 100%; height: auto; }
.circuit-footer { display: grid; gap: .35rem; }
.readout { display: flex; align-items: baseline; gap: .75rem; padding: .5rem .7rem; background: #14232a; border-left: 2px solid #9ed4ec; color: #9ed4ec; font-size: .78rem; }
.readout span { color: #d5e0df; }
.action-readout { background: #25200f; border-color: #efc56a; color: #efc56a; }
.model-note { margin: 0; color: #bcc1af; font-size: .66rem; line-height: 1.35; }
.circuit-footer > small { color: #828c77; font-size: .59rem; }
.is-decision .pathway-number { color: #efc56a; }
</style>
