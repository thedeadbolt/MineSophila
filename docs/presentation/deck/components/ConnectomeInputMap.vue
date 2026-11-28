<script setup lang="ts">
const channels = [
  { name: 'R1–6', value: '0.090', target: 'R1–R6 cells', colour: '#f5d575' },
  { name: 'R7', value: '0.021', target: 'R7 cells', colour: '#c8a9ff' },
  { name: 'R8', value: '0.108', target: 'R8 cells', colour: '#93e1ec' },
]
</script>

<template>
  <main class="eye-encoding-slide connectome-input-map">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / retinotopic map</span>
      <h2>How does the eye <em>feed the connectome?</em></h2>
    </header>

    <section class="input-map-flow" aria-label="Align directions to connectome columns, then route the three receptor channels to their matching cell types">
      <figure class="mapping-figure">
        <figcaption><strong>Simulated eye</strong><small>Same right-eye patch as the models slide</small></figcaption>
        <LocalizationEyePatch />
        <span>One facet samples a viewing direction.</span>
      </figure>

      <span class="map-arrow" aria-hidden="true">→</span>

      <figure class="mapping-figure">
        <figcaption><strong>MaleCNS columns</strong><small>Fit each eye to its aligned column grid</small></figcaption>
        <div class="mapping-columns" role="img" aria-label="Schematic hexagonal layout of optic-lobe columns with one column highlighted">
          <div v-for="row in 5" :key="row">
            <i v-for="column in 7" :key="column" :class="{ 'is-marked': row === 3 && column === 4 }"></i>
          </div>
        </div>
        <span>Match facets to distinct columns by visual position. Column schematic.</span>
      </figure>

      <span class="map-arrow" aria-hidden="true">→</span>

      <figure class="mapping-figure mapping-ports">
        <figcaption><strong>Photoreceptor inputs</strong><small>Route each channel to cells of the matching type</small></figcaption>
        <dl>
          <div v-for="channel in channels" :key="channel.name" :style="{ '--channel': channel.colour }">
            <dt>{{ channel.name }} <b>{{ channel.value }}</b></dt>
            <dd><i aria-hidden="true">→</i>{{ channel.target }}</dd>
          </div>
        </dl>
      </figure>
    </section>

    <aside class="mapping-reason">
      <strong>Where the retina is missing</strong>
      <span>Complete the column with template receptors using average synapse counts measured in reconstructed columns.</span>
    </aside>
  </main>
</template>

<style scoped>
.connectome-input-map { grid-template-rows: auto auto auto; align-content: center; gap: 1.35rem; }
.input-map-flow {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 1.4rem minmax(0, 1fr) 1.4rem minmax(0, 1.05fr);
  gap: .65rem;
}
.mapping-figure {
  display: grid;
  grid-template-rows: auto 1fr auto;
  gap: .8rem;
  margin: 0;
  padding: 1rem;
  border: 1px solid #393b32;
  border-radius: .3rem;
  background: #111310;
}
.mapping-figure figcaption strong { display: block; font-size: 1.08rem; font-weight: 700; }
.mapping-figure small { display: block; margin-top: .15rem; color: #c0c2ba; font-size: .76rem; }
.mapping-figure > span { color: #deddd5; font-size: .79rem; }
.mapping-figure .localization-eye-patch { --patch-width: 100%; align-self: center; }
.map-arrow { align-self: center; color: #efc56a; text-align: center; font-size: 1.4rem; }
.mapping-columns { display: grid; place-content: center; gap: .22rem; min-height: 10rem; }
.mapping-columns > div { display: flex; gap: .28rem; }
.mapping-columns > div:nth-child(even) { transform: translateX(.7rem); }
.mapping-columns i { width: 1.18rem; aspect-ratio: 1.05; clip-path: polygon(25% 0, 75% 0, 100% 50%, 75% 100%, 25% 100%, 0 50%); background: #646449; }
.mapping-columns .is-marked { background: #ffc44c; }
.mapping-ports { background: #19160e; border-color: #5b4826; }
.mapping-ports dl { align-self: center; margin: 0; }
.mapping-ports dl > div { display: flex; justify-content: space-between; align-items: center; gap: .4rem; padding: .65rem 0; border-top: 1px solid #443922; font-size: .83rem; }
.mapping-ports dt { color: var(--channel); white-space: nowrap; }
.mapping-ports dt b { margin-left: .18rem; font-variant-numeric: tabular-nums; }
.mapping-ports dd { margin: 0; white-space: nowrap; }
.mapping-ports dd i { margin-right: .45rem; color: var(--channel); font-style: normal; }
.mapping-reason { display: flex; align-items: baseline; gap: .8rem; padding-top: .65rem; border-top: 1px solid #443922; color: #d0d2c8; font-size: .85rem; }
.mapping-reason strong { color: #efc56a; }
.mapping-reason strong { flex: none; }
</style>
