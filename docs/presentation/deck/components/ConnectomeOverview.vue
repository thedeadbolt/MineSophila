<script setup lang="ts">
import stats from '../figure-data/connectome-overview.json'

const curve = (threshold: boolean) => {
  const soft = (v: number) => Math.log1p(Math.exp(20 * (v - .2))) / 20
  const rest = .5 * Math.tanh(2 * soft(0))
  return Array.from({ length: 101 }, (_, i) => {
    const v = -1 + i / 50
    const release = threshold ? .5 * Math.tanh(2 * soft(v)) - rest : .5 * Math.tanh(2 * v)
    return `${i ? 'L' : 'M'}${i + 5},${threshold ? 52 - release * 90 : 30 - release * 48}`
  }).join(' ')
}
const graded = curve(false)
const thresholded = curve(true)
</script>

<template>
  <main class="eye-encoding-slide connectome-overview">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / selected circuits + dynamics</span>
      <h2>The circuits we selected <em>from MaleCNS</em></h2>
    </header>

    <section class="overview-body">
      <figure class="circuit-atlas">
        <div class="atlas-count"><strong>{{ stats.selected_reconstructed_neurons.toLocaleString() }}</strong><span>reconstructed cells selected<br>across the two configurations</span></div>
        <img src="/assets/connectome-overview.png" alt="All selected circuit families overlaid in the same MaleCNS brain: selected soma positions and representative real skeletons on faint neuropil surfaces" />
        <figcaption>{{ stats.component_count }} components · {{ stats.representative_skeletons }} representative skeletons<br>Dots: {{ stats.somata_with_coordinates.toLocaleString() }} selected cells with soma coordinates.</figcaption>
      </figure>

      <aside class="neuron-dynamics" aria-label="Input and neuron dynamics in the shown configurations">
        <h3>How cell activity becomes an output signal</h3>
        <article class="dynamics-input">
          <span class="rule-letter">IN</span>
          <div><strong>Continuous inputs</strong><p>Receptor values set input-cell activity. The action model also uses yaw and touch.</p></div>
        </article>
        <article>
          <svg viewBox="0 0 110 60" aria-label="Graded tanh release curve"><path class="axis" d="M5 30 H105 M55 4 V56" /><path :d="graded" /></svg>
          <div><strong>Graded release</strong><p>r(v) = ½ tanh(2v)<br>The visual model uses this rule to convert activity into release.</p></div>
        </article>
        <article class="threshold-rule">
          <svg viewBox="0 0 110 60" aria-label="Continuous release behind a smooth threshold"><path class="axis" d="M5 52 H105 M55 4 V56" /><path :d="thresholded" /></svg>
          <div><strong>Smooth threshold</strong><p>A smooth gate suppresses release below threshold in selected action cells.</p></div>
        </article>
        <div class="spiking-option"><strong>Spiking is an implemented option</strong><span>Hard threshold + reset, with surrogate gradients.<br>The two shown configurations do not enable it.</span></div>
      </aside>
    </section>

    <footer class="overview-footer">
      <div class="circuit-key"><span v-for="family in stats.families" :key="family.key"><i :style="{ background: family.colour }"></i>{{ family.label }}</span></div>
      <p>Visual model and earlier action experiments shown together. Grey outlines locate the circuits in the brain. · MaleCNS / FlyEM · CC BY 4.0</p>
    </footer>
  </main>
</template>

<style scoped>
.connectome-overview { grid-template-rows: auto auto auto; align-content: center; gap: 1.05rem; }
.eye-encoding-heading h2 { font-size: 2.4rem; }
.overview-body { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); align-items: center; gap: 1.6rem; }
.circuit-atlas { margin: 0; }
.atlas-count { display: flex; align-items: center; gap: .7rem; }
.atlas-count strong { color: #d3b7ff; font-size: 1.8rem; letter-spacing: -.035em; }
.atlas-count span { color: #aeb7a2; font-size: .75rem; line-height: 1.35; }
.circuit-atlas img { width: 100%; display: block; margin: .2rem 0; }
.circuit-atlas figcaption { color: #929e86; font-size: .66rem; line-height: 1.5; }
.neuron-dynamics { padding-left: 1.1rem; border-left: 1px solid #3e4535; }
.neuron-dynamics h3 { margin: 0 0 .65rem; color: #e6e8db; font-size: 1.05rem; font-weight: 650; }
.neuron-dynamics article { display: grid; grid-template-columns: 5.4rem minmax(0, 1fr); align-items: center; gap: .7rem; padding: .55rem 0; border-top: 1px solid #343d2c; }
.neuron-dynamics strong { display: block; font-size: .85rem; color: #9ed4ec; }
.neuron-dynamics p { margin: .25rem 0 0; color: #b7bfaa; font-size: .68rem; line-height: 1.45; }
.neuron-dynamics svg { width: 5.4rem; fill: none; stroke: #9ed4ec; stroke-width: 2; }
.neuron-dynamics svg .axis { stroke: #424e36; stroke-width: .8; }
.rule-letter { display: grid; place-items: center; width: 2.4rem; height: 2.4rem; margin: auto; border: 1px solid #74643d; border-radius: 50%; color: #efc56a; font-size: .8rem; }
.dynamics-input strong, .threshold-rule strong { color: #efc56a; }
.threshold-rule svg { stroke: #efc56a; }
.spiking-option { margin-top: .6rem; padding: .5rem .6rem; background: #191d14; border-left: 2px solid #707b60; }
.spiking-option strong { color: #c1c8b5; font-size: .75rem; }
.spiking-option span { display: block; margin-top: .25rem; color: #9da88f; font-size: .65rem; line-height: 1.4; }
.overview-footer { padding-top: .7rem; border-top: 1px solid #3e4535; }
.circuit-key { display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem .8rem; }
.circuit-key span { color: #d1d7c3; font-size: .76rem; }
.circuit-key i { display: inline-block; width: .45rem; height: .45rem; margin-right: .4rem; border-radius: 50%; }
.overview-footer p { margin: .65rem 0 0; color: #858f79; font-size: .59rem; }
</style>
