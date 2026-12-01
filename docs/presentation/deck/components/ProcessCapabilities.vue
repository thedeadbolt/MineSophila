<script setup lang="ts">
import { computed, useId } from 'vue'
import BrainAnatomy from './BrainAnatomy.vue'
import { selectedCircuitFamilies as selected } from './process-selection'
import evidence from '../figure-data/process-capabilities.json'
defineProps<{ step: number }>()
type Summary = typeof evidence.combinations['1']
const combinations: Record<string, Summary> = evidence.combinations
const active = computed(() => evidence.families.filter(f => selected.value.has(f.key)).map(f => f.key))
const bits = computed(() => evidence.families.reduce((mask,f,i) => selected.value.has(f.key) ? mask | (1 << i) : mask,0))
const summary = computed(() => combinations[String(bits.value)])
const examples = [
  { component: 'visual_projection', label: 'Visual projection', release: 'Graded release', learning: 'Incoming gain groups frozen', frozen: true },
  { component: 'goal_circuit', label: 'Goal circuit', release: 'Smooth threshold', learning: 'Unfrozen gain groups can train', frozen: false },
] as const

const gainPolicies = [
  { label: 'Global', groups: [0, 0, 0, 0] },
  { label: 'Cell-type pair', groups: [0, 0, 1, 1], used: true },
  { label: 'Per edge', groups: [0, 1, 2, 3] },
]
const gainColours = ['#c4a0ed', '#83c7a9', '#e6b85c', '#9ed4ec']

function releaseShape(graded: boolean) {
  const soft = (value: number) => Math.log1p(Math.exp(20 * (value - .2))) / 20
  const rest = .5 * Math.tanh(2 * soft(0))
  return Array.from({ length: 81 }, (_, i) => {
    const value = -.8 + i * .02
    const release = graded ? .5 * Math.tanh(2 * value) : .5 * Math.tanh(2 * soft(value)) - rest
    return `${i ? 'L' : 'M'}${12 + i * 1.6},${44 - release * 54}`
  }).join(' ')
}
const arrow = `process-arrow-${useId()}`
function blurMouse(event: MouseEvent) { if(event.detail>0) (event.currentTarget as HTMLButtonElement).blur() }
function toggle(key: string,event: MouseEvent) {
  if(key==='vision') return
  const next = new Set(selected.value)
  if(next.has(key)) next.delete(key); else next.add(key)
  selected.value = next
  blurMouse(event)
}
</script>

<template>
  <section v-if="step===0" class="circuit-assembly" aria-label="Assemble BrainNetwork from actual overlapping connectome selections">
    <section class="circuit-library">
      <span class="eyebrow">CIRCUIT LIBRARY</span><h3>NetworkComponent<span>[]</span></h3>
      <div class="family-grid"><button v-for="family in evidence.families" :key="family.key" type="button" :style="{ '--family': family.colour }" :class="{ selected: selected.has(family.key) }" :disabled="family.key==='vision'" :aria-pressed="selected.has(family.key)" :title="family.components.join(', ')" @click.stop="toggle(family.key,$event)"><i></i><strong>{{ family.label }}</strong><small>{{ family.components.length }} {{ family.components.length === 1 ? 'component' : 'components' }}</small><b>{{ family.key==='vision' ? 'BASE' : selected.has(family.key) ? '✓' : '+' }}</b></button></div>
      <div class="library-scope"><code>BrainNetwork.with_component(...)</code><span>Visual circuits and earlier action experiments</span></div>
    </section>
    <section class="assembled-network">
      <header><div><span class="eyebrow">SELECTED CELLS AND CONNECTIONS</span><h3>BrainNetwork</h3></div><span class="component-counter">{{ summary.components }}<small>components</small></span></header>
      <BrainAnatomy :active="active" />
      <div class="network-counts"><div><strong>{{ summary.neurons.toLocaleString() }}</strong><span>unique reconstructed cells</span></div><div><strong>{{ summary.edges.toLocaleString() }}</strong><span>retained directed edges · ≥5 synapses</span></div><small>Overlaps counted once.</small></div>
    </section>
  </section>

  <section v-else-if="step===1" class="model-spec" aria-label="Two components compared under the same staged training policy">
    <header class="configuration-scope">
      <code>BrainModelSpec</code><span>Staged vision training · fixed wiring</span>
    </header>
    <div class="component-scope">
      <strong>PER COMPONENT</strong>
      <span>Choose how each group releases a signal and which parameters training can change.</span>
    </div>
    <div class="component-comparison">
      <figure v-for="item in examples" :key="item.component" :style="{ '--component': evidence.component_details[item.component].colour }">
        <h3>{{ item.label }}</h3>
        <BrainAnatomy :active="[]" :focus="item.component" />
        <figcaption>
          <div class="release-annotation">
            <svg viewBox="0 0 152 78" role="img" :aria-label="`Illustrative ${item.release.toLowerCase()} curve`">
              <path class="axes" d="M12 44 H143 M76 9 V74"/>
              <path :d="releaseShape(item.component === 'visual_projection')"/>
            </svg>
            <span>{{ item.release }}</span>
          </div>
          <div class="learning-annotation">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <template v-if="item.frozen">
                <rect x="5" y="10" width="14" height="10" rx="2"/>
                <path d="M8 10V7a4 4 0 0 1 8 0v3"/>
              </template>
              <path v-else d="M4 18l6-6 4 3 6-8m-5 0h5v5"/>
            </svg>
            <span>{{ item.learning }}</span>
          </div>
        </figcaption>
      </figure>
    </div>
    <div class="shared-gain-policy">
      <div class="gain-policy-heading">
        <strong>WHOLE NETWORK</strong>
        <code>SynapseCountPolicy</code>
        <span class="gain-equation">Edge weight = count-based weight × trainable gain</span>
        <small>Same colour = shared gain</small>
      </div>
      <figure v-for="policy in gainPolicies" :key="policy.label" :aria-label="`${policy.label}: ${new Set(policy.groups).size} gains for four example edges`" :class="{ 'used-policy': policy.used }">
        <svg viewBox="0 0 152 48" aria-hidden="true">
          <g v-for="(group, index) in policy.groups" :key="index"
            :transform="`translate(${16 + index * 40}, 0)`" :style="{ color: gainColours[group] }">
            <text y="10">{{ index < 2 ? 'A' : 'C' }}</text>
            <path d="M0 15v17m-3-4 3 4 3-4"/>
            <text y="45">{{ index < 2 ? 'B' : 'D' }}</text>
          </g>
        </svg>
        <figcaption>{{ policy.label }}<small v-if="policy.used"> · used here</small></figcaption>
      </figure>
    </div>
  </section>

  <section v-else class="brain-execution" aria-label="BrainCompiler prepares indexed topology and JAX JIT executes differentiable batched models on CPU and supported GPU backends">
    <svg class="execution-links" viewBox="0 0 1100 450" aria-hidden="true"><defs><marker :id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M1 1 L9 5 L1 9"/></marker></defs><path d="M280 176 H346" :marker-end="`url(#${arrow})`"/><text x="313" y="160">compile</text><path d="M634 176 H774" :marker-end="`url(#${arrow})`"/><text x="704" y="160">jax.jit</text><path d="M930 348 V406 H636" :marker-end="`url(#${arrow})`"/><text x="760" y="428">gradients · autodiff</text><path d="M630 385 H680 V328 H777" :marker-end="`url(#${arrow})`"/><text x="724" y="314">parameters</text><path d="M280 420 H320 V447 H1088 V388" :marker-end="`url(#${arrow})`"/><text x="1015" y="439">state</text></svg>
    <article class="execution-spec"><span class="eyebrow">MODEL DEFINITION</span><h3>BrainModelSpec</h3><BrainAnatomy :active="active"/><div class="execution-spec-facts"><span>{{ summary.components }} components</span></div></article>
    <article class="compiler-card"><span class="eyebrow">STRUCTURE → ARRAYS</span><h3>BrainCompiler</h3><div class="index-table"><span>neuron ID</span><span>index</span><template v-for="(id,i) in summary.first_neuron_ids" :key="id"><code>{{ id }}</code><code>{{ i }}</code></template></div><div class="sparse-fields"><code>source_indexes</code><code>target_indexes</code><code>anatomical_weights</code></div><span class="compiled-type">CompiledBrain</span></article>
    <article class="jax-runtime">
      <span class="eyebrow">JAX EXECUTION</span>
      <h3>CPU or GPU</h3>
      <div class="backend-comparison" aria-label="Estimated relative runtime. GPU baseline 1×, CPU approximately 10×.">
        <span class="field-label">ESTIMATED RELATIVE RUNTIME</span>
        <div class="backend gpu">
          <div><strong>GPU</strong><span>1× baseline</span></div>
          <div class="runtime-track"><i></i></div>
        </div>
        <div class="backend cpu">
          <div><strong>CPU</strong><span>≈10× longer</span></div>
          <div class="runtime-track"><i></i></div>
        </div>
      </div>
      <p class="execution-features">JIT compilation · Batched clips<br>Automatic differentiation</p>
    </article>
    <div class="runtime-state"><code>BrainState</code><span>Cell activity carried to the next step</span></div><div class="runtime-parameters"><code>BrainParameters</code><span>Gains and readout weights used at each step</span></div>
  </section>
</template>

<style scoped>
.eyebrow, .field-label { display: block; color: #9daba0; font-size: 9px; letter-spacing: .13em; }
h3 { font-family: inherit; font-weight: 550; letter-spacing: -.035em; }
.circuit-assembly, .model-spec, .brain-execution { position: relative; width: 1100px; height: 450px; line-height: 1.3; }
.circuit-assembly { display: grid; grid-template-columns: 340px 725px; gap: 35px; }
.circuit-library { padding-top: 22px; }.circuit-library h3 { margin: 10px 0 23px; color: #d3b7ff; font-size: 22px; }.circuit-library h3 span { color: #819076; margin-left: 3px; }
.family-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 11px; }.family-grid button { position: relative; text-align: left; height: 79px; border: 1px solid #384331; border-radius: 3px; background: #171e14; padding: 13px 11px 11px 33px; cursor: pointer; }.family-grid button.selected { border-color: var(--family); background: color-mix(in srgb, var(--family) 9%, #151b13); }.family-grid i { position: absolute; left: 12px; top: 17px; width: 9px; height: 9px; background: var(--family); opacity: .5; }.family-grid .selected i { opacity: 1; }.family-grid strong { display: block; font-size: 13px; font-weight: 500; color: #c9d2bf; }.family-grid small { display: block; margin-top: 9px; font-size: 10px; color: #7e8f71; }.family-grid b { position: absolute; top: 9px; right: 10px; font-size: 15px; font-weight: 400; color: var(--family); }.family-grid button:disabled { cursor: default; }.family-grid button:disabled b { top: 12px; font-size: 7px; }
.library-scope { border-top: 1px solid #384331; padding-top: 15px; margin-top: 19px; }.library-scope code { display: block; padding: 0; background: none; color: #c4a0ed; font-size: 12px; }.library-scope span { display: block; margin-top: 8px; color: #73836a; font-size: 10px; }
.assembled-network > header { display: flex; justify-content: space-between; align-items: center; padding: 17px 7px 0; }.assembled-network h3 { margin: 8px 0 0; font-size: 27px; color: #d3b7ff; }.component-counter { color: #d3b7ff; font-size: 29px; text-align: center; padding-right: 15px; }.component-counter small { display: block; font-size: 9px; color: #839378; margin-top: 4px; }.assembled-network > .anatomy-stack { margin-top: -1px; width: 725px; height: 305px; aspect-ratio: auto; }
.network-counts { display: flex; align-items: end; gap: 31px; margin-top: 4px; padding-left: 10px; }.network-counts strong { color: #cbb3e8; display: block; font-size: 23px; font-weight: 500; }.network-counts div:nth-child(2) strong { color: #aebd9e; }.network-counts span { display: block; color: #859578; font-size: 10px; margin-top: 6px; }.network-counts > small { margin-left: auto; color: #718267; font-size: 9px; }
.configuration-scope { display: flex; align-items: baseline; gap: 18px; color: #a7b39e; font-size: 13px; }
.configuration-scope { padding-top: 10px; }
.configuration-scope code, .shared-gain-policy code { padding: 0; background: none; color: #d3b7ff; font-size: 15px; }
.component-scope, .shared-gain-policy {
  display: flex;
  align-items: baseline;
  gap: 16px;
  padding: 10px 14px;
  font-size: 13px;
  color: #c9d2c4;
}
.component-scope { margin-top: 13px; border-top: 1px solid #796590; background: #1d1926; }
.component-scope strong, .shared-gain-policy strong { flex: 0 0 128px; font-size: 10px; letter-spacing: .12em; color: #d3b7ff; }
.component-comparison { display: grid; grid-template-columns: 1fr 1fr; gap: 32px; margin-top: 12px; }
.component-comparison figure { margin: 0; min-width: 0; }
.component-comparison figure + figure { border-left: 1px solid #374335; padding-left: 32px; }
.component-comparison h3 { margin: 0; color: var(--component); font-size: 24px; }
.component-comparison .anatomy-stack { height: 174px; margin-top: 2px; }
.component-comparison figcaption { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.release-annotation, .learning-annotation { display: flex; gap: 8px; align-items: center; font-size: 14px; color: #d6dfd3; }
.release-annotation svg { width: 80px; height: 42px; flex: 0 0 auto; }
.release-annotation path { fill: none; stroke: var(--component); stroke-width: 2; }
.release-annotation .axes { stroke: #65725e; stroke-width: .8; }
.learning-annotation svg { width: 18px; flex: 0 0 auto; fill: none; stroke: var(--component); stroke-width: 1.6; }
.shared-gain-policy {
  display: grid;
  grid-template-columns: 1.65fr repeat(3, 1fr);
  align-items: center;
  margin-top: 10px;
  padding-block: 6px;
  border-top: 1px solid #658773;
  background: #17251e;
}
.gain-policy-heading { display: grid; gap: 4px; }
.shared-gain-policy strong, .shared-gain-policy code { color: #a2d7bd; }
.gain-equation { font-size: 12px; color: #d6dfd3; }
.gain-policy-heading small { font-size: 11px; color: #a9c8b5; }
.shared-gain-policy figure { margin: 0; text-align: center; }
.shared-gain-policy svg { display: block; height: 43px; width: 136px; margin: 0 auto 4px; }
.shared-gain-policy svg path { fill: none; stroke: currentColor; stroke-width: 1.7; }
.shared-gain-policy svg text { fill: #d6dfd3; font-size: 10px; text-anchor: middle; }
.shared-gain-policy .used-policy figcaption { color: #a2d7bd; font-weight: 600; }
.shared-gain-policy figcaption small { font-size: 10px; font-weight: 400; }
.execution-links { position: absolute; inset: 0; width: 1100px; height: 450px; pointer-events: none; }
.execution-links path { fill: none; stroke: #a5b298; stroke-width: 1.2; }
.execution-links text { fill: #91a27e; font-size: 11px; text-anchor: middle; }
.execution-spec, .compiler-card, .jax-runtime { position: absolute; box-sizing: border-box; background: #151d14; border: 1px solid #4f5c42; border-radius: 3px; }.execution-spec { left: 0; top: 54px; width: 280px; padding: 20px 13px; }.execution-spec h3 { color: #cbb3e8; font-size: 22px; margin: 8px 0 5px; }.execution-spec .anatomy-stack { margin-top: 7px; height: 125px; }.execution-spec-facts { border-top: 1px solid #34432c; padding-top: 13px; }.execution-spec-facts span { color: #9cab8d; font-size: 11px; }

.compiler-card { left: 350px; top: 54px; width: 280px; height: 300px; padding: 18px 20px; }.compiler-card h3 { color: #d3b7ff; font-size: 24px; line-height: 1.15; margin: 8px 0 12px; }.index-table { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 24px; background: #10180f; padding: 8px 14px; }.index-table > span { font-size: 9px; color: #7b8f6e; padding-bottom: 0; }.index-table code { font-size: 12px; color: #b1c79e; background: none; padding: 0; }.sparse-fields { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 11px; }.sparse-fields code { font-size: 9px; color: #8eab7b; background: #202d19; padding: 3px 4px; }.compiled-type { display: block; margin-top: 10px; color: #c5a5e6; font-size: 12px; }
.jax-runtime { left: 780px; top: 54px; width: 320px; height: 329px; padding: 20px; border-color: #50776a; background: #14201b; }
.jax-runtime h3 { margin: 7px 0 18px; font-size: 27px; color: #9ed8c0; }
.backend-comparison { display: grid; gap: 11px; }
.backend { padding: 10px 12px; border: 1px solid #3c5246; border-radius: 3px; }
.backend.gpu { background: #1b3028; border-color: #507e68; }
.backend > div:first-child { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
.backend strong { font-size: 19px; font-weight: 600; color: #d4e5d6; }
.backend span { color: #b4c8b6; font-size: 13px; }
.backend.cpu span { color: #e6c481; }
.runtime-track { height: 4px; margin-top: 7px; background: #293d31; border-radius: 2px; }
.runtime-track i { display: block; height: 100%; border-radius: inherit; }
.gpu .runtime-track i { width: 10%; background: #83c7a9; }
.cpu .runtime-track i { width: 100%; background: #cda55e; }
.execution-features { margin: 15px 0 0; color: #a1bba8; font-size: 12px; line-height: 1.6; }

.runtime-state, .runtime-parameters { position: absolute; top: 367px; width: 280px; padding: 15px 17px; box-sizing: border-box; border: 1px solid #374e2d; border-radius: 3px; background: #182113; }.runtime-state { left: 0; }.runtime-parameters { left: 350px; border-color: #5e4874; }.runtime-state code, .runtime-parameters code { display: block; background: none; padding: 0; color: #b4ca9f; font-size: 13px; }.runtime-parameters code { color: #d3b7ff; }.runtime-state span, .runtime-parameters span { display: block; margin-top: 8px; color: #718e61; font-size: 10px; }
button:focus-visible { outline: 2px solid #c4a0ed; outline-offset: 3px; }
</style>
