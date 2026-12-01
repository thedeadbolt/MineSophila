<script setup lang="ts">
import { useId } from 'vue'

defineProps<{ loop: boolean }>()

const behaviours = ['Unstick', 'Avoid collision', 'Approach honey', 'Follow wall', 'Go to remembered goal', 'Explore']
const scenarios = [
  { label: 'Clear path', winner: 2, action: 'Move toward honey', colour: '#91c7e6' },
  { label: 'Wall ahead', winner: 1, action: 'Stop and turn', colour: '#e6b85c' },
]
const marker = `act-arrow-${useId()}`
</script>

<template>
  <section v-if="!loop" class="act-reveal controller-reveal">
    <div class="scenario-pair">
      <figure v-for="scenario in scenarios" :key="scenario.label"
        class="approach-example" :style="{ '--scenario-colour': scenario.colour }">
        <figcaption><strong>{{ scenario.label }}</strong><span>{{ scenario.action }}</span></figcaption>
        <svg viewBox="0 0 480 138" role="img"
          :aria-label="`Illustrative scenario. ${scenario.label}. ${scenario.action}.`">
          <defs>
            <marker :id="`${marker}-${scenario.winner}`" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M1 1L8 5L1 9" fill="none" :stroke="scenario.colour" stroke-width="1.6"/>
            </marker>
          </defs>
          <rect x="10" y="12" width="460" height="114" rx="4" fill="#171f1a" stroke="#45564b"/>
          <path v-for="x in [55, 100, 145, 190, 235, 280, 325, 370, 415]" :key="`x${x}`" :d="`M${x} 12v114`" stroke="#2d3b32"/>
          <path v-for="y in [41, 70, 99]" :key="`y${y}`" :d="`M10 ${y}h460`" stroke="#2d3b32"/>
          <path d="M126 70H398" class="bearing"/>
          <path d="M97 54l29 16-29 16 5-16Z" fill="#91c7e6"/>
          <text x="111" y="108" text-anchor="middle">Fly</text>
          <rect x="393" y="57" width="26" height="26" rx="3" fill="#e6b85c"/>
          <text x="407" y="108" text-anchor="middle">Honey</text>
          <g v-if="scenario.winner === 1">
            <rect x="180" y="45" width="33" height="54" rx="2" fill="#69796e" stroke="#a9b5ad"/>
            <path d="M180 63h33m-33 18h33" stroke="#3b4941"/>
            <text x="196" y="34" text-anchor="middle">Wall</text>
            <path d="M132 68Q155 58 152 32" class="motion" :marker-end="`url(#${marker}-${scenario.winner})`"/>
          </g>
          <path v-else d="M139 70H369" class="motion" :marker-end="`url(#${marker}-${scenario.winner})`"/>
        </svg>
      </figure>
    </div>
    <div class="rule-priority">
      <p class="act-eyebrow">RULE NAVIGATOR</p>
      <h3>Check the rules from top to bottom</h3>
      <ol>
        <li v-for="(name, index) in behaviours" :key="name"
          :class="{ winner: scenarios.some(item => item.winner === index) }"
          :style="{ '--scenario-colour': scenarios.find(item => item.winner === index)?.colour }">
          <span>{{ index + 1 }}</span>{{ name }}
          <small v-if="scenarios.some(item => item.winner === index)">{{ scenarios.find(item => item.winner === index)?.label }}</small>
        </li>
      </ol>
      <p class="controller-contract">The rule order stays the same when we change the source of the honey prediction.</p>
    </div>
  </section>

  <section v-else class="act-reveal tick-reveal" aria-label="One recorded Minecraft control tick">
    <div class="tick-sequence">
      <figure>
        <figcaption><span>OBSERVE</span><strong>Tick 109</strong></figcaption>
        <img src="/assets/act-tick-109.webp" alt="Level 4 camera view before the movement at tick 109">
      </figure>
      <div class="tick-pipeline" aria-label="The vision and navigation work between simulator ticks">
        <span class="pipeline-caption">BETWEEN TICKS</span>
        <div class="tick-stage vision-stage">
          <strong>Fly Eye</strong>
          <span>Linearize the pixels, sample each facet, and estimate its receptor responses.</span>
          <small>≈110 ms · cached encoding on CPU</small>
        </div>
        <span class="pipeline-arrow" aria-hidden="true">↓</span>
        <div class="tick-stage">
          <strong>Navigation policy</strong>
          <span>Use the eye signals and body senses to choose a command.</span>
        </div>
        <span class="pipeline-arrow" aria-hidden="true">↓</span>
        <div class="tick-stage motor-stage">
          <strong>Full forward · 8.4° left</strong>
          <span>Minecraft advances one tick</span>
        </div>
      </div>
      <figure>
        <figcaption><span>OBSERVE AGAIN</span><strong>Tick 110</strong></figcaption>
        <img src="/assets/act-tick-110.webp" alt="Updated camera view at tick 110 after moving forward and turning left">
      </figure>
    </div>
    <div class="tick-return"><span aria-hidden="true">↶</span> Repeat with the view from tick 110</div>
  </section>
</template>

<style scoped>
.act-reveal { width: 1100px; height: 450px; }
.controller-reveal { display: grid; grid-template-columns: 520px 1fr; gap: 54px; padding-top: 22px; }
.approach-example, .tick-sequence figure { margin: 0; }
.scenario-pair { display: grid; align-content: start; gap: 14px; }
.approach-example figcaption { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin: 0 10px 4px; }
.approach-example figcaption strong { color: var(--scenario-colour); font-size: 17px; }
.approach-example figcaption span { color: #b8c6bb; font-size: 13px; }
.approach-example svg { width: 100%; display: block; }
.approach-example svg text { fill: #cfdbd0; font-size: 13px; }
.bearing { stroke: #e6b85c; stroke-dasharray: 4 5; opacity: .5; }
.motion { fill: none; stroke: var(--scenario-colour); stroke-width: 2.5; }
.rule-priority { padding: 8px 0 0; }
.act-eyebrow, .tick-sequence figcaption span { color: #9cb0a3; font-size: 10px; letter-spacing: .14em; }
.rule-priority h3 { margin: 8px 0 14px; font-size: 25px; color: #e0e8de; }
.rule-priority ol { padding: 0; margin: 0; list-style: none; }
.rule-priority li { display: flex; align-items: center; gap: 14px; padding: 7px 10px; border-bottom: 1px solid #303c33; color: #adbaae; font-size: 15px; }
.rule-priority li > span { font-variant-numeric: tabular-nums; color: #8a9b90; }
.rule-priority .winner { border-left: 2px solid var(--scenario-colour); background: color-mix(in srgb, var(--scenario-colour) 12%, #171f1a); color: var(--scenario-colour); }
.rule-priority li small { margin-left: auto; color: var(--scenario-colour); font-size: 11px; }
.controller-contract { margin: 17px 0 0; color: #adbaae; font-size: 13px; }
.controller-contract code { color: #a5d1e7; padding: 0; background: none; }
.tick-reveal { padding-top: 22px; }
.tick-sequence { display: grid; grid-template-columns: 1fr 260px 1fr; gap: 30px; align-items: start; }
.tick-sequence figcaption { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; }
.tick-sequence figcaption, .pipeline-caption { height: 22px; line-height: 22px; }
.tick-sequence figcaption strong { color: #c8e3ec; font-size: 16px; }
.tick-sequence img { display: block; width: 100%; border: 1px solid #465f57; }
.tick-pipeline { position: relative; display: grid; justify-items: stretch; gap: 4px; text-align: center; }
.pipeline-caption { margin-bottom: 6px; color: #9cb0a3; font-size: 10px; letter-spacing: .14em; }
.tick-pipeline::before, .tick-pipeline::after {
  position: absolute;
  color: #91c7e6;
  font-size: 21px;
  line-height: 1;
  content: '→';
}
.tick-pipeline::before { top: 61px; right: calc(100% + 6px); }
.tick-pipeline::after { bottom: 26px; left: calc(100% + 6px); }
.tick-stage { display: grid; gap: 3px; padding: 8px 6px; background: #17221c; border-top: 1px solid #465f57; }
.tick-stage strong { color: #d9e8dc; font-size: 16px; }
.tick-stage span { color: #b2c1b5; font-size: 12px; }
.vision-stage strong, .vision-stage small, .pipeline-arrow { color: #91c7e6; }
.vision-stage small { font-size: 11px; }
.pipeline-arrow { font-size: 15px; line-height: 1; }
.motor-stage strong { color: #e6b85c; }
.tick-return { margin: 18px 25px 0; padding: 10px; border: 1px solid #49616b; border-top: 0; text-align: center; color: #b9d6e1; font-size: 14px; }
.tick-return span { margin-right: 8px; color: #91c7e6; }
</style>
