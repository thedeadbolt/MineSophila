<script setup lang="ts">
import { computed } from 'vue'
import { useNav } from '@slidev/client'
import ActCapabilities from './ActCapabilities.vue'
import EyeCapabilities from './EyeCapabilities.vue'
import ProcessCapabilities from './ProcessCapabilities.vue'
import WorldRecipeStory from './WorldRecipeStory.vue'
import WorldSeedStory from './WorldSeedStory.vue'
import { sections } from './architecture-data'

const views = {
  recipe: ['world', '02 · World', 'scene composition', 'Build the experiment', 'you need.', 'Select a part to highlight its contribution'],
  part: ['world', '02 · World', 'reusable layout parts', 'Add a part', 'from another preset.', 'Implement and register LayoutPart to add a new part type'],
  seed: ['world', '02 · World', 'seeded generation', 'One recipe.', 'Many scenes.', 'Illustrative layouts'],
  camera: ['see', '03 · See', 'camera formats', 'One eye.', 'Different cameras.', 'Actual FlyEye outputs · fixed display scale per channel'],
  cache: ['see', '03 · See', 'cached sampling', 'Build the geometry once.', 'Reuse it.', 'Actual FlyEye outputs · fixed display scale per channel'],
  assembly: ['process', '04 · Process', 'circuit assembly', 'Compose the brain.', 'From real circuits.', 'MaleCNS / FlyEM · CC BY 4.0 · real cells + representative skeletons'],
  configuration: ['process', '04 · Process', 'model configuration', 'Fixed wiring.', 'Different rules by circuit.', ''],
  execution: ['process', '04 · Process', 'CPU and GPU execution', 'Compile the network.', 'Run it on CPU or GPU.', 'Sparse indexed topology → JAX JIT → CPU or GPU'],
  rules: ['act', '05 · Act', 'rule priority', 'Same navigator.', 'Different situations.', 'Illustrative situations · default rule order'],
  loop: ['act', '05 · Act', 'closed-loop control', 'One command. One tick.', 'A new observation.', 'Recorded Level 4 rollout'],
} as const

const props = defineProps<{ view: keyof typeof views }>()
const nav = useNav()
const content = computed(() => views[props.view])
const packageInfo = computed(() => sections[content.value[0]])
const processSteps = { assembly: 0, configuration: 1, execution: 2 } as const
</script>

<template>
  <main class="capability-slide" :style="{ '--accent': packageInfo.colour }">
    <header>
      <span class="section-kicker">{{ content[1] }} / Tech highlight · {{ content[2] }}</span>
      <h2>{{ content[3] }} <em>{{ content[4] }}</em></h2>
      <div class="package-ownership">Package ownership <code>{{ packageInfo.owners[0] }}</code></div>
    </header>
    <div class="capability-stage">
      <WorldRecipeStory v-if="view === 'recipe' || view === 'part'" :extended="view === 'part'" @add="nav.nextSlide()" />
      <WorldSeedStory v-else-if="view === 'seed'" />
      <EyeCapabilities v-else-if="view === 'camera' || view === 'cache'" :mode="view" />
      <ProcessCapabilities v-else-if="view === 'assembly' || view === 'configuration' || view === 'execution'" :step="processSteps[view]" />
      <ActCapabilities v-else :loop="view === 'loop'" />
    </div>
    <footer v-if="content[5]">{{ content[5] }}</footer>
  </main>
</template>

<style scoped>
.capability-slide { position: absolute; inset: 35px 50px 22px; color: #e9eddf; }
h2 { font-family: inherit; font-size: 35px; letter-spacing: -.04em; font-weight: 600; margin: 10px 0 0; line-height: 1.15; }
h2 em { color: var(--accent); font-style: normal; font-weight: 400; margin-left: .2em; }
.package-ownership { position: absolute; top: 76px; display: flex; gap: 10px; align-items: center; font-size: 10px; color: #8f9e83; }
.package-ownership code { background: transparent; padding: 0; color: var(--accent); font-size: 11px; }
.capability-stage { position: absolute; top: 98px; width: 1100px; height: 450px; }
footer { position: absolute; bottom: 0; color: #8b9a80; font-size: 10px; }
</style>
