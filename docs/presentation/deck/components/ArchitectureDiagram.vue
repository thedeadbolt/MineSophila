<script setup lang="ts">
import { computed, ref } from 'vue'
import ArchitectureGraph from './ArchitectureGraph.vue'
import { details, packages, sections, system } from './architecture-data'
import type { Section } from './architecture-data'

type View = 'system' | Section | 'packages'
const views: { id: View; label: string }[] = [
  { id: 'system', label: 'Overview' },
  { id: 'world', label: 'World' },
  { id: 'see', label: 'See' },
  { id: 'process', label: 'Process' },
  { id: 'act', label: 'Act' },
  { id: 'inspect', label: 'Inspect' },
  { id: 'packages', label: 'Packages' },
]
const current = ref<View>('system')
const moduleViews = Object.keys(sections) as Section[]

function openCard(id: string) {
  const section = moduleViews.find(view => view === id)
  if (section) current.value = section
}
const detail = computed(() => current.value !== 'system' && current.value !== 'packages' ? current.value : undefined)
const map = computed(() => detail.value ? details[detail.value] : current.value === 'packages' ? packages : system)
const colour = computed(() => detail.value ? sections[detail.value].colour : '#d4c5a7')
const zoomStart = computed(() => {
  if (!detail.value) return undefined
  const [x, y, w, h] = sections[detail.value].target
  return { '--zoom-x': `${x}px`, '--zoom-y': `${y}px`, '--zoom-scale': Math.min(w / 1100, h / 450) }
})

function show(view: View, event: MouseEvent) {
  current.value = view
  if (event.detail > 0) (event.currentTarget as HTMLButtonElement).blur()
}
</script>

<template>
  <main class="architecture-annex">
    <header>
      <span class="section-kicker">Annex / System architecture</span>
      <h2>MineSophila <em>/ Architecture maps</em></h2>
    </header>
    <nav aria-label="Choose an architecture map">
      <button v-for="view in views" :key="view.id" type="button"
        :aria-pressed="view.id === current" @click.stop="show(view.id, $event)">{{ view.label }}</button>
      <button v-if="current !== 'system'" class="close-map" type="button" aria-label="Return to architecture overview"
        @click.stop="show('system', $event)">×</button>
    </nav>
    <div class="annex-stage">
      <Transition name="map-zoom">
        <div :key="current" class="annex-map" :class="{ 'module-map': detail }" :style="zoomStart">
          <ArchitectureGraph :graph="map" :accent="colour" :selectable="current === 'system' ? moduleViews : undefined" @select="openCard" />
        </div>
      </Transition>
    </div>
    <footer v-if="detail">{{ sections[detail].takeaway }}</footer>
    <footer v-else-if="current === 'packages'">Solid arrows show package dependencies. Dashed arrows show runtime communication.</footer>
    <footer v-else>Select a card to zoom into its architecture.</footer>
  </main>
</template>

<style scoped>
.architecture-annex { position: absolute; inset: 30px 50px 22px; color: #e9eddf; }
h2 { font-family: inherit; font-size: 35px; letter-spacing: -.04em; font-weight: 600; margin: 8px 0 0; line-height: 1.15; }
h2 em { color: #aebba5; font-style: normal; font-weight: 400; }
nav { display: flex; gap: 22px; margin-top: 12px; }
nav button { padding: 4px 0; color: #a6b19e; border-bottom: 2px solid transparent; cursor: pointer; font-size: 13px; }
nav button[aria-pressed="true"] { color: #e6b85c; border-color: #e6b85c; }
nav .close-map { margin-left: auto; width: 28px; font-size: 24px; line-height: 20px; color: #e6b85c; }
nav button:focus-visible { outline: 2px solid #e6b85c; outline-offset: 3px; }
.annex-stage { position: absolute; top: 120px; width: 1100px; height: 450px; }
.annex-map { position: absolute; inset: 0; transform-origin: top left; }
.module-map { z-index: 1; }
.map-zoom-leave-active { pointer-events: none; }
.map-zoom-enter-active, .map-zoom-leave-active { transition: opacity .22s ease-out, transform .32s ease-out; }
.map-zoom-enter-from, .map-zoom-leave-to { opacity: 0; }
.module-map.map-zoom-enter-from, .module-map.map-zoom-leave-to { transform: translate(var(--zoom-x), var(--zoom-y)) scale(var(--zoom-scale)); }
footer { position: absolute; bottom: 0; color: #b0bba7; font-size: 12px; }
@media (prefers-reduced-motion: reduce) { .map-zoom-enter-active, .map-zoom-leave-active { transition: none; } }
</style>
