<script setup lang="ts">
import { useNav } from '@slidev/client'

defineProps<{ destination?: string }>()

const { isPresenter, isPrintMode } = useNav()
const groups = [
  { title: 'System and experiments', links: [
    ['Architecture maps', 'annex-architecture'],
    ['Offline benchmark by level', 'annex-offline-results'],
    ['Live benchmark by seed', 'annex-live-results'],
  ] },
  { title: 'World and eye', links: [
    ['Compose a scene recipe', 'annex-scene-recipe'],
    ['Reuse a scene part', 'annex-scene-part'],
    ['Generate seeded scenes', 'annex-seeded-scenes'],
    ['Reuse the eye sampling matrix', 'annex-eye-matrix'],
  ] },
  { title: 'Connectome', links: [
    ['Heading, goal and action pathways', 'annex-action-pathways'],
    ['Assemble connectome circuits', 'annex-circuit-assembly'],
    ['Configure dynamics and learning', 'annex-circuit-config'],
    ['Execute the connectome on CPU or GPU', 'annex-circuit-execution'],
  ] },
  { title: 'Control and inspection', links: [
    ['Choose a rule by priority', 'annex-rule-priority'],
    ['Four views of a run', 'annex-inspect-views'],
  ] },
] as const

function target(alias: string) {
  if (isPrintMode.value) return alias
  return isPresenter.value ? '/presenter/' + alias : '/' + alias
}
</script>

<template>
  <div v-if="destination" :id="isPrintMode ? destination : undefined" class="annex-return">
    <Link :to="target('annex-map')">← Back to annex map</Link>
  </div>
  <main v-else id="annex-map" class="eye-encoding-slide annex-index">
    <header class="eye-encoding-heading">
      <span class="section-kicker">07 · Annex</span>
      <h2>Annex <em>map</em></h2>
    </header>
    <nav aria-label="Annex destinations">
      <section v-for="group in groups" :key="group.title">
        <h3>{{ group.title }}</h3>
        <Link v-for="[label, alias] in group.links" :key="alias" :to="target(alias)">{{ label }}</Link>
      </section>
    </nav>
  </main>
</template>

<style scoped>
.annex-index { grid-template-rows: auto 1fr; gap: 1.15rem; padding: 2.45rem 4.25rem 2rem; }
.annex-index nav { display: grid; grid-template-columns: repeat(2, 1fr); grid-template-rows: 1fr 1fr; column-gap: 2rem; row-gap: 1.05rem; }
.annex-index section { border-top: 1px solid #576253; padding-top: .55rem; }
.annex-index h3 { margin: 0 0 .24rem; color: #ffc769; font-size: 1.05rem; }
.annex-index a { display: block; width: fit-content; margin: .28rem 0; color: #ebede6; font-size: .96rem; text-decoration: none; }
.annex-index a::after { content: ' ↗'; margin-left: .3rem; color: #adbeaa; }
.annex-index a:hover, .annex-index a:focus-visible { color: #ffc769; text-decoration: underline; }
.annex-return {
  position: absolute;
  z-index: 4;
  right: 1.28rem;
  bottom: .7rem;
  padding: .16rem .35rem;
  border: 1px solid #525c50;
  border-radius: .2rem;
  background: #101510;
  color: #dedfd5;
  font-size: .65rem;
}
.annex-return a { color: inherit; text-decoration: none; }
.annex-return a:hover, .annex-return a:focus-visible { color: #ffc769; text-decoration: underline; }
</style>
