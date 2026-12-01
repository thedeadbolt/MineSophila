<script setup lang="ts">
const figures = {
  offline: {
    kicker: '04 · Process / offline benchmark',
    title: 'Is the fly-eye model',
    emphasis: 'nearsighted?',
    image: 'offline-detection-distance.svg',
    alt: 'Detection at 10–16 blocks on Level 1 is 100% for RGB CNN, 95.1% for fly-eye CNN and 41.9% for MaleCNS. On Level 3 detection falls with distance for both CNNs.',
    context: 'All three models see the same test scenes and visibility labels within each level.',
    finding: 'At 10–16 blocks on Level 1',
    detail: 'The fly-eye CNN detected 95.1% of visible targets. MaleCNS detected 41.9% from the same receptor samples.',
  },
  live: {
    kicker: '05 · Act / held-out navigation',
    title: 'Does better vision help the fly',
    emphasis: 'reach the honey?',
    image: 'live-navigation-results.svg',
    alt: 'CNN and MaleCNS reach 60 of 60 and 38 of 60 on Level 1. On Level 3 they reach 32 of 56 and 14 of 56. Oracle reaches 60 of 60 and 49 of 56. CNN plus GRU reaches 57 of 60 and 19 of 56. Bars give 95% Wilson intervals.',
    context: 'Held-out seeds 1001–1003. Bars show 95% Wilson intervals. Four Level 3 scenes failed setup for every policy.',
    finding: 'What the oracle tells us',
    detail: 'The shared navigator reached 49/56 on Level 3 with simulator labels. With learned honey detection it reached 32/56 (CNN) and 14/56 (MaleCNS).',
  },
} as const

defineProps<{ figure: keyof typeof figures }>()
</script>

<template>
  <main class="eye-encoding-slide evidence-slide">
    <header class="eye-encoding-heading">
      <span class="section-kicker">{{ figures[figure].kicker }}</span>
      <h2>{{ figures[figure].title }} <em>{{ figures[figure].emphasis }}</em></h2>
    </header>
    <figure>
      <img :src="`/assets/${figures[figure].image}`" :alt="figures[figure].alt" />
      <figcaption>{{ figures[figure].context }}</figcaption>
    </figure>
    <footer>
      <strong>{{ figures[figure].finding }}</strong>
      <p>{{ figures[figure].detail }}</p>
    </footer>
  </main>
</template>

<style scoped>
.evidence-slide {
  grid-template-rows: auto minmax(0, 1fr) auto;
  padding: 2.45rem 4.25rem 1.85rem;
  gap: .75rem;
}
.evidence-slide h2 { font-size: 2.2rem; }
.evidence-slide figure {
  min-height: 0;
  margin: 0;
  display: grid;
  grid-template-rows: minmax(0, 1fr) auto;
  gap: .45rem;
  padding: .5rem .85rem .65rem;
  background: #111612;
  border: 1px solid #35443a;
}
.evidence-slide img { display: block; width: 100%; height: 100%; min-height: 0; object-fit: contain; }
.evidence-slide figcaption { color: #b7c3b4; font-size: .73rem; }
.evidence-slide footer { border-top: 1px solid #465346; padding-top: .55rem; }
.evidence-slide footer strong { color: #ffc769; font-size: .9rem; }
.evidence-slide footer p { margin: .17rem 0 0; color: #d3ddce; font-size: .85rem; }
</style>
