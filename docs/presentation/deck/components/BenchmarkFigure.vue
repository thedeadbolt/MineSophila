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
    alt: 'Share of held-out episodes reaching the honey on Levels 1 to 4. Oracle plus rules: 100, 100, 88 and 72%. Fly-eye CNN plus rules: 100, 59, 57 and 56%. CNN plus GRU: 95, 44, 34 and 61%. MaleCNS plus rules: 63, 44, 25 and 30%. Blind plus rules: 23, 7, 5 and 9%. Whiskers give 95% Wilson intervals.',
    context: 'Held-out seeds 1001–1003; every policy gets the same scenes and starting poses. Whiskers: 95% Wilson intervals. A scene that failed setup for any policy is dropped for all (19 on Level 2).',
    finding: 'Every policy lands between the floor and the ceiling',
    detail: 'With no honey information, the rules reach 23% → 9% (blind floor); with perfect labels, 100% → 72% (oracle). MaleCNS + rules stays nearest the floor on the harder levels: 44% (tied with CNN + GRU), 25%, 30%.',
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
