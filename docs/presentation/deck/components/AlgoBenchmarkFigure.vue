<script setup lang="ts">
// Algorithm deck copy of BenchmarkFigure.vue: section kickers, and the k-means steps on the
// floors figure. The original stays in the presentation deck.
const figures = {
  offline: {
    kicker: '05 · Detect / offline benchmark',
    title: 'How well does each model',
    emphasis: 'see the honey?',
    image: 'offline-detection-distance.svg',
    alt: 'Left: detection and false alarms per model and level. RGB CNN 100/0, 87/28, 71/13, 82/27 percent; fly-eye CNN 99/0, 78/33, 69/26, 69/31; MaleCNS 65/19, 91/62, 47/48, 62/39. Right: 3D direction skill against a blind always-ahead guess. RGB CNN 0.94, 0.66, 0.66, 0.74; fly-eye CNN 0.92, 0.25, 0.52, 0.57; MaleCNS 0.48, -0.12, 0.17, 0.33.',
    context: 'Held-out test scenes; within a level every model sees the same frames and labels. CNN cutoff 0.5; MaleCNS uses its validation-selected cutoff. Skill = 1 − median 3D error ÷ the blind guess’s error (0 = blind, 1 = perfect).',
    finding: 'Seeing is the gap between ● and ○',
    detail: 'Both CNNs keep a wide gap on every level. MaleCNS’s gap shrinks: on Level 2 it detects 91% but calls 62% of honey-free frames “honey”, with 3D direction no better than blind; on Level 3 the gap is gone.',
  },
  live: {
    kicker: '07 · Act / held-out navigation',
    title: 'Does better vision help the fly',
    emphasis: 'reach the honey?',
    image: 'live-navigation-results.svg',
    alt: 'Share of held-out episodes reaching the honey on Levels 1 to 4. Oracle plus rules: 100, 100, 88 and 72%. Fly-eye CNN plus rules: 100, 59, 57 and 56%. CNN plus GRU: 95, 44, 34 and 61%. MaleCNS plus rules: 63, 44, 25 and 30%. Blind plus rules: 23, 7, 5 and 9%. Whiskers give 95% Wilson intervals.',
    context: 'Held-out seeds 1001–1003; every policy gets the same scenes and starting poses. Whiskers: 95% Wilson intervals. A scene that failed setup for any policy is dropped for all (19 on Level 2).',
    finding: 'Every policy lands between the floor and the ceiling',
    detail: 'With no honey information, the rules reach 23% → 9% (blind floor); with perfect labels, 100% → 72% (oracle). MaleCNS + rules stays nearest the floor on the harder levels: 44% (tied with CNN + GRU), 25%, 30%.',
  },
  floors: {
    kicker: '06 · Explain / pre-model · k-means',
    title: 'What does MaleCNS vision follow',
    emphasis: 'instead of the honey?',
    image: 'floor-shortcut.svg',
    alt: 'For each level, MaleCNS vision honey calls per floor colour cluster from dark to bright, with and without honey in view. On Levels 1 and 2 the darkest floors are called honey on 96 to 100% of ticks either way; on Levels 3 and 4 the brightest floors are called honey on 80 to 95% of ticks either way.',
    context: 'Floors grouped by k-means (k = 8) on receptor colour; each square is one cluster’s centre. Held-out live runs.',
    finding: 'It follows the floor’s brightness, and the direction flips',
    detail: 'Where the two lines meet, it answers the same with or without honey. On Levels 1–2 dark floors read as honey; on Levels 3–4 bright floors do (false alarms 80–93%). The fly-eye CNN keeps detection above false alarms on every floor except Level 2’s darkest.',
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
