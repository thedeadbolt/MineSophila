<script setup lang="ts">
import { computed, ref } from 'vue'

const levels = [
  { number: 1, label: 'Open target', image: 'world-level-1.webp', alt: 'Honey in the open on a plain platform' },
  { number: 2, label: 'Block distractors', image: 'world-level-2.webp', alt: 'Honey among scattered look-alike blocks' },
  { number: 3, label: 'Partial occlusion', variant: 'Night demo', image: 'world-level-3-night.webp', alt: 'Honey partly hidden behind a cobblestone wall at night' },
  { number: 4, label: 'Structured arenas', variant: 'Rain demo', image: 'world-level-4-rain.webp', alt: 'Honey Factory arena with walls and vegetation in the rain' },
]

const selectedLevel = ref(3)
const fileName = computed(() => `l${selectedLevel.value}.json`)
const config = computed(() => {
  const level = selectedLevel.value
  const lighting = level === 3 ? { time: 16000, weather: 'clear' }
    : level === 4 ? { time: 6000, weather: 'rain' } : null
  return [
    '{',
    '  "dataset": {',
    `    "name": "honey-l${level}",`,
    `    "seed": 2026103, "difficulty": ${level}`,
    '  },',
    `  "arena": { "width": ${lighting ? 32 : 40}, "length": 32 },`,
    '  "scene": {',
    `    "preset": "level${level}"${lighting ? ',' : ''}`,
    ...(lighting ? [
      '    "lighting": {',
      `      "time_of_day_ticks": ${lighting.time}, "weather": "${lighting.weather}"`,
      '    }',
    ] : []),
    '  },',
    '  "quotas": { "accepted_scenes": 50 },',
    '  "output": { "root": "/tmp/honey-data" }',
    '}',
  ].join('\n')
})
</script>

<template>
  <section class="world-level-flow" aria-label="Choose a difficulty to see an example Honey Factory configuration">
    <div class="world-generator-config">
      <h3 aria-live="polite">Level {{ selectedLevel }} · Example JSON</h3>
      <pre aria-label="Example Honey Factory JSON configuration"><code>{{ config }}</code></pre>
      <div class="world-generator-command">
        <span>Run in Minecraft chat</span>
        <code>/honeyfactory_dataset generate {{ fileName }}</code>
      </div>
    </div>
    <div class="world-level-grid" aria-label="Select a difficulty">
      <button
        v-for="level in levels"
        :key="level.number"
        type="button"
        class="world-level-option"
        :aria-pressed="selectedLevel === level.number"
        @click="selectedLevel = level.number"
      >
        <img :src="`/assets/${level.image}`" :alt="level.alt">
        <span><b>Level {{ level.number }}</b> {{ level.label }}<small v-if="level.variant">{{ level.variant }}</small></span>
      </button>
    </div>
  </section>

  <aside class="world-seed-note">
    <span><strong>Vary the visual challenge.</strong> Choose floor blocks, add walls, and place distractors around the target.</span>
    <span><strong>Replay a scene.</strong> Use the same seed, settings, and software version to regenerate the layout.</span>
    <span><strong>Set time and weather.</strong> The rain demo uses a plains biome.</span>
  </aside>
</template>
