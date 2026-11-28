<script setup lang="ts">
import { computed, ref } from 'vue'

const levels = [
  { number: 1, label: 'Open target', image: 'world-level-1.webp', alt: 'Honey in the open on a plain platform' },
  { number: 2, label: 'Block distractors', image: 'world-level-2.webp', alt: 'Honey among scattered look-alike blocks' },
  { number: 3, label: 'Partial occlusion', image: 'world-level-3.webp', alt: 'Honey partly hidden behind a constructed obstacle' },
  { number: 4, label: 'Structured arenas', image: 'world-loop-start.webp', alt: 'Honey among walls, pillars, and vegetation' },
]

const selectedLevel = ref(3)
const fileName = computed(() => `l${selectedLevel.value}.json`)
const config = computed(() => {
  const level = selectedLevel.value
  return [
    '{',
    '  "dataset": {',
    `    "name": "honey-l${level}",`,
    `    "seed": 2026103, "difficulty": ${level}`,
    '  },',
    ...(level === 5 ? [] : ['  "arena": { "width": 40, "length": 32 },']),
    `  "scene": { "preset": "level${level}" },`,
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
        <span><b>Level {{ level.number }}</b> {{ level.label }}</span>
      </button>
    </div>
  </section>

  <aside class="world-seed-note">
    <span><strong>Choose what goes in the arena.</strong> Pick the floor blocks, add walls, and place clutter near or away from the honey.</span>
    <span><strong>Replay a scene.</strong> Use the same seed and configuration on the pinned setup.</span>
    <button
      type="button"
      class="world-level-option world-weather-example"
      aria-label="Level 5, natural terrain and weather effects"
      :aria-pressed="selectedLevel === 5"
      @click="selectedLevel = 5"
    >
      <img src="/assets/world-weather-rain.webp" alt="Actual Honey Factory capture of a Level 5 scene in the rain">
      <span><strong>Weather effects · Level 5</strong><span>Add rain or thunder to any level.</span></span>
    </button>
  </aside>
</template>
