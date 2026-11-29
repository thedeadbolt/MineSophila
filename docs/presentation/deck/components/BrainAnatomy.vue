<script setup lang="ts">
import evidence from '../figure-data/process-capabilities.json'
defineProps<{ active: string[]; focus?: string }>()
const details: Record<string, { image: string }> = evidence.component_details
</script>

<template>
  <div :class="['anatomy-stack', { 'has-focus': focus }]" role="img" :aria-label="`Real MaleCNS anatomy with selected circuit groups: ${active.join(', ')}`">
    <img class="context" :src="`/assets/${evidence.context}`" alt="" />
    <img v-if="focus && details[focus]" class="component-focus" :src="`/assets/${details[focus].image}`" alt="" />
    <img v-for="family in evidence.families" :key="family.key" class="circuit-layer" :class="{ visible: active.includes(family.key) }" :src="`/assets/${family.image}`" alt="" />
  </div>
</template>

<style scoped>
.anatomy-stack { position: relative; width: 100%; aspect-ratio: 12 / 6.4; }
.anatomy-stack img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; }
.circuit-layer { opacity: 0; transition: opacity .24s ease; }.circuit-layer.visible { opacity: 1; }
.has-focus .circuit-layer.visible { opacity: .16; }.component-focus { z-index: 1; }
@media (prefers-reduced-motion: reduce) { .circuit-layer { transition: none; } }
</style>
