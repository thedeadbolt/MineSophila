<script setup lang="ts">
import { useId } from 'vue'
import type { Box, Graph } from './architecture-data'
const props = defineProps<{ graph: Graph; accent: string; selectable?: readonly string[] }>()
const emit = defineEmits<{ select: [id: string] }>()

function select(id: string) {
  if (props.selectable?.includes(id)) emit('select', id)
}
const marker = `architecture-arrow-${useId()}`
const titleSize = (node: Box) => Math.min(18, (node.w - 22) / (Math.max(...node.title.map(s => s.length)) * .55))
const descriptionSize = (node: Box) => Math.min(12, (node.w - 20) / (Math.max(...node.description.map(s => s.length)) * .53))
const titleY = (node: Box) => node.store ? 40 : node.h < 90 ? 23 : 27
const typeY = (node: Box) => titleY(node) + (node.title.length - 1) * 19 + (node.store ? 16 : 19)
</script>

<template>
  <svg viewBox="0 0 1100 450" class="architecture-graph" :role="selectable ? 'group' : 'img'" :style="{ '--accent': accent }">
    <defs><marker :id="marker" viewBox="0 0 10 10" markerWidth="8" markerHeight="8" refX="9" refY="5" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="#b9c3b2" stroke-width="1.4" /></marker></defs>
    <g v-for="boundary in graph.boundaries" :key="boundary.label" class="boundary" :class="{ muted: boundary.muted }">
      <rect :x="boundary.x" :y="boundary.y" :width="boundary.w" :height="boundary.h" />
      <text :x="boundary.x + 13" :y="boundary.y + 21">{{ boundary.label }}</text>
    </g>
    <g v-for="(edge, i) in graph.edges" :key="i" class="relationship" :class="{ dashed: edge.dashed }">
      <path :d="edge.path" :marker-end="`url(#${marker})`" />
      <text :x="edge.x" :y="edge.y" text-anchor="middle"><tspan v-for="(line, n) in edge.label" :key="n" :x="edge.x" :dy="n ? 14 : 0">{{ line }}</tspan></text>
    </g>
    <g v-for="node in graph.boxes" :key="node.id" :transform="`translate(${node.x},${node.y})`" class="architecture-node" :class="{ selectable: selectable?.includes(node.id), muted: node.muted }"
      :style="{ '--node-colour': node.colour || accent }"
      :role="selectable?.includes(node.id) ? 'button' : undefined"
      :tabindex="selectable?.includes(node.id) ? 0 : undefined"
      :aria-label="selectable?.includes(node.id) ? `Open ${node.title.join(' ')} architecture` : undefined"
      @click.stop="select(node.id)" @keydown.enter.prevent.stop="select(node.id)" @keydown.space.prevent.stop="select(node.id)">
      <title>{{ node.title.join(' ') }} · {{ node.type }} · {{ node.description.join('. ') }}</title>
      <template v-if="node.store">
        <path :d="`M0 10 C0 -3 ${node.w} -3 ${node.w} 10 V${node.h - 10} C${node.w} ${node.h + 3} 0 ${node.h + 3} 0 ${node.h - 10} Z`" class="node-body" />
        <path :d="`M0 10 C0 23 ${node.w} 23 ${node.w} 10`" class="store-rim" />
      </template>
      <rect v-else class="node-body" :width="node.w" :height="node.h" rx="3" />
      <text :x="node.w / 2" :y="titleY(node)" text-anchor="middle" class="node-title" :font-size="titleSize(node)"><tspan v-for="(line, n) in node.title" :key="n" :x="node.w / 2" :dy="n ? 19 : 0">{{ line }}</tspan></text>
      <text :x="node.w / 2" :y="typeY(node)" text-anchor="middle" class="node-type" :font-size="Math.min(10.5, (node.w - 16) / (node.type.length * .51))">[{{ node.type }}]</text>
      <text :x="node.w / 2" :y="typeY(node) + (node.store ? 18 : 22)" text-anchor="middle" class="node-description" :font-size="descriptionSize(node)"><tspan v-for="(line, n) in node.description" :key="n" :x="node.w / 2" :dy="n ? 16 : 0">{{ line }}</tspan></text>
    </g>
  </svg>
</template>

<style scoped>
.architecture-graph { display: block; width: 100%; height: 100%; overflow: visible; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
.boundary rect { fill: #111610; fill-opacity: .28; stroke: #64725c; stroke-dasharray: 7 5; stroke-width: 1; }
.boundary text { font-size: 11px; fill: #b6c1ad; letter-spacing: .025em; }
.relationship path { fill: none; stroke: #b9c3b2; stroke-width: 1.3; }
.relationship.dashed path { stroke-dasharray: 5 4; }
.relationship text { fill: #c0cbb7; font-size: 11px; stroke: #10140f; stroke-width: 5px; paint-order: stroke; stroke-linejoin: round; }
.node-body { fill: #1a231b; stroke: var(--node-colour); stroke-opacity: .8; stroke-width: 1.2; }
.node-title { fill: var(--node-colour); font-weight: 650; letter-spacing: -.02em; }
.node-type { fill: #9ba992; }
.node-description { fill: #d0d8c6; }
.store-rim { stroke: var(--node-colour); stroke-opacity: .65; fill: none; stroke-width: 1; }
.muted { opacity: .16; }
.selectable { cursor: pointer; }
.selectable:hover .node-body, .selectable:focus-visible .node-body { stroke-width: 2.4; fill: #253025; }
</style>
