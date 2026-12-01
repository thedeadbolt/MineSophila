// Exports the presentation's C4 architecture maps as static SVG files for the docs.
//
// The maps are defined once, in docs/presentation/deck/components/architecture-data.ts, and
// drawn in the deck by ArchitectureGraph.vue. This script draws the same data the same way,
// without Vue, so the docs and the slides cannot disagree.
//
// Run from the repository root (Node 22.6 or later):
//   node --experimental-strip-types docs/explanation/c4/render.mts

import { writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { details, packages, sections, system } from '../../presentation/deck/components/architecture-data.ts'
import type { Box, Graph } from '../../presentation/deck/components/architecture-data.ts'

const here = dirname(fileURLToPath(import.meta.url))

const escape = (text: string) =>
  text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
const round = (value: number) => Math.round(value * 100) / 100

// Text sizes and offsets as in ArchitectureGraph.vue.
const longest = (lines: string[]) => Math.max(...lines.map(line => line.length))
const titleSize = (node: Box) => Math.min(18, (node.w - 22) / (longest(node.title) * 0.55))
const descriptionSize = (node: Box) => Math.min(12, (node.w - 20) / (longest(node.description) * 0.53))
const typeSize = (node: Box) => Math.min(10.5, (node.w - 16) / (node.type.length * 0.51))
const titleY = (node: Box) => (node.store ? 40 : node.h < 90 ? 23 : 27)
const typeY = (node: Box) => titleY(node) + (node.title.length - 1) * 19 + (node.store ? 16 : 19)

const lines = (items: string[], x: number, step: number) =>
  items.map((line, n) => `<tspan x="${round(x)}" dy="${n ? step : 0}">${escape(line)}</tspan>`).join('')

function node(box: Box, accent: string): string {
  const colour = box.colour ?? accent
  const body = box.store
    ? `<path class="body" style="stroke:${colour}" d="M0 10 C0 -3 ${box.w} -3 ${box.w} 10 V${box.h - 10} C${box.w} ${box.h + 3} 0 ${box.h + 3} 0 ${box.h - 10} Z"/>` +
      `<path class="rim" style="stroke:${colour}" d="M0 10 C0 23 ${box.w} 23 ${box.w} 10"/>`
    : `<rect class="body" style="stroke:${colour}" width="${box.w}" height="${box.h}" rx="3"/>`
  const centre = box.w / 2
  return [
    `<g transform="translate(${box.x},${box.y})"${box.muted ? ' opacity="0.16"' : ''}>`,
    `<title>${escape(`${box.title.join(' ')} · ${box.type} · ${box.description.join('. ')}`)}</title>`,
    body,
    `<text class="title" style="fill:${colour}" x="${centre}" y="${titleY(box)}" font-size="${round(titleSize(box))}">${lines(box.title, centre, 19)}</text>`,
    `<text class="type" x="${centre}" y="${typeY(box)}" font-size="${round(typeSize(box))}">[${escape(box.type)}]</text>`,
    `<text class="description" x="${centre}" y="${typeY(box) + (box.store ? 18 : 22)}" font-size="${round(descriptionSize(box))}">${lines(box.description, centre, 16)}</text>`,
    '</g>',
  ].join('')
}

function svg(graph: Graph, accent: string, heading: string, caption: string): string {
  const boundaries = graph.boundaries.map(b =>
    `<g class="boundary"${b.muted ? ' opacity="0.16"' : ''}><rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}"/>` +
    `<text x="${b.x + 13}" y="${b.y + 21}">${escape(b.label)}</text></g>`)
  const edges = graph.edges.map(e =>
    `<g class="edge${e.dashed ? ' dashed' : ''}"><path d="${e.path}" marker-end="url(#arrow)"/>` +
    `<text x="${e.x}" y="${e.y}">${lines(e.label, e.x, 14)}</text></g>`)
  const boxes = graph.boxes.map(b => node(b, accent))
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10 -58 1120 545" width="1120" height="545" role="img" aria-label="${escape(heading)}">
<style>
text { font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
.background { fill: #10140f; }
.heading { fill: #e6ecdf; font-size: 20px; font-weight: 650; }
.caption { fill: #9ba992; font-size: 12px; }
.boundary rect { fill: #111610; fill-opacity: .28; stroke: #64725c; stroke-dasharray: 7 5; stroke-width: 1; }
.boundary text { font-size: 11px; fill: #b6c1ad; letter-spacing: .025em; }
.edge path { fill: none; stroke: #b9c3b2; stroke-width: 1.3; }
.edge.dashed path { stroke-dasharray: 5 4; }
.edge text { fill: #c0cbb7; font-size: 11px; text-anchor: middle; stroke: #10140f; stroke-width: 5px; paint-order: stroke; stroke-linejoin: round; }
.body { fill: #1a231b; stroke-opacity: .8; stroke-width: 1.2; }
.rim { stroke-opacity: .65; fill: none; stroke-width: 1; }
.title { font-weight: 650; letter-spacing: -.02em; text-anchor: middle; }
.type { fill: #9ba992; text-anchor: middle; }
.description { fill: #d0d8c6; text-anchor: middle; }
</style>
<defs><marker id="arrow" viewBox="0 0 10 10" markerWidth="8" markerHeight="8" refX="9" refY="5" orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9" fill="none" stroke="#b9c3b2" stroke-width="1.4"/></marker></defs>
<rect class="background" x="-10" y="-58" width="1120" height="545"/>
<text class="heading" x="15" y="-30">${escape(heading)}</text>
<text class="caption" x="15" y="-12">${escape(caption)}</text>
${[...boundaries, ...edges, ...boxes].join('\n')}
</svg>
`
}

const views: [string, Graph, string, string, string][] = [
  ['system', system, '#d4c5a7', 'MineSophila: running system', 'Container view · the simulator, the agent and the inspection tools'],
  ['packages', packages, '#d4c5a7', 'MineSophila: repository packages', 'Package view · solid arrows are declared Python dependencies; the Java mod is linked at run time'],
  ...Object.entries(sections).map(([id, section]): [string, Graph, string, string, string] =>
    [id, details[id as keyof typeof details], section.colour, section.title, `${section.scope} · ${section.takeaway}`]),
]

for (const [id, graph, accent, heading, caption] of views) {
  writeFileSync(join(here, `${id}.svg`), svg(graph, accent, heading, caption))
  console.log(`wrote ${id}.svg`)
}
