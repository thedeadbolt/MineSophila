<script setup lang="ts">
import { computed, ref, watch } from 'vue'
const props = defineProps<{ extended: boolean }>()
const emit = defineEmits<{ add: [] }>()
const parts = [
  { id: 'hiding', label: 'Occluding structures', code: 'HidingStructurePart', description: 'Walls, corners, recesses or pillars around the target.', colour: '#aeb9a0', blocks: [[4,4,32],[5,4,32],[6,4,32],[6,5,32]] },
  { id: 'background', label: 'Background structures', code: 'BackgroundStructuresPart', description: 'Structures away from the target add visual context.', colour: '#899989', blocks: [[1,1,28],[1,2,44],[1,3,28]] },
  { id: 'scattered', label: 'Scattered blocks', code: 'ScatteredBlocksPart', description: 'Individual blocks introduce objects across the arena.', colour: '#b3a185', blocks: [[2,7,18],[7,2,18],[8,6,18]] },
  { id: 'lookalikes', label: 'Honey look-alikes', code: 'NearLookalikesPart', description: 'Similar-looking blocks make colour alone less reliable.', colour: '#bd995c', blocks: [[4,6,24]] },
  { id: 'decoys', label: 'Decoy structures', code: 'DecoyStructuresPart', description: 'Structures elsewhere prevent the hiding place from identifying honey.', colour: '#8c9da1', blocks: [[7,7,26],[8,7,26],[8,8,26]] },
  { id: 'near', label: 'Add nearby geometry', code: 'NearAimBlocksPart', description: 'Slabs, stairs, fences or vegetation can occupy cells beside the target.', colour: '#8fcbb7', blocks: [[4,5,13],[5,6,18]] },
]
const selected = ref('hiding')
const selectPart = (id: string, event: MouseEvent) => {
  selected.value = id
  // Return mouse users to Slidev's arrow-key navigation; retain keyboard focus.
  if (event.detail > 0) (event.currentTarget as HTMLButtonElement).blur()
}
watch(() => props.extended, value => { selected.value = value ? 'near' : 'hiding' }, { immediate: true })
const active = computed(() => parts.find(p => p.id === selected.value)!)
const visibleParts = computed(() => parts.slice(0, props.extended ? 6 : 5))
const floor = Array.from({ length: 100 }, (_, i) => ({ x: i % 10, z: Math.floor(i / 10) }))
const position = (x: number, z: number) => [250 + (x - z) * 19, 64 + (x + z) * 10]
const tile = (x: number, z: number) => { const [a,b] = position(x,z); return `${a},${b} ${a+19},${b+10} ${a},${b+20} ${a-19},${b+10}` }
const cubes = computed(() => [
  ...visibleParts.value.flatMap(part => part.blocks.map(([x,z,h]) => ({ x,z,h,id:part.id,colour:part.colour }))),
  { x: 5, z: 5, h: 26, id: 'honey', colour: '#efbb4d' },
].sort((a,b) => a.x + a.z - b.x - b.z))
const top = (x: number, z: number, h: number) => { const [a,b] = position(x,z); return `${a},${b-h} ${a+19},${b+10-h} ${a},${b+20-h} ${a-19},${b+10-h}` }
const side = (x: number, z: number, h: number, right: boolean) => { const [a,b] = position(x,z); return right ? `${a},${b+20-h} ${a+19},${b+10-h} ${a+19},${b+10} ${a},${b+20}` : `${a-19},${b+10-h} ${a},${b+20-h} ${a},${b+20} ${a-19},${b+10}` }
</script>

<template>
  <section class="recipe-story" aria-label="Compose a Honey Factory scene from reusable layout parts">
    <section class="recipe-object" aria-label="SceneRecipe with its composed LayoutPart objects">
      <header class="recipe-heading"><div><span class="eyebrow">JAVA BUILDER OBJECT</span><h3>SceneRecipe<span>.of("level3")</span></h3></div><span class="part-count">{{ visibleParts.length }}<small>parts</small></span></header>
      <div class="collection-label"><code>parts: List&lt;LayoutPart&gt;</code><span>Preset contents + your additions</span></div>
      <div class="part-grid">
        <button v-for="part in parts.slice(0,5)" :key="part.id" type="button" class="part-object" :class="{ selected: selected === part.id }" :style="{ '--part': part.colour }" :aria-pressed="selected === part.id" @click.stop="selectPart(part.id, $event)"><i></i><span><strong>{{ part.label }}</strong><code>{{ part.code }}</code></span></button>
        <button v-if="!extended" type="button" class="add-part" @click.stop="emit('add')"><b>+</b><span>Add a registered part<small>Reuse a part from another preset</small></span></button>
        <button v-else type="button" class="part-object added-part" :class="{ selected: selected === 'near' }" style="--part: #8fcbb7" :aria-pressed="selected === 'near'" @click.stop="selectPart('near', $event)"><i></i><span><strong>Nearby geometry <small>ADDED</small></strong><code>NearAimBlocksPart</code></span></button>
      </div>
      <div class="builder-code" aria-label="Actual Java recipe builder API"><code><span>SceneRecipe</span>.of(<b>"level3"</b>)<br><span v-if="extended" class="code-addition">&nbsp;&nbsp;.addPart(NearAimBlocksPart.DEFAULT)<br></span>&nbsp;&nbsp;.build();</code><small>→ immutable SceneSpec</small></div>
    </section>

    <section class="part-effect" aria-label="Illustrative scene showing each part's responsibility">
      <header class="interface-heading"><div><span class="eyebrow">SHARED JAVA INTERFACE</span><h3>LayoutPart</h3></div><code>build(Context)<br>settingsJson()</code></header>
      <svg viewBox="0 0 500 320" class="arena" role="img" aria-label="Schematic isometric platform: honey, an occluding wall, background structures, scattered blocks, look-alikes and decoys">
        <defs><radialGradient id="recipe-floor-glow"><stop offset="0" stop-color="#d1aa54" stop-opacity=".12"/><stop offset="1" stop-color="#d1aa54" stop-opacity="0"/></radialGradient></defs>
        <ellipse cx="250" cy="212" rx="231" ry="100" fill="url(#recipe-floor-glow)" />
        <polygon v-for="cell in floor" :key="`${cell.x}-${cell.z}`" :points="tile(cell.x,cell.z)" fill="#20281e" stroke="#384232" stroke-width=".6" />
        <g v-for="cube in cubes" :key="`${cube.id}-${cube.x}-${cube.z}`" class="cube" :class="{ subdued: cube.id !== selected && cube.id !== 'honey', new: cube.id === 'near', honey: cube.id === 'honey' }" :style="{ '--block': cube.colour }">
          <polygon :points="side(cube.x,cube.z,cube.h,false)" class="left-face"/><polygon :points="side(cube.x,cube.z,cube.h,true)" class="right-face"/><polygon :points="top(cube.x,cube.z,cube.h)" class="top-face"/>
        </g>
        <g class="honey-label"><path d="M250 140 V112 H329"/><circle cx="250" cy="140" r="2"/><text x="335" y="115">Honey target</text></g>
        <text x="250" y="300" text-anchor="middle" class="schematic-label">Illustrative layout · not a generated scene</text>
      </svg>
      <div class="effect-caption" :style="{ '--part': active.colour }" aria-live="polite"><span class="effect-dot"></span><div><code>{{ active.code }}</code><p>{{ active.description }}</p></div></div>
    </section>
  </section>
</template>

<style scoped>
.recipe-story { width: 1100px; height: 450px; display: grid; grid-template-columns: 565px 500px; gap: 35px; }
.recipe-object { align-self: start; border: 1px dashed #716741; padding: 16px 20px 17px; border-radius: 4px; background: #141a13; }
.recipe-heading { display: flex; align-items: center; justify-content: space-between; }
.eyebrow { font-size: 9px; letter-spacing: .14em; color: #a5b099; }
.recipe-heading h3, .interface-heading h3 { font-family: inherit; margin: 7px 0 0; font-size: 24px; font-weight: 600; letter-spacing: -.035em; color: #edbd60; }
.recipe-heading h3 > span { font-family: ui-monospace, monospace; font-size: 15px; color: #b0bba4; font-weight: 400; letter-spacing: -.04em; margin-left: 6px; }
.part-count { color: #e6b85c; font-size: 26px; line-height: 1; text-align: center; padding-right: 5px; }.part-count small { display: block; margin-top: 5px; font-size: 10px; color: #96a38b; }
.collection-label { display: flex; align-items: center; justify-content: space-between; margin: 18px 0 12px; }
.collection-label code { font-size: 12px; color: #c0c8b4; background: none; padding: 0; }.collection-label > span { font-size: 10px; color: #86947a; }
.part-grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 10px; }
.part-object, .add-part { min-width: 0; height: 62px; text-align: left; display: flex; gap: 10px; align-items: center; padding: 10px; border: 1px solid #374230; border-radius: 3px; background: #1a2118; cursor: pointer; transition: border-color .18s, background .18s; }
.part-object i { width: 14px; height: 14px; flex-shrink: 0; background: var(--part); border: 1px solid #ffffff25; box-shadow: inset -4px -4px #00000028; }
.part-object strong { display: block; font-size: 12px; color: #d8dfcc; line-height: 1.3; font-weight: 550; }.part-object code { display: block; margin-top: 5px; font-size: 9px; background: none; padding: 0; color: #8e9b81; white-space: nowrap; }
.part-object.selected { border-color: var(--part); background: #242d20; }.part-object.selected code { color: var(--part); }
.part-object:focus-visible, .add-part:focus-visible { outline: 2px solid #edbd60; outline-offset: 3px; }
.add-part { border-style: dashed; color: #b1bea3; background: transparent; }.add-part:hover { border-color: #e6b85c; }.add-part > b { font-weight: 300; font-size: 24px; color: #e6b85c; }.add-part > span { font-size: 12px; }.add-part small { display: block; font-size: 9px; color: #7f8e74; margin-top: 6px; }
.added-part { animation: insert-part .35s ease-out; }.added-part strong small { font-size: 7px; margin-left: 5px; color: #8fcbb7; letter-spacing: .08em; }
.builder-code { position: relative; border-top: 1px solid #36402e; margin-top: 17px; padding-top: 13px; height: 72px; box-sizing: border-box; }
.builder-code > code { background: none; padding: 0; color: #cbd5bd; font-size: 12px; line-height: 1.7; }.builder-code code > span:first-child { color: #e6b85c; }.builder-code b { font-weight: 400; color: #c7b38a; }.code-addition { color: #8fcbb7; }.builder-code > small { position: absolute; bottom: -3px; right: 0; color: #829275; font-size: 10px; }
.part-effect { position: relative; }
.interface-heading { display: flex; align-items: center; justify-content: space-between; padding: 14px 18px; border: 1px solid #586049; border-radius: 3px; background: #171e15; }
.interface-heading h3 { font-size: 22px; color: #c6cfb7; }.interface-heading > code { background: none; padding: 0; color: #93a184; font-size: 11px; line-height: 1.65; }
.arena { width: 500px; height: 320px; display: block; margin-top: -8px; }
.cube { transition: opacity .2s; }.cube.subdued { opacity: .4; }.cube polygon { stroke: #182016; stroke-width: .8; }.top-face { fill: var(--block); }.left-face { fill: color-mix(in srgb, var(--block) 65%, #121710); }.right-face { fill: color-mix(in srgb, var(--block) 80%, #121710); }.cube.new { animation: place-block .35s ease-out; }
.honey-label path { stroke: #c49f4d; fill: none; stroke-width: .8; }.honey-label circle { fill: #efbb4d; }.honey-label text { fill: #e6bd66; font-size: 10px; }.schematic-label { fill: #738369; font-size: 9px; }
.effect-caption { display: flex; gap: 11px; padding-left: 17px; margin-top: -3px; }.effect-dot { background: var(--part); width: 7px; height: 7px; flex-shrink: 0; margin-top: 5px; }.effect-caption code { display: block; color: var(--part); background: none; padding: 0; font-size: 12px; }.effect-caption p { color: #9caa8f; font-size: 12px; line-height: 1.5; margin: 6px 0 0; max-width: 450px; }
@keyframes insert-part { from { opacity: 0; transform: translateY(-5px); } to { opacity: 1; transform: none; } }
@keyframes place-block { from { opacity: 0; transform: translateY(-7px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .added-part, .cube.new { animation: none; }.cube, .part-object { transition: none; } }
</style>
