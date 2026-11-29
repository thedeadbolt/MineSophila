<script setup lang="ts">
import { computed } from 'vue'
const props = defineProps<{ layoutSeed: number; targetSeed: number }>()
type Cube = { x: number; z: number; h: number; colour: string }
// This schematic shares the composition reveal's voxel geometry and palette.
// It illustrates variation; it does not implement Minecraft's RecipeGenerator.
const floor = Array.from({ length: 100 }, (_, i) => ({ x: i % 10, z: Math.floor(i / 10) }))
const position = (x: number, z: number) => [250 + (x-z)*19, 64 + (x+z)*10]
const tile = (x: number, z: number) => { const [a,b]=position(x,z); return `${a},${b} ${a+19},${b+10} ${a},${b+20} ${a-19},${b+10}` }
const top = (c: Cube) => { const [a,b]=position(c.x,c.z); return `${a},${b-c.h} ${a+19},${b+10-c.h} ${a},${b+20-c.h} ${a-19},${b+10-c.h}` }
const side = (c: Cube, right: boolean) => { const [a,b]=position(c.x,c.z); return right ? `${a},${b+20-c.h} ${a+19},${b+10-c.h} ${a+19},${b+10} ${a},${b+20}` : `${a-19},${b+10-c.h} ${a},${b+20-c.h} ${a},${b+20} ${a-19},${b+10}` }
const cubes = computed(() => {
  let state = Number(BigInt(props.layoutSeed) & 0xffffffffn) || 1
  const draw = (n: number) => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) % n }
  const x = 3 + Number(BigInt(props.targetSeed) % 4n)
  const z = 3 + Number((BigInt(props.targetSeed) >> 4n) % 4n)
  const blocks: Cube[] = [{ x,z,h:26,colour:'#efbb4d' }]
  const add = (a: number,b: number,h: number,colour: string) => {
    if(a>=0&&a<10&&b>=0&&b<10&&!blocks.some(c=>c.x===a&&c.z===b)) blocks.push({x:a,z:b,h,colour})
  }
  const turn = draw(2)
  for(let i=-1;i<=1;i++) add(turn ? x-1 : x+i,turn ? z+i : z-1,28+draw(2)*6,'#aeb9a0')
  add(turn ? x : x+1,turn ? z+1 : z,32,'#aeb9a0')
  const background = 1+draw(6)
  for(let i=0;i<3;i++) add(background+i,1,24+draw(3)*10,'#899989')
  for(let i=0;i<5;i++) add(1+draw(8),1+draw(8),16+draw(2)*5,'#b3a185')
  add(x-1,z+1,24,'#bd995c')
  add(x+1,z,13,'#8fcbb7'); add(x,z+1,18,'#8fcbb7')
  const decoy = 1+draw(2)
  add(decoy,7,26,'#8c9da1'); add(decoy+1,7,26,'#8c9da1'); add(decoy+1,8,26,'#8c9da1')
  return blocks.sort((a,b)=>a.x+a.z-b.x-b.z)
})
</script>

<template>
  <svg viewBox="45 15 410 280" role="img" aria-label="Illustrative voxel scene with honey, occluders, background structures, scattered blocks, look-alikes, decoys and nearby geometry">
    <polygon v-for="cell in floor" :key="`${cell.x}-${cell.z}`" :points="tile(cell.x,cell.z)" fill="#20281e" stroke="#384232" stroke-width=".6" />
    <g v-for="cube in cubes" :key="`${cube.x}-${cube.z}`" :style="{ '--block': cube.colour }"><polygon :points="side(cube,false)" class="left-face"/><polygon :points="side(cube,true)" class="right-face"/><polygon :points="top(cube)" class="top-face"/></g>
  </svg>
</template>

<style scoped>
svg { display: block; width: 100%; height: auto; overflow: visible; }
polygon { stroke: #182016; stroke-width: .8; }.top-face { fill: var(--block); }.left-face { fill: color-mix(in srgb, var(--block) 65%, #121710); }.right-face { fill: color-mix(in srgb, var(--block) 80%, #121710); }
</style>
