<script setup lang="ts">
import { computed, ref, useId } from 'vue'
import evidence from '../figure-data/eye-capabilities.json'
const props = defineProps<{ mode: 'camera' | 'cache' }>()
type Camera = 'panorama' | 'perspective'
type Channel = 'R1_6' | 'R7' | 'R8'
const camera = ref<Camera>('panorama')
const channel = ref<Channel>('R1_6')
const frame = ref(0)
const arrow = `eye-cap-arrow-${useId()}`
const cameras: { id: Camera; label: string }[] = [{ id:'panorama',label:'Panorama' }, { id:'perspective',label:'Perspective' }]
const channels: { id: Channel; label: string; colour: string }[] = [{id:'R1_6',label:'R1–6',colour:'#d8dfd1'},{id:'R7',label:'R7',colour:'#c3a0ed'},{id:'R8',label:'R8',colour:'#8fcbb7'}]
const geometry = computed(() => evidence.cameras[camera.value])
const result = computed(() => geometry.value.frames[frame.value])
const projection = computed(() => camera.value === 'panorama' ? 'EquirectSpec' : 'PerspectiveSpec')
const sourceLabel = computed(() => camera.value === 'panorama' ? '310° × 160° panorama' : '100° perspective view')
const nonzero = computed(() => `${(geometry.value.nonzero_weights/1e6).toFixed(1)}M`)
const chooseCamera = (value: Camera, event: MouseEvent) => { camera.value=value; blurMouse(event) }
const chooseChannel = (value: Channel, event: MouseEvent) => { channel.value=value; blurMouse(event) }
const chooseFrame = (value: number, event: MouseEvent) => { frame.value=value; blurMouse(event) }
function blurMouse(event: MouseEvent) { if(event.detail>0) (event.currentTarget as HTMLButtonElement).blur() }
</script>

<template>
  <section class="eye-capabilities" :class="{ 'cache-mode': mode === 'cache' }" :aria-label="mode === 'camera' ? 'One FlyEye implementation supports panoramic and perspective cameras' : 'One cached sampling matrix reused for different captured frames'">
    <svg class="flow-lines" viewBox="0 0 1100 450" aria-hidden="true"><defs><marker :id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M1 1 L9 5 L1 9"/></marker></defs><path d="M302 222 H337" :marker-end="`url(#${arrow})`"/><path d="M592 222 H627" :marker-end="`url(#${arrow})`"/></svg>

    <section class="input-camera">
      <span class="eyebrow">{{ mode === 'camera' ? 'CAMERA FORMAT' : 'CAPTURED INPUTS' }}</span>
      <div class="camera-switch" aria-label="Choose camera format"><button v-for="choice in cameras" :key="choice.id" type="button" :aria-pressed="camera===choice.id" :class="{ active: camera===choice.id }" @click.stop="chooseCamera(choice.id,$event)">{{ choice.label }}</button></div>
      <figure v-if="mode === 'camera'" class="camera-preview"><img :src="`/assets/${result.input}`" :alt="`${sourceLabel} of captured Minecraft scene ${frame === 0 ? 'A' : 'B'}`"/><figcaption><strong>{{ projection }}</strong><span>{{ sourceLabel }}</span></figcaption></figure>
      <div v-else class="frame-list" aria-label="Choose a captured frame"><button v-for="(item,index) in geometry.frames" :key="index" type="button" :aria-pressed="frame===index" :class="{ active: frame===index }" @click.stop="chooseFrame(index,$event)"><img :src="`/assets/${item.input}`" :alt="`Captured frame ${index===0?'A':'B'}`"/><span><strong>Frame {{ index===0?'A':'B' }}</strong><small>{{ index===0?'scene 15':'scene 5' }}</small></span></button></div>
      <div class="input-contract"><span>RGB image</span><code>{{ geometry.projection.width }} × {{ geometry.projection.height }} × 3</code></div>
    </section>

    <section v-if="mode === 'camera'" class="eye-object" aria-label="FlyEye composes an interchangeable Projection with a fixed lattice and spectral model">
      <header><span class="eyebrow">PYTHON OBJECT</span><h3>FlyEye</h3></header>
      <div class="projection-slot"><strong>Projection</strong><small>maps pixels to viewing rays</small><code>{{ projection }}</code></div>
      <div class="fixed-slot"><strong>Lattice</strong><small>same receptor directions</small></div>
      <div class="fixed-slot"><strong>SpectralModel</strong><small>same receptor sensitivities</small></div>
    </section>
    <section v-else class="matrix-object" aria-label="Cached SamplingMatrix used for both input frames">
      <header><span class="eyebrow">CACHED GEOMETRY</span><h3>W</h3><code>SamplingMatrix</code></header>
      <svg class="matrix-glyph" viewBox="0 0 240 72" role="img" aria-label="Binned nonzero structure of the actual sparse sampling matrix"><g v-for="(row,y) in geometry.sparsity_bins" :key="y"><rect v-for="(value,x) in row" :key="x" :x="x*10" :y="y*6" width="8" height="4" :fill="value>0?'#8fcbb7':'#35412c'" :opacity="value>0 ? .15+.85*value : .3"/></g></svg>
      <div class="matrix-facts"><strong>{{ nonzero }} <span>nonzero weights</span></strong><small>compressed sparse row · CSR</small></div>
      <div class="shared-matrix">One W for frames A + B</div>
      <code class="matrix-key" :title="geometry.matrix_key">key {{ geometry.matrix_key.slice(0,12) }}</code>
    </section>

    <section class="eye-output" aria-label="Actual FlyFrame activations and valid sampling directions">
      <header><div><span class="eyebrow">RECEPTOR RESPONSES</span><h3>FlyFrame</h3></div><code>{{ evidence.receptor_count }} × 3</code></header>
      <div class="channel-switch" aria-label="Choose receptor channel"><button v-for="choice in channels" :key="choice.id" type="button" :style="{ '--channel':choice.colour }" :class="{ active: channel===choice.id }" :aria-pressed="channel===choice.id" @click.stop="chooseChannel(choice.id,$event)">{{ choice.label }}</button></div>
      <img class="eye-plot" :src="`/assets/${result.outputs[channel]}`" :alt="`Computed ${channel} activations in both eyes for ${sourceLabel}; valid directions are filled and unavailable directions are outlined`"/>
      <div class="coverage"><strong>{{ result.valid_count.toLocaleString() }}<small> / {{ evidence.receptor_count.toLocaleString() }}</small></strong><span>directions in view</span><i></i><small>Outlined facets fall outside the camera view.</small></div>
    </section>
  </section>
</template>

<style scoped>
.eye-capabilities { position: relative; width: 1100px; height: 450px; display: grid; grid-template-columns: 300px 250px 470px; gap: 40px; }
.flow-lines { position: absolute; inset: 0; width: 1100px; height: 450px; pointer-events: none; }.flow-lines path { fill: none; stroke: #91a882; stroke-width: 1.2; }
.eyebrow { display: block; color: #91a385; font-size: 9px; letter-spacing: .14em; }
.input-camera { padding-top: 28px; }.camera-switch { display: grid; grid-template-columns: 1fr 1fr; border-bottom: 1px solid #40523a; margin: 15px 0 18px; }.camera-switch button { padding: 9px 0; color: #839579; background: transparent; border-bottom: 2px solid transparent; font-size: 13px; cursor: pointer; }.camera-switch button.active { color: #a4d8c3; border-bottom-color: #8fcbb7; }
.camera-preview { margin: 0; }.camera-preview > img { display: block; width: 300px; height: 202px; object-fit: contain; background: #11180f; border: 1px solid #34472e; }.camera-preview figcaption { margin-top: 14px; }.camera-preview strong { display: block; color: #9dceba; font-family: ui-monospace, monospace; font-size: 15px; font-weight: 500; }.camera-preview figcaption span { display: block; margin-top: 7px; color: #8d9e80; font-size: 12px; }
.input-contract { display: flex; align-items: center; justify-content: space-between; border-top: 1px solid #33452c; padding-top: 12px; margin-top: 17px; color: #819675; font-size: 11px; }.input-contract code { padding: 0; background: none; color: #a6b69a; font-size: 11px; }
.eye-object { align-self: start; margin-top: 58px; padding: 19px 16px 17px; border: 1px dashed #54765e; background: #141d14; border-radius: 3px; }.eye-object h3 { font-family: inherit; color: #8fcbb7; font-size: 28px; font-weight: 550; letter-spacing: -.04em; margin: 8px 0 20px; }.projection-slot { border: 1px solid #8fcbb7; padding: 12px; background: #203326; }.projection-slot strong, .fixed-slot strong { display: block; font-size: 14px; color: #c8d7bc; font-weight: 550; }.projection-slot small { display: block; color: #799b7f; font-size: 9px; margin-top: 5px; }.projection-slot code { display: block; color: #8fcbb7; background: none; padding: 0; font-size: 12px; margin-top: 10px; }.fixed-slot { padding: 13px 12px 0; }.fixed-slot small { display: block; color: #7f9675; font-size: 10px; margin-top: 6px; }
.eye-output { padding-top: 28px; }.eye-output > header { display: flex; justify-content: space-between; align-items: end; }.eye-output h3 { font-family: inherit; color: #a3d3bf; font-weight: 550; letter-spacing: -.035em; font-size: 25px; margin: 8px 0 0; }.eye-output header > code { font-size: 14px; color: #a4b899; background: none; padding: 0 8px 4px; }.channel-switch { display: flex; justify-content: flex-end; gap: 7px; margin-top: 13px; }.channel-switch button { font-size: 11px; padding: 5px 12px; color: #6d8364; border-bottom: 1px solid #3e5035; background: none; cursor: pointer; }.channel-switch button.active { color: var(--channel); border-color: var(--channel); }
.eye-plot { display: block; width: 470px; height: 225px; object-fit: contain; margin: 5px 0 0; }.coverage { display: flex; align-items: baseline; gap: 9px; margin-top: 15px; }.coverage > strong { font-size: 24px; font-weight: 500; color: #a0d3ba; }.coverage > strong small { font-size: 14px; color: #637b59; }.coverage > span { color: #869d7a; font-size: 10px; }.coverage > i { width: 8px; height: 8px; border: 1px solid #697b59; margin-left: auto; }.coverage > small { color: #738a67; font-size: 9px; }
.frame-list { display: grid; gap: 13px; }.frame-list button { display: flex; align-items: center; gap: 13px; padding: 10px; border: 1px solid #374d30; background: #141e12; border-radius: 3px; cursor: pointer; text-align: left; }.frame-list button.active { border-color: #8fcbb7; background: #21321d; }.frame-list img { width: 150px; height: 82px; object-fit: contain; background: #10170e; }.frame-list strong { display: block; font-size: 15px; color: #c1d4b6; font-weight: 500; }.frame-list small { display: block; margin-top: 8px; color: #78936b; font-size: 10px; }
.matrix-object { align-self: start; margin-top: 58px; border: 1px solid #608460; border-radius: 3px; padding: 18px 16px; background: #172417; text-align: center; }.matrix-object h3 { font-family: ui-monospace, monospace; margin: 2px 0 0; font-size: 57px; font-weight: 400; color: #8fcbb7; line-height: 1.1; }.matrix-object header > code { display: block; color: #b0c7a0; font-size: 12px; background: none; padding: 0; margin-top: 5px; }.matrix-glyph { display: block; width: 210px; height: 63px; margin: 16px auto; }.matrix-facts strong { color: #b2cfa0; font-size: 16px; font-weight: 500; }.matrix-facts strong span { font-size: 10px; color: #809b70; }.matrix-facts > small { display: block; margin-top: 7px; color: #759069; font-size: 10px; }.shared-matrix { margin-top: 17px; padding-top: 13px; border-top: 1px solid #3d5930; font-size: 12px; color: #8fcbb7; }.matrix-key { display: block; margin-top: 9px; font-size: 9px; color: #56744b; background: none; padding: 0; }
button:focus-visible { outline: 2px solid #8fcbb7; outline-offset: 3px; }
</style>
