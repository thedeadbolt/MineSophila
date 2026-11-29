<script setup lang="ts">
import { useId } from 'vue'
import SeededVoxelScene from './SeededVoxelScene.vue'
import example from '../figure-data/world-seed-example.json'
const arrow = `seed-branch-${useId()}`
</script>

<template>
  <section class="seed-story" aria-label="One recipe branches into three illustrated scenes with different seeds">
    <section class="fixed-recipe">
      <span class="eyebrow">KEEP THE EXPERIMENT FIXED</span>
      <h3>One recipe.</h3>
      <code class="spec-name">SceneSpec · Level 3 + 1 part</code>
      <ul><li>Occluding structures</li><li>Background structures</li><li>Scattered blocks</li><li>Honey look-alikes</li><li>Decoy structures</li><li class="added">Nearby geometry</li></ul>
      <div class="fixed-setup"><strong>Same configuration</strong><span>Pin the software and render setup<br>when repeating an experiment.</span></div>
    </section>
    <svg class="seed-branches" viewBox="0 0 1100 450" aria-hidden="true">
      <defs><marker :id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M1 1 L9 5 L1 9" /></marker></defs>
      <path class="trunk" d="M280 210 H301 V76 H975" />
      <path v-for="x in [445,710,975]" :key="x" :d="`M${x} 76 V133`" :marker-end="`url(#${arrow})`" />
      <circle cx="301" cy="210" r="2" />
      <text x="710" y="40" text-anchor="middle">SceneSeeds</text>
      <text class="dataset-seed" x="710" y="59" text-anchor="middle">dataset seed {{ example.dataset_seed }}</text>
    </svg>
    <section class="scene-gallery" aria-label="Three seed variants of the same recipe">
      <figure v-for="scene in example.scenes" :key="scene.scene_index" class="scene-instance">
        <figcaption><strong>Scene {{ scene.scene_index }}</strong><code>layout seed {{ scene.seeds.layout }}</code></figcaption>
        <SeededVoxelScene :layout-seed="scene.seeds.layout" :target-seed="scene.seeds.target" />
      </figure>
    </section>
  </section>
</template>

<style scoped>
.seed-story { position: relative; width: 1100px; height: 450px; line-height: 1.3; }
.eyebrow { display: block; font-size: 9px; letter-spacing: .14em; color: #a3b095; }
.fixed-recipe { position: relative; width: 280px; box-sizing: border-box; border: 1px dashed #716741; padding: 18px; background: #141a13; border-radius: 3px; }
.fixed-recipe h3 { font-family: inherit; color: #e6b85c; font-size: 26px; margin: 8px 0 4px; line-height: 1.1; font-weight: 550; letter-spacing: -.04em; }
.spec-name { font-size: 11px; padding: 0; background: none; color: #a5b198; }
.fixed-recipe ul { list-style: none; padding: 0; margin: 16px 0 0; }.fixed-recipe li { display: flex; align-items: center; gap: 10px; font-size: 12px; color: #aab89e; margin: 0; padding: 5px 0; border-bottom: 1px solid #2c3726; line-height: 1.25; }.fixed-recipe li::before { content: ''; width: 8px; height: 8px; background: #78876e; }.fixed-recipe li.added { color: #8fcbb7; }.fixed-recipe li.added::before { background: #8fcbb7; }
.fixed-setup { border-top: 1px solid #485039; padding-top: 10px; margin-top: 12px; }.fixed-setup strong { display: block; color: #c2ccb5; font-size: 12px; font-weight: 500; }.fixed-setup span { display: block; margin-top: 6px; color: #7e9073; font-size: 10px; line-height: 1.6; }
.seed-branches { position: absolute; inset: 0; width: 1100px; height: 450px; pointer-events: none; }
.seed-branches path { fill: none; stroke: #acb58e; stroke-width: 1.2; }.seed-branches circle { fill: #acb58e; }.seed-branches text { fill: #e6b85c; font-size: 14px; font-family: ui-monospace, monospace; }.seed-branches .dataset-seed { fill: #829177; font-size: 10px; }
.scene-gallery { position: absolute; left: 320px; right: 0; top: 149px; display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 15px; }
.scene-instance { margin: 0; min-width: 0; }
.scene-instance figcaption { text-align: center; }.scene-instance strong { display: block; font-size: 20px; color: #d9dfcb; font-weight: 500; }.scene-instance code { display: block; margin-top: 8px; color: #899a7b; font-size: 9px; padding: 0; background: none; white-space: nowrap; }
.scene-instance svg { margin-top: 21px; width: 100%; }
</style>
