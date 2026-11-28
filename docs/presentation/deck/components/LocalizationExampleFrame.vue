<script setup lang="ts">
defineProps<{ truth?: boolean }>()
</script>

<template>
  <figure class="example-frame">
    <div class="example-panorama">
      <img src="/assets/level4-premise-s000015-c00-f000.png" alt="Level 4 panorama with the honey partly hidden by a pillar" />
      <img v-if="truth" class="example-mask" src="/assets/level4-honey-mask-s000015-c00-f000.png" alt="Ground-truth mask highlighting 3,735 visible honey pixels" />
      <div class="example-axis" aria-hidden="true"><span>Forward · 0°</span></div>
      <div class="example-ray is-prediction" aria-hidden="true"><span>24.0°</span></div>
      <div v-if="truth" class="example-ray is-truth" aria-hidden="true"><span>15.3°</span></div>
    </div>
    <figcaption><span>Level 4 · same frame as the opening</span><span><i class="cyan"></i> Example prediction</span><span v-if="truth"><i class="gold"></i> Ground truth</span></figcaption>
  </figure>
</template>

<style scoped>
.example-frame { margin: 0; }
.example-panorama { position: relative; overflow: hidden; border: 1px solid #414339; border-radius: .3rem; }
.example-panorama img { display: block; width: 100%; }
.example-panorama img:first-child { filter: brightness(.74) saturate(.86); }
.example-mask { position: absolute; inset: 0; }
.example-frame figcaption { display: flex; align-items: baseline; gap: .8rem; margin-top: .45rem; color: #c0c2ba; font-size: .69rem; }
.example-frame figcaption > span:first-child { margin-right: auto; }
.example-frame figcaption i { display: inline-block; width: .44rem; aspect-ratio: 1; margin-right: .2rem; }
.cyan { background: #9bdaef; }
.gold { background: #ffc44c; }
.example-axis { position: absolute; inset-block: 0; left: 50%; border-left: 1px dashed #f4f1e9b0; }
.example-axis span, .example-ray span {
  position: absolute; background: #101210; padding: .15rem .3rem; border-radius: .15rem;
  color: #f4f1e9; font-size: .7rem; white-space: nowrap;
}
.example-axis span { top: .55rem; transform: translateX(-50%); }
.example-ray { position: absolute; left: 50%; height: 2px; background: currentColor; filter: drop-shadow(0 1px 2px #090b0a); }
.example-ray::after { position: absolute; right: 0; top: 50%; transform: translateY(-50%); border-left: .38rem solid currentColor; border-block: .22rem solid transparent; content: ''; }
.example-ray span { left: calc(100% + .26rem); top: 50%; color: inherit; transform: translateY(-50%); }
.is-prediction { width: 7.742%; top: 49%; color: #9bdaef; }
.is-truth { width: 4.93%; top: 60.86%; color: #ffc44c; }
</style>
