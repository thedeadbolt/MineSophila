<script setup lang="ts">
defineProps<{ truth?: boolean }>()
</script>

<template>
  <figure class="example-frame">
    <div class="example-panorama">
      <img src="/assets/level4-premise-s000015-c00-f000.png" alt="Level 4 panorama with the honey partly hidden by a pillar" />
      <img v-if="truth" class="example-mask" src="/assets/level4-honey-mask-s000015-c00-f000.png" alt="Ground-truth mask highlighting 3,735 visible honey pixels" />
      <div class="example-axis" aria-hidden="true"><span>Azimuth 0°</span></div>
      <div class="example-horizon" aria-hidden="true"><span>Elevation 0°</span></div>
      <div class="example-ray is-prediction" aria-hidden="true"></div>
      <div v-if="truth" class="example-ray is-truth" aria-hidden="true"></div>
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
.example-axis span, .example-horizon span {
  position: absolute; background: #101210; padding: .15rem .3rem; border-radius: .15rem;
  color: #f4f1e9; font-size: .7rem; white-space: nowrap;
}
.example-axis span { top: .55rem; transform: translateX(-50%); }
.example-horizon { position: absolute; inset-inline: 0; top: 56.25%; border-top: 1px dashed #f4f1e985; }
.example-horizon span { left: .45rem; bottom: .28rem; }
.example-ray {
  position: absolute; top: 56.25%; left: 50%;
  border-top: 2px solid currentColor; border-right: 2px solid currentColor;
  filter: drop-shadow(0 1px 2px #090b0a);
}
.example-ray::after {
  position: absolute; right: -1px; bottom: 0; transform: translate(50%, 50%);
  width: .45rem; aspect-ratio: 1; border-radius: 50%; background: currentColor; content: '';
}
.is-prediction { width: 7.742%; height: 2.5%; color: #9bdaef; }
.is-truth { width: 4.885%; height: 4.64%; color: #ffc44c; }
</style>
