<script setup lang="ts">
defineProps<{ neighbours?: boolean }>()

// Pixel offsets from site 1233 in the saved false-colour view. These are its six closest angular neighbours.
const offsets = [[-11.5, 22.2], [25.6, 0], [12.4, -22.2], [14.5, 22.2], [-25.5, 0], [-13.1, -22.3]]
const links = offsets.map(([x, y]) => ({
  width: `${100 * Math.hypot(x, y) / 138}%`,
  rotate: `${Math.atan2(y, x) * 180 / Math.PI}deg`,
}))
</script>

<template>
  <div class="localization-eye-patch" role="img" :aria-label="neighbours ? 'Actual receptor samples with the selected facet linked to its six angular neighbours' : 'Actual receptor samples with one facet highlighted'">
    <img src="/assets/fly-view-s000015-false-colour.png" alt="" />
    <template v-if="neighbours">
      <i v-for="line in links" :key="line.rotate" class="patch-neighbour" :style="line"></i>
    </template>
    <i class="patch-centre"></i>
  </div>
</template>

<style scoped>
.localization-eye-patch {
  position: relative;
  width: var(--patch-width, 7.2rem);
  aspect-ratio: 138 / 94;
  isolation: isolate;
  overflow: hidden;
  border: 1px solid #584827;
  border-radius: .18rem;
  background: #090b0a;
}

.localization-eye-patch img {
  position: absolute;
  width: 1826.09%;
  max-width: none;
  left: -1109.42%;
  top: -548.40%;
}

.patch-centre, .patch-neighbour { position: absolute; top: 50%; left: 50%; }
.patch-centre, .patch-neighbour::after { width: 10%; aspect-ratio: 1; border: 1px solid #ffc44c; border-radius: 50%; }
.patch-centre { transform: translate(-50%, -50%); box-shadow: 0 0 0 1px #382806; }
.patch-neighbour { height: 1px; transform-origin: left center; background: #ffc44cb0; }
.patch-neighbour::after {
  position: absolute;
  top: 50%;
  right: 0;
  width: .42rem;
  transform: translate(50%, -50%);
  content: '';
}
</style>
