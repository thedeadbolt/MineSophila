<script setup lang="ts">
// Algorithm deck copy of ConnectomeVisionModel.vue: names the recurrent update, fixed sparse weights, weight sharing and BPTT. The original stays in the presentation deck.
import { ref } from 'vue'
import BrainAnatomy from './BrainAnatomy.vue'
import ConnectomeOverview from './ConnectomeOverview.vue'

defineProps<{ training: boolean }>()

const showAtlas = ref(false)
const frames = ['Frame 1', 'Frame 2', 'Frame 3']

function toggleAtlas(event: MouseEvent) {
  showAtlas.value = !showAtlas.value
  if (event.detail > 0) (event.currentTarget as HTMLButtonElement).blur()
}
</script>

<template>
  <ConnectomeOverview v-if="showAtlas" />
  <main v-else class="eye-encoding-slide connectome-model">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Learn / recurrent neural network</span>
      <h2>The connectome as <em>a recurrent neural network</em></h2>
    </header>

    <section class="model-path" aria-label="Receptor samples drive the graph, and visual projection cells supply the outputs">
      <figure class="eye-input">
        <figcaption>
          <strong>One facet feeds one optic-lobe column</strong>
          <span>863 facets per eye, three signals per facet</span>
        </figcaption>
        <img src="/assets/fly-view-s000015-false-colour.png" alt="Receptor responses across the fly’s two eyes" />
        <p>A column is a group of cells that processes input from one viewing direction.</p>
        <p><b>Receptor template:</b> a simulated receptor we add where the scan is missing one, with typical connections measured from the same receptor type.</p>
      </figure>

      <span class="path-arrow" aria-hidden="true">→</span>

      <figure class="visual-brain">
        <figcaption>
          <strong>Cell activity changes over time</strong>
          <span>83,284 cells · 1.18M directed connections</span>
          <span>46,881 trainable parameters</span>
        </figcaption>
        <BrainAnatomy :active="['vision']" />
        <p><b>v<sub>t+1</sub> = v<sub>t</sub> + (W r<sub>t</sub> + b − v<sub>t</sub>) / τ</b> with a smooth release r = ½ tanh(2v): a leaky RNN cell, 4 updates per frame.</p>
      </figure>

      <span class="path-arrow" aria-hidden="true">→</span>

      <section class="vision-readout">
        <strong>Turn cell signals into predictions</strong>
        <p>Visual projection neurons carry signals out of the optic lobe. For each prediction, the <b>readout</b> adds those signals using learned weights.</p>
        <div class="model-outputs"><span>Honey visibility</span><span>3D direction</span></div>
      </section>
    </section>

    <section class="training-choices" aria-label="What stays fixed and what training can change">
      <div>
        <strong>Fixed sparse weights W from MaleCNS</strong>
        <p>W<sub>ij</sub> = g × sign × synaptic weight. Which cells connect, and whether each connection excites or inhibits, never changes. Only the gains g train.</p>
      </div>
      <div>
        <strong>Weight sharing by cell-type pair, like a convolution</strong>
        <p>One gain scales every L2 → Tm1 connection in every column, as a filter shares weights across positions. Trained by truncated backpropagation through time (128 steps) with AdamW and gradient clipping.</p>
      </div>
    </section>

    <section class="clip-sequence" aria-label="State carries forward between frames and training sends gradients backward">
      <div class="clip-track">
        <template v-for="(frame, index) in frames" :key="frame">
          <span v-if="index" class="state-arrow" aria-label="Carry cell activity forward">→</span>
          <div class="clip-frame"><strong>{{ frame }}</strong><span>4 updates</span></div>
        </template>
      </div>
      <div class="gradient-track" :class="{ 'training-active': training }" aria-hidden="true"></div>
      <div class="clip-annotation">
        <p><b>Single image</b> Start from zero activity and run four updates on that image.</p>
        <p><b>Video</b> Run four updates per frame. Each frame starts from the activity left by the previous frame.</p>
      </div>
      <p class="training-caption" :class="{ 'training-active': training }">During training, send gradients backward through windows of up to 128 frames.</p>
    </section>
  </main>
  <button class="atlas-toggle" type="button" :aria-pressed="showAtlas" @click.stop="toggleAtlas">
    {{ showAtlas ? 'Back to the visual model' : 'All selected circuits' }}
  </button>
</template>

<style scoped>
.connectome-model {
  --violet: #d3b7ff;
  --green: #9ccfbe;
  grid-template-rows: auto minmax(0, 1fr) auto auto;
  gap: .85rem;
  padding: 2.6rem 4.4rem 2rem;
}
.connectome-model .eye-encoding-heading em { color: var(--violet); }
.model-path {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 1.6rem minmax(0, 1.35fr) 1.6rem minmax(0, .85fr);
  gap: .65rem;
  align-items: center;
}
.model-path figure { margin: 0; }
.model-path strong, .training-choices strong, .clip-frame strong {
  display: block;
  color: var(--ink);
  font-size: 1rem;
  line-height: 1.2;
}
.model-path figcaption span, .model-path p, .training-choices p, .clip-annotation p {
  color: #bec8b6;
  font-size: .75rem;
  line-height: 1.35;
}
.model-path figcaption span { display: block; margin-top: .3rem; }
.model-path p { margin: .45rem 0 0; }
.eye-input img { display: block; width: 100%; margin-top: .7rem; }
.visual-brain :deep(.anatomy-stack) { aspect-ratio: 2.35; margin: .15rem 0; }
.visual-brain figcaption strong, .vision-readout strong { color: var(--violet); }
.path-arrow { color: var(--violet); font-size: 1.4rem; text-align: center; }
.vision-readout { padding: .65rem 0 .65rem .9rem; border-left: 2px solid #72598c; }
.model-outputs { display: grid; gap: .35rem; margin-top: .6rem; }
.model-outputs span { color: var(--violet); font-size: .78rem; font-weight: 650; }

.training-choices {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
  gap: 1rem;
  padding: .6rem .8rem;
  border-block: 1px solid #41394a;
  background: #16131b;
}
.training-choices strong { color: var(--violet); font-size: .85rem; margin-bottom: .25rem; }
.training-choices p { margin: 0; }

.clip-sequence {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, .85fr);
  grid-template-rows: auto .6rem auto;
  column-gap: 1.4rem;
  align-items: center;
  padding-bottom: 1rem;
}
.clip-track {
  display: grid;
  grid-template-columns: 1fr 2rem 1fr 2rem 1fr;
  align-items: center;
}
.clip-frame {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: .45rem;
  padding: .45rem .62rem;
  border: 1px solid #3b5b53;
  background: #14201c;
}
.clip-frame strong { color: var(--green); font-size: .79rem; }
.clip-frame span { color: #b1c6be; font-size: .68rem; }
.state-arrow { color: var(--green); text-align: center; }
.clip-annotation { grid-column: 2; grid-row: 1 / span 2; }
.clip-annotation p { margin: 0; }
.clip-annotation p + p { margin-top: .3rem; }
.clip-annotation b { color: var(--green); margin-right: .3rem; }
.training-caption {
  grid-column: 1 / -1;
  grid-row: 3;
  margin: .25rem 0 0;
  color: var(--violet);
  font-size: .72rem;
  line-height: 1.35;
  visibility: hidden;
}
.training-caption.training-active { visibility: visible; }
.gradient-track {
  grid-column: 1;
  grid-row: 2;
  position: relative;
  margin-left: .2rem;
  border-top: 1px solid var(--violet);
  color: var(--violet);
  opacity: 0;
  transition: opacity .2s ease;
}
.gradient-track.training-active { opacity: 1; }
.gradient-track::before {
  position: absolute;
  content: '';
  left: 0;
  top: -.22rem;
  width: .38rem;
  height: .38rem;
  border-left: 1px solid currentColor;
  border-bottom: 1px solid currentColor;
  transform: rotate(45deg);
}
.atlas-toggle {
  position: absolute;
  bottom: 1.12rem;
  right: 2rem;
  z-index: 2;
  padding: .2rem .45rem;
  border: 1px solid #625573;
  border-radius: .16rem;
  background: #141018;
  color: #d3b7ff;
  font-size: .68rem;
}
.atlas-toggle:hover, .atlas-toggle:focus-visible { border-color: #d3b7ff; }
</style>
