<script setup lang="ts">
// Algorithm deck copy of ConnectomeLearningLimits.vue: frames parameter counts as capacity and the bias–variance trade-off. The original stays in the presentation deck.
const filterPositions = Array.from({ length: 9 }, (_, index) => index)
const exampleConnections = [1, 3, 2]
</script>

<template>
  <main class="eye-encoding-slide learning-limits">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Learn / model capacity</span>
      <h2>Model capacity: <em>bias versus variance</em></h2>
      <p>Same fly-eye samples. The CNN has about 7× the parameters: lower bias, more variance. MaleCNS is held by its wiring: few parameters, higher bias.</p>
    </header>

    <section class="learning-models" aria-label="Compare trainable filters and shared connection gains">
      <article class="learning-model cnn-limit">
        <div class="model-heading">
          <h3>Fly-eye CNN</h3>
          <div class="parameter-total"><b>325,751</b><small>trainable parameters</small></div>
        </div>
        <p class="parameter-split">322,784 in feature extraction · 2,967 in the output heads</p>
        <h4>Weights within a filter can move in opposite directions</h4>
        <div class="diagram">
          <div class="weight-example" role="img" aria-label="Example of a filter coefficient increasing while another decreases">
            <div class="kernel"><span v-for="position in filterPositions" :key="position"></span></div>
            <span class="example-arrow" aria-hidden="true">→</span>
            <div class="kernel">
              <span v-for="position in filterPositions" :key="position" :class="{ increase: position === 1, decrease: position === 7 }">{{ position === 1 ? '↑' : position === 7 ? '↓' : '' }}</span>
            </div>
          </div>
          <p>That lets training change which contrasts or shapes a filter responds to. The filter still shares its weights across image locations.</p>
        </div>
        <div class="output-choice">
          <p><strong>What reaches the predictor</strong> All final feature maps, with weights that can differ by location.</p>
          <p><strong>How training uses time</strong> Each labelled frame trains the layers that processed that frame.</p>
        </div>
      </article>

      <article class="learning-model brain-limit">
        <div class="model-heading">
          <h3>MaleCNS vision</h3>
          <div class="parameter-total"><b>46,881</b><small>trainable parameters</small></div>
        </div>
        <p class="parameter-split">10,073 inside the circuit · 36,808 in the readout</p>
        <h4>Our benchmark uses one gain per cell-type pair</h4>
        <div class="diagram">
          <div class="weight-example" role="img" aria-label="Example of three L2 to Tm1 connections strengthening by the same factor">
            <div class="repeated-edges">
              <div v-for="width in exampleConnections" :key="width" class="edge">
                <span>L2</span><i :style="{ '--edge-width': width + 'px' }"></i><span>Tm1</span>
              </div>
            </div>
            <span class="example-arrow" aria-hidden="true">→</span>
            <div class="repeated-edges">
              <div v-for="width in exampleConnections" :key="width" class="edge">
                <span>L2</span><i :style="{ '--edge-width': width * 2 + 'px' }"></i><span>Tm1</span>
              </div>
            </div>
          </div>
          <p>Doubling the shared L2 → Tm1 gain doubles the strength of all those connections. We can also configure one gain per connection or one for the whole network.</p>
        </div>
        <div class="output-choice">
          <p><strong>What reaches the predictor</strong> A weighted sum of signals from visual projection cells only.</p>
          <p><strong>How training uses time</strong> Training traces each error through four updates per frame and back into earlier frames.</p>
        </div>
      </article>
    </section>

    <footer class="learning-result">
      <div><strong>Level 1 · held-out balanced accuracy</strong><span><b>99.3%</b> fly-eye CNN <b>72.9%</b> MaleCNS <b class="per-edge">76.9%</b> per synapse</span></div>
      <p><strong>We tested the gain sharing.</strong> One gain per synapse (about 1.2 million parameters, 26×) gained 4 points offline and reached the honey in the same 38 of 60 live episodes. Sharing gains is not the main limit.</p>
    </footer>
  </main>
</template>

<style scoped>
.learning-result .per-edge { color: #b99ee8; }
.learning-result p strong { color: #e6ecdf; }
.learning-limits {
  --cnn-colour: #ffc44c;
  --brain-colour: #d3b7ff;
  grid-template-rows: auto 1fr auto;
  gap: 1.35rem;
  padding: 2.7rem 4.4rem 2.3rem;
}

.learning-limits .eye-encoding-heading p {
  margin: .55rem 0 0;
  color: #bec8b6;
  font-size: .9rem;
}

.learning-models { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.65rem; }

.learning-model {
  display: grid;
  grid-template-rows: auto auto auto 1fr auto;
  padding: 1rem 1.15rem;
  border-top: 2px solid var(--series);
  background: #151911;
}
.cnn-limit { --series: var(--cnn-colour); }
.brain-limit { --series: var(--brain-colour); background: #19151e; }

.learning-model h3, .learning-model h4 { margin: 0; line-height: 1.2; }
.model-heading { display: flex; justify-content: space-between; align-items: baseline; gap: .45rem; }
.learning-model h3 { color: var(--series); font-size: 1.35rem; }
.learning-model h4 { margin-top: .85rem; color: var(--ink); font-size: 1.05rem; }
.parameter-split { margin: .25rem 0 0; color: #c8cdbc; font-size: .74rem; line-height: 1.3; }
.parameter-total { display: flex; align-items: baseline; gap: .35rem; }
.parameter-total b { color: var(--series); font-size: 1.16rem; font-variant-numeric: tabular-nums; }
.parameter-total small { color: #c8cdbc; font-size: .72rem; }

.diagram { display: grid; gap: .58rem; align-content: center; padding-block: .65rem; }
.diagram p { margin: 0; color: #d5d7cc; font-size: .81rem; line-height: 1.4; }
.weight-example { display: flex; align-items: center; justify-content: center; gap: 1rem; }
.example-arrow { color: var(--series); font-size: 1.3rem; }

.kernel {
  display: grid;
  width: 4.55rem;
  aspect-ratio: 1;
  grid-template-columns: repeat(3, 1fr);
  grid-template-rows: repeat(3, 1fr);
  gap: .19rem;
}
.kernel span {
  display: grid;
  place-items: center;
  border: 1px solid #97783e;
  background: #252317;
  color: var(--series);
  font: .82rem ui-monospace, monospace;
}
.kernel .increase { background: #5b4721; color: #ffdb8b; }
.kernel .decrease { background: #35362d; color: #b9cfe0; }

.repeated-edges { display: grid; width: 7rem; gap: .3rem; color: var(--series); }
.edge { display: grid; grid-template-columns: 1.45rem 1fr 1.65rem; align-items: center; gap: .35rem; }
.edge span { text-align: center; font: .73rem ui-monospace, monospace; border: 1px solid #65537a; padding-block: .16rem; }
.edge i { position: relative; height: var(--edge-width); background: #9d83b7; }
.edge i::after {
  position: absolute;
  right: 0;
  top: 50%;
  transform: translateY(-50%);
  content: '';
  border-left: .35rem solid #9d83b7;
  border-top: .22rem solid transparent;
  border-bottom: .22rem solid transparent;
}
.output-choice { display: grid; gap: .32rem; padding-top: .6rem; border-top: 1px solid #4a4547; }
.output-choice p { margin: 0; color: #d5d7cc; font-size: .76rem; line-height: 1.35; }
.output-choice strong { margin-right: .32rem; color: var(--series); }

.learning-result {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.08fr);
  gap: 1.3rem;
  align-items: center;
  padding-top: .65rem;
  border-top: 1px solid #43483e;
}
.learning-result strong, .learning-result span { display: block; color: #c8cdbc; font-size: .8rem; }
.learning-result span { margin-top: .2rem; }
.learning-result span b { color: var(--cnn-colour); font-size: 1.25rem; }
.learning-result span b + b { color: var(--brain-colour); margin-left: .7rem; }
.learning-result p { margin: 0; color: #c8cdbc; font-size: .8rem; line-height: 1.38; }
</style>
