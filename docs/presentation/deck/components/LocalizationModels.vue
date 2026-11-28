<template>
  <main class="eye-encoding-slide localization-models">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / model outputs</span>
      <h2>From one frame to <em>two predictions.</em></h2>
    </header>

    <section class="model-flow" aria-label="Two models process the same frame and estimate honey visibility and direction">
      <figure class="model-input rgb-input">
        <img src="/assets/level4-premise-s000015-c00-f000.png" alt="The original RGB panorama" />
        <figcaption>RGB panorama <small>124 × 64 after downsampling</small></figcaption>
      </figure>
      <span class="model-arrow" aria-hidden="true">→</span>
      <article class="model-step rgb-step">
        <h3>RGB CNN</h3>
        <p>Apply convolutions to the image, then pool the feature maps.</p>
      </article>
      <span class="model-arrow" aria-hidden="true">→</span>

      <figure class="model-input fly-input">
        <img src="/assets/fly-view-s000015-false-colour.png" alt="False-colour view of the ommatidia for the same panorama" />
        <figcaption>Compound-eye view <small>Three receptor values per ommatidium</small></figcaption>
      </figure>
      <span class="model-arrow" aria-hidden="true">→</span>
      <article class="model-step fly-step">
        <h3>Fly-eye spatial model</h3>
        <p>Build a graph from the eye’s viewing angles. Combine neighbouring signals to predict honey coverage and weight the viewing rays.</p>
      </article>
      <span class="model-arrow" aria-hidden="true">→</span>

      <article class="model-output">
        <h3>Each model returns</h3>
        <dl>
          <div>
            <dt>Visibility score</dt>
            <dd><strong>[0, 1]</strong> <span>Continuous sigmoid score. Higher means more evidence of visible honey.</span></dd>
            <dd class="model-threshold">Score ≥ threshold → visible<br>Score &lt; threshold → not visible</dd>
          </div>
          <div>
            <dt>Direction</dt>
            <dd><strong aria-hidden="true">↗</strong> <span>Normalized 3D vector in camera coordinates</span></dd>
          </div>
        </dl>
      </article>
    </section>
    <footer class="model-caption">Minecraft supplies the frame. The camera stays fixed.</footer>
  </main>
</template>

<style scoped>
.localization-models { grid-template-rows: auto auto auto; align-content: center; gap: 1.45rem; }

.model-flow {
  display: grid;
  grid-template-columns: minmax(0, 1.1fr) 1.5rem minmax(0, 1.05fr) 1.5rem minmax(0, .95fr);
  grid-template-rows: repeat(2, 1fr);
  gap: .9rem .75rem;
  align-items: stretch;
}

.model-input {
  display: grid;
  align-content: start;
  margin: 0;
  overflow: hidden;
  border: 1px solid #393b32;
  border-radius: .3rem;
  background: #111310;
}

.model-input img { width: 100%; height: 7rem; object-fit: contain; background: #090b0a; }
.model-input figcaption { padding: .5rem .72rem; color: var(--ink); font-size: .94rem; font-weight: 640; }
.model-input small { display: block; margin-top: .12rem; color: #c0c2ba; font-size: .75rem; font-weight: 400; }
.fly-input { grid-column: 1; grid-row: 2; }
.model-arrow { align-self: center; color: #9b9e92; font-size: 1.4rem; text-align: center; }

.model-step, .model-output {
  display: grid;
  align-content: center;
  padding: .85rem 1rem;
  border: 1px solid #393b32;
  border-radius: .3rem;
  background: #111310;
}

.model-step h3, .model-output h3 { margin: 0; font-size: 1.06rem; font-weight: 700; }
.rgb-step h3 { color: #9ed4ec; }
.fly-step h3 { color: #ffc44c; }
.model-step p { margin: .42rem 0 0; color: #deddd5; font-size: .94rem; line-height: 1.42; }

.model-output { grid-area: 1 / 5 / 3 / 6; padding: 1rem 1.15rem; border-color: #5b4826; background: #19160e; }
.model-output dl { margin: .72rem 0 0; }
.model-output dl > div { padding: .75rem 0; border-top: 1px solid #443922; }
.model-output dt { color: var(--ink); font-size: .93rem; font-weight: 650; }
.model-output dd { display: flex; align-items: center; gap: .65rem; margin: .25rem 0 0; }
.model-output dd strong { flex: 0 0 3.15rem; color: #ffc44c; font-size: 1.4rem; white-space: nowrap; }
.model-output dd span { color: #deddd5; font-size: .82rem; line-height: 1.3; }
.model-output .model-threshold { display: block; margin-top: .55rem; color: #efc56a; font-size: .77rem; line-height: 1.45; }

.model-caption { color: #c0c2ba; font-size: .89rem; }
</style>
