<template>
  <main class="eye-encoding-slide vision-models">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / vision models</span>
      <h2>Three ways to <em>see the honey.</em></h2>
    </header>

    <section class="vision-rows" aria-label="Three perception models on the same Minecraft scene">
      <article>
        <img src="/assets/level4-premise-s000015-c00-f000.png" alt="The Minecraft panorama in RGB" />
        <div><h3>RGB CNN</h3><p>Baseline with the original colour image.</p></div>
        <div class="vision-operation"><b>RGB panorama → CNN</b><p>Match the fly-eye CNN’s architecture and raster size.</p></div>
      </article>
      <article>
        <img src="/assets/level4-receptor-raster.png" alt="The same frame rasterized from the R1–6, R7 and R8 receptor channels" />
        <div><h3>Fly-eye CNN</h3><p>Learned baseline for fly vision.</p></div>
        <div class="vision-operation"><b>Receptor raster → same CNN</b><p>Each grid cell takes its nearest sampled facet.</p></div>
      </article>
      <article>
        <img src="/assets/fly-view-s000015-false-colour.png" alt="The same frame on the two ommatidial lattices" />
        <div><h3>MaleCNS vision</h3><p>Perception through the fly’s measured wiring.</p></div>
        <div class="vision-operation"><b>Receptors → optic lobe → readout</b><p>Map samples onto biological columns and decode the projection neurons.</p></div>
      </article>
    </section>

    <aside class="vision-architecture">
      <strong>Shared CNN design</strong>
      <span>64 × 128 × 3 input</span><i aria-hidden="true">→</i>
      <span>4 convolutions · 3 × 3, stride 2<br><small>16 / 32 / 64 / 64 channels</small></span><i aria-hidden="true">→</i>
      <span>128 features<br><small>~326k parameters with all heads</small></span>
    </aside>
  </main>
</template>

<style scoped>
.vision-models { grid-template-rows: auto auto auto; align-content: center; gap: 1.25rem; }
.vision-rows { display: grid; gap: .58rem; }
.vision-rows article {
  --series: #a3d9f2;
  display: grid;
  grid-template-columns: 10.8rem minmax(0, .93fr) minmax(0, 1.2fr);
  align-items: center;
  gap: 1.1rem;
  padding: .62rem .92rem;
  border: 1px solid #3a3c32;
  border-left: 3px solid var(--series);
  border-radius: .25rem;
  background: #111310;
}
.vision-rows article:nth-child(2) { --series: #ffc44c; }
.vision-rows article:nth-child(3) { --series: #d3b7ff; }
.vision-rows img { display: block; width: 100%; height: 4.45rem; object-fit: contain; background: #090b0a; }
.vision-rows h3 { margin: 0; color: var(--series); font-size: 1.18rem; font-weight: 700; }
.vision-rows p { margin: .22rem 0 0; color: #c0c2ba; font-size: .83rem; line-height: 1.35; }
.vision-operation { padding-left: 1rem; border-left: 1px solid #363930; }
.vision-operation b { color: var(--ink); font-size: .9rem; }
.vision-architecture {
  display: flex; justify-content: space-between; align-items: center; gap: .6rem;
  padding: .65rem .85rem; border: 1px solid #4b3e26; border-radius: .25rem; background: #18160e;
  color: #e3e1d8; font-size: .81rem; line-height: 1.25;
}
.vision-architecture strong, .vision-architecture i { color: #ffc44c; font-style: normal; }
.vision-architecture small { color: #c0c2ba; }
</style>
