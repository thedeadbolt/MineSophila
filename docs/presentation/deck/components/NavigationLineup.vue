<template>
  <main class="eye-encoding-slide navigation-lineup">
    <header class="eye-encoding-heading">
      <span class="section-kicker">05 · Act / live navigation</span>
      <h2>Can it <em>reach the honey?</em></h2>
    </header>

    <section class="navigation-comparison" aria-label="Three sources of perception feed one shared navigator">
      <div class="navigation-sources">
        <div><strong>Fly-eye CNN</strong><span>Learned perception</span></div>
        <div><strong>MaleCNS vision</strong><span>Connectome honey readout</span></div>
        <div><strong>Oracle</strong><span>Simulator ground truth</span></div>
      </div>
      <span class="navigation-arrow" aria-hidden="true">→</span>
      <div class="navigator">
        <strong>Same rule navigator</strong>
        <span>Avoid walls and drops<br>Approach, remember, or explore</span>
      </div>
      <span class="navigation-arrow" aria-hidden="true">→</span>
      <div class="navigation-actions"><strong>Move the fly</strong><span>Apply the command and capture the next frame.</span></div>
    </section>

    <div class="direct-policy"><strong>End-to-end CNN + GRU</strong><span>Fly-eye frames + motion/touch context</span><b aria-hidden="true">→</b><span>Predict actions directly</span></div>
    <footer class="navigation-note"><b>Levels 1–4</b> · same scenes, starting poses, tick budget, and reach criterion for all four policies</footer>
  </main>
</template>

<style scoped>
.navigation-lineup { grid-template-rows: auto auto auto auto; align-content: center; gap: 1.1rem; }
.navigation-comparison { display: grid; grid-template-columns: minmax(0, 1.2fr) 1.4rem minmax(0, 1fr) 1.4rem minmax(0, .9fr); align-items: stretch; gap: .62rem; }
.navigation-sources { display: grid; gap: .42rem; }
.navigation-sources > div, .navigator, .navigation-actions, .direct-policy { padding: .73rem .9rem; border: 1px solid #3d4035; border-radius: .25rem; background: #121511; }
.navigation-sources > div { display: flex; justify-content: space-between; align-items: baseline; gap: .35rem; }
.navigation-sources > div:nth-child(1) strong { color: #ffc44c; }
.navigation-sources > div:nth-child(2) strong { color: #d3b7ff; }
.navigation-sources > div:nth-child(3) strong { color: #a9d9e9; }
.navigation-sources span, .navigator span, .navigation-actions span, .direct-policy span { color: #c0c2ba; font-size: .82rem; line-height: 1.4; }
.navigator, .navigation-actions { display: grid; align-content: center; gap: .5rem; }
.navigator { background: #1e1b12; border-color: #53452b; }
.navigator strong { color: #ffc44c; }
.navigation-arrow { align-self: center; color: #efc56a; font-size: 1.45rem; text-align: center; }
.direct-policy { display: flex; align-items: baseline; gap: .9rem; }
.direct-policy strong { color: #b7dbae; }
.direct-policy b { color: #b7dbae; }
.navigation-note { color: #c0c2ba; font-size: .86rem; }
.navigation-note b { color: var(--ink); }
</style>
