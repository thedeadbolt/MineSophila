<template>
  <main class="eye-encoding-slide connectome-visual-circuit">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / MaleCNS model</span>
      <h2>How does <em>MaleCNS</em> find the honey?</h2>
    </header>

    <section class="circuit-path" aria-label="Follow the receptor signals through the simulated optic lobe to two honey predictions">
      <article class="circuit-input">
        <h3>Drive the photoreceptors</h3>
        <LocalizationEyePatch />
        <div class="circuit-channels"><span>R1–6</span><span>R7</span><span>R8</span></div>
        <ConnectomeInputMap />
      </article>

      <span class="circuit-arrow" aria-hidden="true">→</span>

      <article class="circuit-simulation">
        <h3>Simulate the optic lobe</h3>
        <div class="circuit-anatomy-and-regions">
          <figure class="circuit-anatomy">
            <div>
              <img src="/assets/malecns-frontal.webp" alt="MaleCNS reconstruction with both optic lobes circled" />
              <i class="circuit-lobe is-left" aria-hidden="true"></i>
              <i class="circuit-lobe is-right" aria-hidden="true"></i>
            </div>
            <figcaption>Optic lobes · FlyEM et al.</figcaption>
          </figure>
          <dl class="optic-regions">
            <div><dt>Lamina</dt><dd>L1–L5</dd></div>
            <div><dt>Medulla</dt><dd>Selected relays and R7 partners</dd></div>
            <div><dt>Lobula and lobula plate</dt><dd>Selected column types</dd></div>
          </dl>
        </div>
        <p>Receptor activity propagates through directed connections from MaleCNS.</p>
      </article>

      <span class="circuit-arrow" aria-hidden="true">→</span>

      <article class="circuit-readout">
        <h3>Predict from the output</h3>
        <p>Take the activity of the <b>visual projection neurons</b>, where signals leave the optic lobe for the central brain.</p>
        <div class="circuit-predictions">
          <div><b>Is honey visible?</b><small>Visibility score</small></div>
          <div><b>Which way?</b><small>Target direction</small></div>
        </div>
      </article>
    </section>

    <aside class="circuit-decisions">
      <div><strong>Wiring fixed by the reconstruction</strong><small>Keep edges with ≥5 synapses. Include extra cell types supplying ≥0.5% of pooled projection-neuron input.</small></div>
      <div><strong>Parameters learned for honey detection</strong><small>Fit a shared gain per pair of cell types and a readout of the projection-neuron activity.</small></div>
    </aside>
  </main>
</template>

<style scoped>
.connectome-visual-circuit { grid-template-rows: auto auto auto; align-content: center; gap: 1.15rem; }
.circuit-path { display: grid; grid-template-columns: minmax(0, .97fr) 1.25rem minmax(0, 1.43fr) 1.25rem minmax(0, 1.02fr); gap: .65rem; }
.circuit-path article { display: flex; flex-direction: column; padding: .84rem .9rem; border: 1px solid #393b32; border-radius: .3rem; background: #111310; }
.circuit-path h3 { margin: 0; font-size: 1.05rem; font-weight: 700; }
.circuit-path p { margin: .55rem 0 0; color: #d0d2c8; font-size: .81rem; line-height: 1.38; }
.circuit-arrow { align-self: center; color: #d3b7ff; font-size: 1.38rem; text-align: center; }
.circuit-input .localization-eye-patch { --patch-width: 8.6rem; margin-top: .7rem; }
.circuit-channels { display: flex; gap: .35rem; margin-top: .5rem; font-size: .72rem; font-weight: 700; }
.circuit-channels span { padding: .15rem .35rem; border-radius: .17rem; background: #262118; color: #f5d575; }
.circuit-channels span:nth-child(2) { background: #261d32; color: #d3b7ff; }
.circuit-channels span:nth-child(3) { background: #16282b; color: #93e1ec; }
.circuit-anatomy-and-regions { display: grid; grid-template-columns: 5.5rem minmax(0, 1fr); align-items: center; gap: .65rem; margin-top: .68rem; }
.circuit-anatomy { margin: 0; }
.circuit-anatomy > div { position: relative; width: 5rem; margin: auto; }
.circuit-anatomy img { display: block; width: 100%; }
.circuit-lobe { position: absolute; top: 11%; width: 31%; height: 25%; border: 1.5px solid #ffc44c; border-radius: 50%; box-shadow: 0 0 0 1px #181209; }
.circuit-lobe.is-left { left: 2%; }
.circuit-lobe.is-right { right: 2%; }
.circuit-anatomy figcaption { margin-top: .25rem; color: #c0c2ba; font-size: .62rem; text-align: center; }
.optic-regions { display: grid; gap: .32rem; margin: 0; }
.optic-regions > div { padding: .26rem .42rem; background: #1d211a; }
.optic-regions dt { color: #f4f1e9; font-size: .78rem; font-weight: 650; }
.optic-regions dd { margin: .08rem 0 0; color: #c0c2ba; font-size: .71rem; line-height: 1.24; }
.circuit-path .circuit-readout { border-color: #4e405c; background: #19151e; }
.circuit-readout p b { color: #d3b7ff; }
.circuit-predictions { display: grid; gap: .35rem; margin-top: .68rem; }
.circuit-predictions > div { padding: .38rem .5rem; border-left: 2px solid #d3b7ff; background: #251e2e; }
.circuit-predictions b, .circuit-predictions small { display: block; }
.circuit-predictions b { font-size: .8rem; }
.circuit-predictions small { color: #c0c2ba; font-size: .71rem; }
.circuit-decisions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
.circuit-decisions > div { padding: .55rem .7rem; border-top: 1px solid #4b4255; background: #17141b; }
.circuit-decisions strong { display: block; color: #d3b7ff; font-size: .85rem; }
.circuit-decisions small { display: block; margin-top: .15rem; color: #d0d2c8; font-size: .73rem; line-height: 1.3; }
</style>
