<template>
  <main class="eye-encoding-slide connectome-visual-circuit">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / MaleCNS vision</span>
      <h2>Can the fly’s <em>wiring</em> carry the signal?</h2>
    </header>

    <section class="circuit-path" aria-label="Highlight the optic lobes in the MaleCNS reconstruction and trace the modeled visual circuit to its readout">
      <figure class="circuit-anatomy">
        <div>
          <img src="/assets/malecns-frontal.webp" alt="MaleCNS reconstruction with the optic lobes highlighted on both sides" />
          <i class="circuit-lobe is-left" aria-hidden="true"></i>
          <i class="circuit-lobe is-right" aria-hidden="true"></i>
        </div>
        <figcaption><strong>Optic lobes</strong><small>MaleCNS reconstruction · FlyEM et al.</small></figcaption>
      </figure>
      <span class="circuit-arrow" aria-hidden="true">→</span>
      <article>
        <h3>Selected visual circuit</h3>
        <ul class="optic-regions">
          <li>Photoreceptors <strong>Mapped inputs</strong></li>
          <li>Lamina <strong>L1–L5</strong></li>
          <li>Medulla <strong>Selected relays</strong></li>
          <li>Lobula and lobula plate <strong>Selected column types</strong></li>
          <li>R7 pathway <strong>Selected multicolumn cells</strong></li>
        </ul>
        <p>Keep measured edges with at least five synapses. Fit a shared gain per pair of cell types.</p>
      </article>
      <span class="circuit-arrow" aria-hidden="true">→</span>
      <article class="circuit-readout">
        <h3>Read out the signal</h3>
        <strong>Visual projection neurons</strong>
        <p>Decode honey visibility and direction where the optic lobe sends visual information onward to the central brain.</p>
      </article>
    </section>

    <aside class="circuit-selection">
      <ConnectomeInputMap />
      <div>
        <strong>Which extra cells did we include?</strong>
        <p>Add cell types that supply at least <b>0.5%</b> of pooled VPN input to restore major inputs and bound simulation size.</p>
      </div>
    </aside>
  </main>
</template>

<style scoped>
.connectome-visual-circuit { grid-template-rows: auto auto auto; align-content: center; gap: 1.35rem; }

.circuit-path {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 1.4rem minmax(0, 1.1fr) 1.4rem minmax(0, 1fr);
  gap: .65rem;
}

.circuit-path article, .circuit-anatomy {
  display: flex;
  flex-direction: column;
  padding: 1rem;
  border: 1px solid #393b32;
  border-radius: .3rem;
  background: #111310;
}

.circuit-path h3 { margin: 0; font-size: 1.12rem; font-weight: 700; }
.circuit-anatomy { align-items: center; margin: 0; }
.circuit-anatomy > div { position: relative; width: 7.6rem; }
.circuit-anatomy img { display: block; width: 100%; }
.circuit-lobe { position: absolute; top: 11%; width: 31%; height: 25%; border: 2px solid #ffc44c; border-radius: 50%; box-shadow: 0 0 0 1px #181209; }
.circuit-lobe.is-left { left: 2%; }
.circuit-lobe.is-right { right: 2%; }
.circuit-anatomy figcaption { margin-top: .45rem; text-align: center; }
.circuit-anatomy figcaption strong { display: block; color: #ffc44c; font-size: .9rem; }
.circuit-anatomy figcaption small { display: block; color: #c0c2ba; font-size: .65rem; }
.circuit-path p, .circuit-selection p { margin: .6rem 0 0; color: #d0d2c8; font-size: .87rem; line-height: 1.4; }
.circuit-arrow { align-self: center; color: #b9b8ac; font-size: 1.4rem; text-align: center; }

.optic-regions { display: grid; gap: .28rem; margin: .7rem 0 0; padding: 0; list-style: none; }
.optic-regions li { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; column-gap: .5rem; padding: .25rem .4rem; font-size: .74rem; background: #1d211a; }
.optic-regions strong { color: #cbd5bd; font-size: .7rem; }
.circuit-path .circuit-readout { border-color: #5b4826; background: #19160e; }
.circuit-readout > strong { margin-top: .8rem; color: #ffc44c; font-size: 1.35rem; line-height: 1.2; }

.circuit-selection { display: grid; grid-template-columns: 1.12fr 1fr; align-items: center; gap: 1rem; padding: .7rem .9rem; border: 1px solid #483b22; border-radius: .3rem; background: #19160e; }
.circuit-selection > div { padding-left: .9rem; border-left: 1px solid #483b22; }
.circuit-selection > div strong { color: #efc56a; font-size: .86rem; }
.circuit-selection > div p { margin-top: .2rem; font-size: .72rem; }
</style>
