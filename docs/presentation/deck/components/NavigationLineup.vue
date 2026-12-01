<template>
  <main class="eye-encoding-slide navigation-lineup">
    <header class="eye-encoding-heading">
      <span class="section-kicker">05 · Act / live navigation</span>
      <h2>Five policies tested on <em>the same scenes</em></h2>
    </header>

    <section class="navigation-experiment">
      <div class="navigation-policies">
        <div class="modular-path" aria-label="Four perception sources each feed the same rule navigator">
          <div class="navigation-sources">
            <header>Perception</header>
            <div class="oracle-source"><strong>Oracle</strong><span>Simulator ground truth</span></div>
            <div class="cnn-source"><strong>Fly-eye CNN</strong><span>Honey and clearance from the CNN</span></div>
            <div class="connectome-source"><strong>MaleCNS vision</strong><span>Honey from MaleCNS, clearance from the CNN</span></div>
            <div class="blind-source"><strong>Blind · the floor</strong><span>No honey information, clearance from the CNN</span></div>
          </div>
          <div class="policy-join" aria-hidden="true"><i></i><i></i><i></i><i></i><span>→</span></div>
          <div class="navigator">
            <header>Control</header>
            <div>
              <strong>Same rule navigator</strong>
              <span>Avoid walls and drops first. When the path is clear, use the honey bearing or search.</span>
              <small>Commands: forward speed and turn rate</small>
            </div>
          </div>
        </div>

        <div class="direct-policy" aria-label="The end-to-end CNN and GRU predicts motor commands directly">
          <div><strong>End-to-end CNN + GRU</strong><span>Fly-eye frames, motion and touch</span></div>
          <b aria-hidden="true">→</b>
          <span>Predict motor commands directly</span>
        </div>
      </div>

      <figure class="tick-example">
        <figcaption><strong>One Minecraft tick</strong><small>Recorded Level 4 rollout</small></figcaption>
        <div class="tick-frame">
          <img src="/assets/act-tick-109.webp" alt="Level 4 camera view at tick 109, before the movement" />
          <span>Tick 109 · observe</span>
        </div>
        <div class="tick-command"><span aria-hidden="true">↓</span><span>Full forward · turn 8.4° left</span></div>
        <div class="tick-frame">
          <img src="/assets/act-tick-110.webp" alt="The next camera view at tick 110 after the fly moves and turns left" />
          <span>Tick 110 · observe again</span>
        </div>
      </figure>
    </section>

    <footer class="navigation-note"><b>Matched tests</b><span>Within each level, give all five policies the same scenes, starting poses, tick limit and reach criterion.</span></footer>
  </main>
</template>

<style scoped>
.navigation-lineup { grid-template-rows: auto auto auto; align-content: center; gap: 1.15rem; }
.navigation-experiment { display: grid; grid-template-columns: minmax(0, 1.69fr) minmax(0, 1fr); align-items: center; gap: 1.5rem; }
.navigation-policies { display: grid; gap: .9rem; }
.modular-path { display: grid; grid-template-columns: minmax(0, 1.1fr) 2.25rem minmax(0, .95fr); gap: .3rem; }
.navigation-sources, .navigator { display: grid; grid-template-rows: 1.2rem repeat(3, 1fr); gap: .35rem; }
.modular-path header { color: #aeafa6; font-size: .74rem; font-weight: 650; }
.navigation-sources > div { display: flex; flex-direction: column; justify-content: center; padding: .43rem .68rem; border-left: 2px solid var(--series); background: #161a16; }
.oracle-source { --series: #a9d9e9; }
.blind-source { --series: #9aa59c; }
.cnn-source { --series: #ffc44c; }
.connectome-source { --series: #d3b7ff; }
.navigation-sources strong { color: var(--series); font-size: 1rem; }
.navigation-sources span, .navigator span, .direct-policy span { color: #c0c2ba; font-size: .76rem; line-height: 1.38; }
.navigator > div { grid-row: 2 / -1; display: grid; align-content: center; gap: .45rem; padding: .72rem; border: 1px solid #55492d; border-radius: .24rem; background: #201c12; }
.navigator strong { color: #ffc44c; font-size: 1.02rem; }
.navigator small { padding-top: .35rem; border-top: 1px solid #55492d; color: #efc56a; font-size: .68rem; }

.policy-join { position: relative; margin-top: 1.55rem; color: #efc56a; }
.policy-join::before { position: absolute; left: 42%; top: 12.5%; bottom: 12.5%; border-left: 1px solid #837247; content: ''; }
.policy-join i { position: absolute; left: 0; width: 42%; border-top: 1px solid #837247; }
.policy-join i:nth-child(1) { top: 12.5%; }
.policy-join i:nth-child(2) { top: 37.5%; }
.policy-join i:nth-child(3) { top: 62.5%; }
.policy-join i:nth-child(4) { top: 87.5%; }
.policy-join span { position: absolute; left: 41%; top: 50%; transform: translateY(-53%); font-size: 1.35rem; }

.direct-policy { display: flex; align-items: center; gap: .65rem; padding: .6rem .68rem; border: 1px solid #3d4738; border-left: 2px solid #b7dbae; background: #151b15; }
.direct-policy div span { display: block; }
.direct-policy strong, .direct-policy b { color: #b7dbae; }
.direct-policy strong { font-size: .92rem; }
.direct-policy b { margin-left: auto; }

.tick-example { margin: 0; padding: .65rem .7rem .7rem; border: 1px solid #484a3f; border-radius: .3rem; background: #111411; }
.tick-example figcaption { display: flex; align-items: baseline; justify-content: space-between; gap: .4rem; margin-bottom: .45rem; }
.tick-example figcaption strong { font-size: .92rem; }
.tick-example figcaption small { color: #c0c2ba; font-size: .68rem; }
.tick-frame { position: relative; }
.tick-frame img { display: block; width: 100%; border-radius: .16rem; }
.tick-frame span { position: absolute; left: .38rem; top: .32rem; padding: .15rem .3rem; border-radius: .14rem; background: #101310e8; color: #f4f1e9; font-size: .69rem; }
.tick-command { display: flex; justify-content: center; align-items: center; gap: .4rem; padding: .27rem 0; color: #efc56a; font-size: .74rem; }
.navigation-note { display: flex; align-items: baseline; gap: .65rem; padding-top: .55rem; border-top: 1px solid #3d3f34; color: #c0c2ba; font-size: .81rem; }
.navigation-note b { color: var(--ink); }
</style>
