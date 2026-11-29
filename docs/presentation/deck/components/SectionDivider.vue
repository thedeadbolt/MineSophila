<script setup lang="ts">
const props = defineProps<{
  section: 'biology' | 'world' | 'see' | 'process' | 'act' | 'inspect' | 'learned' | 'annex'
}>()

const sections = [
  ['biology', '01', 'Foundation'],
  ['world', '02', 'Build the world'],
  ['see', '03', 'Encode the view'],
  ['process', '04', 'Transform the signal'],
  ['act', '05', 'Close the loop'],
  ['inspect', '06', 'Open the black box'],
  ['learned', '07', 'What we learned'],
  ['annex', '08', 'Architecture reference'],
] as const

const current = sections.find(([id]) => id === props.section)!
</script>

<template>
  <main class="section-divider" :class="`is-${section}`">
    <div class="divider-grid" aria-hidden="true"></div>
    <div class="divider-motif" aria-hidden="true">
      <i v-for="n in 12" :key="n"></i>
    </div>
    <section class="divider-copy">
      <span>{{ current[1] }} · {{ current[2] }}</span>
      <h2>{{ current[0] }}</h2>
    </section>
    <div class="divider-route">
      <ProjectPath :active="section" />
    </div>
    <span v-if="section === 'biology'" class="foundation-note">PRIOR RESEARCH · THE CONSTRAINTS WE STARTED FROM</span>
    <span v-else class="project-note">PROJECT PATH</span>
    <b class="divider-index" aria-hidden="true">{{ current[1] }}</b>
  </main>
</template>

<style scoped>
.section-divider {
  position: relative;
  width: 100%;
  height: 100%;
  overflow: hidden;
  color: #f3f0e8;
  background:
    radial-gradient(circle at 64% 48%, rgba(224,161,0,.095), transparent 25%),
    #090b0a;
}

.divider-grid {
  position: absolute;
  inset: 0;
  opacity: .32;
  background-image: radial-gradient(rgba(255,255,255,.14) .45px, transparent .55px);
  background-size: 8px 8px;
  mask-image: linear-gradient(90deg, transparent 5%, black 38%, black 72%, transparent 96%);
}

.divider-copy {
  position: absolute;
  z-index: 2;
  top: 12.4rem;
  left: 8.2rem;
}

.divider-copy span {
  display: flex;
  align-items: center;
  gap: .65rem;
  color: #969a94;
  font-size: .5rem;
  font-weight: 750;
  letter-spacing: .2em;
  text-transform: uppercase;
}

.divider-copy span::before {
  content: '';
  width: 1.8rem;
  height: 1px;
  background: #e0a100;
}

.divider-copy h2 {
  margin: .7rem 0 0;
  color: #f4f1e9;
  font-size: 5.6rem;
  font-weight: 780;
  letter-spacing: -.075em;
  line-height: .86;
  text-transform: capitalize;
}

.divider-index {
  position: absolute;
  right: 6rem;
  top: 5rem;
  color: transparent;
  font-size: 19rem;
  font-weight: 800;
  letter-spacing: -.12em;
  line-height: 1;
  -webkit-text-stroke: 1px rgba(255,255,255,.045);
}

.divider-route {
  position: absolute;
  z-index: 2;
  right: 8rem;
  bottom: 4.15rem;
  left: 8rem;
}

.foundation-note,
.project-note {
  position: absolute;
  bottom: 6.15rem;
  left: 8rem;
  color: rgba(224,161,0,.58);
  font-size: .34rem;
  font-weight: 750;
  letter-spacing: .18em;
}

.divider-motif {
  position: absolute;
  z-index: 1;
  top: 10rem;
  right: 9rem;
  width: 16rem;
  height: 10rem;
}

.divider-motif i {
  position: absolute;
  width: 2.35rem;
  height: 2.35rem;
  border: 1px solid rgba(224,161,0,.24);
  border-radius: 50%;
}

.divider-motif i:nth-child(1) { left: 1rem; top: 3rem; }
.divider-motif i:nth-child(2) { left: 3.5rem; top: 1.1rem; }
.divider-motif i:nth-child(3) { left: 6.4rem; top: 4.9rem; }
.divider-motif i:nth-child(4) { left: 10.2rem; top: 2rem; }
.divider-motif i:nth-child(n+5) { display: none; }

.is-world .divider-motif i,
.is-see .divider-motif i {
  display: block;
  border-radius: 0;
  transform: rotate(30deg);
  clip-path: polygon(25% 0,75% 0,100% 50%,75% 100%,25% 100%,0 50%);
}
.is-world .divider-motif i:nth-child(5) { left: 6rem; top: 0; }
.is-world .divider-motif i:nth-child(6) { left: 8.5rem; top: 1.45rem; }
.is-world .divider-motif i:nth-child(n+7),
.is-see .divider-motif i:nth-child(n+7) { display: none; }
.is-see .divider-motif i { width: 1.5rem; height: 1.5rem; border-color: rgba(224,161,0,.3); }
.is-see .divider-motif i:nth-child(5) { left: 12rem; top: 5rem; }
.is-see .divider-motif i:nth-child(6) { left: 8.2rem; top: 7.2rem; }
.is-process .divider-motif i,
.is-act .divider-motif i,
.is-inspect .divider-motif i,
.is-learned .divider-motif i,
.is-annex .divider-motif i { box-shadow: 0 0 1rem rgba(224,161,0,.08); }
.is-process .divider-motif::before,
.is-act .divider-motif::before,
.is-inspect .divider-motif::before,
.is-learned .divider-motif::before,
.is-annex .divider-motif::before {
  content: '';
  position: absolute;
  inset: 1rem;
  border: 1px solid rgba(224,161,0,.16);
  transform: rotate(-9deg);
}
</style>
