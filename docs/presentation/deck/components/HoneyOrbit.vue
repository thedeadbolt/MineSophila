<script setup>
const flies = ['a', 'b', 'c']
</script>

<template>
  <div class="honey-orbit" aria-label="Honey symbol with three orbiting flies">
    <div class="orbit-line orbit-line-outer"></div>
    <div class="orbit-line orbit-line-inner"></div>
    <div class="orbit-line orbit-line-middle"></div>
    <div v-for="fly in flies" :key="fly" :class="`fly-orbit fly-orbit-${fly}`">
      <svg :class="`fly fly-${fly}`" viewBox="0 0 42 34" aria-hidden="true">
        <path class="fly-leg" d="m17 19-9 8m12-6-3 11m8-12 8 8m-10-10 11-2" />
        <path class="fly-wing fly-wing-left" d="M19 16C10 16 4 11 6 6c2-4 10-1 15 8Z" />
        <path class="fly-wing fly-wing-right" d="M22 15c7-7 15-9 17-5 2 5-6 9-15 9Z" />
        <ellipse class="fly-abdomen" cx="22" cy="22" rx="5.3" ry="9" transform="rotate(-8 22 22)" />
        <ellipse class="fly-thorax" cx="20.5" cy="15.5" rx="5.7" ry="5.2" />
        <circle class="fly-head" cx="19.5" cy="9.5" r="4.2" />
        <path class="fly-eye" d="M16.4 8.1a2.6 2.6 0 0 1 2.1-2.3l.1 4.8a2.7 2.7 0 0 1-2.2-2.5Zm6.2-.3a2.7 2.7 0 0 0-2-2.1l-.1 4.8a2.6 2.6 0 0 0 2.1-2.7Z" />
        <path class="fly-antenna" d="m18 6-3-4m7 4 2-4" />
      </svg>
    </div>
    <svg class="honey-mark" viewBox="0 0 160 160" role="img" aria-label="Simple honey symbol">
      <path class="hex" d="M80 11 140 45.5v69L80 149l-60-34.5v-69Z" />
      <path class="drop" d="M80 48c0 0-27 34-27 53a27 27 0 0 0 54 0c0-19-27-53-27-53Z" />
      <circle class="drop-cut" cx="71" cy="92" r="5" />
    </svg>
  </div>
</template>

<style scoped>
.honey-orbit { position: relative; width: 20rem; height: 16rem; margin: .35rem auto .25rem; }
.honey-mark { position: absolute; top: 50%; left: 50%; width: 7.5rem; height: 7.5rem; transform: translate(-50%, -50%); overflow: visible; animation: breathe 4.8s ease-in-out infinite; }
.hex { fill: #e0a100; }
.drop { fill: #11120f; }
.drop-cut { fill: #e0a100; opacity: .72; }
.orbit-line { position: absolute; top: 50%; left: 50%; border: 1px solid rgba(224, 161, 0, .16); border-radius: 50%; transform: translate(-50%, -50%) rotate(-14deg); }
.orbit-line-outer { width: 19rem; height: 11.6rem; }
.orbit-line-inner { width: 14.7rem; height: 8.9rem; transform: translate(-50%, -50%) rotate(22deg); opacity: .52; }
.orbit-line-middle { width: 17rem; height: 10.1rem; transform: translate(-50%, -50%) rotate(5deg); opacity: .68; }
.fly-orbit { position: absolute; top: calc(50% - 1.05rem); left: calc(50% - 1.05rem); width: 2.1rem; height: 2.1rem; animation: orbit 12s linear infinite; }
.fly-orbit-a { --radius: 7.9rem; animation-delay: -2.2s; }
.fly-orbit-b { --radius: 6.1rem; animation-duration: 10.5s; animation-delay: -7.1s; animation-direction: reverse; }
.fly-orbit-c { --radius: 8.15rem; animation-duration: 16s; animation-delay: -12.4s; }
.fly { width: 2.1rem; height: 1.7rem; overflow: visible; filter: drop-shadow(0 2px 3px rgba(0,0,0,.5)); animation: counter-orbit 12s linear infinite; }
.fly-a { animation-delay: -2.2s; }
.fly-b { width: 1.9rem; height: 1.55rem; animation-duration: 10.5s; animation-delay: -7.1s; animation-direction: reverse; }
.fly-c { width: 2.2rem; height: 1.78rem; animation-duration: 16s; animation-delay: -12.4s; }
.fly-leg, .fly-antenna { fill: none; stroke: #858e8a; stroke-width: 1.4; stroke-linecap: round; }
.fly-wing { fill: rgba(194, 222, 219, .16); stroke: rgba(218, 238, 235, .72); stroke-width: 1.1; transform-origin: 21px 16px; animation: flutter .13s ease-in-out infinite alternate; }
.fly-wing-right { animation-delay: -.065s; }
.fly-head, .fly-thorax { fill: #242723; stroke: #090a09; stroke-width: 1; }
.fly-abdomen { fill: #151713; stroke: #080908; stroke-width: 1; }
.fly-eye { fill: #d99b00; }
@keyframes orbit { from { transform: rotate(0deg) translateX(var(--radius)); } to { transform: rotate(360deg) translateX(var(--radius)); } }
@keyframes counter-orbit { from { transform: rotate(0deg); } to { transform: rotate(-360deg); } }
@keyframes flutter { from { transform: rotate(-5deg) scaleY(.88); opacity: .55; } to { transform: rotate(6deg) scaleY(1.08); opacity: .95; } }
@keyframes breathe { 0%, 100% { transform: translate(-50%, -50%) scale(1); } 50% { transform: translate(-50%, -50%) scale(1.025); } }
@media (prefers-reduced-motion: reduce) { .fly-orbit, .fly, .fly-wing, .honey-mark { animation-play-state: paused; } }
</style>
