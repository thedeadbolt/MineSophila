<script setup lang="ts">
// Selected held-out test results from docs/science/per-level-static-input-comparison.md.
const results = [
  { level: 1, accuracy: [100, 97.50], error: [3.95, 3.51] },
  { level: 2, accuracy: [80.78, 76.82], error: [24.23, 24.96] },
  { level: 3, accuracy: [69.30, 67.58], error: [30.01, 33.71] },
  { level: 4, accuracy: [74.45, 69.94], error: [11.44, 14.82] },
] as const

const metrics = [
  { key: 'accuracy', title: 'Is the honey visible?', label: 'Balanced accuracy', better: 'Higher is better', max: 100, unit: '%' },
  { key: 'error', title: 'Which way is it?', label: 'Mean 3D bearing error', better: 'Lower is better', max: 40, unit: '°' },
] as const

const inputs = [
  {
    id: 'rgb',
    label: 'RGB CNN',
    description: '124 × 64 RGB + viewing rays',
    image: '/assets/level4-premise-s000015-c00-f000.png',
    alt: 'RGB panorama from the Level 4 example',
  },
  {
    id: 'fly',
    label: 'Fly-eye spatial model',
    description: 'Three receptor values per ommatidium',
    image: '/assets/fly-view-s000015-false-colour.png',
    alt: 'False-colour visualization of the receptor responses for the same frame',
  },
] as const

</script>

<template>
  <main class="eye-encoding-slide localization-benchmark">
    <header class="eye-encoding-heading">
      <span class="section-kicker">04 · Process / input benchmark</span>
      <h2>Can the fly’s view <em>pick out the honey?</em></h2>
    </header>

    <div class="benchmark-inputs" role="group" aria-label="Models in both charts">
      <figure v-for="input in inputs" :key="input.id" :class="`is-${input.id}`">
        <img :src="input.image" :alt="input.alt" />
        <figcaption>
          <strong><i aria-hidden="true"></i>{{ input.label }}</strong>
          <small>{{ input.description }}</small>
        </figcaption>
      </figure>
    </div>

    <div class="benchmark-panels">
      <section v-for="metric in metrics" :key="metric.key" class="benchmark-panel">
        <header>
          <h3>{{ metric.title }}</h3>
          <p>{{ metric.label }} <span>{{ metric.better }}</span></p>
        </header>
        <dl class="benchmark-results">
          <div v-for="result in results" :key="result.level" class="benchmark-row">
            <dt>Level {{ result.level }}</dt>
            <dd>
              <div
                v-for="(input, index) in inputs"
                :key="input.id"
                :class="['benchmark-series', `is-${input.id}`]"
              >
                <div class="benchmark-track" aria-hidden="true">
                  <i :style="{ width: `${100 * result[metric.key][index] / metric.max}%` }"></i>
                </div>
                <b><span class="sr-only">{{ input.label }} </span>{{ +result[metric.key][index].toFixed(1) }}{{ metric.unit }}</b>
              </div>
            </dd>
          </div>
        </dl>
        <div class="benchmark-scale" aria-hidden="true">
          <span>0{{ metric.unit }}</span>
          <span>{{ metric.max / 2 }}{{ metric.unit }}</span>
          <span>{{ metric.max }}{{ metric.unit }}</span>
        </div>
      </section>
    </div>
  </main>
</template>

<style scoped>
.localization-benchmark {
  --rgb: #9ed4ec;
  --fly: #ffc44c;
  grid-template-rows: auto auto auto;
  align-content: center;
  gap: 1.15rem;
}

.benchmark-panels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.5rem; }

.benchmark-inputs {
  display: flex;
  justify-content: center;
  gap: 2.8rem;
  padding: .45rem .8rem;
  border: 1px solid #34352c;
  border-radius: .28rem;
  background: #111310;
}

.benchmark-inputs figure {
  display: flex;
  align-items: center;
  gap: .7rem;
  margin: 0;
}

.benchmark-inputs img {
  width: 7rem;
  height: 3.1rem;
  object-fit: contain;
  border: 1px solid #3a3b33;
  border-radius: .22rem;
  background: #090b0a;
}

.is-rgb { --series: var(--rgb); }
.is-fly { --series: var(--fly); }
.benchmark-inputs figcaption strong { display: block; color: var(--series); font-size: .98rem; }
.benchmark-inputs figcaption small { display: block; margin-top: .12rem; color: #c0c2ba; font-size: .78rem; }

.benchmark-inputs figcaption i {
  display: inline-block;
  width: .45rem;
  height: .45rem;
  margin: 0 .45rem .09rem 0;
  border-radius: 50%;
  background: var(--series);
}

.benchmark-inputs .is-fly i { border-radius: 0; }

.benchmark-panel {
  --level-width: 3.65rem;
  --value-width: 3.6rem;
  --column-gap: .6rem;
  padding: .9rem 1rem .75rem;
  border: 1px solid #3a3a30;
  border-radius: .35rem;
  background: #111310;
}

.benchmark-panel h3 { margin: 0; font-size: 1.23rem; font-weight: 680; }
.benchmark-panel header p {
  display: flex;
  justify-content: space-between;
  margin: .2rem 0 .65rem;
  color: #c0c2ba;
  font-size: .82rem;
}

.benchmark-panel header p span { color: #a9ada3; }
.benchmark-results { margin: 0; }

.benchmark-row {
  display: grid;
  grid-template-columns: var(--level-width) minmax(0, 1fr);
  align-items: center;
  gap: var(--column-gap);
  min-height: 3.3rem;
  border-top: 1px solid #2d3028;
}

.benchmark-row dt { font-size: .83rem; }
.benchmark-row dd { display: grid; gap: .15rem; margin: 0; }

.benchmark-series {
  display: grid;
  grid-template-columns: minmax(0, 1fr) var(--value-width);
  align-items: center;
  gap: var(--column-gap);
  color: var(--series);
  font-size: .86rem;
  font-variant-numeric: tabular-nums;
  line-height: 1.05rem;
}

.benchmark-series b { text-align: right; }
.benchmark-track { height: .48rem; background: #282b23; }
.benchmark-track i { display: block; height: 100%; background: var(--series); }
.benchmark-series.is-rgb i { border-radius: .35rem; }

.benchmark-scale {
  display: flex;
  justify-content: space-between;
  margin: .1rem calc(var(--value-width) + var(--column-gap)) 0 calc(var(--level-width) + var(--column-gap));
  padding-top: .35rem;
  border-top: 1px solid #46483e;
  color: #b4b7ad;
  font-size: .69rem;
}

.benchmark-scale span:first-child { transform: translateX(-50%); }
.benchmark-scale span:last-child { transform: translateX(50%); }
</style>
