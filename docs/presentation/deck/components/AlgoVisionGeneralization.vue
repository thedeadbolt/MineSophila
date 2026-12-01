<template>
  <main class="eye-encoding-slide generalization">
    <header class="eye-encoding-heading">
      <span class="section-kicker">05 · Detect / generalisation and overfitting</span>
      <h2>Does the CNN generalize to <em>new scenes?</em></h2>
    </header>

    <div class="generalization-body">
      <section class="evaluation-split">
        <h3>Split by scene</h3>
        <p>Keep all clips and frames from a scene together. Nearby frames can look almost identical.</p>
        <dl class="split-roles">
          <div><dt>Train</dt><dd>Fit the model on labelled scenes.</dd></div>
          <div><dt>Validation</dt><dd>Choose the MaleCNS visibility cutoff.</dd></div>
          <div><dt>Test</dt><dd>Score predictions on held-out scenes.</dd></div>
        </dl>
        <p class="score-definition"><strong>Balanced error</strong><br>Average the miss rate on in-view frames and the false-alarm rate on negative frames.</p>
        <p class="stopping-rule"><strong>When to stop collecting scenes</strong><br>Stop if doubling the training set is projected to reduce <b>both detection and balanced error</b> by less than the larger of <b>1 percentage point</b> or <b>half the test set’s 95% detection interval</b>.</p>
      </section>

      <figure class="learning-curve">
        <figcaption>
          <strong>Balanced error on held-out scenes</strong>
          <span>E2 development results for the fly-eye CNN · lower is better</span>
        </figcaption>
        <img src="/assets/tp7-learning-curves.svg" alt="Measured balanced error for Levels 1 through 4. Error at the largest sample is 1.2% for Level 1, 27.3% for Level 2, 29.1% for Level 3, and 31.0% for Level 4. Level 2 has a single-seed outlier of 46.7% at 100 scenes." />
        <small>Levels 1 and 3 use the older eye map and show mean ± SD over three seeds.<br>Levels 2 and 4 use this fly’s eye map and one seed per point.</small>
      </figure>
    </div>

    <footer class="scene-decision">
      <p><strong>Overfitting guards:</strong> scene-wise hold-out · threshold set on validation · test scored once. No augmentation, dropout or early stopping.</p>
      <p><strong>Level 1 top-up:</strong> doubling from 203 to 414 scenes gained 0.6 points on this fly’s map.</p>
    </footer>
  </main>
</template>

<style scoped>
.generalization {
  grid-template-rows: auto minmax(0, 1fr) auto;
  gap: .78rem;
  padding: 2.8rem 4.4rem 2.15rem;
}

.generalization-body {
  display: grid;
  min-height: 0;
  grid-template-columns: minmax(0, .9fr) minmax(0, 1.8fr);
  gap: 1.4rem;
  align-items: stretch;
}

.evaluation-split { display: grid; align-content: center; padding-right: .15rem; }
.evaluation-split h3 { margin: 0; color: var(--ink); font-size: 1.3rem; }
.evaluation-split p, .split-roles dd, .scene-decision p {
  color: #c5cec0;
  font-size: .83rem;
  line-height: 1.38;
}
.evaluation-split p { margin: .35rem 0 0; }
.split-roles { display: grid; gap: .4rem; margin: .85rem 0; }
.split-roles div { padding: .38rem .55rem; border-left: 2px solid #8fbbab; background: #19231d; }
.split-roles dt { color: #b0decd; font-size: .82rem; font-weight: 650; }
.split-roles dd { margin: .06rem 0 0; }
.evaluation-split .score-definition { margin-top: 0; }
.evaluation-split .stopping-rule { margin-top: .65rem; }
.score-definition strong, .stopping-rule strong, .stopping-rule b { color: var(--ink); }

.learning-curve {
  display: grid;
  min-height: 0;
  grid-template-rows: auto minmax(0, 1fr) auto;
  gap: .25rem;
  margin: 0;
  padding: .85rem .9rem .65rem;
  border: 1px solid #35463c;
  background: #111613;
}
.learning-curve figcaption strong, .learning-curve figcaption span { display: block; }
.learning-curve figcaption strong { color: var(--ink); font-size: 1.04rem; }
.learning-curve figcaption span, .learning-curve small { color: #b4bfb0; font-size: .73rem; }
.learning-curve img { display: block; width: 100%; height: 100%; min-height: 0; object-fit: contain; }
.learning-curve small { padding-left: .15rem; }

.scene-decision {
  padding-top: .62rem;
  border-top: 1px solid #405046;
}
.scene-decision p { margin: 0 0 .25rem; font-size: .75rem; }
.scene-decision strong { color: #ffc766; margin-right: .22rem; }
</style>
