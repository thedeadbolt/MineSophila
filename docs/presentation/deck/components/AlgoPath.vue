<script setup lang="ts">
// The algorithm-focused deck's path: the stages of a computer vision system.
const props = defineProps<{ active: 'biology' | 'capture' | 'sample' | 'learn' | 'detect' | 'explain' | 'act' | 'annex' }>()

const steps = [
  ['biology', 'Biology'],
  ['capture', 'Capture'],
  ['sample', 'Sample'],
  ['learn', 'Learn'],
  ['detect', 'Detect'],
  ['explain', 'Explain'],
  ['act', 'Act'],
  ['annex', 'Annex'],
] as const

const activeIndex = steps.findIndex(([id]) => id === props.active)
</script>

<template>
  <nav class="project-path" aria-label="Current position in the project path">
    <div
      v-for="([id, label], index) in steps"
      :key="id"
      class="project-path__step"
      :class="{ 'is-active': id === active, 'is-complete': index < activeIndex }"
    >
      <span class="project-path__dot"></span>
      <small>{{ String(index + 1).padStart(2, '0') }}</small>
      <strong>{{ label }}</strong>
    </div>
  </nav>
</template>

<style scoped>
.project-path {
  position: relative;
  display: grid;
  grid-template-columns: repeat(8, 1fr);
  gap: .65rem;
  width: 100%;
  padding-top: .7rem;
}

.project-path::before {
  content: '';
  position: absolute;
  top: .19rem;
  right: calc((100% - 4.55rem) / 8 - .19rem);
  left: calc(100% / 8 + .25rem);
  height: 1px;
  background: rgba(255,255,255,.12);
}

.project-path__step:first-child::after {
  content: '';
  position: absolute;
  top: -.49rem;
  left: .38rem;
  width: calc(100% - .15rem);
  border-top: 1px dashed rgba(224,161,0,.3);
}

.project-path__step:last-child::after {
  content: '';
  position: absolute;
  top: -.49rem;
  right: .35rem;
  left: .38rem;
  border-top: 1px dotted rgba(224,161,0,.3);
}

.project-path__step:first-child small,
.project-path__step:first-child strong { opacity: .68; }

.project-path__step {
  position: relative;
  display: flex;
  align-items: baseline;
  gap: .35rem;
  color: rgba(244,241,233,.34);
}

.project-path__dot {
  position: absolute;
  top: -.67rem;
  left: 0;
  width: .39rem;
  height: .39rem;
  border: 1px solid currentColor;
  border-radius: 50%;
  background: #0b0d0c;
}

.project-path__step small {
  font-size: .35rem;
  font-weight: 700;
  letter-spacing: .08em;
}

.project-path__step strong {
  font-size: .47rem;
  font-weight: 650;
  letter-spacing: .08em;
  text-transform: uppercase;
}

.project-path__step.is-complete { color: rgba(224,161,0,.46); }
.project-path__step.is-active { color: #e0a100; }

.project-path__step.is-active .project-path__dot {
  background: #e0a100;
  box-shadow: 0 0 0 .2rem rgba(224,161,0,.1), 0 0 .7rem rgba(224,161,0,.35);
}
</style>
