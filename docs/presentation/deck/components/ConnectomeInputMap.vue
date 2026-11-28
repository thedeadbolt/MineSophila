<template>
  <section class="column-input-summary" aria-label="Eye samples are mapped to the complete MaleCNS column grid">
    <LocalizationEyePatch />
    <div>
      <strong>1,726 facets → 1,726 matched columns</strong>
      <p>Match positions one to one. Where receptors are missing, use templates wired with mean measured synapse counts.</p>
    </div>
  </section>
</template>

<style scoped>
.column-input-summary { display: flex; align-items: center; gap: .65rem; }
.column-input-summary .localization-eye-patch { --patch-width: 4.2rem; flex: none; }
.column-input-summary strong { color: #efc56a; font-size: .86rem; }
.column-input-summary p { margin: .2rem 0 0; color: #d0d2c8; font-size: .72rem; line-height: 1.35; }
</style>
