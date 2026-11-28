<template>
  <svg class="facet-frame" viewBox="0 0 1200 675" preserveAspectRatio="none" aria-hidden="true">
    <defs>
      <!-- Authored on a 33 × 50 lattice, then scaled to regular-hex proportions. -->
      <path id="facet" d="M0 25 11 0h22l11 25-11 25H11Z" />
    </defs>

    <!-- Sparse fragments entering from the corners, as in the sketch. -->
    <g class="corner corner-left">
      <g transform="scale(1 .762)">
        <use href="#facet" x="-22" y="-25" />
        <use href="#facet" x="11" y="0" />
        <use href="#facet" x="44" y="-25" />
        <use href="#facet" x="77" y="0" />
        <use href="#facet" x="-22" y="25" />
        <use class="faint" href="#facet" x="11" y="50" />
      </g>

      <g transform="translate(0 675) scale(1 .762) translate(0 -675)">
        <use href="#facet" x="-22" y="650" />
        <use href="#facet" x="11" y="625" />
        <use href="#facet" x="44" y="650" />
        <use href="#facet" x="77" y="625" />
        <use class="faint" href="#facet" x="110" y="650" />
      </g>
    </g>

    <g class="corner corner-right">
      <g transform="scale(1 .762)">
        <use class="faint" href="#facet" x="800" y="-25" />
        <use href="#facet" x="833" y="0" />
        <use href="#facet" x="866" y="-25" />
        <use href="#facet" x="899" y="0" />
        <use href="#facet" x="932" y="-25" />
        <use href="#facet" x="965" y="0" />
        <use href="#facet" x="998" y="-25" />
        <use class="faint" href="#facet" x="899" y="50" />
        <use href="#facet" x="932" y="25" />
        <use href="#facet" x="965" y="50" />
        <use class="faint" href="#facet" x="998" y="25" />
      </g>

      <g transform="translate(0 675) scale(1 .762) translate(0 -675)">
        <use class="faint" href="#facet" x="800" y="650" />
        <use href="#facet" x="833" y="625" />
        <use href="#facet" x="866" y="650" />
        <use href="#facet" x="899" y="625" />
        <use href="#facet" x="932" y="650" />
        <use href="#facet" x="965" y="625" />
        <use href="#facet" x="998" y="650" />
        <use class="faint" href="#facet" x="899" y="575" />
        <use href="#facet" x="932" y="600" />
        <use href="#facet" x="965" y="575" />
        <use class="faint" href="#facet" x="998" y="600" />
      </g>
    </g>

    <!-- A tessellated crescent: dense at the edge, curved toward the slide. -->
    <g class="compound-eye" transform="translate(0 337.5) scale(1 .762) translate(0 -337.5)">
      <use class="facet faint" href="#facet" x="1068" y="225" />
      <use class="facet" href="#facet" x="1068" y="275" />
      <use class="facet soft-fill" href="#facet" x="1068" y="325" />
      <use class="facet" href="#facet" x="1068" y="375" />
      <use class="facet faint" href="#facet" x="1068" y="425" />

      <use class="facet faint" href="#facet" x="1101" y="100" />
      <use class="facet accent" href="#facet" x="1101" y="150" />
      <use class="facet" href="#facet" x="1101" y="200" />
      <use class="facet soft-fill" href="#facet" x="1101" y="250" />
      <use class="facet" href="#facet" x="1101" y="300" />
      <use class="facet" href="#facet" x="1101" y="350" />
      <use class="facet accent" href="#facet" x="1101" y="400" />
      <use class="facet faint" href="#facet" x="1101" y="450" />

      <use class="facet faint" href="#facet" x="1134" y="75" />
      <use class="facet" href="#facet" x="1134" y="125" />
      <use class="facet soft-fill" href="#facet" x="1134" y="175" />
      <use class="facet" href="#facet" x="1134" y="225" />
      <use class="facet" href="#facet" x="1134" y="275" />
      <use class="facet soft-fill" href="#facet" x="1134" y="325" />
      <use class="facet" href="#facet" x="1134" y="375" />
      <use class="facet" href="#facet" x="1134" y="425" />
      <use class="facet soft-fill" href="#facet" x="1134" y="475" />
      <use class="facet" href="#facet" x="1134" y="525" />
      <use class="facet faint" href="#facet" x="1134" y="575" />

      <use class="facet faint" href="#facet" x="1167" y="0" />
      <use class="facet" href="#facet" x="1167" y="50" />
      <use class="facet" href="#facet" x="1167" y="100" />
      <use class="facet" href="#facet" x="1167" y="150" />
      <use class="facet soft-fill" href="#facet" x="1167" y="200" />
      <use class="facet" href="#facet" x="1167" y="250" />
      <use class="facet accent" href="#facet" x="1167" y="300" />
      <use class="facet" href="#facet" x="1167" y="350" />
      <use class="facet soft-fill" href="#facet" x="1167" y="400" />
      <use class="facet" href="#facet" x="1167" y="450" />
      <use class="facet" href="#facet" x="1167" y="500" />
      <use class="facet" href="#facet" x="1167" y="550" />
      <use class="facet faint" href="#facet" x="1167" y="600" />
    </g>
  </svg>
</template>

<style scoped>
.facet-frame {
  position: absolute;
  inset: 0;
  z-index: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}
.corner use,
.compound-eye .facet {
  fill: rgba(185, 215, 211, .012);
  stroke: #8ea09d;
  stroke-width: 1;
  stroke-linejoin: round;
}
.corner { opacity: .16; }
.corner-right { opacity: .12; }
.corner .faint { opacity: .42; }
.compound-eye { opacity: .22; }
.compound-eye .faint { opacity: .38; }
.compound-eye .soft-fill { fill: rgba(185, 215, 211, .09); }
.compound-eye .accent {
  fill: rgba(224, 161, 0, .025);
  stroke: #e0a100;
  stroke-width: 1.2;
  opacity: 1;
}
</style>
