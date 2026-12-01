<script setup lang="ts">
// Every looping video in the deck pauses or resumes on click (and with "p" while hovering),
// so the presenter can hold a frame while talking. A small badge shows when one is paused.
import { onMounted, onBeforeUnmount } from 'vue'

function toggle(video: HTMLVideoElement) {
  if (video.paused) void video.play()
  else video.pause()
  video.classList.toggle('deck-paused', video.paused)
}

function onClick(event: MouseEvent) {
  const target = event.target as HTMLElement | null
  // Videos with native controls handle their own clicks (scrubbing, play/pause).
  if (target instanceof HTMLVideoElement && !target.controls) {
    event.stopPropagation()
    toggle(target)
  }
}

function onKey(event: KeyboardEvent) {
  if (event.key !== 'p') return
  const hovered = document.querySelectorAll('video:hover')
  const video = hovered[hovered.length - 1] as HTMLVideoElement | undefined
  if (video) toggle(video)
}

onMounted(() => {
  document.addEventListener('click', onClick, true)
  document.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  document.removeEventListener('click', onClick, true)
  document.removeEventListener('keydown', onKey)
})
</script>

<template>
  <span />
</template>

<style>
.slidev-layout video { cursor: pointer; }
.slidev-layout video.deck-paused { outline: 2px solid #ffc769; outline-offset: -2px; }
</style>
