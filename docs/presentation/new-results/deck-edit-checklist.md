# Deck edits: checklist

Worked one slide at a time, on `main` in `../MineSophila-merge`. The deck runs at
http://localhost:3031.

**Data:** `new-results.json` (`../scripts/build_new_results.py`). **Drafts:**
`slides-draft.md`.

**Done means:**
- the slide renders;
- its screenshot is checked;
- story, scientific accuracy and typography are each re-rated;
- one commit per slide.

Ratings at the start: story 6, accuracy 7, typography 7. Target: 8.5 / 9 / 8.

## Order

- [x] 1. **Slide 27 · Does better vision help the fly reach the honey?** — 4 levels × 5 policies, with the blind floor (live data)
- [x] 2. **Slide 22 · Is the fly-eye model nearsighted?** — all 4 levels, false alarms beside detection, 3D skill vs blind
- [x] 3. **Slide 46 · Reaches by seed** (annex) — levels 2 and 4 and the blind floor
- [x] 4. **Slide 45 · Offline vision by level** (annex) — 3D angle and skill instead of azimuth; fix the footer
- [x] 5. **Slide 19 · One visibility score and one direction** — 3D angle is the direction metric; azimuth only in the notes
- [x] 6. **Slide 20 · How we score the prediction** — the false-alarm line (honey-free-scene hallucinations)
- [x] 7. **Slide 23 · What can each benchmark model learn?** — the per-edge ablation result
- [x] 8. **Slide 25 · Four policies tested on the same scenes** — the blind floor as the fifth reference
- [x] 9. **New · Can the whole fly brain steer?** (after slide 27)
- [x] 10. **Slide 30 · Which inputs change the honey score?** — brightness shortcut (pre-model) and saliency (post-model)
- [x] 11. **Slide 31 · Two policies from the same starting pose** — the paired replay, level 1
- [x] 12. **New · What we learned** — the closing slide
- [x] 13. **Slide 44 · Four recordings of a run** (annex) — the four loops
- [x] 14. **Final pass** — re-rate the whole deck; a readability pass on the densest slides if time allows

## Log

(one line per finished item: what changed, the ratings after, the commit)

- **1 · Slide 27:** one panel, reach rate by level, with the blind floor and the oracle ceiling, Wilson whiskers, labels nudged apart; text tells the floor-to-ceiling story. The live data in `benchmarks.json` now comes from the runs. Ratings: story 6.5, accuracy 7.5, typography 7.
- **2 · Slide 22:** retitled "How well does each model see the honey?". Left: detection vs false alarms per model and level, with a no-gap label on level 3's MaleCNS. Right: 3D skill vs the blind guess. Distance bands move to the annex (item 4). Ratings: story 7, accuracy 8, typography 7.
- **3 · Slide 46 (annex, renders as 44):** all 4 levels × 5 policies, per seed; tightened rows so the table fits; footer gives the dropped-scene counts. Slide 22's panel titles aligned. Ratings: story 7, accuracy 8.5, typography 7.
- **4 · Slide 45 (annex, renders as 43):** the median 3D error with skill replaces azimuth; the footer defines skill and the blind errors. Skill is now computed from unrounded errors in the build script, so the chart, the table and the results record agree (level 2: +0.66 and −0.12). Ratings: story 7, accuracy 9, typography 7.
- **5 · Slide 19:** the Direction box says direction is scored as the 3D angle and steered by azimuth; the notes give the reason (a blind guess gets 4–21° azimuth but 15–32° in 3D). Ratings unchanged: 7 / 9 / 7.
- **6 · Slide 20:** detection is tied to balanced accuracy; false alarms say where they fall (scenes with no honey, so not near-misses); direction error is the 3D angle against the blind guess. Ratings: story 7, accuracy 9, typography 7.
- **7 · Slide 23:** the footer shows the per-synapse score (76.9%) and the result (26× the parameters, +4 points, the same 38/60 live; gain sharing is not the main limit); the notes' "follow-up" sentence now reports the ablation. Ratings: story 7.5, accuracy 9, typography 7.
- **8 · Slide 25:** retitled "Five policies tested on the same scenes"; "Blind · the floor" added as a fourth perception source (no honey information, CNN clearance), with four connector branches. Slide 27's notes now describe the paired 60/41/56/54 scenes and the floor. Ratings: story 7.5, accuracy 9, typography 7.
- **9 · New slide after the live benchmark:** "Can the whole fly brain steer?". A 400- vs 2,000-step table (seeing, walls, steering vs a constant command, live) and a muted compass-ring clip (`full-brain-compass.mp4`, cut from the Brain take; captioned without claiming the bump tracks the heading). Finding: it sees but does not steer. Ratings: story 8, accuracy 9, typography 7.5.
- **10 · Slide 30, split in two:** (a) saliency: one matched level-1 frame (input, CNN gradient on the honey, MaleCNS gradient on the floor), the four-level × chance table and a finding line; (b) a new slide right after it, "What does MaleCNS follow instead of the honey?": a four-level floor chart (k-means floor clusters, dark to bright) showing the brightness shortcut and its flip between levels. Ratings: story 8.5, accuracy 9, typography 7.5.
- **11 · Paired replay:** two looping videos from one held-out Level 1 scene and start (15.8 blocks, turned 90°): the CNN reaches the honey in 79 steps, MaleCNS times out at 200. Outcomes in the captions; the notes give the source. Ratings: story 8.5, accuracy 9, typography 8.
- **12 · New closing slide, "What we learned":** three takeaways (the eye carries the honey; the connectome learned a shortcut; seeing is not steering) and three next steps, before the annex. Sources in the notes. Ratings: story 9, accuracy 9, typography 8.
- **13 · Four recordings of a run (annex):** the four placeholder tiles become muted loops (Scene, Fly Eye, Brain, Live) with one-line captions, sized to fit the scaled canvas; the notes describe where each comes from (all real data). Ratings: story 9, accuracy 9, typography 8.
- **14 · Final pass:** screenshotted all 47 slides. The one fault was slide 22's chart not loading: a stale dev-server cache after the SVG was rewritten, fixed by restarting (the file and the build were fine). A production build (`slidev build`) passes with no errors or warnings.

## Final ratings

| | Start | Now | Target |
|---|---|---|---|
| Story | 6 | **9** | 8.5 |
| Scientific accuracy | 7 | **9** | 9 |
| Typography / design | 7 | **8** | 8 |

**Still open (not done this pass):** a readability pass on the densest original slides (17, 18 and the annex circuit slides), whose body text is small when projected; and the speaker notes of the unchanged slides.
- **Removed (user's call, 12-01):** the paired-replay slide. Its videos stay in `public/assets/replay/` if it is wanted back; a speaker note that pointed to it now points to the floor-brightness slide. The deck has 46 slides.
