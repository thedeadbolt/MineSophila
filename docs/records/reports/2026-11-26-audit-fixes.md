# Fly-brain audit fixes (2026-11-26)

Working through the 14 issues of `docs/records/issues/fly-brain-audit/`, one commit per issue, after
splitting the 4,670-line `cli.py` into the `fly_brain/cli/` subpackage (`e87659f`). Each
issue file now ends with a **Resolution** section; this report keeps the running summary.

| # | Issue | Result |
|---|---|---|
| 1 | Targets one tick off | fixed: commands paired with the frame they were chosen from; old caches refused |
| 14 | Inputs point at archived data | fixed: layout from the default lattice, archived paths refused, configs moved |
| 2 | Receptor path cannot run | fixed: no frontend needed; raw-receptor cache, receptor GRU, CNN + GRU; run-live drives all three |
| 3 | Spatial-coverage cache can train a "receptor" model | fixed: frontend kind and checkpoint checked in training and live; GRU refuses frontend outputs unless a named shortcut arm |
| 6 | Body senses predict the turn; GRU got the last command | fixed: named context columns (default = connectome senses), copycat arm guard, senses-only baseline in every action report, sign-change turn agreement |
| 7 | Targets ask for what the fly cannot know | fixed: teacher belief and 2.5° visibility in caches; localisation targets from the belief by default, weight configurable; reports split by belief and clip type; ADR 0035 on search labels |
| 8 | Level-1 imitation is mostly no-honey frames | fixed: frame shares measured (58.7% no-honey) and reported; per-clip-type loss shares (level-1 decision 0.5/0.15/0.15/0.2); probe-state-memory for the truncation choice |
| 9 | Connectome and GRU reports not like for like | fixed: one shared action evaluator (all test clips, same masks, splits by visibility, belief, clip type, distance, scene intervals); same training masks; matched budgets in clip draws; --seed and summarize-seeds (three-seed floor) |
| 4 | Eye wired to photoreceptors by body-ID order | fixed: retinotopic map from partner columns (neighbours 5.0° apart vs 55.9° for the rank map), rank map kept as control, left/right drive reported, probe-turn-bias |
| 5 | Learned maps outside the connectome carry vision | fixed: no-egocentric, routed-sources (998 of 9,201 VPNs) and open-gate arms; parameter split in every report (inside 7,202 vs outside 27,952 for fb-threshold); egocentric knockout offline and live |
| 11 | Far honey below one ommatidium, detectability unmeasured | fixed: Check A per band and angle on new data; 2.5° threshold kept as a logged decision (no smaller honey at level 1); contrast-normalised receptor arm |
| 13 | Training frames lossy, live not | closed (user decision: lossy is fine); the unmeasured difference is noted for far-honey results |
| 12 | Live evaluation tests one easy case | fixed: start modes turned, random, behind and no_honey (new Java reset option); per-mode episode length; summary records every argument, training dataset and seed, input kind, success with Wilson intervals by start distance and height; training seed refused; DAgger needs --teacher-kind |
| — | Heatmap frontend code (follow-up) | removed at the user's request: spatial_coverage transform, --frontend-checkpoint, prepare-clips, shortcut arm, 41 configs; old frontend caches still refused |
