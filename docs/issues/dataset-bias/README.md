# Dataset generator biases (issue tree)

The honey-factory generator leaks the honey's location through context in several ways that a
model can use instead of learning what honey looks like. These biases were found in a code review
on 2026-11-25, before the first dataset of the hard reset was generated
(`docs/science/fly-brain-decision-log.md`).

Each child issue gives the problem, where it is in the code, its effect, the fix and when it is
done. They are kept here until they are mirrored on GitHub. Six already exist there
(GitHub numbers below); the rest are to be created, and the GitHub parent issue is still to be
opened.

| # | Issue | Severity | Status | GitHub |
|---|---|---|---|---|
| [1](01.md) | Start poses always face the honey | high | fixed | #43 |
| [2](02.md) | Raised honey always stands on an oak-plank column that honey-absent scenes never have | high | fixed | #44 |
| [3](03.md) | Level 1 holds nothing but the honey: presence is 'anything not grey' | high | fixed | #45 |
| [4](04.md) | Look-alike blocks are never near the honey | high | fixed | not yet |
| [5](05.md) | The level-3 hiding structure always hugs the honey, and nothing else | high | fixed | #46 |
| [6](06.md) | Report every result by distance: the honey drops below one ommatidium beyond about 10 blocks | high | fixed | not yet |
| [7](07.md) | Camera distance and direction are skewed for honey near the arena edge | medium | fixed (distance; direction not reported) | not yet |
| [8](08.md) | Hiding structures ignore raised honey | medium | fixed | not yet |
| [9](09.md) | Clip types silently fall back to approach | medium | fixed | not yet |
| [10](10.md) | Approach clips keep running while the teacher stands at the honey | medium | fixed | #47 |
| [11](11.md) | One lighting condition and one floor for levels 1–4 | medium | fixed | not yet |
| [12](12.md) | Eight correlated viewpoints per scene: count scenes, not images | medium | fixed | #48 |
| [13](13.md) | The teacher sees honey the fly's eye cannot resolve, and searches by wandering | high | fixed | not yet |
