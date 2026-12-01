# Changelog

## [0.1.0](https://github.com/thedeadbolt/MineSophila/compare/honey-factory-v0.0.1...honey-factory-v0.1.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* **honey-factory:** the same dataset config now generates different scenes than under v1.

### Features

* **fly-brain:** live start modes, intervals and a self-describing live report ([6a4f25e](https://github.com/thedeadbolt/MineSophila/commit/6a4f25e14759163e0da491f5117a48cb410f1243))
* **honey-factory:** a reactive teacher that detours by what the fly can sense ([61a8ccf](https://github.com/thedeadbolt/MineSophila/commit/61a8ccf88e4a9b5e614858bd5e340506d149d1eb))
* **honey-factory:** a student driver in the clip contract (ADR 0033) ([e16e52c](https://github.com/thedeadbolt/MineSophila/commit/e16e52c896376a2821315af7021a1c449b542348))
* **honey-factory:** clearance rays in tick labels and an antenna touch sense ([a609ee7](https://github.com/thedeadbolt/MineSophila/commit/a609ee7b8ae343b07645a206e0eea12727f81131))
* **honey-factory:** control truth carries the target block's centre ([23f2ee2](https://github.com/thedeadbolt/MineSophila/commit/23f2ee22e9e941860425cc97e31f90b3b28d9804))
* **honey-factory:** detour and search clips can start farther from the honey ([e4a8df4](https://github.com/thedeadbolt/MineSophila/commit/e4a8df434e9e148643291b7c8a94690e0fa1d33b))
* **honey-factory:** hands-off live-control session game test ([073a544](https://github.com/thedeadbolt/MineSophila/commit/073a5446291d871cc5c5ab684f1f38d5f50d6c53))
* **honey-factory:** honey can sit at different heights on a support column ([ff0de8e](https://github.com/thedeadbolt/MineSophila/commit/ff0de8e77c0e2c9db2a8ff99da2282764042a2ba))
* **honey-factory:** hybrid teacher (trap escape over the seen map) benchmarked against both teachers ([af0abd0](https://github.com/thedeadbolt/MineSophila/commit/af0abd0a3932df5fbc3e118ac8c2dccc0ba1957b))
* **honey-factory:** level1b preset, level 1 with a few blocks some honey-coloured ([8c68ccc](https://github.com/thedeadbolt/MineSophila/commit/8c68ccc1c332fde6df495e28987a584c0756fa04))
* **honey-factory:** per-scene floors and daylight; scene-recipe-v2 ([2c3906a](https://github.com/thedeadbolt/MineSophila/commit/2c3906ac25599c396602e6a86b16138d41217e0d))
* **honey-factory:** privileged control observations carry the teacher's label ([cfe56eb](https://github.com/thedeadbolt/MineSophila/commit/cfe56eb7839d54a7c27c66026d78fad16e858d50))
* **honey-factory:** raised honey on live resets, and the teachers benched on it ([8648b97](https://github.com/thedeadbolt/MineSophila/commit/8648b975f388db1e8b6f0942ef2984b69497e8f5))
* **honey-factory:** student-driven clip generation (ADR 0033) ([cc204ce](https://github.com/thedeadbolt/MineSophila/commit/cc204ce1e4b48d23ffda43699bd19d39b4549304))
* **honey-factory:** teacher sees honey only across 2.5 degrees; scans then searches ([0e37122](https://github.com/thedeadbolt/MineSophila/commit/0e37122fde764cad2dfd37d42137f18508efe088))
* **honey-factory:** teachers aim at the visible part of the honey; bench sight like the game ([88d1b44](https://github.com/thedeadbolt/MineSophila/commit/88d1b448379984cc5446eafca1ef4dc033711846))
* **honey-factory:** the hybrid teacher as a dataset and live teacher kind ([e96c82e](https://github.com/thedeadbolt/MineSophila/commit/e96c82ebc73935e923606d36c6b37d8e6574492a))
* **honey-factory:** the student link that drives student clip datasets ([504bc54](https://github.com/thedeadbolt/MineSophila/commit/504bc54923a539eed969dc4b6db0c42a40f32c13))
* label linger ticks after reaching the honey and leave them out of imitation ([3a964ea](https://github.com/thedeadbolt/MineSophila/commit/3a964ead0cc65e070bc21437254dd6425aa4b5a4))
* label the teacher's planned ticks and let training leave them out ([61bc854](https://github.com/thedeadbolt/MineSophila/commit/61bc8544b67a26c452b68c222fad9cf396f98859))


### Bug Fixes

* **fly-brain:** keep clearance labels through DAgger and cache merges, size reflex turns by the free ray, name the labelling teacher ([41f7131](https://github.com/thedeadbolt/MineSophila/commit/41f713192c9c2395fcf248603d8a5be4baf5375d))
* **fly-brain:** train localisation only on what the teacher knew ([43bb2ac](https://github.com/thedeadbolt/MineSophila/commit/43bb2ac5208a9fb9cfc6eb04cc80969e25414547))
* **honey-factory:** body-wide corridors for the reactive teacher, the labelling teacher kind on live resets, and a bench on the level-3 evaluation scenes ([b07cf47](https://github.com/thedeadbolt/MineSophila/commit/b07cf47a67a90a4497617931437ecc161a5c96d1))
* **honey-factory:** cap each game client's heap at 4G (honeyfactory.clientHeap) ([de63a9a](https://github.com/thedeadbolt/MineSophila/commit/de63a9a8cd5980e73501029d14a9b173d8dc6616))
* **honey-factory:** clip starts no longer all face the honey ([bc6cde7](https://github.com/thedeadbolt/MineSophila/commit/bc6cde76a5b70d609fcf567831b6f2457b18fdb6))
* **honey-factory:** decoy hiding structures; skipped clips are counted ([dffbaa9](https://github.com/thedeadbolt/MineSophila/commit/dffbaa9afc8be6c1d880e22c89c7f6b18671e7ee))
* **honey-factory:** hiding structures rise with raised honey; reports count accepted heights ([c9f82be](https://github.com/thedeadbolt/MineSophila/commit/c9f82bede44a7a9e4dcd56088ef2ffd63fe606e2))
* **honey-factory:** look-alike blocks beside the honey (near_lookalikes) ([b046ac4](https://github.com/thedeadbolt/MineSophila/commit/b046ac4a1aa9b5ef16d6537583e5bcc664fb373c))
* **honey-factory:** spell the grass floor canonically so its arena check passes ([d7574df](https://github.com/thedeadbolt/MineSophila/commit/d7574dfbe47bb3efc1bf6f099bda11eafc0494e2))
* **honey-factory:** support columns stand in honey-absent scenes too, in varied materials ([a6a99b4](https://github.com/thedeadbolt/MineSophila/commit/a6a99b4fe68d1112cca62386873c741acfdf7a70))
* **honey-factory:** the A* teacher plans to raised honey from the floor beside its column ([cf550cc](https://github.com/thedeadbolt/MineSophila/commit/cf550ccc148b93f5cda91c657da0dafe351fa78e))

## Changelog

All notable changes to `honey-factory` are documented here. This file is generated by
[release-please](https://github.com/googleapis/release-please) from Conventional Commits
scoped `honey-factory`. Don't edit it by hand.
