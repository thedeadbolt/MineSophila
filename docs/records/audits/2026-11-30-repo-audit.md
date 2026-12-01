# Repository audit, 2026-11-30

An audit of the repository's documentation and organisation before it is handed in as the code
of a master's Computer Vision project. The code itself is not graded; a reader uses it to judge
how much was implemented, so it must be easy to navigate.

- **Branch:** `chore/repo-audit`, from `feat/fly-brain-contracts` at `ef4214f`.
- **Out of scope (other work is editing them):** `docs/records/reports/2026-11-29-endgame-results.md`,
  `docs/records/decision-log.md`, `docs/records/issues/endgame/`, `docs/presentation/`,
  `fly_brain/cli/saliency.py`, `fly_brain/tasks/saliency.py`, `fly_brain/cli/connectome_clips.py`,
  `packages/fly-brain/configs/policies/*-final.json` and the configs they reference. They are
  linked to, never edited.
- **Rules followed:** nothing is deleted; superseded material gets a banner; behaviour is not
  changed.

**Status column** (last column of each table): **done** (fixed on this branch), **proposed** (needs the user's decision; see
[Proposed removals and decisions](#proposed-removals-and-decisions-needs-the-users-yes)),
**left** (reported only; no change is needed or allowed).

## How the audit was done

| Check | Method |
|---|---|
| Markdown links | A script over every tracked `*.md`: each relative link and `#anchor` must resolve (code blocks skipped). |
| TODO/TBD | `git grep -E '\b(TODO\|TBD\|FIXME\|XXX)\b' -- '*.md'`. |
| Private data | `git grep` for `/home/`, `/Users/`, the user's name, e-mail addresses, `~/`, `ghp_`/`github_pat_`/`sk-`/`AKIA` tokens and `api_key`. |
| Configs | For each file in `packages/*/configs`, `git grep` for its file name and its stem anywhere else in the repository. |
| Dead code | An AST import graph of every tracked `.py` (who imports each module, from source and from tests), plus `pytest --cov=fly_brain` line coverage. |
| Commands | `fly-brain --help`, `honey-factory-tools --help`, compared with the READMEs. |
| ADRs | Every ADR's `Status:` line against `docs/adr/README.md` and against later ADRs and the endgame. |

## 1. READMEs

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| R1 | `README.md` | Says the repository holds "package scaffolds" and that "vision processing and dataset capture remain unimplemented". Does not say what the project is (fly compound eye + MaleCNS connectome as perception, compared with CNNs), omits `fly-brain`, has no results or reading order. | Lines 6–7; package table lists 3 of 4 packages; layout tree has no `packages/fly-brain`, `docs/records/issues`, `docs/records/reports`. | Rewrite: project question, pipeline diagram, all four packages with their state, how to run the tests (including `just` via `uvx`), where results and decisions are, a reading order. | Low (docs only) || **done** |
| R2 | `packages/README.md` | "Current state" column is months old: fly-brain "Framework-independent observation contracts", honey-factory "M0 rendering fixture; M1 configuration". | Table rows 1 and 3. | Update both rows to what exists now. | Low || **done** |
| R3 | `packages/fly-brain/README.md` | Describes only the early experiments (stills, spatial coverage, recurrent localisation, first connectome model). The package's final work (modular navigation, perception CNN, connectome visual perception, live runs, perception gate, saliency) and its 49 CLI commands are absent; no module map. | `fly-brain --help` lists 49 commands; README shows 6. No mention of `navigation/`, `live/`, `tasks/`. | Add an overview of the endgame comparison, a module map and the main commands; keep the early sections under an "Earlier experiments" heading. | Low || **done** |
| R4 | `packages/honey-factory-tools/README.md` | Five CLI commands are undocumented here: `acceptance-report`, `merge-slices`, `clip-report`, `generate`, `control-demo`. The Python control client (`control.py`) is not mentioned. | `honey-factory-tools --help` against `grep` of the README; the commands are documented in `packages/honey-factory/docs/operating.md`. | Add a short "Other commands" list that links to the operator guide. | Low || **done** |
| R5 | `packages/honey-factory/README.md` | Accurate up to M8; M9, M11 and M12 (acceptance, lock-step control, parallel generation, motion clips) are not in the "implemented so far" paragraph. | Roadmap table, `packages/honey-factory/docs/roadmap.md` lines 55–59. | Add one sentence for M9, M11, M12-1 and M12-2 with links to their findings. | Low || **done** |
| R6 | `packages/fly-vision/README.md` | Accurate for the eye model. The package belongs to a collaborator (fly-vision is not this team's work). | `docs/records/plans/2026-10-22-project-roadmap.md` "The collaborator owns `fly-vision`". | None. | — || **left** |
| R8 | `AGENTS.md` (read by `CLAUDE.md`) | Lists only `fly-vision` and `honey-factory` as packages; `fly-brain` and `honey-factory-tools` are missing. | First bullet list. | Add the two packages. Left to the user: it is the agents' instruction file. | Low | **done** (after the user's yes) |
| R7 | `tests/README.md` | Suite table omits `tests/fly-brain/` (`just test fly-brain`), the largest Python suite (80 files). | Table at the top. | Add the row. | Low || **done** |

## 2. `docs/explanation/architecture.md` against the code

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| A1 | `docs/explanation/architecture.md` intro | "`honey-factory` implements its roadmap through M5, a dataset runner for levels 1–3". | M6–M9, M11, M12-1 exit gates passed (honey-factory roadmap); levels 4–5 exist (`scene/` recipes, ADR 0011–0012). | Rewrite the status paragraph. | Low || **done** |
| A2 | `docs/explanation/architecture.md` Overview diagram | Shows an "adapter (future)" between honey-factory and fly-vision and no fly-brain. The adapter exists in `fly_brain.adapters` (`fly_vision.py`, `honey_factory.py`, `examples.py`); the live loop goes through the control server (`ControlServer`, `honey_factory_tools.control`, `fly_brain.live`). | Source tree. | New diagram: honey-factory → datasets/clips and the control protocol → fly-vision eye → fly-brain perception (CNN or connectome) → rule navigator → commands back to the game. | Low || **done** |
| A3 | `docs/explanation/architecture.md` "Adapter (future)" | Planned API that now exists, under a different name and package (`fly_brain.adapters`, not a third workspace package or `Scene` objects). | `packages/fly-brain/src/fly_brain/adapters/`. | Replace the section with what exists. | Low || **done** |
| A4 | `docs/explanation/architecture.md` honey-factory | "Levels 1–3 … are implemented; levels 4–5 are planned." | `honey-factory` README: "Levels 1–5 have generators." | Correct. | Low || **done** |
| A5 | `docs/explanation/architecture.md` fly-brain | Says later slices "add connectome loading … training, evaluation and live inference" and points to the foundation plan for the object model. All of this exists, and the final design is ADR 0038 (modular navigation) plus ADR 0039/0040. | `fly_brain/{connectome,models,navigation,live,tasks}`. | Describe the actual subpackages, the perception/controller split and the two perception arms. | Low || **done** |
| A6 | `docs/explanation/architecture.md` honey-factory-tools | Package not described at all (validation, inspector/visualizer, generation orchestration, control client). | `honey_factory_tools/` modules. | Add a section. | Low || **done** |
| A7 | `docs/explanation/architecture.md` fly-vision "Proposed" | `Scene`, `Receptor`, `VisionMode`, `FlyVision` facade are still not implemented. Correctly marked proposed. | No such classes in `fly_vision/`. | Keep, but say plainly that the project did not need them (the eye is used directly). | Low || **done** |
| A8 | `docs/explanation/architecture.md` | "Define the dataset format and storage in #1." Issue #1's decision is recorded as ADR 0006 (contract) and ADR 0025 (storage). | ADRs 0006, 0025. | Point to the ADRs. | Low || **done** |

## 3. Outdated documents, links and TODOs

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| D1 | `docs/adr/0005-shared-depth-target-annotation.md` | Broken link `../packages/honey-factory/docs/m0-rendering-feasibility.md` (resolves to `docs/packages/...`). | Link checker. | Change to `../../packages/...`. | Low || **done** |
| D2 | `docs/records/issues/endgame/DEADLINE.md` | Broken link `../presentation/claude-study-prompt.md`: from `docs/records/issues/endgame/` it needs `../../presentation/`. | Link checker; the target is tracked. | Change `../` to `../../` (out of scope for this branch: the endgame folder is being edited). | Low || **left** |
| D3 | `docs/records/plans/2026-10-22-project-roadmap.md` | "Updated 2026-10-22. All phases are planned; the packages are currently scaffolds." "Next milestone: … M0". | Lines 3, 113–118. | Add a status banner at the top (what was done, where the final plan and results are), and mark "Next milestone" as historical. Keep the text. | Low || **done** |
| D4 | `docs/records/issues/fly-brain-vision-steering/README.md` | Statuses "config applied, awaiting the trained run" and "stage 1 next" were overtaken: staged vision was trained, then the endgame (2026-11-28) replaced end-to-end steering with modular navigation. | Endgame README "Why the connectome perception failed" items 2–3; ADR 0038. | Superseded banner linking ADR 0038 and the endgame tree. | Low || **done** |
| D5 | `docs/records/issues/fly-brain-approach/README.md` | Issue tree for the end-to-end central-complex model (fb-threshold v2); superseded by the vision-steering tree, then the endgame. | Opened 2026-11-26; endgame README. | Superseded banner. | Low || **done** |
| D6 | `docs/records/issues/fly-brain-audit/README.md` | Audit of the fb-threshold model; its fixes are done, the model it audited was dropped by the endgame. | Same. | Historical banner. | Low || **done** |
| D7 | `docs/records/issues/navigation/README.md` | B, C, D "open"; A done. The endgame froze the plan, so B–D were not pursued. | Endgame README "nothing outside the plan is started". | Banner: A became ADR 0038; B–D not pursued before the deadline. | Low || **done** |
| D8 | `docs/records/plans/2026-11-19-fly-brain-foundation.md`, `…-9i-goal-memory.md`, `…-slice10-live-loop.md`, `…-slice10b-pathfinding.md` | Implementation plans whose slices were implemented or replaced (goal memory and pathfinding were dropped with the end-to-end model; the live loop exists). `architecture.md` and `docs/records/plans/2026-10-22-project-roadmap.md` still point to the foundation plan as "the proposed object model". | `fly_brain/{connectome/goal.py,live/}`; ADR 0038. | Historical banner on each; repoint architecture/roadmap to `architecture.md`'s new fly-brain section. | Low || **done** |
| D9 | `docs/records/plans/2026-10-25-m11-*`, `…-m12-1-*`, `…-m12-2-*` and the three specs | Implementation plans for milestones whose gates passed (M11, M12-1) or that are implemented (M12-2). | honey-factory roadmap. | Historical banner pointing to the milestone findings. | Low || **done** |
| D10 | `docs/records/reports/2026-11-26-*`, `2026-11-27-*`, `2026-11-28-results.md` | Dated reports; superseded by the endgame results but correctly dated and self-describing. | — | Listed in the docs index as history; no banner needed. | — || **left** |
| D11 | `docs/records/results/*.md` | Result notes from earlier stages (first connectome model, ablations, clip memory, slice 9/10 live). Dated and accurate for their time. | — | Listed in the docs index by stage. | — || **left** |
| D12 | `docs/` | No docs index; a reader cannot tell which of 150+ Markdown files matter. | `ls docs`. | Add `docs/README.md`: reading order, then every folder. | Low || **done** |
| D13 | `packages/fly-vision/docs/fly-vision-agent-brief.md:303` | Only TODO in the docs: a heading "Later (document as TODO, do not block v0)" in the collaborator's brief. Intentional. | `git grep`. | None. | — || **left** |
| D14 | `packages/honey-factory/docs/roadmap.md` | M12-2 "In progress: pilot to rerun with the edge-aware teacher"; M10, M13, M14 "Planned". The motion-clip generator was used for every fly-brain dataset since (hybrid-teacher clips); M13/M14 were replaced by fly-brain's live loop. | `configs/hybrid-level*.json`; `fly_brain.live`. | Unsure whether M12-2's exit gate was formally passed; left for the user. | — || **done** (after the user's yes) |

## 4. Scripts outside packages

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| S1 | `docs/presentation/scripts/*.py` (6), `docs/presentation/deck/scripts/*.py` (3) | The only `.py`/`.sh`/notebook files outside `packages/*/src` and `tests/`. They render the presentation's figures and download connectome context data. | `git ls-files` filter. | They belong with the deck, which is out of scope for this audit. If they should live in a package later, `packages/fly-brain/scripts/presentation/` fits; the deck references them by relative path. | — || **left** |
| S2 | — | No other stray scripts, notebooks or duplicated helpers are tracked. One-off scripts named in reports (`/mnt/fastvault/minesophila/work/*.sh`) live on the data drive, not in git. | `git ls-files '*.sh' '*.ipynb'` is empty. | None. | — || **left** |

## 5. Configs

`packages/fly-brain/configs/` has 70 tracked files, `packages/honey-factory/configs/` 5.
No config is orphaned in code: `tests/fly-brain/test_action_inputs.py` and `test_cli_inputs.py`
parse every `configs/*.json`, `test_navigation_factory.py` builds every `configs/policies/*.json`,
and the Java `CommittedConfigsTest` resolves every `packages/honey-factory/configs/*.json`. The
rows below are configs that no document names; all are kept as provenance.

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| C1 | `configs/connectome-clips-central-complex-actions-fb-threshold-*-v2.json` (13), `connectome-clips-check-b-*-v2.json` (3) | Not referenced by name anywhere. They are the arms of the fb-threshold v2 model and Check B (2026-11-26), named by arm in the decision log and the approach/audit issues. | Name and stem `git grep` empty; `git log` → 0c4ee97, 691e901. | Keep (provenance). Listed in the [configs README](../../../packages/fly-brain/configs/README.md). | — || **left** |
| C2 | `configs/connectome-localization-{cell-pair,per-edge,per-eye,photoreceptor-readout,regional}-v1.json` | Not referenced by name; arms of the first-connectome ablations. | `docs/records/results/connectome-ablation-results.md` describes them by arm. | Keep (provenance). | — || **left** |
| C3 | `configs/recurrent-localization-*-visual-kenyon*-v1.json` (4), `recurrent-localization-level1-context-v1.json` | Not referenced by name; arms of the recurrent localisation and Kenyon-cell pathway runs. | `docs/records/results/pathway-information-ladder.md`, `first-visual-network.md`. | Keep (provenance). | — || **left** |
| C4 | `configs/image-cnn-level1-v1`, `image-cnn-level3-v2`, `image-mlp-level1-v1`, `spatial-coverage-v2`, `spatial-coverage-level2-v2`, `spatial-eye-check-large-v1` | Not referenced by name; earlier versions of configs whose later version is cited. | `per-level-static-input-comparison.md` cites the next version. | Keep (provenance). | — || **left** |
| C5 | `configs/perception-cnn-level{1,3}-long-v1`, `perception-cnn-level3-v1`, `perception-cnn-level3-sighting-v1`, `cnn-gru-actions-reactive-only-v1` | Not referenced by name; navigation-A and E2 perception CNN runs. | `fly-brain train-perception --config`. | Keep; candidates to cite in the results record (out of scope here). | — || **left** |
| C6 | `configs/hybrid-level*.json` (7), `reactive-level3-*.json`, `student-level*.json`, `packages/honey-factory/configs/m12-2-pilot-level*.json` | Generation configs: only some are cited. They hold absolute output paths on the author's data drive (`/mnt/fastvault/minesophila/...`). | `git grep /mnt/`. | Keep; documented in the configs README as machine-specific. | — || **left** |
| C7 | `configs/policies/cnn-smoothed-rules-level{1,3}`, `oracle-smoothed-rules`, `end-to-end-connectome-level1`, `connectome-rules-level1` | Not referenced outside the test that loads all policies. Development policies before the `-final` ones. | `test_navigation_factory.py`. | Keep. | — || **left** |
| C8 | `packages/fly-brain/configs/` | No README: 70 files with long names and no map from file family to experiment. | `ls`. | Add `configs/README.md` grouping the families and pointing to the documents that use them. | Low || **done** |

## 6. Dead code (report only)

From the AST import graph and `pytest --cov=fly_brain` (see [coverage](#fly-brain-coverage)).
Every `fly_brain` module is reachable from the CLI (`fly_brain/cli/__init__.py` registers every
command module) or from another module; none is orphaned. The weak spots are commands without
tests:

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| X1 | `fly_brain/cli/{clips,diagnose,eye_subtypes,fits,gate,learning_curve,recurrent,stills}.py`, `experiments/heatmap.py` | CLI modules no test imports directly; their task and model modules are tested (`tasks/*`, `models/*`). | Import graph. | Report only. | — || **left** |
| X2 | `fly_brain` early-experiment commands: `train-linear`, `train-mlp`, `train-image-mlp`, `train-heatmap`, `coarsen-frames`, `eye-check`, `probe-*`, `fit-goal-memory`, `fit-compass-integrator`, `knockout-actions`, `drive-student` | Commands of the end-to-end and early-baseline stages that the endgame no longer uses. Still the provenance of results in `docs/records/results/`. | Decision log; science notes. | Report only. Do not remove before the hand-in. | — || **left** |
| X3 | `fly_brain/connectome/{goal,goal_probe,compass,integrator,central_complex}.py` | Central-complex memory code (ADRs 0028–0032); unused by the final modular navigation, which keeps a rule-based goal memory. Tested. | ADR 0038. | Report only. | — || **left** |
| X4 | `fly_vision.diagnostics`, `fly_vision.cli`, `honey_factory_tools.patch` | Not imported by other source modules; reached through the console scripts or tests. Not dead. | Import graph. | None. | — || **left** |

## 7. ADR index

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| ADR1 | `docs/adr/0029` | Numbering gap: 0029 (visualizer workspaces) exists only on `feat/honey-factory-tools-visualizer` / `feat/visualizer-live-episodes` (PR #31), not on this branch. ADR 0033 links to "ADR 0029" in prose. | `git log --all -- 'docs/adr/0029*'` → d43a5ab. | Note the gap in the ADR index; it closes when PR #31 merges. | Low || **done** |
| ADR2 | `docs/adr/0028`, `0030`, `0031`, `0032` | Still "Proposed". Their code was built and measured (compass integrator, goal memory, whole-connectome fractions, synaptic goal store), then the endgame dropped the central-complex controller for the rule navigator (ADR 0038). | `connectome/{compass,integrator,goal}.py`; ADR 0038. | Decide per ADR: Accepted then Superseded by 0038, or Rejected. A status is a decision, so it is left to the user. | Medium (changes the record of a decision) || **done** (after the user's yes) |
| ADR3 | `docs/adr/0033`, `0034` | "Proposed", but implemented and used: student clips (`drive-student`, `honey_factory_tools.student`) and the reactive teacher (`reactive-level3-*.json`). 0034's collision-pathway part was superseded by ADR 0038's rule navigator. | Code and configs. | Same: the user decides the status. | Medium || **done** (after the user's yes) |
| ADR4 | `docs/adr/README.md` | Index does not say where the next decision goes (0041 is reserved by endgame E7). | `docs/records/issues/endgame/README.md` E7 row. | Add a note on 0029 and 0041. | Low || **done** |

## 8. Private data

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| P1 | whole tree | No e-mail addresses, `/home/<user>` paths, user names or tokens are tracked. | `git grep` checks above (the only `@` hits are Java annotations). | None. | — || **left** |
| P2 | `docs/records/reports/2026-11-27-run-plan-and-decisions.md:137` | `cd ~/Documents/GitHub/personal/MineSophila`: reveals the local checkout layout. Harmless, but personal. | `git grep '~/'`. | Optional: replace with "from the repository root". | Low || **done** (after the user's yes) |
| P3 | 34 files (configs, reports, docs, `fly_brain/cli/common.py`) | Absolute paths on the author's data drive, `/mnt/fastvault/minesophila/...`. Not secret; the storage root is an ADR 0025 decision, and `cli/common.py` uses it to refuse archived inputs. | `git grep -l /mnt/`. | None; documented in the configs README. | — || **left** |
| P4 | `docs/reference/hardware-and-capacity.md` | Describes the author's machine (CPU, RAM, GPU, drives). Deliberate; capacity planning. | — | None. | — || **left** |
| P5 | `packages/fly-brain/pyproject.toml`, `packages/honey-factory-tools/pyproject.toml` | `authors = [{ name = "João Moutinho" }]` while the package was written by this repository's owner (Claude-assisted). Not a leak, possibly a wrong attribution. | `pyproject.toml`. | The user to check. Not changed: package metadata is release-please's area. | Low || **done** (after the user's yes) |

## 9. Checks

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| K1 | `docs/presentation/deck/scripts/{render_fly_false_colour,render_sampled_rgb,render_pigment_remap}.py` | `just check` fails at `lint` on the base commit too: two `I001` unsorted imports (`ruff check`) and one file `ruff format` would reformat. Nothing else in the tree fails lint. | `uv run ruff check . --exclude docs/presentation`: all checks passed; `ruff format --check .`: 1 file of 436. | Run `uv run ruff check --fix docs/presentation && uv run ruff format docs/presentation` when the deck is free (out of scope here). | Low | **left** |
| K2 | `justfile` (`typecheck`) | In a fresh worktree, `just typecheck` reports 87 pyright errors (no `pyarrow` stubs) until `just setup` (`uv sync --all-packages`) has run: `pyarrow-stubs` is only in fly-brain's dev group, which plain `uv run` in the root does not install. After the sync: 0 errors. | Both runs on this branch. | None needed; the README's quick start runs `just setup` first. Optionally add `pyarrow-stubs` to the root dev group. | Low | **left** |

## 10. Diátaxis layout and architecture views (second pass)

Every document was sorted into one [Diátaxis](https://diataxis.fr/) quadrant (tutorial, how-to,
reference, explanation) or into the project records (decisions, results, reports, issue
trees, plans), which Diátaxis does not cover. The sorting is in the
[documentation index](../../README.md).

| # | Path | Problem | Evidence | Proposed action | Risk | Status |
|---|---|---|---|---|---|---|
| DX1 | `docs/` | The index was sorted by folder, so a reader could not tell learning material from reference from records. | Previous `docs/README.md`. | Sort the index by quadrant, with records separate. | Low | **done** |
| DX2 | `docs/` folder tree | The folders (`science/`, `reports/`, `issues/`, `superpowers/`) are by origin, not by quadrant. | — | Not moved: about 170 links point into these folders from files that must not change (endgame, results record, decision log, presentation). The index carries the layout; new documents go into `tutorials/`, `reference/`, `how-to/` or `explanation/`. | Moving: High (broken links in off-limits files) | **left** |
| DX3 | Tutorials | None existed that runs without Minecraft and the data drive; the operator guide needs both. | — | Add [a first tutorial](../../tutorials/first-fly-eye-frame.md): setup, checks, a hand-drawn panorama through `fly-vision convert`. Every step was run on this branch (prints `(1726, 3)` and `110 ommatidia see some honey`). | Low | **done** |
| DX4 | Reference | No list of the 60 commands of `fly-brain` (49), `honey-factory-tools` (10) and `fly-vision` (1); 13 fly-brain commands have no help text. | Parsers, listed on this branch. | Add the [command reference](../../reference/commands.md); this page's own descriptions of the 13 are in italics. Adding help text to the parsers is a code change, left. | Low | **done** (page); **left** (help text) |
| DX5 | `docs/presentation/deck/components/architecture-data.ts` | The C4 architecture maps (system, packages and five component views) existed only inside the slide deck. | `ArchitectureDiagram.vue` (annex slide). | Export them as SVG into [`docs/explanation/c4/`](../../explanation/c4/README.md) with a renderer that reads the deck's data, embed them in `architecture.md`. The deck was not edited. Every class named in the views was found in the code. | Low | **done** |
| DX6 | `packages/fly-brain/README.md` | Mixes explanation (what it does), reference (modules), how-to (main commands) and records (earlier experiments). | — | Left: each part is short and labelled; the index links each part from its quadrant. | — | **left** |
| DX7 | `docs/explanation/architecture.md` | Mixes explanation with module reference tables. | — | Left: AGENTS.md makes it the home of planned APIs; the index lists it under both. | — | **left** |
| DX8 | `packages/honey-factory/docs/operating.md` | Both a tutorial (sections 1–6 as one walk-through) and a set of how-to sections. | — | Left; listed under both. | — | **left** |

## Proposed removals and decisions (needs the user's yes)

Nothing was deleted, and no removal is proposed before the hand-in: the unreferenced configs
(C1–C7) and early commands (X2, X3) are the provenance of reported results. After the hand-in,
the fb-threshold v2 configs (C1) and the central-complex probes (X3) could move to an `archive/`
folder rather than be deleted.

Decisions asked for, and the answers (2026-11-30):

1. **ADR statuses** (ADR2, ADR3): done. 0028 and 0030–0032 are "Superseded by 0038"; 0033 is
   Accepted; 0034 is Accepted with its circuit and trainer layers superseded by 0038.
2. **Presentation scripts** (S1): left; the deck is being changed on another branch.
3. **`AGENTS.md`** (R8): done; `fly-brain` and `honey-factory-tools` added.
4. **Lint in the deck scripts** (K1): left; the deck is being changed on another branch, so
   `just check` keeps failing at `lint` until that branch fixes it.
5. **`docs/records/issues/endgame/DEADLINE.md`** (D2): left; the endgame folder stays off limits.
6. **Personal path in a report** (P2): done; replaced with the repository root.
7. **Author metadata** (P5): done; `fly-brain` and `honey-factory-tools` now name Rafael Correia.
   `fly-vision` keeps its author.
8. **honey-factory roadmap** (D14): done. M12-2 is "built and used" with its five-level gate
   pilot recorded as not run; M10 and M13 as not done; M14 as covered by fly-brain's live loop.

## fly-brain coverage

`just test fly-brain -q --cov=fly_brain --cov-report=term` on this branch: **497 passed in 540 s,
71% line coverage** (13,017 statements, 3,415 missed). Every module is imported by the test run;
none is at 0% except the three below. Modules under 40%:

| Coverage | Module | Note |
|---|---|---|
| 0% | `cli/__main__.py` | Two-line `python -m` entry point |
| 0% | `cli/saliency.py` | New this week (out of scope here); its task module `tasks/saliency.py` is tested |
| 0% | `experiments/heatmap.py` | Non-fly heatmap U-Net experiment (overnight report 2026-11-26) |
| 10–24% | `cli/{fits,diagnose,stills,connectome_clips,evaluation,eye_subtypes,build,traces,recurrent}.py` | Command wiring: argument parsing and file I/O around tested tasks |
| 15% | `datasets/audit.py` | `audit-stills` label audit; needs a real dataset |
| 34% | `cli/live.py` | Live wiring; needs a running game |
| 38% | `datasets/images.py` | Image caches for the early CNN baselines |

The low numbers are command wiring and code that needs a game or a dataset; the models, tasks,
navigation and connectome modules carry the coverage.
