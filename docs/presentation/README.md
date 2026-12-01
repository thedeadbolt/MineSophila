# Course presentation

The [course deck](deck/slides-algorithms.md) covers the computer vision algorithms, experiments
and limitations. The [two-page report (PDF)](report/minesophila-report.pdf) and
[poster (PDF)](report/minesophila-poster.pdf) summarize the project. See the
[results guide](../explanation/reading-the-results.md) for the experiment tables and the
[implementation credits](../reference/implementation.md) for the algorithms and dependencies.

## Run the slides

From the repository root, with Node.js and npm installed:

```sh
cd docs/presentation/deck
npm ci
npm run dev:algo
```

Open the local address printed by Slidev. Run `npm run build:algo` in the same folder to build
the course deck into `dist/algorithms`. The [original deck](deck/slides.md) is available through
`npm run dev`.

## Presentation files

- [Course presentation (PDF)](minesophila-presentation.pdf) includes the annex and stills from the recorded demos.
- [Poster (SVG)](report/minesophila-poster.svg) for a scalable copy.
- [Figure scripts](scripts/README.md) for the connectome, benchmark and eye graphics.
- [Slide figures, data and components](deck/) for the source of the visuals.

## Preparation notes

- [Story](story.md), [slide blueprint](slide-blueprint.md), and [slide plan](slide-plan.md)
  describe the development of the talk.
- [New results drafts](new-results/) and the [slide revision plan](new-results-slide-plan.md)
  record how later experiments were incorporated.
- [Architecture research](architecture-research.md) describes the design of the system diagrams.
- [Laptop handoff](laptop-handoff.md) covers previewing and presenting the deck.
- [Study prompt](claude-study-prompt.md) contains the questions used to prepare for the talk.
