# Laptop handoff

2026-11-29 · Resume on `feat/fly-brain-contracts` in MineSophila.

## Prompt to paste into the laptop agent

> Continue the MineSophila Slidev presentation on the `feat/fly-brain-contracts` branch. Work on the presentation and its Markdown planning files. The desktop is running the benchmark analysis. Coordinate through the committed results record and leave training and generation to that machine. The deck is for a computer vision class, with 15 minutes to speak, an original target of at most 25 slides, and a separate report of at most two pages.
>
> First read `docs/presentation/slide-plan.md`, `docs/presentation/architecture-research.md`, and the current `docs/presentation/deck/slides.md`. Then read `docs/adr/0040-standard-perception-metrics.md`, `docs/records/issues/endgame/DEADLINE.md`, and the latest `docs/records/reports/2026-11-29-endgame-results.md`. The planning document includes future slides, so check the actual deck before choosing what to edit. The older narrative and study prompt are background. Current source code and the results record govern technical claims and figures.
>
> Start with the **Process** slides. Make the three-model comparison legible: RGB CNN versus fly-eye CNN tests the encoding, and fly-eye CNN versus MaleCNS compares what two readers recover from the same receptor samples. Verify the RGB input shape against the final run; the deadline plan gives 64 × 124 for RGB and 64 × 128 for the fly-eye raster, so the current shared-input-size label needs review. Keep the relevant computer vision details, especially rasterisation and the model readouts. On the MaleCNS slide, show how wiring the full eye improved input coverage from 569/863 left and 667/863 right to 863/863 per side. Explain that missing reconstructed receptors use templates based on measured connections. Coverage is a verified mapping result. Check any claim about prediction performance against the final benchmark.
>
> On the scoring slide, make it visible that **every ground-truth in-view frame counts for direction, including misses**. In view means visible honey spanning at least 2.5°. Keep the real mask and illustrative prediction. The ground-truth vector points to the honey block’s centre. The scorer reports azimuth, elevation and the 3D angle. Steering uses azimuth. Keep the detected-only yaw statistic separate as a diagnostic, and correct the stale speaker note about the E5 gate from the current gate code. Use only traceable, matching results and keep unavailable cells marked.
>
> Next, work through **Act**, **Inspect** and **Learned** with me. In Act, keep the oracle first and seek one paired replay from the same scene and starting pose. The modular MaleCNS condition can use connectome honey estimates and CNN wall/drop clearance. CNN + GRU is the direct-action reference. For Inspect, use four looping clips with click-to-enlarge, then show one that explains the paired replay. For Learned, connect conclusions and next experiments to observations. Keep pilot results, final held-out results and hypotheses clearly labeled.
>
> Discuss architecture slide content with me before drawing it. The approved direction is to grow one consistent diagram across chapter ends. The current chapter is expanded, earlier parts shrink to single boxes with the same names and inputs/outputs, Act closes the motor loop, and Inspect reads the artifacts. Keep the chapter cards and placeholders unless I ask to remove a slide. Use visuals that carry the explanation, short labels, and the existing Slidev theme. Work slide by slide and preview your changes. If results or clips live only on the desktop, keep the placeholder and tell me exactly which file, metric or clip you need.

## Preview on the laptop

From the repository root after syncing the branch:

```sh
cd docs/presentation/deck
npm ci
npm run dev -- --port 3030
```

Use `npm run build` after edits. Committed assets are in `deck/public/assets`. The research report has the source links and module inventory.
