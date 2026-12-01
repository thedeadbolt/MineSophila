"""Build the data for the deck's new-result slides (docs/presentation/new-results-slide-plan.md)
from the run folders, so every number has a source. Writes
docs/presentation/new-results/new-results.json and prints a cross-check against the deck's
current figure-data/benchmarks.json.

Run: python3 docs/presentation/scripts/build_new_results.py
"""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

RUNS = Path("/mnt/fastvault/minesophila/runs")
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "new-results" / "new-results.json"
DECK = HERE / "deck" / "figure-data" / "benchmarks.json"
LEVELS = (1, 2, 3, 4)
HELD_OUT = (1001, 1002, 1003)
BANDS = ("0-6", "6-10", "10-16")
CONNECTOME_RUN = {1: "e4-full", 2: "p2-l2-full", 3: "p2-l3-full", 4: "p2-l4-full"}
# Live policies in the deck's order, plus the floor control (decision 16).
POLICIES = (
    ("Oracle + rules", "oracle"),
    ("Fly-eye CNN + rules", "cnn"),
    ("MaleCNS + rules", "connectome"),
    ("CNN + GRU", "end-to-end"),
    ("Blind + rules (floor)", "blind"),
)
# Best constant ("always ahead") 3D error per level: results record, "3D direction: blind
# baseline" (computed on the same test frames).
BLIND_3D = {1: 19.3, 2: 15.0, 3: 24.5, 4: 32.4}


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def pct(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(100 * value, digits)


def wilson(k: int, n: int, z: float = 1.959964) -> list[int]:
    if n == 0:
        return [0, 0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * max(0.0, centre - half)), round(100 * min(1.0, centre + half))]


def offline_row(model: str, standard: dict[str, Any]) -> dict[str, Any]:
    bands = standard["by_distance"]
    return {
        "model": model,
        "detection": pct(standard["detection_rate"]),
        "byDistance": [pct(bands[b]["detection_rate"]) for b in BANDS],
        "falseAlarms": pct(standard["false_alarm_rate"]),
        "balanced": pct(standard["balanced_accuracy"]),
        "azimuth": round(standard["azimuth_error_deg_median"], 1),
        "direction3d": round(standard["angular_error_deg_median"], 1),
        "direction3dExact": standard["angular_error_deg_median"],
        "threshold": round(standard["threshold"], 3),
    }


def offline() -> dict[str, Any]:
    levels: dict[str, Any] = {}
    for level in LEVELS:
        rows: list[dict[str, Any]] = []
        for model, arm in (("RGB CNN", "rgb"), ("Fly-eye CNN", "eye")):
            report = load(RUNS / "perception-benchmark" / f"l{level}-{arm}-s0" / "report.json")
            rows.append(offline_row(model, report["test"]["standard"]))
        connectome = load(RUNS / "connectome-perception" / CONNECTOME_RUN[level] / "report.json")
        standard = connectome["test_standard"]["at_selected_threshold"]
        rows.append(offline_row("MaleCNS", standard))
        in_view = [standard["by_distance"][b]["in_view_frames"] for b in BANDS]
        levels[str(level)] = {"inViewByBand": in_view, "rows": rows}
    return {
        "models": ["RGB CNN", "Fly-eye CNN", "MaleCNS"],
        "distanceBands": ["0\u20136", "6\u201310", "10\u201316"],
        "levels": levels,
    }


def episodes(name: str, seed: int) -> list[dict[str, Any]]:
    path = RUNS / "live-final" / f"{name}-s{seed}" / "episodes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def not_run(episode: dict[str, Any]) -> bool:
    return str(episode.get("failure") or "").startswith("RESET")


def live() -> dict[str, Any]:
    levels: dict[str, Any] = {}
    for level in LEVELS:
        runs = {
            key: {seed: episodes(f"l{level}-{key}", seed) for seed in HELD_OUT}
            for _, key in POLICIES
        }
        # Paired scoring: a scene that could not be reset for any policy is left out for all.
        excluded = {
            (seed, e["scene_index"])
            for key in runs
            for seed in HELD_OUT
            for e in runs[key][seed]
            if not_run(e)
        }
        rows: list[dict[str, Any]] = []
        total = 0
        for _, key in POLICIES:
            reached = left = n = 0
            per_seed: list[str] = []
            for seed in HELD_OUT:
                kept = [e for e in runs[key][seed] if (seed, e["scene_index"]) not in excluded]
                hits = sum(1 for e in kept if e.get("reached"))
                per_seed.append(f"{hits}/{len(kept)}")
                reached += hits
                n += len(kept)
                left += sum(1 for e in kept if e.get("failure") == "OUT_OF_ARENA")
            total = n
            rows.append(
                {
                    "reached": reached,
                    "interval": wilson(reached, n),
                    "perSeed": " · ".join(per_seed),
                    "leftArena": left,
                }
            )
        levels[str(level)] = {"episodes": total, "excludedScenes": len(excluded), "rows": rows}
    return {"policies": [name for name, _ in POLICIES], "levels": levels}


def floors() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for level in LEVELS:
        per_policy: dict[str, Any] = {}
        for policy in ("connectome", "cnn"):
            agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
            centroids: dict[str, list[int]] = {}
            for seed in HELD_OUT:
                path = (
                    RUNS
                    / "live-final"
                    / f"l{level}-{policy}-s{seed}"
                    / "diagnosis"
                    / "diagnosis.json"
                )
                for group in load(path)["live"]["Floor"]:
                    a = agg[group["group"]]
                    a[0] += group["visible"]
                    a[1] += group["detected"]
                    a[2] += group["absent"]
                    a[3] += group["false_alarms"]
                    _, rgb = group["group"].split(" ", 1)
                    centroids[group["group"]] = [int(v) for v in rgb.strip("()").split(",")]
            rows: list[dict[str, Any]] = []
            for group in sorted(agg, key=lambda g: int(g.split()[0][1:])):
                visible, detected, absent, alarms = agg[group]
                rows.append(
                    {
                        "name": group.split()[0],
                        "centroid": centroids[group],
                        "inView": visible,
                        "detection": round(100 * detected / visible) if visible else None,
                        "notInView": absent,
                        "falseAlarms": round(100 * alarms / absent) if absent else None,
                    }
                )
            per_policy[policy] = rows
        out[str(level)] = per_policy
    return out


def direction_skill(off: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for level in LEVELS:
        blind = BLIND_3D[level]
        rows: list[dict[str, Any]] = []
        for row in off["levels"][str(level)]["rows"]:
            rows.append(
                {
                    "model": row["model"],
                    "error3d": row["direction3d"],
                    "skill": round(1 - row["direction3dExact"] / blind, 2),
                }
            )
        out[str(level)] = {"blind": blind, "rows": rows}
    return out


def saliency() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("l1", "l2", "l3", "l4", "l1-per-edge", "l1-full-brain-long"):
        data = load(RUNS / "saliency" / name / "saliency.json")
        chance = data["chance_on_target"]
        means = data["mean_on_target"]
        out[name] = {
            "chance": round(chance, 4),
            "clips": len(data["clips"]),
            **{
                k: {"share": round(v, 4), "timesChance": round(v / chance, 1)}
                for k, v in means.items()
            },
        }
    return out


def strict_false_alarms() -> dict[str, Any]:
    path = RUNS / "perception-benchmark" / "strict-false-alarms.json"
    data = load(path)
    return {
        key: {
            "standard": pct(v["standard_false_alarm"]["honey_said"]),
            "noHoneyInScene": pct(v["no_honey_in_scene"]["honey_said"]),
            "noHoneyFrames": v["no_honey_in_scene"]["frames"],
        }
        for key, v in data.items()
    }


def ablations() -> dict[str, Any]:
    def perception(run: str) -> dict[str, Any]:
        report = load(RUNS / "connectome-perception" / run / "report.json")
        s = report["test_standard"]["at_selected_threshold"]
        return {
            "detection": pct(s["detection_rate"]),
            "falseAlarms": pct(s["false_alarm_rate"]),
            "balanced": pct(s["balanced_accuracy"]),
            "direction3d": round(s["angular_error_deg_median"], 1),
            "skill3d": round(1 - s["angular_error_deg_median"] / BLIND_3D[1], 2),
            "trainableParameters": report["model"]["compilation"]["trainable_parameter_count"],
        }

    def reached(name: str) -> dict[str, Any]:
        eps = [e for seed in HELD_OUT for e in episodes(name, seed) if not not_run(e)]
        k = sum(1 for e in eps if e.get("reached"))
        return {
            "reached": k,
            "episodes": len(eps),
            "interval": wilson(k, len(eps)),
            "leftArena": sum(1 for e in eps if e.get("failure") == "OUT_OF_ARENA"),
        }

    out: dict[str, Any] = {}
    for key, run, live_name in (
        ("e4", "e4-full", "l1-connectome"),
        ("perEdge", "ablation-per-edge-l1", "l1-connectome-per-edge"),
        ("fullBrain400", "full-brain-l1", "l1-full-brain"),
        ("fullBrain2000", "full-brain-l1-long", "l1-full-brain-long"),
    ):
        entry = {"run": run, **perception(run), "live": reached(live_name)}
        report = load(RUNS / "connectome-perception" / run / "report.json")
        if report.get("test_actions"):
            all_ = report["test_actions"]["all"]
            entry["steering"] = {
                "turnError": round(all_["mean_absolute_error"]["turn_rate"], 3),
                "constantTurnError": round(
                    all_["constant_baseline_mean_absolute_error"]["turn_rate"], 3
                ),
                "switchAgreement": pct(all_["turn_direction_agreement_on_sign_changes"]),
            }
            c = report["test_clearance"]
            entry["clearance"] = {
                "blockedAuc": round(c["blocked_ahead_auc"], 3),
                "blockedBalanced": pct(c["blocked_ahead_balanced_accuracy"]),
            }
        out[key] = entry
    return out


def cross_check(new: dict[str, Any]) -> list[str]:
    deck = load(DECK)
    notes: list[str] = []
    for level, block in deck["offline"]["levels"].items():
        for old in block["rows"]:
            fresh = next(
                r for r in new["offline"]["levels"][level]["rows"] if r["model"] == old["model"]
            )
            for field in ("detection", "falseAlarms", "balanced"):
                if old.get(field) is not None and abs(old[field] - fresh[field]) > 0.15:
                    notes.append(
                        f"offline L{level} {old['model']} {field}: "
                        f"deck {old[field]} vs runs {fresh[field]}"
                    )
    for level, block in deck["live"]["levels"].items():
        for i, old in enumerate(block["rows"]):
            fresh = new["live"]["levels"][level]["rows"][i]
            if old["reached"] != fresh["reached"]:
                notes.append(
                    f"live L{level} {deck['live']['policies'][i]}: "
                    f"deck {old['reached']} vs runs {fresh['reached']}"
                )
    for old in deck.get("floors", []):
        fresh = next(
            (r for r in new["floors"]["1"]["connectome"] if r["name"] == old["name"]), None
        )
        if fresh and fresh["inView"] != old["inView"]:
            notes.append(
                f"floors L1 {old['name']} inView: "
                f"deck {old['inView']} vs pooled runs {fresh['inView']}"
            )
    return notes


def main() -> None:
    off = offline()
    new = {
        "offline": off,
        "live": live(),
        "floors": floors(),
        "direction3d": direction_skill(off),
        "saliency": saliency(),
        "strictFalseAlarms": strict_false_alarms(),
        "ablations": ablations(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")
    for note in cross_check(new) or ["cross-check: the deck's current numbers match the runs"]:
        print(note)


if __name__ == "__main__":
    main()
