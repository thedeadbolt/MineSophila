"""Run folders: one self-describing directory per experiment run ("save states").

A run folder holds ``config.json`` (a copy of the config used), ``manifest.json`` (command,
code revision, environment, input hashes, timing and a result summary), and whatever the run
writes (``report.json``, ``checkpoint.npz``, probes, logs). ``list_runs`` reads a directory of
them into rows for comparison.
"""

import hashlib
import json
import platform
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

_FORMAT = "fly-brain-run-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*arguments: str) -> str:
    try:
        return subprocess.run(
            ["git", *arguments], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _environment() -> dict[str, object]:
    environment: dict[str, object] = {
        "python": platform.python_version(),
        "host": platform.node(),
    }
    try:
        import jax

        environment["jax"] = jax.__version__
        environment["devices"] = [str(device) for device in jax.devices()]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType, reportUnknownMemberType]
    except Exception as error:  # pragma: no cover - reported, never fatal
        environment["jax_error"] = str(error)
    return environment


def start_run(
    run_dir: Path, command: Sequence[str], config: Path, inputs: Mapping[str, Path]
) -> dict[str, Any]:
    """Create ``run_dir``, copy the config and write the starting manifest."""
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        previous = cast(dict[str, Any], json.loads(manifest_path.read_text()))
        if previous.get("finished") is not None:
            raise FileExistsError(f"run folder {run_dir} already holds a finished run")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config, run_dir / "config.json")
    manifest: dict[str, Any] = {
        "format": _FORMAT,
        "name": run_dir.name,
        "command": list(command),
        "config_source": str(config),
        "git_revision": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "environment": _environment(),
        "inputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in inputs.items()
            if path.is_file()
        },
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "finished": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _summary(run_dir: Path) -> dict[str, float]:
    report_path = run_dir / "report.json"
    if not report_path.is_file():
        return {}
    report = cast(dict[str, Any], json.loads(report_path.read_text()))
    summary: dict[str, float] = {}
    # A split may have no frames of a kind (level 2's test split has no occluded frames), and
    # the report then holds null for it.
    test = cast(dict[str, Any], report.get("test") or {})
    if "presence_balanced_accuracy" in test:
        summary["presence"] = float(test["presence_balanced_accuracy"])
    for key, name in (("test_occluded", "occluded_deg"), ("test_visible", "visible_deg")):
        part = cast(dict[str, Any], report.get(key) or {})
        if "mean_bearing_error_deg" in part:
            summary[name] = float(part["mean_bearing_error_deg"])
    return summary


def finish_run(run_dir: Path, manifest: dict[str, Any], *, exit_code: int) -> dict[str, Any]:
    """Record the end time, exit code and a summary of ``report.json`` in the manifest."""
    finished = {
        **manifest,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "exit_code": exit_code,
        "summary": _summary(run_dir),
    }
    (run_dir / "manifest.json").write_text(json.dumps(finished, indent=2, sort_keys=True) + "\n")
    return finished


def list_runs(root: Path) -> list[dict[str, Any]]:
    """One row per run folder under ``root``, sorted by name."""
    rows: list[dict[str, Any]] = []
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = cast(dict[str, Any], json.loads(manifest_path.read_text()))
        if manifest.get("format") != _FORMAT:
            continue
        environment = cast(dict[str, Any], manifest.get("environment", {}))
        rows.append(
            {
                "name": manifest_path.parent.name,
                "started": manifest.get("started"),
                "finished": manifest.get("finished"),
                "git": str(manifest.get("git_revision", ""))[:7]
                + ("*" if manifest.get("git_dirty") else ""),
                "devices": ",".join(cast(list[str], environment.get("devices", []))),
                **cast(dict[str, float], manifest.get("summary", {})),
            }
        )
    return rows
