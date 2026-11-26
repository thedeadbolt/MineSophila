"""Small helpers shared by the fly-brain commands."""

import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np

#: Data moved aside by the 2026-11-25 reset; results must not rest on it (audit 14).
DEFAULT_ARCHIVE_ROOT = "/mnt/fastvault/minesophila/archive"


def archive_root() -> Path:
    """The archive folder, ``FLY_BRAIN_ARCHIVE_ROOT`` or ``DEFAULT_ARCHIVE_ROOT``."""
    return Path(os.environ.get("FLY_BRAIN_ARCHIVE_ROOT", DEFAULT_ARCHIVE_ROOT)).resolve()


def _paths(value: object) -> Iterator[Path]:
    if isinstance(value, Path):
        yield value
    elif isinstance(value, list | tuple):
        for item in cast(list[object], value):
            yield from _paths(item)


def _json_strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in cast(dict[str, object], value).values():
            yield from _json_strings(item)
    elif isinstance(value, list):
        for item in cast(list[object], value):
            yield from _json_strings(item)


def refuse_archived_paths(args: argparse.Namespace) -> None:
    """Refuse any path argument, or path inside a JSON config argument, under the archive.

    ``--allow-archived`` lets them through, for a command that is meant to read old data."""
    if getattr(args, "allow_archived", False):
        return
    root = archive_root()
    found: list[str] = []
    for path in (p for value in vars(args).values() for p in _paths(value)):
        if path.resolve().is_relative_to(root):
            found.append(str(path))
        elif path.suffix == ".json" and path.is_file():
            try:
                values: Any = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            found += [
                f"{text} (in {path})"
                for text in _json_strings(values)
                if text.startswith("/") and Path(text).resolve().is_relative_to(root)
            ]
    if found:
        raise ValueError(
            f"these paths are in the archive ({root}): {', '.join(found)}; results must not "
            "rest on archived data. Pass --allow-archived to use them on purpose"
        )


def named_option(value: str, option: str) -> tuple[str, str]:
    name, separator, rest = value.partition("=")
    if not separator or not name or not rest:
        raise ValueError(f"{option} must have the form NAME=VALUE, got {value!r}")
    return name, rest


def balanced_threshold(probabilities: np.ndarray, truth: np.ndarray) -> float:
    best_threshold, best_score = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = probabilities >= threshold
        recall = float(np.mean(predicted[truth])) if truth.any() else 0.0
        specificity = float(np.mean(~predicted[~truth])) if (~truth).any() else 0.0
        score = (recall + specificity) / 2.0
        if score > best_score:
            best_threshold, best_score = float(threshold), score
    return best_threshold


ACTION_NAMES = ("forward", "strafe", "turn_rate", "pitch_rate", "jump", "delay_ticks")


COMPARED_ACTION_COLUMNS = (0, 2, 3)


def mean_or_none(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
