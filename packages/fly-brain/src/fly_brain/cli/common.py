"""Small helpers shared by the fly-brain commands."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np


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
