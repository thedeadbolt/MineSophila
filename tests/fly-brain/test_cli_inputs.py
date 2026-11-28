import json
from pathlib import Path

import numpy as np
import pytest

from fly_brain.cli import main
from fly_brain.cli.inputs import (
    cached_sensor_layout,
    default_sensor_layout,
    sensor_layout,
)
from fly_brain.datasets import CachedStillDataset
from fly_vision.config import FlyVisionConfig, config_hash
from fly_vision.lattice import lattice_hash
from fly_vision.projection import to_unit

CONFIGS = Path(__file__).parents[2] / "packages" / "fly-brain" / "configs"


def stills_cache(layout_id: str, directions: np.ndarray) -> CachedStillDataset:
    sites = directions.shape[0]
    return CachedStillDataset(
        activations=np.zeros((1, sites, 3), np.float32),
        valid=np.ones(sites, bool),
        coverage=np.zeros((1, sites), np.float32),
        directions=directions,
        scene_ids=("s",),
        sample_ids=("a",),
        splits=("train",),
        metadata={"layout_id": layout_id, "sensor_config_hash": config_hash(FlyVisionConfig())},
    )


def test_the_sensor_layout_comes_from_the_fly_lattice_without_a_stills_cache() -> None:
    # Audit 14: the eye layout needs no cached stills dataset. Endgame E1c: it is the fly
    # lattice (fly-vision's, with this fly's pale/yellow map).
    from fly_brain.eye import fly_lattice

    lattice = fly_lattice()
    vision = config_hash(FlyVisionConfig())

    layout = default_sensor_layout()

    assert layout.layout_id == f"{lattice.version}:{lattice_hash(lattice)}:{vision}"
    assert layout.config_hash == vision
    np.testing.assert_array_equal(layout.site_ids, lattice.ommatidium_id)
    assert list(layout.ommatidium_subtypes) == lattice.subtype.tolist()
    np.testing.assert_allclose(
        layout.directions,
        to_unit(lattice.direction_deg[:, 0], lattice.direction_deg[:, 1]),
        atol=1e-6,
    )
    cached = cached_sensor_layout([stills_cache(layout.layout_id, layout.directions)])
    assert cached.layout_id == layout.layout_id
    assert sensor_layout(None).layout_id == layout.layout_id


def test_a_given_layout_cache_must_match_the_default_layout(tmp_path: Path) -> None:
    layout = default_sensor_layout()
    path = tmp_path / "stills.npz"
    stills_cache("another-eye", layout.directions).save(path)

    with pytest.raises(ValueError, match="layout"):
        sensor_layout(path)


def test_archived_inputs_are_refused_unless_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "archive"
    (archive / "old").mkdir(parents=True)
    monkeypatch.setenv("FLY_BRAIN_ARCHIVE_ROOT", str(archive))
    archived = archive / "old" / "clips.fly-brain.npz"

    code = main(["merge-clip-caches", str(archived), "--out", str(tmp_path / "merged.npz")])

    assert code == 1
    assert "--allow-archived" in capsys.readouterr().err
    # Named on purpose, the archived path gets past the guard (and then fails to load).
    code = main(
        [
            "--allow-archived",
            "merge-clip-caches",
            str(archived),
            "--out",
            str(tmp_path / "merged.npz"),
        ]
    )
    assert "--allow-archived" not in capsys.readouterr().err


def test_archived_paths_inside_a_config_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "archive"
    archive.mkdir()
    monkeypatch.setenv("FLY_BRAIN_ARCHIVE_ROOT", str(archive))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": {"checkpoint": str(archive / "old.npz")}}))

    code = main(
        [
            "train-recurrent-actions",
            str(tmp_path / "c.npz"),
            *("--config", str(config), "--report", str(tmp_path / "r.json")),
            *("--checkpoint", str(tmp_path / "c.npz")),
        ]
    )

    assert code == 1
    assert "--allow-archived" in capsys.readouterr().err


def test_no_config_writes_into_an_archived_folder() -> None:
    moved = ("/minesophila/archive/", "/minesophila/pilot/", "/minesophila/student")
    for path in CONFIGS.glob("*.json"):
        text = path.read_text()
        assert not any(name in text for name in moved), path.name
