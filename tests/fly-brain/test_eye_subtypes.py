"""Endgame E1c: the eye's pale/yellow map comes from this fly's reconstructed R7 and R8."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from fly_brain.connectome.eye_subtypes import apply_reconstructed_subtypes
from fly_brain.eye import fly_lattice, lattice_with_subtypes

SRC = Path(__file__).resolve().parents[2] / "packages" / "fly-brain" / "src" / "fly_brain"


def test_reconstructed_cells_set_their_ommatidiums_subtype() -> None:
    default = ["yellow", "pale", "dorsal_yellow", "pale", "dra", "yellow", "pale"]
    elevation = [0.0, 0.0, 40.0, 40.0, 70.0, 0.0, 0.0]
    observed = {
        0: ("p", None),  # yellow -> pale
        1: (None, "y"),  # pale -> yellow (below the dorsal zone)
        3: ("y", "y"),  # pale -> dorsal yellow (in the dorsal zone)
        4: ("p", None),  # the dorsal rim stays
        5: ("p", "y"),  # R7 and R8 disagree: the R7's, counted
        6: ("d", None),  # a rim cell off the rim: kept as drawn, counted
    }
    subtypes, counts = apply_reconstructed_subtypes(default, elevation, observed)
    assert subtypes == ["pale", "yellow", "dorsal_yellow", "dorsal_yellow", "dra", "pale", "pale"]
    assert counts == {
        "set_from_reconstruction": 4,
        "changed": 4,
        "conflicts": 1,
        "rim_kept": 1,
        "rim_cell_off_rim": 1,
        "kept_as_drawn": 2,
    }


def test_the_dorsal_zone_is_read_from_the_default_lattice() -> None:
    # Dorsal yellow begins at 30 degrees in this lattice: a yellow cell at 30 is dorsal.
    default = ["dorsal_yellow", "pale", "pale"]
    subtypes, _ = apply_reconstructed_subtypes(
        default, [30.0, 30.0, 29.0], {1: ("y", None), 2: ("y", None)}
    )
    assert subtypes == ["dorsal_yellow", "dorsal_yellow", "yellow"]


def test_the_lattice_takes_the_map_and_refuses_one_for_another_lattice(tmp_path: Path) -> None:
    from fly_vision.lattice import default_lattice

    base = default_lattice()
    subtypes = ["pale" if s == "yellow" else str(s) for s in base.subtype.tolist()]
    good = tmp_path / "map.json"
    good.write_text(
        json.dumps(
            {"lattice_version": base.version, "site_count": len(subtypes), "subtypes": subtypes}
        )
    )
    lattice = lattice_with_subtypes(good)
    assert lattice.subtype.tolist() == subtypes
    np.testing.assert_array_equal(lattice.direction_deg, base.direction_deg)

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"lattice_version": base.version, "site_count": 3, "subtypes": ["pale"] * 3})
    )
    with pytest.raises(ValueError, match="sites"):
        lattice_with_subtypes(bad)


def test_the_packaged_map_is_this_flys() -> None:
    lattice = fly_lattice()
    from fly_vision.lattice import default_lattice

    assert lattice.subtype.size == default_lattice().subtype.size
    assert not np.array_equal(lattice.subtype, default_lattice().subtype)


def test_every_eye_in_fly_brain_uses_the_fly_lattice() -> None:
    allowed = {SRC / "eye.py", SRC / "cli" / "eye_subtypes.py"}
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if path not in allowed and re.search(r"\bdefault_lattice\(\)", path.read_text())
    ]
    assert offenders == []
