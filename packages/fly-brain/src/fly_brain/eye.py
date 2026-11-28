"""The fly's eye: one lattice for every eye fly-brain builds (endgame E1c).

fly-vision's default lattice, with this fly's pale/yellow map: the subtypes of the ommatidia
whose connectome column holds a reconstructed R7 or R8 of known subtype
(``connectome.eye_subtypes``, written by ``fly-brain derive-eye-subtypes`` to
``eye_maps/male-cns-v1-subtypes.json``). Directions, the dorsal rim and every other ommatidium are
fly-vision's.

Every eye, layout and cache in fly-brain is built from ``fly_lattice()``. The layout ID includes
the lattice hash, so a cache built with another map does not match.
"""

import json
from dataclasses import replace
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import numpy as np

from fly_vision.lattice import SUBTYPES, Lattice, default_lattice, validate_lattice

SUBTYPE_MAP = "male-cns-v1-subtypes.json"


def subtype_map_path() -> Path:
    return Path(str(files("fly_brain") / "eye_maps" / SUBTYPE_MAP))


def lattice_with_subtypes(path: Path) -> Lattice:
    """fly-vision's default lattice with the subtypes in ``path`` (``derive-eye-subtypes``)."""
    lattice = default_lattice()
    values = cast(dict[str, Any], json.loads(Path(path).read_text()))
    subtypes = [str(value) for value in cast(list[Any], values["subtypes"])]
    if int(values["site_count"]) != lattice.subtype.size or len(subtypes) != lattice.subtype.size:
        raise ValueError(
            f"{path} has {len(subtypes)} sites; the lattice has {lattice.subtype.size}"
        )
    if values["lattice_version"] != lattice.version:
        raise ValueError(f"{path} was made for lattice {values['lattice_version']}")
    if set(subtypes) - set(SUBTYPES):
        raise ValueError(f"{path} has unknown subtypes")
    mapped = replace(lattice, subtype=np.asarray(subtypes, dtype="<U13"))
    validate_lattice(mapped)
    return mapped


@cache
def fly_lattice() -> Lattice:
    """The lattice every fly-brain eye uses: fly-vision's, with this fly's subtype map."""
    return lattice_with_subtypes(subtype_map_path())
