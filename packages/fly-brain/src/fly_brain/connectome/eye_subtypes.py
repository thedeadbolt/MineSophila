"""The eye's pale/yellow map from this fly's reconstructed R7 and R8 (endgame E1c).

fly-vision draws each ommatidium's subtype at random: 30% pale, 70% yellow, with dorsal yellow
in the dorsal third and the dorsal rim by elevation. MaleCNS v1.0 has this fly's own pattern in
its R7p, R7y, R8p and R8y cells. Against the random draw, only 53% of them sat on an ommatidium
of their own subtype (chance), so half received the other opsin's signal.

Each ommatidium matched to a column holding a reconstructed R7 or R8 of known subtype takes that
subtype:
- p → ``pale``;
- y → ``dorsal_yellow`` in fly-vision's dorsal zone, ``yellow`` below it;
- if the column's R7 and R8 disagree, the R7's (counted as a conflict);
- the dorsal rim (``dra``) is kept as fly-vision places it: it anchors the alignment;
- a rim cell (d) on a non-rim ommatidium leaves it as drawn (counted).

Every other ommatidium keeps fly-vision's draw.
"""

from collections.abc import Mapping, Sequence

#: A site's reconstructed subtypes: (R7 letter, R8 letter), each p, y, d or None.
Observed = tuple[str | None, str | None]


def apply_reconstructed_subtypes(
    default: Sequence[str],
    elevation_deg: Sequence[float],
    observed: Mapping[int, Observed],
) -> tuple[list[str], dict[str, int]]:
    """The eye's subtypes with ``observed`` applied (site index -> its column's R7 and R8
    subtype letters), and counts of what was done. The dorsal zone starts at the lowest
    elevation fly-vision gave a ``dorsal_yellow`` ommatidium."""
    subtypes = [str(value) for value in default]
    dorsal = [e for e, s in zip(elevation_deg, subtypes, strict=True) if s == "dorsal_yellow"]
    dorsal_from = min(dorsal) if dorsal else float("inf")
    counts: dict[str, int] = dict.fromkeys(
        (
            "set_from_reconstruction",
            "changed",
            "conflicts",
            "rim_kept",
            "rim_cell_off_rim",
            "kept_as_drawn",
        ),
        0,
    )
    for site, drawn in enumerate(default):
        if site not in observed:
            if drawn != "dra":
                counts["kept_as_drawn"] += 1
            continue
        if drawn == "dra":
            counts["rim_kept"] += 1
            continue
        r7, r8 = observed[site]
        if r7 is not None and r8 is not None and r7 != r8:
            counts["conflicts"] += 1
        letter = r7 if r7 is not None else r8
        if letter == "d":
            counts["rim_cell_off_rim"] += 1
            counts["kept_as_drawn"] += 1
            continue
        if letter == "p":
            chosen = "pale"
        elif letter == "y":
            chosen = "dorsal_yellow" if elevation_deg[site] >= dorsal_from else "yellow"
        else:
            counts["kept_as_drawn"] += 1
            continue
        counts["set_from_reconstruction"] += 1
        if chosen != drawn:
            counts["changed"] += 1
        subtypes[site] = chosen
    return subtypes, counts
