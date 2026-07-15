"""Peril registry.

The engine is *peril-agnostic*: the loss pipeline (hazard -> vulnerability ->
exposure -> financial) is identical for every peril.  What changes between
perils is only the intensity measure (its name and units) and the set of
vulnerability curves.  This module records the intensity metadata; the
vulnerability library keys its curves on the same peril identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Peril:
    """Metadata describing a peril's intensity measure."""

    key: str
    label: str
    imt: str  # intensity measure type
    unit: str
    # A representative intensity scale, useful for synthetic footprints / plots.
    typical_min: float
    typical_max: float


# Built-in perils.  Add more here (wildfire, hail, storm surge, ...) and supply
# matching vulnerability curves in ``vulnerability.py``.
PERILS: dict[str, Peril] = {
    "earthquake": Peril(
        "earthquake", "Earthquake (shaking)", "PGA", "g", 0.0, 2.0
    ),
    "tropical_cyclone": Peril(
        "tropical_cyclone", "Tropical cyclone (wind)", "gust_3s", "m/s", 0.0, 90.0
    ),
    "flood": Peril(
        "flood", "Flood (inundation)", "depth", "m", 0.0, 6.0
    ),
}


def get_peril(key: str) -> Peril:
    if key not in PERILS:
        raise KeyError(
            f"unknown peril {key!r}; available: {sorted(PERILS)}"
        )
    return PERILS[key]


def list_perils() -> list[Peril]:
    return list(PERILS.values())
