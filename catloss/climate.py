"""Climate conditioning under IPCC SSP scenarios.

Climate change shifts *how often* and *how hard* weather-driven perils strike.
We model this as two multipliers applied to a hazard event set:

* ``frequency_multiplier`` -- scales event rates (more/fewer events per year)
* ``intensity_multiplier`` -- scales footprint intensities (stronger/weaker)

Re-running the loss engine on the scaled event set gives climate-conditioned
AAL and EP curves.  The multipliers below are **illustrative placeholders** that
encode the *direction and rough magnitude* of published projections (e.g. more
intense tropical cyclones and heavier flooding under higher-emissions SSPs);
seismic hazard is not climate-driven, so earthquake multipliers are 1.0.  For
real work, replace these with values derived from downscaled climate models.

Scenarios follow the IPCC AR6 Shared Socioeconomic Pathways:
``SSP1-2.6`` (low emissions) ... ``SSP5-8.5`` (very high emissions).
"""

from __future__ import annotations

from dataclasses import dataclass

from .hazard import HazardEventSet


@dataclass(frozen=True)
class ClimateScenario:
    """A named climate adjustment for a peril at a time horizon."""

    peril: str
    ssp: str
    horizon: int
    frequency_multiplier: float
    intensity_multiplier: float

    @property
    def label(self) -> str:
        return f"{self.ssp} @ {self.horizon}"

    def apply(self, event_set: HazardEventSet) -> HazardEventSet:
        if event_set.peril != self.peril:
            raise ValueError(
                f"scenario is for {self.peril!r}, event set is {event_set.peril!r}"
            )
        return event_set.scaled(
            frequency_multiplier=self.frequency_multiplier,
            intensity_multiplier=self.intensity_multiplier,
        )


# (peril, ssp, horizon) -> (frequency_multiplier, intensity_multiplier).
# Illustrative only -- see module docstring.
_TABLE = {
    # Tropical cyclone: fewer-but-stronger storms; intensity rises with warming.
    ("tropical_cyclone", "SSP1-2.6", 2050): (0.98, 1.02),
    ("tropical_cyclone", "SSP2-4.5", 2050): (0.98, 1.04),
    ("tropical_cyclone", "SSP5-8.5", 2050): (0.97, 1.07),
    ("tropical_cyclone", "SSP1-2.6", 2100): (0.97, 1.03),
    ("tropical_cyclone", "SSP2-4.5", 2100): (0.96, 1.07),
    ("tropical_cyclone", "SSP5-8.5", 2100): (0.95, 1.13),
    # Flood: heavier extreme precipitation raises both frequency and depth.
    ("flood", "SSP1-2.6", 2050): (1.08, 1.05),
    ("flood", "SSP2-4.5", 2050): (1.15, 1.08),
    ("flood", "SSP5-8.5", 2050): (1.25, 1.12),
    ("flood", "SSP1-2.6", 2100): (1.12, 1.07),
    ("flood", "SSP2-4.5", 2100): (1.30, 1.15),
    ("flood", "SSP5-8.5", 2100): (1.55, 1.25),
}

SSPS = ("SSP1-2.6", "SSP2-4.5", "SSP5-8.5")
HORIZONS = (2050, 2100)


def get_scenario(peril: str, ssp: str, horizon: int) -> ClimateScenario:
    """Look up a built-in climate scenario.

    Earthquake (and any peril without a table entry) returns a no-op scenario
    (multipliers 1.0), since it is not climate-conditioned.
    """
    freq, inten = _TABLE.get((peril, ssp, horizon), (1.0, 1.0))
    return ClimateScenario(peril, ssp, horizon, freq, inten)
