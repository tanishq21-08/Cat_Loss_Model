"""Hazard representation: a stochastic event set with footprints.

A catastrophe model's hazard input is an *event set*: a large collection of
possible events, each with an annual rate of occurrence and a *footprint* -- the
intensity it produces at every exposed location.  We store this compactly as:

* ``rates``      -- annual frequency of each event, shape ``(n_events,)``
* ``intensity``  -- intensity at each asset, shape ``(n_events, n_assets)``

This is exactly the "user-supplied hazard layer" the engine consumes, and it is
peril-agnostic: the numbers in ``intensity`` are PGA for earthquake, gust speed
for cyclone, depth for flood, etc., as recorded by ``imt``/``unit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass
class HazardEventSet:
    """Stochastic event set with per-asset intensity footprints."""

    peril: str
    imt: str
    unit: str
    rates: np.ndarray          # (n_events,)
    intensity: np.ndarray      # (n_events, n_assets)
    asset_ids: Sequence[str]
    event_ids: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.rates = np.asarray(self.rates, float)
        self.intensity = np.asarray(self.intensity, float)
        if self.intensity.ndim != 2:
            raise ValueError("intensity must be 2-D (n_events, n_assets)")
        if self.intensity.shape[0] != self.rates.shape[0]:
            raise ValueError("rates and intensity disagree on n_events")
        if self.intensity.shape[1] != len(self.asset_ids):
            raise ValueError("intensity and asset_ids disagree on n_assets")
        if self.event_ids is None:
            self.event_ids = np.arange(self.n_events)

    @property
    def n_events(self) -> int:
        return self.intensity.shape[0]

    @property
    def n_assets(self) -> int:
        return self.intensity.shape[1]

    @property
    def annual_event_rate(self) -> float:
        """Expected number of events per year across the whole set."""
        return float(self.rates.sum())

    def scaled(
        self,
        frequency_multiplier: float = 1.0,
        intensity_multiplier: float = 1.0,
    ) -> "HazardEventSet":
        """Return a copy with rates and/or intensities scaled.

        Used by climate conditioning to shift how *often* and how *hard* events
        strike under a future scenario.
        """
        return HazardEventSet(
            peril=self.peril,
            imt=self.imt,
            unit=self.unit,
            rates=self.rates * frequency_multiplier,
            intensity=self.intensity * intensity_multiplier,
            asset_ids=list(self.asset_ids),
            event_ids=None if self.event_ids is None else np.array(self.event_ids),
        )
