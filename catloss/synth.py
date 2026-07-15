"""Synthetic hazard generator, so the pipeline runs with no external data.

Produces a plausible :class:`~catloss.hazard.HazardEventSet` for a given
portfolio and peril: a set of stochastic events, each with an epicentre, a
severity, an annual rate (rarer events are more severe), and a spatially
correlated footprint that decays with distance from the epicentre.  It is not a
real hazard model -- it exists to exercise and demonstrate the loss engine.  In
production you would replace it with footprints from a real hazard model (e.g.
the sibling PSHA engine for earthquake, or IBTrACS-derived wind fields).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .exposure import Portfolio
from .hazard import HazardEventSet
from .perils import get_peril

# Footprint decay length (km) by peril -- how far damaging intensity reaches.
_DECAY_KM = {"earthquake": 60.0, "tropical_cyclone": 120.0, "flood": 15.0}
# Default expected number of events per year for the whole set.
_ANNUAL_FREQ = {"earthquake": 0.2, "tropical_cyclone": 0.6, "flood": 1.2}

_EARTH_R = 6371.0


def _haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    d = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return _EARTH_R * 2 * np.arcsin(np.sqrt(np.clip(d, 0, 1)))


def generate_synthetic_event_set(
    portfolio: Portfolio,
    peril: str,
    n_events: int = 500,
    annual_frequency: Optional[float] = None,
    seed: Optional[int] = None,
) -> HazardEventSet:
    """Generate a synthetic event set with footprints over the portfolio."""
    rng = np.random.default_rng(seed)
    pinfo = get_peril(peril)
    decay = _DECAY_KM.get(peril, 50.0)
    total_freq = annual_frequency if annual_frequency is not None else \
        _ANNUAL_FREQ.get(peril, 0.5)

    alon = portfolio.longitudes
    alat = portfolio.latitudes
    # Epicentres in a box padded around the portfolio footprint.
    pad_lon = max((alon.max() - alon.min()) * 0.5, 1.0)
    pad_lat = max((alat.max() - alat.min()) * 0.5, 1.0)
    ev_lon = rng.uniform(alon.min() - pad_lon, alon.max() + pad_lon, n_events)
    ev_lat = rng.uniform(alat.min() - pad_lat, alat.max() + pad_lat, n_events)

    # Severity in [0, 1]; skewed toward small events.
    severity = rng.beta(1.6, 4.0, n_events)

    # Rates: rarer for more severe events, normalised to the target frequency.
    weights = np.exp(-3.0 * severity)
    rates = total_freq * weights / weights.sum()

    # Footprints: peak intensity at epicentre, Gaussian decay with distance,
    # times log-normal noise for footprint roughness.
    peak = pinfo.typical_max * (0.25 + 0.75 * severity)  # (E,)
    dist = _haversine_km(
        ev_lon[:, None], ev_lat[:, None], alon[None, :], alat[None, :]
    )  # (E, A)
    shape = np.exp(-0.5 * (dist / decay) ** 2)
    noise = np.exp(rng.normal(0.0, 0.2, size=dist.shape))
    intensity = peak[:, None] * shape * noise
    intensity = np.clip(intensity, 0.0, pinfo.typical_max * 1.2)

    return HazardEventSet(
        peril=peril,
        imt=pinfo.imt,
        unit=pinfo.unit,
        rates=rates,
        intensity=intensity,
        asset_ids=portfolio.asset_ids,
    )


def make_demo_portfolio(seed: int = 0, n: int = 40) -> Portfolio:
    """A small, geographically clustered demo portfolio (California-ish)."""
    from .exposure import Asset

    rng = np.random.default_rng(seed)
    constructions = ["wood", "masonry", "reinforced_concrete", "steel"]
    occupancies = ["residential", "commercial", "industrial"]
    assets = []
    for i in range(n):
        lat = float(37.4 + rng.normal(0, 0.25))
        lon = float(-121.9 + rng.normal(0, 0.25))
        value = float(np.round(rng.lognormal(mean=np.log(2_000_000), sigma=0.8), -3))
        con = constructions[rng.integers(len(constructions))]
        assets.append(Asset(
            asset_id=f"LOC{i+1:03d}",
            latitude=lat, longitude=lon, value=value,
            construction=con,
            occupancy=occupancies[rng.integers(len(occupancies))],
            deductible=float(np.round(value * 0.05, -3)),
            limit=float(value * 0.9),
            share=1.0,
        ))
    return Portfolio(name="demo_portfolio", currency="USD", assets=assets)
