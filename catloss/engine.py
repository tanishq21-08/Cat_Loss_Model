"""The loss engine: exposure + hazard + vulnerability -> loss metrics.

Pipeline for every event ``e`` and asset ``a``:

1. intensity ``I[e,a]`` (from the hazard footprint)
2. mean damage ratio ``MDR = curve(I)`` and its CoV (vulnerability)
3. ground-up loss ``G = TIV * MDR`` (mean) with variance ``TIV^2 * Var(MDR)``
4. net loss = financial terms applied to ``G``
5. event loss ``L[e] = sum_a net[e,a]`` -> **Event Loss Table (ELT)**

From the ELT we derive:

* **AAL** -- average annual loss ``= sum_e rate_e * L_e``
* **OEF** -- occurrence exceedance frequency curve (analytical, from the ELT)
* **OEP / AEP** -- occurrence / aggregate exceedance-probability curves, from a
  Monte-Carlo **Year Loss Table** that also propagates secondary (damage)
  uncertainty via moment-matched log-normal per-occurrence sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .exposure import Portfolio
from .financial import apply_financial_terms, gearing_factor
from .hazard import HazardEventSet
from .vulnerability import DEFAULT_LIBRARY, VulnerabilityLibrary, _beta_variance


@dataclass
class EventLosses:
    """Per-event mean and standard deviation of loss, plus rates."""

    event_ids: np.ndarray
    rates: np.ndarray
    mean_loss: np.ndarray
    sd_loss: np.ndarray

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "event_id": self.event_ids,
            "rate": self.rates,
            "mean_loss": self.mean_loss,
            "sd_loss": self.sd_loss,
        })


def compute_event_losses(
    portfolio: Portfolio,
    event_set: HazardEventSet,
    library: VulnerabilityLibrary = DEFAULT_LIBRARY,
) -> EventLosses:
    """Roll intensity footprints up to a per-event loss distribution."""
    if event_set.n_assets != len(portfolio):
        raise ValueError("event set and portfolio disagree on number of assets")

    tiv = portfolio.values                       # (A,)
    construction = np.array(portfolio.taxonomy_keys())
    intensity = event_set.intensity              # (E, A)

    mdr = np.zeros_like(intensity)
    var_mdr = np.zeros_like(intensity)

    # Evaluate curves construction-group at a time (vectorised over events).
    for con in np.unique(construction):
        cols = np.where(construction == con)[0]
        curve = library.get(event_set.peril, str(con))
        sub = intensity[:, cols]
        m = curve.mdr(sub)
        v = _beta_variance(m, curve.cov(sub))
        mdr[:, cols] = m
        var_mdr[:, cols] = v

    ground_up_mean = mdr * tiv                    # (E, A)
    ground_up_var = var_mdr * tiv**2

    net_mean = apply_financial_terms(
        ground_up_mean, portfolio.deductibles, portfolio.limits, portfolio.shares
    )
    gearing = gearing_factor(ground_up_mean, net_mean)
    net_var = ground_up_var * gearing**2

    # Aggregate over assets assuming inter-asset independence within an event.
    event_mean = net_mean.sum(axis=1)             # (E,)
    event_sd = np.sqrt(net_var.sum(axis=1))
    return EventLosses(
        event_ids=np.asarray(event_set.event_ids),
        rates=event_set.rates,
        mean_loss=event_mean,
        sd_loss=event_sd,
    )


def average_annual_loss(losses: EventLosses) -> float:
    """AAL = sum of rate * mean loss over all events."""
    return float(np.sum(losses.rates * losses.mean_loss))


def occurrence_exceedance_frequency(losses: EventLosses):
    """Analytical loss exceedance-frequency curve from the ELT.

    Returns ``(loss_levels, exceedance_rate)`` where ``exceedance_rate[i]`` is
    the annual rate of an event whose mean loss exceeds ``loss_levels[i]``.
    Sorted by descending loss so rate increases monotonically.
    """
    order = np.argsort(losses.mean_loss)[::-1]
    loss_sorted = losses.mean_loss[order]
    rate_sorted = losses.rates[order]
    cum_rate = np.cumsum(rate_sorted)
    # Keep only positive-loss events.
    keep = loss_sorted > 0
    return loss_sorted[keep], cum_rate[keep]


def _lognormal_samples(mean, sd, rng):
    """Sample from a log-normal matched to the given mean and sd (0 -> 0)."""
    mean = np.asarray(mean, float)
    sd = np.asarray(sd, float)
    out = np.zeros_like(mean)
    pos = mean > 0
    m = mean[pos]
    s = sd[pos]
    sigma2 = np.log1p((s / m) ** 2)
    mu = np.log(m) - 0.5 * sigma2
    out[pos] = np.exp(rng.normal(mu, np.sqrt(sigma2)))
    return out


@dataclass
class YearLossTable:
    """Simulated annual aggregate and maximum-occurrence losses."""

    aggregate: np.ndarray   # (n_years,) total loss each year
    occurrence: np.ndarray  # (n_years,) largest single-event loss each year
    n_years: int

    def ep_curve(self, kind: str = "OEP", n_points: int = 200):
        """Exceedance-probability curve.

        Returns ``(annual_prob, loss)`` with ``annual_prob`` decreasing.
        ``kind='OEP'`` uses the annual maximum event loss; ``'AEP'`` uses the
        annual aggregate.
        """
        data = self.occurrence if kind.upper() == "OEP" else self.aggregate
        s = np.sort(data)[::-1]
        prob = np.arange(1, len(s) + 1) / (len(s) + 1)
        # Downsample to n_points for a compact curve.
        idx = np.unique(np.linspace(0, len(s) - 1, n_points).astype(int))
        return prob[idx], s[idx]

    def return_period_loss(self, return_period: float, kind: str = "OEP") -> float:
        """Loss for a given return period (percentile of the annual series)."""
        data = self.occurrence if kind.upper() == "OEP" else self.aggregate
        q = 1.0 - 1.0 / return_period
        return float(np.quantile(data, q))


def simulate_year_loss_table(
    losses: EventLosses,
    n_years: int = 100_000,
    secondary_uncertainty: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> YearLossTable:
    """Monte-Carlo Year Loss Table from an ELT.

    Each event occurs a Poisson number of times per year (rate = annual
    frequency).  Each occurrence's loss is either its mean (if
    ``secondary_uncertainty`` is False) or a log-normal draw matched to the
    event's mean and sd.  Aggregated per year for AEP, maximised for OEP.
    """
    rng = np.random.default_rng() if rng is None else rng
    rates = losses.rates
    mean_loss = losses.mean_loss
    sd_loss = losses.sd_loss
    n_events = len(rates)

    counts = rng.poisson(np.broadcast_to(rates, (n_years, n_events)))
    year_idx, event_idx = np.nonzero(counts)
    k = counts[year_idx, event_idx]

    aggregate = np.zeros(n_years)
    occurrence = np.zeros(n_years)
    if year_idx.size:
        occ_year = np.repeat(year_idx, k)
        occ_event = np.repeat(event_idx, k)
        if secondary_uncertainty:
            occ_loss = _lognormal_samples(
                mean_loss[occ_event], sd_loss[occ_event], rng
            )
        else:
            occ_loss = mean_loss[occ_event]
        np.add.at(aggregate, occ_year, occ_loss)
        np.maximum.at(occurrence, occ_year, occ_loss)

    return YearLossTable(aggregate=aggregate, occurrence=occurrence, n_years=n_years)


@dataclass
class LossResult:
    """Bundled loss metrics for a portfolio / event set."""

    aal: float
    total_tiv: float
    event_losses: EventLosses
    ylt: YearLossTable
    currency: str = "USD"

    @property
    def aal_ratio(self) -> float:
        """AAL as a fraction of total insured value (the 'pure premium' rate)."""
        return self.aal / self.total_tiv if self.total_tiv else float("nan")

    def return_period_loss(self, return_period: float, kind: str = "OEP") -> float:
        return self.ylt.return_period_loss(return_period, kind)

    def summary(self, return_periods=(10, 25, 50, 100, 250, 500, 1000)) -> pd.DataFrame:
        rows = []
        for tr in return_periods:
            rows.append({
                "return_period": tr,
                "OEP": self.ylt.return_period_loss(tr, "OEP"),
                "AEP": self.ylt.return_period_loss(tr, "AEP"),
            })
        return pd.DataFrame(rows)


def run_loss(
    portfolio: Portfolio,
    event_set: HazardEventSet,
    library: VulnerabilityLibrary = DEFAULT_LIBRARY,
    secondary_uncertainty: bool = True,
    sim_years: int = 100_000,
    rng: Optional[np.random.Generator] = None,
) -> LossResult:
    """Run the full loss pipeline and return AAL + EP metrics."""
    ev = compute_event_losses(portfolio, event_set, library)
    aal = average_annual_loss(ev)
    ylt = simulate_year_loss_table(ev, sim_years, secondary_uncertainty, rng)
    return LossResult(
        aal=aal,
        total_tiv=portfolio.total_tiv,
        event_losses=ev,
        ylt=ylt,
        currency=portfolio.currency,
    )
