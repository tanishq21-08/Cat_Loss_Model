import numpy as np

from catloss import (
    average_annual_loss,
    compute_event_losses,
    generate_synthetic_event_set,
    make_demo_portfolio,
    run_loss,
    simulate_year_loss_table,
)
from catloss.engine import occurrence_exceedance_frequency


def _setup(peril="earthquake", seed=3):
    pf = make_demo_portfolio(seed=seed, n=50)
    es = generate_synthetic_event_set(pf, peril, n_events=600, seed=seed)
    return pf, es


def test_aal_equals_rate_weighted_mean():
    pf, es = _setup()
    ev = compute_event_losses(pf, es)
    aal = average_annual_loss(ev)
    assert abs(aal - float(np.sum(ev.rates * ev.mean_loss))) < 1e-6
    assert aal > 0


def test_ylt_mean_matches_analytical_aal():
    """E[annual aggregate loss] must converge to the analytical AAL."""
    pf, es = _setup()
    ev = compute_event_losses(pf, es)
    aal = average_annual_loss(ev)
    ylt = simulate_year_loss_table(
        ev, n_years=200_000, secondary_uncertainty=True,
        rng=np.random.default_rng(0),
    )
    mc_aal = ylt.aggregate.mean()
    assert abs(mc_aal / aal - 1.0) < 0.05  # within 5%


def test_return_period_loss_monotonic_and_ordering():
    pf, es = _setup()
    res = run_loss(pf, es, sim_years=100_000, rng=np.random.default_rng(1))
    oep = [res.return_period_loss(t, "OEP") for t in (25, 100, 500)]
    aep = [res.return_period_loss(t, "AEP") for t in (25, 100, 500)]
    # Losses increase with return period.
    assert oep[0] < oep[1] < oep[2]
    assert aep[0] < aep[1] < aep[2]
    # Aggregate (AEP) >= occurrence (OEP) at the same return period.
    for t in (25, 100, 500):
        assert res.return_period_loss(t, "AEP") >= res.return_period_loss(t, "OEP") - 1e-6


def test_secondary_uncertainty_widens_tail():
    """Turning on secondary uncertainty should not shrink the tail loss."""
    pf, es = _setup()
    ev = compute_event_losses(pf, es)
    ylt_off = simulate_year_loss_table(ev, 100_000, False, np.random.default_rng(5))
    ylt_on = simulate_year_loss_table(ev, 100_000, True, np.random.default_rng(5))
    assert ylt_on.return_period_loss(500, "OEP") >= \
        ylt_off.return_period_loss(500, "OEP") * 0.95


def test_exceedance_frequency_curve_shape():
    pf, es = _setup()
    ev = compute_event_losses(pf, es)
    loss, rate = occurrence_exceedance_frequency(ev)
    assert np.all(np.diff(loss) <= 1e-6)   # losses sorted descending
    assert np.all(np.diff(rate) >= -1e-12)  # cumulative rate increases
