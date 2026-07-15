import numpy as np

from catloss import (
    generate_synthetic_event_set,
    get_scenario,
    make_demo_portfolio,
    parse_exposure,
    run_loss,
)


def test_climate_increases_flood_loss():
    pf = make_demo_portfolio(seed=2, n=50)
    fl = generate_synthetic_event_set(pf, "flood", n_events=600, seed=2)
    base = run_loss(pf, fl, sim_years=80_000, rng=np.random.default_rng(0))
    scen = get_scenario("flood", "SSP5-8.5", 2100)
    fut = run_loss(pf, scen.apply(fl), sim_years=80_000, rng=np.random.default_rng(0))
    assert fut.aal > base.aal  # warming raises flood AAL


def test_earthquake_not_climate_conditioned():
    scen = get_scenario("earthquake", "SSP5-8.5", 2100)
    assert scen.frequency_multiplier == 1.0
    assert scen.intensity_multiplier == 1.0


def test_heuristic_parser_extracts_fields():
    txt = ("12-storey reinforced concrete office, built 2004, $85M, 37.79N 122.40W; "
           "wooden home $750k at 37.42, -122.14")
    pf = parse_exposure(txt, use_llm=False)
    assert len(pf) == 2
    a = pf.assets[0]
    assert a.construction == "reinforced_concrete"
    assert a.occupancy == "commercial"
    assert a.value == 85_000_000
    assert a.num_stories == 12
    assert a.year_built == 2004
    assert abs(a.latitude - 37.79) < 1e-6 and abs(a.longitude + 122.40) < 1e-6


def test_warehouse_is_industrial_not_residential():
    pf = parse_exposure("Masonry warehouse, USD 6 million, 37.33N 121.89W", use_llm=False)
    assert len(pf) == 1
    assert pf.assets[0].occupancy == "industrial"
    assert pf.assets[0].construction == "masonry"
