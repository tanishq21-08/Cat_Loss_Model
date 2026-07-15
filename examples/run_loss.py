"""End-to-end catastrophe loss demo.

    1. GenAI/heuristic parse a messy free-text exposure submission
    2. Build a demo portfolio + synthetic earthquake hazard event set
    3. Run the loss engine -> AAL and OEP/AEP return-period losses
    4. Re-run under IPCC SSP climate scenarios (flood, to show the effect)
    5. Write EP-curve figures to examples/output/

Run: ``python examples/run_loss.py``
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from catloss import (  # noqa: E402
    generate_synthetic_event_set,
    get_scenario,
    make_demo_portfolio,
    parse_exposure,
    run_loss,
)
from catloss import viz  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def money(x):
    for u, d in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= d:
            return f"${x/d:.2f}{u}"
    return f"${x:.0f}"


def main():
    os.makedirs(OUT, exist_ok=True)

    # 1. GenAI exposure parsing (offline heuristic unless OPENAI_API_KEY set) --
    submission = """
    Portfolio submission:
    - 12-storey reinforced concrete office tower, downtown, built 2004, TIV $85M, 37.79N 122.40W
    - Wooden residential home, $750k, 37.42, -122.14, built 1975
    - Masonry warehouse (industrial), USD 6.5 million, 37.33N 121.89W
    """
    parsed = parse_exposure(submission, use_llm=True)
    print(f"[1] Parsed {len(parsed)} assets via "
          f"'{getattr(parsed, '_parse_backend', 'heuristic')}' backend:")
    for a in parsed.assets:
        print(f"      {a.asset_id}: {a.construction}/{a.occupancy} "
              f"{money(a.value)} @({a.latitude}, {a.longitude})")

    # 2. Demo portfolio + synthetic hazard --------------------------------
    pf = make_demo_portfolio(seed=1, n=60)
    print(f"\n[2] Demo portfolio: {len(pf)} assets, total TIV = {money(pf.total_tiv)}")

    eq_set = generate_synthetic_event_set(pf, "earthquake", n_events=800, seed=7)
    print(f"    Earthquake event set: {eq_set.n_events} events, "
          f"{eq_set.annual_event_rate:.3f} events/yr expected")

    # 3. Loss metrics -----------------------------------------------------
    res = run_loss(pf, eq_set, sim_years=100_000, rng=np.random.default_rng(0))
    print(f"\n[3] Earthquake loss metrics:")
    print(f"      AAL = {money(res.aal)}  ({res.aal_ratio*100:.3f}% of TIV)")
    print(res.summary([25, 50, 100, 250, 500, 1000])
          .assign(OEP=lambda d: d.OEP.map(money), AEP=lambda d: d.AEP.map(money))
          .to_string(index=False))

    # 4. Climate conditioning (flood shows a clear signal) ----------------
    fl_set = generate_synthetic_event_set(pf, "flood", n_events=800, seed=11)
    base_fl = run_loss(pf, fl_set, sim_years=100_000, rng=np.random.default_rng(1))
    print(f"\n[4] Flood AAL today: {money(base_fl.aal)}")
    scenarios = {}
    for ssp in ("SSP2-4.5", "SSP5-8.5"):
        scen = get_scenario("flood", ssp, 2100)
        fut_set = scen.apply(fl_set)
        fut = run_loss(pf, fut_set, sim_years=100_000, rng=np.random.default_rng(1))
        scenarios[scen.label] = fut
        print(f"      {scen.label}: AAL {money(fut.aal)} "
              f"({(fut.aal/base_fl.aal-1)*100:+.1f}% vs today)")

    # 5. Figures ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = viz.plot_ep_curve([res], kind="OEP", labels=["Earthquake"])
    ax.figure.savefig(os.path.join(OUT, "ep_curve_earthquake.png"), dpi=130,
                      bbox_inches="tight")
    plt.close(ax.figure)

    ax = viz.plot_climate_comparison(base_fl, scenarios, kind="AEP")
    ax.figure.savefig(os.path.join(OUT, "climate_flood_aep.png"), dpi=130,
                      bbox_inches="tight")
    plt.close(ax.figure)

    print(f"\nFigures written to {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
