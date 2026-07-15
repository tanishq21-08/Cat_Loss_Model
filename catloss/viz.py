"""Plotting: exceedance-probability curves and climate comparisons."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .engine import LossResult


def _fmt_money(x, _pos=None):
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"{x/div:.1f}{unit}"
    return f"{x:.0f}"


def plot_ep_curve(
    results: LossResult | Sequence[LossResult],
    kind: str = "OEP",
    labels: Optional[Sequence[str]] = None,
    ax=None,
    return_periods=(5, 10, 25, 50, 100, 250, 500, 1000, 2000),
):
    """Loss vs return period (the EP curve), for one or more results."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    if isinstance(results, LossResult):
        results = [results]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5))

    rp = np.array(return_periods, float)
    for i, res in enumerate(results):
        losses = [res.return_period_loss(t, kind) for t in rp]
        label = labels[i] if labels else f"result {i+1}"
        ax.plot(rp, losses, marker="o", ms=4, lw=1.6, label=label)

    ax.set_xscale("log")
    ax.set_xlabel("Return period (years)")
    ax.set_ylabel(f"{kind} loss")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_money))
    ax.set_title(f"{kind} exceedance-probability curve")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend()
    return ax


def plot_climate_comparison(
    baseline: LossResult,
    scenarios: dict[str, LossResult],
    kind: str = "OEP",
    ax=None,
):
    """Overlay baseline and climate-conditioned EP curves."""
    results = [baseline] + list(scenarios.values())
    labels = ["Baseline (current)"] + list(scenarios.keys())
    return plot_ep_curve(results, kind=kind, labels=labels, ax=ax)
