"""Financial module: turn ground-up loss into insured (net) loss.

The simplest and most common policy structure applies, per location, a
deductible (retained by the insured), a limit (maximum recovery) and a
participation share.  Given a ground-up loss ``G``:

    net = min( max(G - deductible, 0), limit ) * share

Everything is vectorised over ``(n_events, n_assets)`` so it applies to a whole
event set at once.  Applying terms to an uncertain loss is non-linear; we apply
them to the mean and scale the standard deviation by the same effective gearing
(a standard, documented approximation for portfolio roll-ups).
"""

from __future__ import annotations

import numpy as np


def apply_financial_terms(
    ground_up: np.ndarray,
    deductibles: np.ndarray,
    limits: np.ndarray,
    shares: np.ndarray,
) -> np.ndarray:
    """Apply per-asset deductible, limit and share to ground-up loss.

    Parameters
    ----------
    ground_up:
        Ground-up loss, shape ``(..., n_assets)``.
    deductibles, limits, shares:
        Per-asset terms, shape ``(n_assets,)``.  Use ``np.inf`` for "no limit".
    """
    net = np.clip(ground_up - deductibles, 0.0, None)
    net = np.minimum(net, limits)
    return net * shares


def gearing_factor(
    ground_up_mean: np.ndarray,
    net_mean: np.ndarray,
) -> np.ndarray:
    """Effective ratio ``net/ground_up`` used to scale loss uncertainty.

    Returns 0 where there is no ground-up loss.
    """
    out = np.zeros_like(ground_up_mean, dtype=float)
    nz = ground_up_mean > 0
    out[nz] = net_mean[nz] / ground_up_mean[nz]
    return out
