"""FastAPI service exposing the catastrophe loss model.

Endpoints
---------
* ``GET  /health``           liveness probe
* ``GET  /perils``           available perils and their intensity measures
* ``POST /parse-exposure``   free text -> validated Portfolio (GenAI + fallback)
* ``POST /analyze``          Portfolio (+ hazard) -> AAL, EP curve, RP losses,
                             optional climate-conditioned projection

Run locally::

    uvicorn catloss.api:app --reload
    # docs at http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .climate import get_scenario, HORIZONS, SSPS
from .engine import run_loss
from .exposure import Portfolio
from .exposure_parsing import parse_exposure
from .hazard import HazardEventSet
from .perils import get_peril, list_perils
from .synth import generate_synthetic_event_set

app = FastAPI(
    title="Catastrophe Loss Model",
    version="0.1.0",
    description="Peril-agnostic Hazard->Vulnerability->Exposure->Loss engine "
                "with AAL/EP metrics, GenAI exposure parsing and climate "
                "conditioning.",
)


# ---- request / response models -------------------------------------------
class ParseRequest(BaseModel):
    text: str = Field(..., description="Free-text asset description(s)")
    use_llm: bool = True


class ParseResponse(BaseModel):
    backend: str
    n_assets: int
    total_tiv: float
    portfolio: Portfolio


class SyntheticSpec(BaseModel):
    n_events: int = Field(500, ge=1, le=20_000)
    annual_frequency: Optional[float] = Field(None, gt=0)
    seed: Optional[int] = 42


class EventSetPayload(BaseModel):
    """Explicit hazard footprints; asset order must match the portfolio."""

    rates: List[float]
    intensity: List[List[float]]


class ClimateSpec(BaseModel):
    ssp: str = Field(..., description=f"one of {SSPS}")
    horizon: int = Field(..., description=f"one of {HORIZONS}")


class AnalyzeRequest(BaseModel):
    portfolio: Portfolio
    peril: str
    synthetic: Optional[SyntheticSpec] = SyntheticSpec()
    event_set: Optional[EventSetPayload] = None
    climate: Optional[ClimateSpec] = None
    secondary_uncertainty: bool = True
    sim_years: int = Field(20_000, ge=1_000, le=200_000)
    return_periods: List[int] = Field(
        default_factory=lambda: [10, 25, 50, 100, 250, 500, 1000]
    )


class RPLoss(BaseModel):
    return_period: int
    OEP: float
    AEP: float


class ClimateResult(BaseModel):
    label: str
    aal: float
    aal_change_pct: float


class AnalyzeResponse(BaseModel):
    peril: str
    currency: str
    n_assets: int
    total_tiv: float
    annual_event_rate: float
    aal: float
    aal_ratio: float
    return_period_losses: List[RPLoss]
    climate: Optional[ClimateResult] = None


# ---- helpers --------------------------------------------------------------
def _build_event_set(req: AnalyzeRequest) -> HazardEventSet:
    pinfo = get_peril(req.peril)
    if req.event_set is not None:
        intensity = np.asarray(req.event_set.intensity, float)
        if intensity.shape[1] != len(req.portfolio):
            raise HTTPException(
                422, "event_set.intensity columns must match number of assets"
            )
        return HazardEventSet(
            peril=req.peril, imt=pinfo.imt, unit=pinfo.unit,
            rates=np.asarray(req.event_set.rates, float),
            intensity=intensity, asset_ids=req.portfolio.asset_ids,
        )
    spec = req.synthetic or SyntheticSpec()
    return generate_synthetic_event_set(
        req.portfolio, req.peril,
        n_events=spec.n_events, annual_frequency=spec.annual_frequency,
        seed=spec.seed,
    )


# ---- endpoints ------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    """Redirect the bare root URL to the interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/perils")
def perils():
    return {
        "perils": [
            {"key": p.key, "label": p.label, "imt": p.imt, "unit": p.unit}
            for p in list_perils()
        ]
    }


@app.post("/parse-exposure", response_model=ParseResponse)
def parse_exposure_endpoint(req: ParseRequest):
    pf = parse_exposure(req.text, use_llm=req.use_llm)
    backend = getattr(pf, "_parse_backend", "heuristic")
    if len(pf) == 0:
        raise HTTPException(422, "no assets could be parsed from the text")
    return ParseResponse(
        backend=backend, n_assets=len(pf), total_tiv=pf.total_tiv, portfolio=pf
    )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if len(req.portfolio) == 0:
        raise HTTPException(422, "portfolio has no assets")
    try:
        get_peril(req.peril)
    except KeyError as e:
        raise HTTPException(422, str(e))

    event_set = _build_event_set(req)
    rng = np.random.default_rng(12345)
    base = run_loss(
        req.portfolio, event_set,
        secondary_uncertainty=req.secondary_uncertainty,
        sim_years=req.sim_years, rng=rng,
    )

    rp_losses = [
        RPLoss(
            return_period=t,
            OEP=base.return_period_loss(t, "OEP"),
            AEP=base.return_period_loss(t, "AEP"),
        )
        for t in req.return_periods
    ]

    climate_result = None
    if req.climate is not None:
        scen = get_scenario(req.peril, req.climate.ssp, req.climate.horizon)
        future_set = scen.apply(event_set)
        future = run_loss(
            req.portfolio, future_set,
            secondary_uncertainty=req.secondary_uncertainty,
            sim_years=req.sim_years, rng=np.random.default_rng(12345),
        )
        change = (future.aal / base.aal - 1.0) * 100 if base.aal else float("nan")
        climate_result = ClimateResult(
            label=scen.label, aal=future.aal, aal_change_pct=change
        )

    return AnalyzeResponse(
        peril=req.peril,
        currency=req.portfolio.currency,
        n_assets=len(req.portfolio),
        total_tiv=req.portfolio.total_tiv,
        annual_event_rate=event_set.annual_event_rate,
        aal=base.aal,
        aal_ratio=base.aal_ratio,
        return_period_losses=rp_losses,
        climate=climate_result,
    )
