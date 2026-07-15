# Catastrophe Loss Model

A **peril-agnostic** catastrophe loss engine implementing the industry-standard
four-module pipeline — **Hazard → Vulnerability → Exposure → Financial loss** —
and producing the metrics insurers actually price on: **Average Annual Loss
(AAL)** and **exceedance-probability (OEP / AEP) curves**. It adds a **GenAI
exposure parser** (messy free text → validated records), **IPCC-SSP climate
conditioning**, and a **FastAPI** service.

The same engine runs any peril (earthquake, tropical-cyclone wind, flood, …);
only the intensity measure and vulnerability curves change.

## The pipeline

```
Exposure (portfolio of assets: location, TIV, construction, policy terms)
   +
Hazard   (stochastic event set: per-event annual rate + intensity footprint)
   |
   ▼  Vulnerability  (intensity → mean damage ratio + uncertainty)
Ground-up loss  G = TIV × MDR
   |
   ▼  Financial      (deductible, limit, share)
Net loss per event  →  Event Loss Table (ELT)
   |
   ├── AAL  = Σ rate × loss
   ├── OEF  (analytical loss exceedance-frequency curve)
   └── OEP / AEP  (Monte-Carlo Year Loss Table with secondary uncertainty)
```

## Key concepts

- **AAL** — the long-run expected loss per year; the technical "pure premium".
- **OEP** (Occurrence EP) — distribution of the *largest single event* loss in a
  year. **AEP** (Aggregate EP) — distribution of the *total* annual loss. A
  "250-year loss" is the loss exceeded with 1/250 annual probability.
- **Secondary uncertainty** — damage at a fixed intensity is uncertain; modelled
  with a moment-matched Beta/log-normal so the loss tail isn't understated.
- **Peril-agnostic** — hazard footprints, vulnerability curves and exposure
  attributes are abstracted; the loss maths is identical across perils.

## Install

```bash
pip install -r requirements.txt
# or: pip install -e ".[api,genai,dev]"
```

## Quick start

```python
import numpy as np
from catloss import make_demo_portfolio, generate_synthetic_event_set, run_loss

pf = make_demo_portfolio(n=60)
events = generate_synthetic_event_set(pf, "earthquake", n_events=800, seed=7)
res = run_loss(pf, events, sim_years=100_000, rng=np.random.default_rng(0))

print(f"AAL = ${res.aal/1e6:.2f}M  ({res.aal_ratio*100:.2f}% of TIV)")
print(res.summary([100, 250, 500]))          # OEP/AEP return-period losses
```

### GenAI exposure parsing

```python
from catloss import parse_exposure

pf = parse_exposure(
    "12-storey RC office, built 2004, $85M, 37.79N 122.40W; "
    "wooden home $750k at 37.42, -122.14",
    use_llm=True,          # uses OpenAI if OPENAI_API_KEY is set, else offline
)
```

Set `OPENAI_API_KEY` (and optionally `CATLOSS_OPENAI_MODEL`, default
`gpt-4o-mini`) to use the LLM backend; otherwise a regex/keyword parser runs
offline. Both return the same Pydantic-validated `Portfolio`.

### Climate conditioning

```python
from catloss import get_scenario
scen = get_scenario("flood", "SSP5-8.5", 2100)
future = run_loss(pf, scen.apply(events), sim_years=100_000)
```

## Run the demo

```bash
python examples/run_loss.py
```

Prints parsed exposure, earthquake AAL + return-period losses, and flood AAL
under two SSP scenarios; writes `examples/output/ep_curve_earthquake.png` and
`climate_flood_aep.png`. On the demo portfolio, flood AAL rises **~+67 %**
(SSP2-4.5) and **~+129 %** (SSP5-8.5) by 2100.

## Run the API

```bash
uvicorn catloss.api:app --reload
# interactive docs: http://127.0.0.1:8000/docs
```

| Method & path        | Purpose |
|----------------------|---------|
| `GET  /health`       | liveness |
| `GET  /perils`       | available perils + intensity measures |
| `POST /parse-exposure` | free text → validated portfolio |
| `POST /analyze`      | portfolio (+ hazard) → AAL, EP curve, RP losses, optional climate projection |

Example:

```bash
curl -X POST localhost:8000/analyze -H "Content-Type: application/json" -d '{
  "portfolio": {"assets": [
    {"asset_id":"A1","latitude":37.4,"longitude":-121.9,"value":5000000,
     "construction":"reinforced_concrete"}]},
  "peril": "earthquake",
  "synthetic": {"n_events": 500, "seed": 1},
  "climate": {"ssp": "SSP5-8.5", "horizon": 2100}
}'
```

## Package layout

| Module | Contents |
|---|---|
| `catloss/perils.py` | peril registry (intensity measure + units) |
| `catloss/exposure.py` | `Asset` / `Portfolio` Pydantic models |
| `catloss/hazard.py` | `HazardEventSet` (rates + footprint matrix) |
| `catloss/vulnerability.py` | damage curves + default library |
| `catloss/financial.py` | deductible / limit / share |
| `catloss/engine.py` | ELT, AAL, OEF, Monte-Carlo YLT, OEP/AEP |
| `catloss/climate.py` | IPCC-SSP scenario conditioning |
| `catloss/exposure_parsing.py` | OpenAI + offline free-text parser |
| `catloss/synth.py` | synthetic hazard + demo portfolio |
| `catloss/api.py` | FastAPI service |
| `catloss/viz.py` | EP-curve plots |

## Tests

```bash
pytest -q
```

19 tests cover vulnerability monotonicity, financial terms, the AAL identity,
**Monte-Carlo YLT convergence to the analytical AAL**, OEP≤AEP ordering,
secondary-uncertainty tail behaviour, climate scaling, the parser, and every API
endpoint.

## Notes and next steps

- Vulnerability curves, climate multipliers and the synthetic hazard are
  **illustrative** (correct in shape and direction, not calibrated). Swap in real
  curves, downscaled climate factors, and real hazard footprints for production.
- Feed real hazard by constructing a `HazardEventSet` from any model — e.g. the
  sibling **PSHA engine** for earthquake footprints, or IBTrACS-derived wind
  fields for cyclone.
- Natural extensions: reinsurance-treaty financial structures, spatial
  correlation of damage within an event, and per-asset (rather than event-level)
  secondary-uncertainty sampling.

## License

MIT
