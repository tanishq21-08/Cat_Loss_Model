from fastapi.testclient import TestClient

from catloss.api import app
from catloss.synth import make_demo_portfolio

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_perils():
    r = client.get("/perils")
    assert r.status_code == 200
    keys = {p["key"] for p in r.json()["perils"]}
    assert {"earthquake", "tropical_cyclone", "flood"} <= keys


def test_parse_exposure_endpoint():
    r = client.post("/parse-exposure", json={
        "text": "RC office, $4.2M, 34.05N 118.24W; wooden home $650k at 37.77, -122.42",
        "use_llm": False,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["n_assets"] == 2
    assert body["total_tiv"] == 4_200_000 + 650_000


def test_analyze_endpoint_synthetic():
    pf = make_demo_portfolio(seed=0, n=20)
    r = client.post("/analyze", json={
        "portfolio": pf.model_dump(),
        "peril": "earthquake",
        "synthetic": {"n_events": 300, "seed": 1},
        "sim_years": 5000,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["aal"] > 0
    assert 0 < body["aal_ratio"] < 1
    assert len(body["return_period_losses"]) == 7
    assert body["climate"] is None


def test_analyze_endpoint_with_climate():
    pf = make_demo_portfolio(seed=0, n=20)
    r = client.post("/analyze", json={
        "portfolio": pf.model_dump(),
        "peril": "flood",
        "synthetic": {"n_events": 300, "seed": 1},
        "sim_years": 5000,
        "climate": {"ssp": "SSP5-8.5", "horizon": 2100},
    })
    assert r.status_code == 200
    body = r.json()
    assert body["climate"] is not None
    assert body["climate"]["aal_change_pct"] > 0  # flood loss rises under warming


def test_analyze_rejects_empty_portfolio():
    r = client.post("/analyze", json={
        "portfolio": {"name": "empty", "currency": "USD", "assets": []},
        "peril": "earthquake",
    })
    assert r.status_code == 422
