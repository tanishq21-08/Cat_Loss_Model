"""GenAI exposure ingestion: messy free text -> validated Asset records.

Underwriting submissions arrive as prose ("3-storey RC office in downtown LA,
built 1998, ~$4.2M, 34.05N 118.24W").  This module turns that into clean
:class:`~catloss.exposure.Asset` objects.

Two backends:

* **LLM (OpenAI)** -- asks the model to return JSON matching the asset schema,
  then validates it with Pydantic.  Used when the ``openai`` package is
  installed *and* ``OPENAI_API_KEY`` is set.  Model is configurable via
  ``CATLOSS_OPENAI_MODEL`` (default ``gpt-4o-mini``).
* **Heuristic fallback** -- regex/keyword extraction with no network calls, so
  the pipeline (and the test suite) always runs offline.

``parse_exposure`` transparently falls back to the heuristic backend on any LLM
error (missing key, network, malformed output), so callers get a Portfolio
regardless.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Optional

from .exposure import Asset, Portfolio

# ---------------------------------------------------------------------------
# Field extraction schema shared with the LLM prompt.
# ---------------------------------------------------------------------------
_SCHEMA_HINT = {
    "assets": [
        {
            "asset_id": "string (optional; generated if missing)",
            "latitude": "number, decimal degrees",
            "longitude": "number, decimal degrees",
            "value": "number, total insured value in currency units",
            "construction": "one of: wood, masonry, reinforced_concrete, steel, unknown",
            "occupancy": "one of: residential, commercial, industrial, unknown",
            "year_built": "integer or null",
            "num_stories": "integer or null",
            "deductible": "number, default 0",
            "limit": "number or null",
            "share": "number 0-1, default 1.0",
        }
    ]
}


# ---------------------------------------------------------------------------
# LLM backend (OpenAI)
# ---------------------------------------------------------------------------
def _llm_available() -> bool:
    if not os.environ.get("OPENAI_API_KEY"):
        return False
    try:
        import openai  # noqa: F401
        return True
    except Exception:
        return False


def _parse_with_llm(text: str, model: Optional[str]) -> List[dict]:
    from openai import OpenAI

    client = OpenAI()
    model = model or os.environ.get("CATLOSS_OPENAI_MODEL", "gpt-4o-mini")
    system = (
        "You extract structured insurance exposure records from free text. "
        "Return ONLY JSON of the form "
        '{"assets": [ {asset fields...} ]}. '
        "Use decimal degrees for latitude/longitude (south/west negative). "
        "Convert value shorthand ($4.2M -> 4200000). "
        "Map construction to one of wood|masonry|reinforced_concrete|steel|unknown "
        "and occupancy to residential|commercial|industrial|unknown. "
        "Use null for anything not stated. One object per distinct asset.\n"
        f"Schema: {json.dumps(_SCHEMA_HINT)}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    payload = json.loads(resp.choices[0].message.content)
    return payload.get("assets", [])


# ---------------------------------------------------------------------------
# Heuristic backend (offline)
# ---------------------------------------------------------------------------
_CONSTRUCTION_KEYWORDS = [
    (r"reinforced\s*concrete|\brcc?\b|\bconcrete\b", "reinforced_concrete"),
    (r"\bwood(en)?\b|\btimber\b", "wood"),
    (r"\bmasonry\b|\bbrick\b", "masonry"),
    (r"\bsteel\b", "steel"),
]
# Order matters: check industrial before residential so "warehouse" is not
# caught by the "house" pattern.
_OCCUPANCY_KEYWORDS = [
    (r"industr|warehouse|factory|\bplant\b|godown", "industrial"),
    (r"office|commercial|retail|\bshop\b|\bmall\b", "commercial"),
    (r"resid|\bhome\b|\bhouse\b|apartment|\bflat\b|dwelling|villa|bungalow", "residential"),
]


_VALUE_MULT = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "mn": 1e6, "million": 1e6,
    "b": 1e9, "bn": 1e9, "billion": 1e9,
    "lakh": 1e5, "cr": 1e7, "crore": 1e7,
}
# A monetary amount must carry a currency symbol OR a magnitude suffix, so we
# don't mistake a year ("1998") or "3-storey" for a value.
_VALUE_PATTERNS = (
    r"(?:\$|usd|inr|eur|gbp|rs\.?)\s*(\d[\d,]*(?:\.\d+)?)\s*"
    r"(k|m|mn|bn|b|million|thousand|billion|lakh|cr|crore)?",
    r"(\d[\d,]*(?:\.\d+)?)\s*(k|m|mn|bn|b|million|thousand|billion|lakh|cr|crore)\b",
)


def _parse_value(text: str) -> Optional[float]:
    # e.g. $4.2M, USD 4,200,000, 4.2 million, 850k, Rs 2 crore
    for pat in _VALUE_PATTERNS:
        m = re.search(pat, text, re.I)
        if not m:
            continue
        num = float(m.group(1).replace(",", ""))
        mult = _VALUE_MULT.get((m.group(2) or "").lower(), 1.0)
        val = num * mult
        if val > 0:
            return val
    return None


def _parse_latlon(text: str):
    # "34.05N 118.24W" / "34.05, -118.24" / "lat 34.05 lon -118.24"
    m = re.search(r"(-?\d{1,2}\.\d+)\s*([NnSs])[, ]+\s*(-?\d{1,3}\.\d+)\s*([EeWw])", text)
    if m:
        lat = float(m.group(1)) * (-1 if m.group(2) in "Ss" else 1)
        lon = float(m.group(3)) * (-1 if m.group(4) in "Ww" else 1)
        return lat, lon
    m = re.search(r"(-?\d{1,2}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)", text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None, None


def _parse_int(pattern: str, text: str):
    m = re.search(pattern, text, re.I)
    return int(m.group(1)) if m else None


def _heuristic_record(line: str, idx: int) -> Optional[dict]:
    lat, lon = _parse_latlon(line)
    value = _parse_value(line)
    if lat is None and value is None:
        return None  # not enough to be an asset

    construction = "unknown"
    for pat, label in _CONSTRUCTION_KEYWORDS:
        if re.search(pat, line, re.I):
            construction = label
            break
    occupancy = "unknown"
    for pat, label in _OCCUPANCY_KEYWORDS:
        if re.search(pat, line, re.I):
            occupancy = label
            break

    return {
        "asset_id": f"A{idx+1}",
        "latitude": lat if lat is not None else 0.0,
        "longitude": lon if lon is not None else 0.0,
        "value": value if value is not None else 1.0,
        "construction": construction,
        "occupancy": occupancy,
        "year_built": _parse_int(r"(?:built|constructed|year)\D{0,6}(\d{4})", line)
                      or _parse_int(r"\b(19\d{2}|20\d{2})\b", line),
        "num_stories": _parse_int(r"(\d+)\s*[- ]?(?:stor(?:e|y|ies|eys))", line)
                       or _parse_int(r"[Gg]\+(\d+)", line),
    }


def _parse_heuristic(text: str) -> List[dict]:
    # Split into candidate asset descriptions on newlines / semicolons.
    chunks = re.split(r"[\n;]+", text)
    records = []
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if not chunk:
            continue
        rec = _heuristic_record(chunk, len(records))
        if rec:
            records.append(rec)
    if not records:  # whole text as one asset
        rec = _heuristic_record(text, 0)
        if rec:
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_exposure(
    text: str,
    use_llm: bool = True,
    model: Optional[str] = None,
    portfolio_name: str = "parsed",
) -> Portfolio:
    """Parse free-text asset descriptions into a validated Portfolio.

    Tries the OpenAI backend when available; otherwise (or on any error) uses the
    offline heuristic parser.  Records that fail Pydantic validation are skipped.
    """
    records: List[dict] = []
    backend = "heuristic"
    if use_llm and _llm_available():
        try:
            records = _parse_with_llm(text, model)
            backend = "llm"
        except Exception:
            records = []
    if not records:
        records = _parse_heuristic(text)
        backend = "heuristic"

    assets = []
    for i, rec in enumerate(records):
        rec.setdefault("asset_id", f"A{i+1}")
        try:
            assets.append(Asset(**rec))
        except Exception:
            continue  # skip records that don't validate

    pf = Portfolio(name=portfolio_name, assets=assets)
    # Record which backend was used (handy for the API/demo; not part of schema).
    try:
        object.__setattr__(pf, "_parse_backend", backend)
    except Exception:
        pass
    return pf
