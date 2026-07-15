"""Exposure data model.

An *exposure* is the portfolio of assets at risk.  Each asset carries a location,
a total insured value (TIV), a small set of physical attributes that select its
vulnerability, and its financial (policy) terms.  Everything is a Pydantic model
so it validates on the way in -- important because the GenAI parser turns messy
free text into exactly these objects.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator


# Construction taxonomy used to select vulnerability curves.  Deliberately
# coarse and peril-independent; the vulnerability library maps (peril,
# construction) -> curve.
CONSTRUCTION_CLASSES = ("wood", "masonry", "reinforced_concrete", "steel", "unknown")
OCCUPANCY_CLASSES = ("residential", "commercial", "industrial", "unknown")


class Asset(BaseModel):
    """A single insured asset (a location / risk item)."""

    asset_id: str = Field(..., description="Unique identifier")
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    value: float = Field(..., gt=0, description="Total insured value (TIV)")
    construction: str = "unknown"
    occupancy: str = "unknown"
    year_built: Optional[int] = Field(None, ge=1500, le=2100)
    num_stories: Optional[int] = Field(None, ge=1, le=200)

    # Financial / policy terms (per-location).
    deductible: float = Field(0.0, ge=0, description="Per-location deductible")
    limit: Optional[float] = Field(None, gt=0, description="Per-location limit")
    share: float = Field(1.0, ge=0, le=1, description="Participation share (0-1)")

    @field_validator("construction")
    @classmethod
    def _norm_construction(cls, v: str) -> str:
        v = (v or "unknown").strip().lower().replace(" ", "_")
        aliases = {
            "rc": "reinforced_concrete",
            "concrete": "reinforced_concrete",
            "rcc": "reinforced_concrete",
            "brick": "masonry",
            "timber": "wood",
        }
        v = aliases.get(v, v)
        return v if v in CONSTRUCTION_CLASSES else "unknown"

    @field_validator("occupancy")
    @classmethod
    def _norm_occupancy(cls, v: str) -> str:
        v = (v or "unknown").strip().lower()
        return v if v in OCCUPANCY_CLASSES else "unknown"


class Portfolio(BaseModel):
    """A collection of assets with a common currency."""

    name: str = "portfolio"
    currency: str = "USD"
    assets: List[Asset] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.assets)

    @property
    def total_tiv(self) -> float:
        return float(sum(a.value for a in self.assets))

    # ---- array views used by the vectorised engine ---------------------
    @property
    def values(self) -> np.ndarray:
        return np.array([a.value for a in self.assets], dtype=float)

    @property
    def latitudes(self) -> np.ndarray:
        return np.array([a.latitude for a in self.assets], dtype=float)

    @property
    def longitudes(self) -> np.ndarray:
        return np.array([a.longitude for a in self.assets], dtype=float)

    @property
    def deductibles(self) -> np.ndarray:
        return np.array([a.deductible for a in self.assets], dtype=float)

    @property
    def limits(self) -> np.ndarray:
        # np.inf where no limit, so financial maths stays vectorised.
        return np.array(
            [a.limit if a.limit is not None else np.inf for a in self.assets],
            dtype=float,
        )

    @property
    def shares(self) -> np.ndarray:
        return np.array([a.share for a in self.assets], dtype=float)

    @property
    def asset_ids(self) -> list[str]:
        return [a.asset_id for a in self.assets]

    def taxonomy_keys(self) -> list[str]:
        """``"peril-independent"`` construction key per asset."""
        return [a.construction for a in self.assets]

    # ---- IO -------------------------------------------------------------
    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, name: str = "portfolio") -> "Portfolio":
        assets = [Asset(**{k: v for k, v in row.items() if pd.notna(v)})
                  for row in df.to_dict(orient="records")]
        return cls(name=name, assets=assets)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([a.model_dump() for a in self.assets])
