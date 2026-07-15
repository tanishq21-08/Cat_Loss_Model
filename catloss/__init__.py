"""catloss: a peril-agnostic catastrophe loss model.

Pipeline: **Hazard -> Vulnerability -> Exposure -> Financial loss**, producing
Average Annual Loss (AAL) and exceedance-probability (OEP/AEP) curves. Includes
GenAI free-text exposure parsing, IPCC-SSP climate conditioning, and a FastAPI
service.

Key entry points:

* :class:`catloss.exposure.Portfolio` / ``Asset``     the exposure
* :class:`catloss.hazard.HazardEventSet`              hazard footprints
* :data:`catloss.vulnerability.DEFAULT_LIBRARY`       vulnerability curves
* :func:`catloss.engine.run_loss`                     AAL + EP metrics
* :func:`catloss.climate.get_scenario`                climate conditioning
* :func:`catloss.exposure_parsing.parse_exposure`     GenAI exposure ingestion
* :func:`catloss.synth.generate_synthetic_event_set`  demo hazard
"""

from .perils import Peril, PERILS, get_peril, list_perils
from .exposure import Asset, Portfolio
from .hazard import HazardEventSet
from .vulnerability import (
    DEFAULT_LIBRARY,
    LognormalVulnerability,
    TabulatedVulnerability,
    VulnerabilityLibrary,
)
from .financial import apply_financial_terms
from .engine import (
    EventLosses,
    LossResult,
    YearLossTable,
    average_annual_loss,
    compute_event_losses,
    occurrence_exceedance_frequency,
    run_loss,
    simulate_year_loss_table,
)
from .climate import ClimateScenario, get_scenario, SSPS, HORIZONS
from .exposure_parsing import parse_exposure
from .synth import generate_synthetic_event_set, make_demo_portfolio

__all__ = [
    "Peril", "PERILS", "get_peril", "list_perils",
    "Asset", "Portfolio",
    "HazardEventSet",
    "DEFAULT_LIBRARY", "LognormalVulnerability", "TabulatedVulnerability",
    "VulnerabilityLibrary",
    "apply_financial_terms",
    "EventLosses", "LossResult", "YearLossTable",
    "average_annual_loss", "compute_event_losses",
    "occurrence_exceedance_frequency", "run_loss", "simulate_year_loss_table",
    "ClimateScenario", "get_scenario", "SSPS", "HORIZONS",
    "parse_exposure",
    "generate_synthetic_event_set", "make_demo_portfolio",
]

__version__ = "0.1.0"
