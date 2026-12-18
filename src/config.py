"""Canonical, typed configuration for the EPEX DE-LU forecasting & procurement platform.

Every path is resolved relative to ``PROJECT_ROOT`` so the project is fully portable;
no absolute user-specific paths are ever written into code or generated artefacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------- paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

FEATURE_STORE_PATH = PROCESSED_DIR / "features_de_lu_2019_2025.parquet"
CLEAN_DATA_PATH = PROCESSED_DIR / "clean_de_lu_2019_2025.parquet"
FORENSIC_REPORT_PATH = PROCESSED_DIR / "forensic_audit_report.json"
METRICS_PATH = REPORTS_DIR / "metrics_summary.json"
PREDICTIONS_PATH = REPORTS_DIR / "predictions_2025_hourly.parquet"
GEMINI_CACHE_PATH = REPORTS_DIR / "gemini_cached_briefings.json"

# ----------------------------------------------------------------------------- core
SEED = 42
KAGGLE_DATASET_SLUG = "williamdennis/de-lu-electricity-market"
LOCAL_TZ = "Europe/Berlin"
CUTOFF_HOUR_LOCAL = 10          # Last observed actuals at D-1 10:00 Europe/Berlin (2h before 12:00 Gate Closure)
EMBARGO_HOURS = 48              # Purge gap between CV train end and val start (> max horizon 38 h, October DST day)
CQR_WINDOW_DAYS = 60            # Rolling causal conformal calibration window (60 completed days)
QUANTILE_GRID = (0.10, 0.25, 0.50, 0.75, 0.80, 0.90)
TEST_YEAR = 2025
RECENCY_HALF_LIFE_YEARS = 2.5
NUCLEAR_PHASEOUT_UTC = "2023-04-15 21:00:00+00:00"

# ----------------------------------------------------------------------------- portfolio & flexibility
PORTFOLIO_MEAN_MW = 1000.0      # Scaled from the 2019-2024 DE-LU national mean load (pre-holdout, ~55,568 MW)
FLEX_POWER_MW = 100.0           # +-100 MW max charge / discharge rate (10% flexible load/BESS)
FLEX_CAPACITY_MWH = 400.0       # 4-hour storage / shiftable industrial energy buffer
FLEX_INITIAL_SOC_MWH = 200.0    # Mid-point neutral start & end-of-day requirement (SoC_24 == SoC_0)
FLEX_ROUNDTRIP_EFF = 0.92       # eta_charge = eta_discharge = sqrt(0.92)
WEAR_COST_EUR_MWH = 0.50        # Marginal cycling cost (prevents pointless cycling on flat spreads)
EPEX_MIN_PRICE = -500.0         # Official SDAC/EPEX technical floor (EUR/MWh)
EPEX_MAX_PRICE = 4000.0         # Official SDAC/EPEX technical cap (EUR/MWh)
NEG_PRICE_THRESHOLD = 0.0
SPIKE_PRICE_THRESHOLD = 150.0
BOOTSTRAP_SAMPLES = 2000

# ----------------------------------------------------------------------------- Gemini 4 (google-genai >= 3.5.0)
GEMINI_REASONING_MODEL = "gemini-4-hydrogen"   # GA on v1 Interactions API (primary memo writer)
# Ordered failover for the memo writer: (model, timeout ms). A busy primary (429 / 503 / timeout) hands over to the
# lighter model so the morning note is still written by an LLM and checked by the same guardrails.
# (model, timeout ms, attempts): transient 503s / timeouts on the fallback are retried with a short backoff.
GEMINI_REASONING_MODELS = (("gemini-4-hydrogen", 15_000, 1), ("gemini-3.5-flash-lite", 30_000, 4))
GEMINI_DECISION_MODEL = "gemini-decision-1"    # v1beta Decisions API (0 output tokens)

# ----------------------------------------------------------------------------- palette (colourblind-safe)
PALETTE = {
    "navy": "#0F172A",          # Titles, Actual observations
    "blue": "#2563EB",          # Primary Flagship Forecast (P50)
    "emerald": "#059669",       # Optimal Policy / Positive EUR Savings
    "amber": "#D97706",         # Official ENTSO-E Benchmark / Warnings
    "coral": "#DC2626",         # Scarcity Spikes / Deficit Penalties
    "violet": "#7C3AED",        # Negative-Price Solar Cannibalization Regime
    "band_fill": "#93C5FD",     # Conformal P10-P90 Uncertainty Fan
    "slate_bg": "#F8FAFC",      # Slide & Card background
    "grid": "#E2E8F0",          # Subtle gridlines
    "slate": "#64748B",         # Secondary text
}

PROJECT_TITLE = (
    "Day-Ahead European Power Forecasting & AI-Guided Procurement Optimization "
    "(EPEX SPOT DE-LU 2019-2025)"
)
AUTHOR = "George Bocioroagă · Senior Data Scientist"


@dataclass(frozen=True)
class FlexAsset:
    """Physical parameters of the dispatchable BESS / C&I demand-response asset."""

    power_mw: float = FLEX_POWER_MW
    capacity_mwh: float = FLEX_CAPACITY_MWH
    initial_soc_mwh: float = FLEX_INITIAL_SOC_MWH
    roundtrip_eff: float = FLEX_ROUNDTRIP_EFF
    wear_cost_eur_mwh: float = WEAR_COST_EUR_MWH

    @property
    def eta_charge(self) -> float:
        return self.roundtrip_eff ** 0.5

    @property
    def eta_discharge(self) -> float:
        return self.roundtrip_eff ** 0.5


def ensure_dirs() -> None:
    """Create every output directory used by the pipeline (idempotent)."""
    for d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, DELIVERABLES_DIR, NOTEBOOKS_DIR):
        d.mkdir(parents=True, exist_ok=True)
