"""Causal cleaning of the raw DE-LU frame (six market-data anomalies, D1-D6) and the column contract.

The four column lists below are *disjoint* and jointly cover all 75 non-timestamp columns.
Only ``EX_ANTE_DA_FORECAST_COLS`` and ``WEATHER_COLS`` may be used at delivery hour ``t``;
``STRICT_CUTOFF_ONLY_COLS`` and ``TARGET_COLS`` are reachable exclusively through
:func:`lookup_at_or_before_cutoff` (values observed no later than D-1 10:00 Europe/Berlin).
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_DATA_PATH,
    CUTOFF_HOUR_LOCAL,
    FORENSIC_REPORT_PATH,
    LOCAL_TZ,
    NUCLEAR_PHASEOUT_UTC,
    PROCESSED_DIR,
    TEST_YEAR,
)

# ----------------------------------------------------------------------------- causal column contract
TARGET_COLS: list[str] = ["load_actual_mw", "price_eur_mwh"]

EX_ANTE_DA_FORECAST_COLS: list[str] = [
    "load_forecast_mw",
    "forecast_solar_mw",
    "forecast_wind_offshore_mw",
    "forecast_wind_onshore_mw",
]

WEATHER_COLS: list[str] = [
    "weather_temperature_2m_degc",
    "weather_relative_humidity_2m_pct",
    "weather_wind_speed_10m_kmh",
    "weather_wind_speed_100m_kmh",
    "weather_shortwave_radiation_wm2",
    "weather_direct_normal_irradiance_wm2",
    "weather_precipitation_mm",
]

ZONES: list[str] = ["fr", "nl", "at", "pl", "cz", "dk_1", "dk_2", "be", "se_4"]

GEN_COLS: list[str] = [
    "gen_biomass_mw",
    "gen_fossil_brown_coal_lignite_mw",
    "gen_fossil_coal_derived_gas_mw",
    "gen_fossil_gas_mw",
    "gen_fossil_hard_coal_mw",
    "gen_fossil_oil_mw",
    "gen_geothermal_mw",
    "gen_hydro_pumped_storage_mw",
    "gen_hydro_pumped_storage_consumption_mw",
    "gen_hydro_run_of_river_and_poundage_mw",
    "gen_hydro_water_reservoir_mw",
    "gen_nuclear_mw",
    "gen_other_mw",
    "gen_other_renewable_mw",
    "gen_solar_mw",
    "gen_waste_mw",
    "gen_wind_offshore_mw",
    "gen_wind_onshore_mw",
]
NEIGHBOUR_PRICE_COLS: list[str] = [f"price_{z}_eur_mwh" for z in ZONES]
FLOW_COLS: list[str] = [f"flow_{z}_{k}_mw" for k in ("export", "import") for z in ZONES] + [
    f"flow_{z}_net_import_mw" for z in ZONES
]
NTC_COLS: list[str] = [
    "ntc_dk_1_export_mw",
    "ntc_dk_1_import_mw",
    "ntc_dk_2_export_mw",
    "ntc_dk_2_import_mw",
    "ntc_nl_export_mw",
    "ntc_nl_import_mw",
]
COMMODITY_COLS: list[str] = ["carbon_price_usd", "gas_price_usd"]

STRICT_CUTOFF_ONLY_COLS: list[str] = GEN_COLS + NEIGHBOUR_PRICE_COLS + FLOW_COLS + NTC_COLS + COMMODITY_COLS

assert len(STRICT_CUTOFF_ONLY_COLS) == 62
_ALL = TARGET_COLS + EX_ANTE_DA_FORECAST_COLS + WEATHER_COLS + STRICT_CUTOFF_ONLY_COLS
assert len(_ALL) == len(set(_ALL)) == 75, "causal column lists must be disjoint and cover 75 columns"


# ----------------------------------------------------------------------------- helpers
def add_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """Attach UTC/local timestamps, the local delivery date and the local hour."""
    out = df.copy()
    out["ts_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
    out["ts_local"] = out["ts_utc"].dt.tz_convert(LOCAL_TZ)
    out["delivery_date"] = out["ts_local"].dt.tz_localize(None).dt.normalize()
    out["hour_local"] = out["ts_local"].dt.hour.astype(int)
    return out


def cutoff_timestamp_local(delivery_date: pd.Timestamp) -> pd.Timestamp:
    """t_cutoff(D) = (D - 1 day) 10:00 Europe/Berlin."""
    d = pd.Timestamp(delivery_date).normalize()
    if d.tzinfo is not None:
        d = d.tz_localize(None)
    return (d - pd.Timedelta(days=1) + pd.Timedelta(hours=CUTOFF_HOUR_LOCAL)).tz_localize(LOCAL_TZ)


def lookup_at_or_before_cutoff(daily_table: pd.DataFrame, delivery_dates: pd.Series) -> pd.DataFrame:
    """Map a table indexed by *cutoff date* (local date whose 10:00 row produced the stats)
    onto delivery hours of day D, using cutoff date D-1. This is the single legal access
    path for ``STRICT_CUTOFF_ONLY_COLS`` and realised targets (anomaly D1)."""
    keys = pd.to_datetime(delivery_dates).dt.normalize() - pd.Timedelta(days=1)
    return daily_table.reindex(keys.values).set_axis(delivery_dates.index)


def cutoff_rows(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the rows observed exactly at 10:00 local (one per local date)."""
    return (df["hour_local"] == CUTOFF_HOUR_LOCAL) & (df["ts_local"].dt.minute == 0)


# ----------------------------------------------------------------------------- sanitisation
def sanitize(raw: pd.DataFrame, write_report: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the cleaning rules D1-D6 and return ``(clean_df, report)``.

    The transformation is strictly causal: only forward fills (plus a single documented
    warm-up back-fill at the very first hours of 2019) and shift-based imputations.
    """
    report: dict[str, Any] = {"raw_rows": int(len(raw)), "raw_columns": int(raw.shape[1])}
    df = add_time_index(raw)

    # D2 -- boundary row 2025-12-31 23:00 UTC == 2026-01-01 00:00 CET: keep complete local years.
    year = df["ts_local"].dt.year
    in_scope = (year >= 2019) & (year <= 2025)
    report["D2_boundary_rows_dropped"] = int((~in_scope).sum())
    report["D2_dropped_timestamps_utc"] = [str(t) for t in df.loc[~in_scope, "ts_utc"]]
    df = df.loc[in_scope].sort_values("ts_utc").reset_index(drop=True)
    report["rows_after_D2"] = int(len(df))
    report["first_local"] = str(df["ts_local"].iloc[0])
    report["last_local"] = str(df["ts_local"].iloc[-1])

    # Weather warm-up: the very first local hour (2019-01-01 00:00 CET) carries NaN weather.
    w_nulls = df[WEATHER_COLS].isna().sum()
    report["weather_nulls_before"] = {k: int(v) for k, v in w_nulls.items() if v}
    df[WEATHER_COLS] = df[WEATHER_COLS].ffill().bfill(limit=1)
    report["weather_nulls_after"] = int(df[WEATHER_COLS].isna().sum().sum())

    # D3 -- NTC gaps from the Flow-Based Market Coupling migration: never dropna().
    ntc_nulls = df[NTC_COLS].isna().sum()
    report["D3_ntc_nulls"] = {k: int(v) for k, v in ntc_nulls.items()}
    report["D3_ntc_null_pct"] = {k: round(100 * v / len(df), 2) for k, v in ntc_nulls.items()}
    df["is_fbmc_regime"] = df["ntc_nl_import_mw"].isna().astype(int)
    report["D3_rows_dropped"] = 0

    # D4 -- commodity gaps on weekends/holidays: causal forward fill only.
    report["D4_commodity_nulls_before"] = {c: int(df[c].isna().sum()) for c in COMMODITY_COLS}
    df[COMMODITY_COLS] = df[COMMODITY_COLS].ffill()
    warmup = df[COMMODITY_COLS].isna().sum()
    report["D4_warmup_backfilled_hours"] = {k: int(v) for k, v in warmup.items()}
    df[COMMODITY_COLS] = df[COMMODITY_COLS].bfill()
    report["D4_commodity_nulls_after"] = int(df[COMMODITY_COLS].isna().sum().sum())

    # Residual isolated gaps in realised generation / flow series: causal ffill.
    other_strict = [c for c in GEN_COLS + FLOW_COLS + NEIGHBOUR_PRICE_COLS]
    report["isolated_strict_nulls_ffilled"] = {
        c: int(v) for c, v in df[other_strict].isna().sum().items() if v
    }
    df[other_strict] = df[other_strict].ffill()

    # D5 -- TSO load forecast gaps: flag + same-hour-previous-week causal fill.
    df["is_tso_forecast_missing"] = df["load_forecast_mw"].isna().astype(int)
    report["D5_load_forecast_nulls"] = int(df["is_tso_forecast_missing"].sum())
    df["load_forecast_mw"] = df["load_forecast_mw"].fillna(df["load_forecast_mw"].shift(168))
    df["load_forecast_mw"] = df["load_forecast_mw"].ffill()
    report["D5_load_forecast_nulls_after"] = int(df["load_forecast_mw"].isna().sum())
    report["target_nulls"] = {c: int(df[c].isna().sum()) for c in TARGET_COLS}

    # D6 -- German nuclear phase-out structural break.
    phaseout = pd.Timestamp(NUCLEAR_PHASEOUT_UTC)
    df["post_nuclear_phaseout"] = (df["ts_utc"] > phaseout).astype(int)
    pre, post = df[df["post_nuclear_phaseout"] == 0], df[df["post_nuclear_phaseout"] == 1]
    last_nuc = df.loc[df["gen_nuclear_mw"] > 10, "ts_local"].max()
    report["D6_nuclear_phaseout"] = {
        "phaseout_utc": NUCLEAR_PHASEOUT_UTC,
        "last_hour_nuclear_gt_10mw_local": str(last_nuc),
        "pre": {
            "hours": int(len(pre)),
            "mean_price": round(float(pre["price_eur_mwh"].mean()), 2),
            "mean_nuclear_mw": round(float(pre["gen_nuclear_mw"].mean()), 1),
            "mean_lignite_mw": round(float(pre["gen_fossil_brown_coal_lignite_mw"].mean()), 1),
            "negative_price_share_pct": round(100 * float((pre["price_eur_mwh"] < 0).mean()), 2),
        },
        "post": {
            "hours": int(len(post)),
            "mean_price": round(float(post["price_eur_mwh"].mean()), 2),
            "mean_nuclear_mw": round(float(post["gen_nuclear_mw"].mean()), 1),
            "mean_lignite_mw": round(float(post["gen_fossil_brown_coal_lignite_mw"].mean()), 1),
            "negative_price_share_pct": round(100 * float((post["price_eur_mwh"] < 0).mean()), 2),
        },
    }
    # D1 -- documented by construction: strict columns only reachable via cutoff lookup.
    report["D1_strict_cutoff_only_columns"] = len(STRICT_CUTOFF_ONLY_COLS)
    report["D1_rule"] = "Realised/coupled columns accessed only at t <= D-1 10:00 Europe/Berlin"

    # Annual regime table (Section 1.3)
    yr = df["ts_local"].dt.year
    report["annual_regimes"] = {
        int(y): {
            "hours": int(len(g)),
            "mean_price": round(float(g["price_eur_mwh"].mean()), 2),
            "min_price": round(float(g["price_eur_mwh"].min()), 2),
            "max_price": round(float(g["price_eur_mwh"].max()), 2),
            "negative_hours": int((g["price_eur_mwh"] < 0).sum()),
            "non_positive_hours": int((g["price_eur_mwh"] <= 0).sum()),
            "spike_hours_gt_200": int((g["price_eur_mwh"] > 200).sum()),
            "mean_load_mw": round(float(g["load_actual_mw"].mean()), 1),
            "mean_gas_usd": round(float(g["gas_price_usd"].mean()), 2),
        }
        for y, g in df.groupby(yr)
    }
    report["clean_rows"] = int(len(df))
    report["duplicate_timestamps"] = int(df["ts_utc"].duplicated().sum())
    # Portfolio scaling uses the pre-holdout years only, so nothing realised in the 2025 test year leaks into it.
    report["national_mean_load_train_2019_2024_mw"] = round(float(df.loc[yr < TEST_YEAR, "load_actual_mw"].mean()), 2)
    report["national_mean_load_all_years_mw"] = round(float(df["load_actual_mw"].mean()), 2)  # informative only
    report["national_mean_load_mw"] = report["national_mean_load_train_2019_2024_mw"]

    if write_report:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FORENSIC_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return df, report


def build_clean_dataset(force: bool = False) -> pd.DataFrame:
    """Load, sanitise and cache the clean frame as parquet (``data/processed``)."""
    if CLEAN_DATA_PATH.exists() and FORENSIC_REPORT_PATH.exists() and not force:
        cached = json.loads(FORENSIC_REPORT_PATH.read_text(encoding="utf-8"))
        if "national_mean_load_train_2019_2024_mw" in cached:  # older caches predate the pre-holdout scaling mean
            return pd.read_parquet(CLEAN_DATA_PATH)
    from src.data_loader import load_raw_dataset

    df, _ = sanitize(load_raw_dataset(), write_report=True)
    df.to_parquet(CLEAN_DATA_PATH, index=False)
    return df


def nan_safe(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x
