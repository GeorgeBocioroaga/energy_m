"""Wave 1 gate: the forensic sanitisation contract (traps D1-D6) holds on the real Kaggle data."""
from __future__ import annotations

import pandas as pd

from src.preprocessing import (
    EX_ANTE_DA_FORECAST_COLS,
    NTC_COLS,
    STRICT_CUTOFF_ONLY_COLS,
    TARGET_COLS,
    WEATHER_COLS,
)


def test_raw_contract(raw_df):
    assert raw_df.shape == (61_369, 76)


def test_column_lists_are_disjoint_and_complete(raw_df):
    groups = [TARGET_COLS, EX_ANTE_DA_FORECAST_COLS, WEATHER_COLS, STRICT_CUTOFF_ONLY_COLS]
    flat = [c for g in groups for c in g]
    assert len(flat) == len(set(flat)) == 75
    assert set(flat) | {"timestamp_utc"} == set(raw_df.columns)
    assert len(STRICT_CUTOFF_ONLY_COLS) == 62


def test_exact_local_hours_and_no_duplicates(clean_and_report):
    df, rep = clean_and_report
    assert len(df) == 61_368
    assert df["ts_utc"].duplicated().sum() == 0
    assert str(df["ts_local"].iloc[0]) == "2019-01-01 00:00:00+01:00"
    assert str(df["ts_local"].iloc[-1]) == "2025-12-31 23:00:00+01:00"
    assert rep["D2_boundary_rows_dropped"] == 1
    # The UTC grid is gap-free (positional shifts == calendar shifts).
    assert (df["ts_utc"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_targets_and_weather_have_no_nulls(clean_and_report):
    df, _ = clean_and_report
    assert df[TARGET_COLS].isna().sum().sum() == 0
    assert df[WEATHER_COLS].isna().sum().sum() == 0
    assert df["load_forecast_mw"].isna().sum() == 0
    assert df[["gas_price_usd", "carbon_price_usd"]].isna().sum().sum() == 0


def test_no_rows_dropped_for_ntc_and_fbmc_flag(clean_and_report):
    df, rep = clean_and_report
    assert rep["D3_rows_dropped"] == 0
    # Raw FBMC-era NTC gaps are preserved (never dropna'd): 23.0%-26.2% on NL and DK2 borders.
    gaps = df[NTC_COLS].isna().sum()
    assert gaps["ntc_nl_import_mw"] == 14_135 and gaps["ntc_dk_2_import_mw"] == 16_101
    assert set(rep["D3_ntc_nulls"]) == set(NTC_COLS)
    assert set(df["is_fbmc_regime"].unique()) <= {0, 1}
    assert df["is_fbmc_regime"].sum() == df["ntc_nl_import_mw"].isna().sum()


def test_tso_forecast_missing_flag(clean_and_report):
    df, rep = clean_and_report
    assert rep["D5_load_forecast_nulls"] == 42
    assert df["is_tso_forecast_missing"].sum() == 42


def test_nuclear_phaseout_in_april_2023(clean_and_report):
    df, _ = clean_and_report
    last = df.loc[df["gen_nuclear_mw"] > 10, "ts_local"].max()
    assert (last.year, last.month) == (2023, 4)
    assert df.loc[df["ts_utc"] > pd.Timestamp("2023-04-16 00:00Z"), "post_nuclear_phaseout"].eq(1).all()


def test_negative_hours_2025(clean_and_report):
    df, _ = clean_and_report
    y25 = df[df["ts_local"].dt.year == 2025]
    assert len(y25) == 8_760
    assert int((y25["price_eur_mwh"] < 0).sum()) == 576
    assert int((y25["price_eur_mwh"] <= 0).sum()) == 654
