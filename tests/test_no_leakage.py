"""THE critical gate: the feature matrix of delivery day D is bit-for-bit invariant to any
corruption of realised data observed after the D-1 10:00 Europe/Berlin cutoff.

For 5 random days of 2024-2025, every value of the 62 STRICT_CUTOFF_ONLY_COLS (gen_*,
EUPHEMIA-coupled neighbour prices, flows, NTCs, commodities) and of both targets observed
strictly after t_cutoff(D) is overwritten with +999999.0 in the *raw* frame. The whole
pipeline (sanitisation + feature engineering) is re-run and X(D) must be unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_features, feature_columns
from src.preprocessing import STRICT_CUTOFF_ONLY_COLS, TARGET_COLS, cutoff_timestamp_local, sanitize

RNG = np.random.default_rng(42)
_days = pd.date_range("2024-01-20", "2025-12-31", freq="D")
TEST_DAYS = sorted(RNG.choice(_days, size=5, replace=False))


@pytest.fixture(scope="module")
def clean_features(raw_df):
    clean, _ = sanitize(raw_df)
    return build_features(clean)


def _mutate(raw: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    cutoff = cutoff_timestamp_local(day)
    ts_local = pd.to_datetime(raw["timestamp_utc"], utc=True).dt.tz_convert("Europe/Berlin")
    future = (ts_local > cutoff).to_numpy()
    mutated = raw.copy()
    cols = STRICT_CUTOFF_ONLY_COLS + TARGET_COLS
    mutated.loc[future, cols] = 999999.0
    return mutated


@pytest.mark.parametrize("day", TEST_DAYS, ids=lambda d: str(pd.Timestamp(d).date()))
def test_features_invariant_to_post_cutoff_corruption(raw_df, clean_features, day):
    day = pd.Timestamp(day)
    clean_mut, _ = sanitize(_mutate(raw_df, day))
    feats_mut = build_features(clean_mut)
    cols = feature_columns(clean_features)
    assert len(cols) >= 80
    sel_a = clean_features["delivery_date"] == day
    sel_b = feats_mut["delivery_date"] == day
    assert sel_a.sum() in (23, 24, 25)
    X_clean = clean_features.loc[sel_a, cols].to_numpy(dtype=float)
    X_mut = feats_mut.loc[sel_b, cols].to_numpy(dtype=float)
    # Sanity: the corruption is real -- the day's own targets were overwritten.
    assert (feats_mut.loc[sel_b, "y_price"] == 999999.0).all()
    assert (feats_mut.loc[sel_b, "y_load"] == 999999.0).all()
    np.testing.assert_allclose(X_clean, X_mut, rtol=0, atol=0, equal_nan=True)


def test_leakage_detector_has_power(raw_df, clean_features):
    """Negative control: a deliberately leaky feature (same-hour price) IS detected."""
    day = pd.Timestamp(TEST_DAYS[0])
    clean_mut, _ = sanitize(_mutate(raw_df, day))
    a = clean_features.loc[clean_features["delivery_date"] == day, "y_price"].to_numpy()
    b = clean_mut.loc[clean_mut["delivery_date"] == day, "price_eur_mwh"].to_numpy()
    assert not np.allclose(a, b)
    # A contemporaneous neighbour price (EUPHEMIA) would leak as well.
    c = clean_mut.loc[clean_mut["delivery_date"] == day, "price_fr_eur_mwh"].to_numpy()
    assert (c == 999999.0).all()


def test_forecast_horizon_is_exact_across_dst(clean_features):
    """F10: the horizon is measured in UTC from the D-1 10:00 cutoff; the two 02:00 hours of 26 Oct 2025 are 16 h and 17 h."""
    f = clean_features
    oct26 = f[f["delivery_date"] == pd.Timestamp("2025-10-26")].sort_values("ts_utc")
    assert len(oct26) == 25
    two_am = oct26[oct26["hour_local"] == 2]
    assert two_am["forecast_horizon_h"].tolist() == [16.0, 17.0]
    assert [str(t) for t in two_am["ts_local"]] == ["2025-10-26 02:00:00+02:00", "2025-10-26 02:00:00+01:00"]
    assert np.all(np.diff(oct26["forecast_horizon_h"].to_numpy()) == 1.0)
    mar30 = f[f["delivery_date"] == pd.Timestamp("2025-03-30")].sort_values("ts_utc")
    assert len(mar30) == 23 and mar30["forecast_horizon_h"].iloc[0] == 14.0 and mar30["forecast_horizon_h"].iloc[-1] == 36.0
    expected = (pd.to_datetime(f["ts_utc"], utc=True) - pd.to_datetime(f["delivery_date"].map(
        lambda d: cutoff_timestamp_local(d).tz_convert("UTC")), utc=True)).dt.total_seconds() / 3600
    assert np.array_equal(f["forecast_horizon_h"].to_numpy(), expected.to_numpy())
    assert f["forecast_horizon_h"].between(13, 38).all()
