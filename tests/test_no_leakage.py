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
