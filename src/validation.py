"""Expanding walk-forward cross-validation with a 48 h embargo and exponential recency weights."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import EMBARGO_HOURS, RECENCY_HALF_LIFE_YEARS, TEST_YEAR

TRAIN_START = pd.Timestamp("2019-01-15")  # 14-day warm-up for the 336 h lags
CV_FOLDS = [
    ("2023-07-01", "2023-09-30"),
    ("2023-10-01", "2023-12-31"),
    ("2024-01-01", "2024-04-30"),
    ("2024-05-01", "2024-08-31"),  # solar cannibalisation peak
    ("2024-09-01", "2024-12-31"),  # includes the 936 EUR/MWh Dunkelflaute
]


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    weights: np.ndarray
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def recency_weights(ts_local: pd.Series, reference: pd.Timestamp, half_life_years: float = RECENCY_HALF_LIFE_YEARS) -> np.ndarray:
    """w_t = exp(-ln 2 * dyears_t / half_life)."""
    ref = pd.Timestamp(reference)
    t = pd.to_datetime(ts_local).dt.tz_localize(None) if getattr(ts_local.dt, "tz", None) else pd.to_datetime(ts_local)
    dyears = (ref - t).dt.total_seconds() / (365.25 * 86400)
    return np.exp(-np.log(2) * np.clip(dyears.values, 0, None) / half_life_years)


def _make_fold(frame: pd.DataFrame, name: str, val_start: str, val_end: str, uniform: bool = False) -> Fold:
    dates = frame["delivery_date"]
    vs, ve = pd.Timestamp(val_start), pd.Timestamp(val_end)
    train_end = vs - pd.Timedelta(hours=EMBARGO_HOURS)  # exclusive end -> 48 h purge gap
    tr = np.where((dates >= TRAIN_START) & (dates < train_end))[0]
    va = np.where((dates >= vs) & (dates <= ve))[0]
    w = np.ones(len(tr)) if uniform else recency_weights(frame["delivery_date"].iloc[tr], train_end)
    return Fold(name, tr, va, w, train_end, vs, ve)


def walk_forward_folds(frame: pd.DataFrame, uniform: bool = False) -> list[Fold]:
    """The 5 expanding folds over the post-nuclear regime (2023-07 .. 2024-12)."""
    return [_make_fold(frame, f"Fold {i + 1}", a, b, uniform) for i, (a, b) in enumerate(CV_FOLDS)]


def holdout_split(frame: pd.DataFrame, uniform: bool = False) -> Fold:
    """Final fit on 2019-01-15 .. 2024-12-29 (48 h embargo) and evaluation on the 2025 holdout."""
    return _make_fold(frame, "Holdout 2025", f"{TEST_YEAR}-01-01", f"{TEST_YEAR}-12-31", uniform)


HOLDOUT_QUARTERS = [
    (f"{TEST_YEAR}-01-01", f"{TEST_YEAR}-03-31"),
    (f"{TEST_YEAR}-04-01", f"{TEST_YEAR}-06-30"),
    (f"{TEST_YEAR}-07-01", f"{TEST_YEAR}-09-30"),
    (f"{TEST_YEAR}-10-01", f"{TEST_YEAR}-12-31"),
]


def holdout_quarterly_folds(frame: pd.DataFrame, uniform: bool = False) -> list[Fold]:
    """Production cadence for the 2025 holdout: expanding quarterly refits, each trained only
    on data delivered >= 48 h before the quarter starts (no 2025 label of the quarter is seen)."""
    return [_make_fold(frame, f"2025 Q{i + 1}", a, b, uniform) for i, (a, b) in enumerate(HOLDOUT_QUARTERS)]


def holdout_refit_report(frame: pd.DataFrame) -> list[dict]:
    """What each 2025 refit trained on, for the reports: training rows from the test year and the real gap.

    The embargo is set in local delivery days, so its length in UTC hours moves with the clock change:
    the refit for 1 April trains up to 29 March and the gap to the first scored hour is 47 h, not 48 h.
    """
    out = []
    ts = pd.to_datetime(frame["ts_utc"], utc=True)
    for f in holdout_quarterly_folds(frame):
        tr_ts, va_ts = ts.iloc[f.train_idx], ts.iloc[f.val_idx]
        out.append({
            "quarter": f.name, "val_start": str(f.val_start.date()), "train_last_delivery_day": str((f.train_end - pd.Timedelta(days=1)).date()),
            "train_hours_from_test_year": int((frame["delivery_date"].iloc[f.train_idx].dt.year == TEST_YEAR).sum()),
            "gap_hours_utc": float((va_ts.min() - (tr_ts.max() + pd.Timedelta(hours=1))).total_seconds() / 3600),
        })
    return out
