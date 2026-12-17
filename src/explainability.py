"""Explainability: exact TreeSHAP attributions for the Optuna-LightGBM members of Engines 1 & 2.

Each 2025 quarter is explained with the model that actually produced its forecasts, so the
attributions (in MW for demand, EUR/MWh for the price residual) are faithful to the holdout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.ml_core import SegmentRun


def shap_holdout(run: SegmentRun, F: pd.DataFrame, cols: list[str], segments: list, n_quarters: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rows, shap_values[n, k], base_values[n]) for the 2025 quarterly segments."""
    import shap

    rows, vals, bases = [], [], []
    for model, seg in list(zip(run.models, segments))[-n_quarters:]:
        X = F.iloc[seg.val_idx][cols].to_numpy()
        expl = shap.TreeExplainer(model.model)
        sv = np.asarray(expl.shap_values(X, check_additivity=False))
        rows.append(seg.val_idx)
        vals.append(sv)
        bases.append(np.full(len(seg.val_idx), float(np.ravel(expl.expected_value)[0])))
    return np.concatenate(rows), np.vstack(vals), np.concatenate(bases)


def global_importance(shap_vals: np.ndarray, cols: list[str]) -> pd.Series:
    return pd.Series(np.abs(shap_vals).mean(axis=0), index=cols).sort_values(ascending=False)


def hourly_top_drivers(shap_vals: np.ndarray, cols: list[str], k: int = 3) -> pd.DataFrame:
    order = np.argsort(-np.abs(shap_vals), axis=1)[:, :k]
    out = {}
    for j in range(k):
        out[f"shap_driver_{j + 1}"] = np.asarray(cols)[order[:, j]]
        out[f"shap_value_{j + 1}"] = shap_vals[np.arange(len(shap_vals)), order[:, j]]
    return pd.DataFrame(out)


def daily_top_drivers(shap_vals: np.ndarray, cols: list[str], mask: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
    """Mean signed contribution over a delivery day, ranked by magnitude."""
    mean = shap_vals[mask].mean(axis=0)
    idx = np.argsort(-np.abs(mean))[:k]
    return [(cols[i], float(mean[i])) for i in idx]


def error_heatmap(dates: pd.Series, hours: np.ndarray, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """Month x Hour MAE matrix."""
    df = pd.DataFrame({"month": pd.to_datetime(dates).dt.month.to_numpy(), "hour": hours, "ae": np.abs(p - y)})
    return df.pivot_table(index="month", columns="hour", values="ae", aggfunc="mean")
