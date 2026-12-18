"""Explainability: exact TreeSHAP attributions of the flagship ensembles of Engines 1 & 2.

Each 2025 quarter is explained with the models that actually produced its forecasts. The ensemble
attribution is the blend-weighted sum of the TreeSHAP values of every tree member (LightGBM and
CatBoost, anchored or level-space), so

    flagship = anchor + base_value + non_tree_term + sum_j phi_j

holds exactly for every hour, where ``non_tree_term`` is the weighted output of the Spline-Ridge and
24h-net members (reported as a single bar in the waterfalls).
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


def _tree_shap(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(phi[n, k], base[n]) for a fitted LightGBM or CatBoost learner wrapper."""
    est = model.model
    if est.__class__.__module__.startswith("catboost"):
        from catboost import Pool

        sv = np.asarray(est.get_feature_importance(Pool(X), type="ShapValues"))
        return sv[:, :-1], sv[:, -1]
    import shap

    expl = shap.TreeExplainer(est)
    phi = np.asarray(expl.shap_values(X, check_additivity=False))
    return phi, np.full(len(X), float(np.ravel(expl.expected_value)[0]))


def shap_ensemble(runs: dict, weights: dict[str, float], F: pd.DataFrame, cols: list[str], segments: list,
                  anchor: np.ndarray, level_members: set[str] = frozenset(), tree_members: set[str] = frozenset(),
                  n_quarters: int = 4) -> dict:
    """Blend-weighted TreeSHAP over the 2025 quarterly refits.

    ``weights`` maps run keys to convex blend weights; level-space members explain the price level,
    so their base value is shifted by -anchor to express them in residual units.
    Returns rows (positional), phi, base, non_tree (all aligned) and the tree weight share.
    """
    segs = segments[-n_quarters:]
    rows = np.concatenate([s.val_idx for s in segs])
    phi = np.zeros((len(rows), len(cols)))
    base = np.zeros(len(rows))
    non_tree = np.zeros(len(rows))
    for key, w in weights.items():
        if w <= 0:
            continue
        run = runs[key]
        if key not in tree_members:
            non_tree += w * run.preds[rows]
            continue
        off = 0
        for model, seg in zip(run.models[-n_quarters:], segs):
            n = len(seg.val_idx)
            p_k, b_k = _tree_shap(model, F.iloc[seg.val_idx][cols].to_numpy())
            if key in level_members:
                b_k = b_k - anchor[seg.val_idx]
            phi[off:off + n] += w * p_k
            base[off:off + n] += w * b_k
            off += n
    share = float(sum(w for k, w in weights.items() if k in tree_members))
    return {"rows": rows, "phi": phi, "base": base, "non_tree": non_tree, "tree_weight_share": share}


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
