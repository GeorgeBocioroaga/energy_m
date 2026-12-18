"""Engine 1 -- Multi-paradigm day-ahead demand forecasting with rolling 60-day CQR.

Model ladder (all evaluated on the walk-forward CV 2023-07..2024-12 and the 2025 holdout):
B0 seasonal naive (L_{D-7,h}) -> B1 official ENTSO-E TSO forecast -> M1 pure causal LightGBM
without any TSO input -> M2 spline-Ridge -> M3 24h PyTorch net -> M4 flagship convex ensemble
(Optuna-LightGBM + CatBoost-MAE + 24h net) with rolling-CQR P10..P90 quantiles.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from src.config import QUANTILE_GRID
from src.econometrics import diebold_mariano
from src.features import TSO_DERIVED, build_features, perturb_weather_nwp
from src.ml_core import (
    CatPoint, DayNet24, LGBMPoint, LGBMQuantile, SplineRidge, convex_weights, interval_metrics,
    monotone, point_metrics, predict_segments, rolling_cqr, run_segments, set_global_seed,
    tune_lgbm_optuna,
)
from src.validation import holdout_quarterly_folds, walk_forward_folds

LOGGER = logging.getLogger(__name__)
TARGET, BASE = "y_load", "load_forecast_mw"
MODEL_LABELS = {
    "B0_Seasonal_Naive": "Seasonal Naive (D-7)",
    "B1_Official_ENTSOE_TSO": "ENTSO-E Official TSO",
    "M1_Pure_Causal_LGBM_No_TSO": "Pure Causal LGBM (no TSO)",
    "M2_Econometric_Spline_Ridge": "Spline Ridge",
    "M3_Deep_MultiHorizon_24h_Net": "24h Neural Net",
    "M4_Flagship_Ensemble_CQR": "Flagship Ensemble + CQR",
}


def run_demand_engine(F: pd.DataFrame, clean: pd.DataFrame, cols: list[str], tuned: dict | None = None,
                      n_trials: int = 25, stress_test: bool = True) -> dict:
    set_global_seed()
    t0 = time.time()
    timings: dict[str, float] = {}
    folds, quarters = walk_forward_folds(F), holdout_quarterly_folds(F)
    segs = folds + quarters
    y = F[TARGET].to_numpy(dtype=float)
    base = F[BASE].to_numpy(dtype=float)
    r = y - base
    cv_mask = np.zeros(len(F), bool)
    for f in folds:
        cv_mask[f.val_idx] = True
    te_mask = np.zeros(len(F), bool)
    for q in quarters:
        te_mask[q.val_idx] = True
    tso_ok = F["is_tso_forecast_missing"].to_numpy() == 0

    # ---------------- Optuna tuning of the flagship LightGBM (cached)
    if tuned is None:
        scale = float(1.35 * np.nanmedian(np.abs(r[folds[-1].train_idx] - np.nanmedian(r[folds[-1].train_idx]))))
        tuned = tune_lgbm_optuna(F, cols, r, folds[-3:], n_trials=n_trials, scale=scale)
    timings["optuna"] = time.time() - t0

    preds: dict[str, np.ndarray] = {
        "B0_Seasonal_Naive": F["load_lag_168h"].to_numpy(dtype=float),
        "B1_Official_ENTSOE_TSO": base.copy(),
    }
    runs = {}
    t = time.time()
    no_tso = [c for c in cols if c not in TSO_DERIVED]
    m1 = run_segments(lambda: LGBMPoint({"n_estimators": 500, "learning_rate": 0.05}), F, no_tso, y, segs)
    preds["M1_Pure_Causal_LGBM_No_TSO"] = m1.preds
    timings["M1"] = time.time() - t
    t = time.time()
    runs["ridge"] = run_segments(SplineRidge, F, cols, r, segs)
    preds["M2_Econometric_Spline_Ridge"] = base + runs["ridge"].preds
    timings["M2"] = time.time() - t
    t = time.time()
    runs["lgbm"] = run_segments(lambda: LGBMPoint(tuned["params"]), F, cols, r, segs)
    timings["lgbm"] = time.time() - t
    t = time.time()
    runs["cat"] = run_segments(CatPoint, F, cols, r, segs)
    timings["catboost"] = time.time() - t
    t = time.time()
    runs["nn"] = run_segments(DayNet24, F, cols, r, segs)
    preds["M3_Deep_MultiHorizon_24h_Net"] = base + runs["nn"].preds
    timings["nn"] = time.time() - t
    preds["Optuna_LGBM"] = base + runs["lgbm"].preds
    preds["CatBoost_MAE"] = base + runs["cat"].preds

    # ---------------- convex ensemble weights on OOF CV
    members = ["ridge", "lgbm", "cat", "nn"]
    P_oof = np.column_stack([runs[k].preds[cv_mask] for k in members])
    w = convex_weights(P_oof, r[cv_mask], step=0.01)
    ens_r = np.column_stack([runs[k].preds for k in members]) @ w
    preds["M4_Flagship_Ensemble_CQR"] = base + ens_r

    # ---------------- quantiles: LightGBM quantile offsets centred on the ensemble + rolling CQR
    t = time.time()
    qsegs = [folds[-1]] + quarters
    hist_mask = np.zeros(len(F), bool)
    for s in qsegs:
        hist_mask[s.val_idx] = True
    raw_q = np.column_stack([run_segments(lambda a=a: LGBMQuantile(a), F, cols, r, qsegs).preds for a in QUANTILE_GRID])
    i50 = list(QUANTILE_GRID).index(0.5)
    Qc = monotone(np.where(hist_mask[:, None], (base + ens_r)[:, None] + raw_q - raw_q[:, [i50]], np.nan))
    Q_raw = Qc.copy()
    Qcal = rolling_cqr(F["delivery_date"], F["hour_local"].to_numpy(), y, Qc, te_mask)
    timings["quantiles_cqr"] = time.time() - t

    # ---------------- metrics
    ladder = list(MODEL_LABELS)
    metrics = {"holdout_2025": {}, "cv_2023_2024": {}}
    for k in ladder + ["Optuna_LGBM", "CatBoost_MAE"]:
        p = preds[k]
        mask_te = te_mask & (tso_ok if k == "B1_Official_ENTSOE_TSO" else True)
        mask_cv = cv_mask & (tso_ok if k == "B1_Official_ENTSOE_TSO" else True)
        metrics["holdout_2025"][k] = point_metrics(y[mask_te], p[mask_te])
        metrics["cv_2023_2024"][k] = point_metrics(y[mask_cv], p[mask_cv])
        mape = np.mean(np.abs(p[mask_te] - y[mask_te]) / y[mask_te]) * 100
        metrics["holdout_2025"][k]["mape_pct"] = float(mape)
    yt, Qt = y[te_mask], Qcal[te_mask]
    metrics["intervals_2025_calibrated"] = interval_metrics(yt, Qt)
    metrics["intervals_2025_uncalibrated"] = interval_metrics(yt, Q_raw[te_mask])
    flag = metrics["holdout_2025"]["M4_Flagship_Ensemble_CQR"]["mae"]
    tso = metrics["holdout_2025"]["B1_Official_ENTSOE_TSO"]["mae"]
    metrics["improvement_vs_entsoe_pct"] = float(100 * (1 - flag / tso))
    metrics["improvement_vs_naive_pct"] = float(100 * (1 - flag / metrics["holdout_2025"]["B0_Seasonal_Naive"]["mae"]))
    dm_mask = te_mask & tso_ok
    metrics["diebold_mariano"] = {
        "M4_vs_ENTSOE": diebold_mariano(preds["M4_Flagship_Ensemble_CQR"][dm_mask] - y[dm_mask], base[dm_mask] - y[dm_mask]),
        "M4_vs_Naive": diebold_mariano(preds["M4_Flagship_Ensemble_CQR"][te_mask] - y[te_mask], preds["B0_Seasonal_Naive"][te_mask] - y[te_mask]),
        "M4_vs_SplineRidge": diebold_mariano(preds["M4_Flagship_Ensemble_CQR"][te_mask] - y[te_mask], preds["M2_Econometric_Spline_Ridge"][te_mask] - y[te_mask]),
    }
    metrics["ensemble_weights"] = {"Spline_Ridge": float(w[0]), "Optuna_LGBM": float(w[1]), "CatBoost_MAE": float(w[2]),
                                   "24h_Net": float(w[3])}
    metrics["optuna"] = tuned
    metrics["features"] = {"n": len(cols), "n_no_tso": len(no_tso)}

    # ---------------- NWP stress test (ERA5-perfect vs perturbed 24-36h NWP weather)
    if stress_test:
        t = time.time()
        Fp = build_features(perturb_weather_nwp(clean))
        pr = {k: predict_segments(runs[k], Fp, cols, segs) for k in members}
        ens_p = Fp[BASE].to_numpy() + np.column_stack([pr[k] for k in members]) @ w
        mae_p = float(np.mean(np.abs(ens_p[te_mask] - y[te_mask])))
        metrics["nwp_stress_test"] = {
            "mae_era5": flag, "mae_perturbed_nwp": mae_p, "degradation_pct": float(100 * (mae_p / flag - 1)),
            "still_beats_entsoe_pct": float(100 * (1 - mae_p / tso)),
        }
        timings["nwp_stress"] = time.time() - t
    timings["total"] = time.time() - t0
    metrics["timings_s"] = {k: round(v, 1) for k, v in timings.items()}

    out = F.loc[te_mask, ["ts_utc", "ts_local", "delivery_date", "hour_local", TARGET, BASE]].copy()
    for k in ladder + ["Optuna_LGBM", "CatBoost_MAE"]:
        out[f"load_{k}"] = preds[k][te_mask]
    for j, tau in enumerate(QUANTILE_GRID):
        out[f"load_q{int(round(tau * 100)):02d}"] = Qcal[te_mask, j]
    return {"metrics": metrics, "predictions": out, "runs": runs, "weights": w, "cols": cols,
            "segments": segs, "tuned": tuned, "oof_mask": cv_mask,
            "members": members}
