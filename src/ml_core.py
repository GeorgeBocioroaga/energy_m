"""Shared modelling core for Engines 1 & 2.

Every learner follows the same interface ``fit(F, idx, cols, r, w)`` / ``predict(F, idx, cols)``
where ``F`` is the causal feature store, ``idx`` positional row indices, ``r`` the
(residual) target and ``w`` the recency sample weights. Segments (CV folds or the quarterly
2025 refits) are :class:`src.validation.Fold` objects.
"""
from __future__ import annotations

import itertools
import logging
import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from src.config import CQR_WINDOW_DAYS, QUANTILE_GRID, SEED

LOGGER = logging.getLogger(__name__)


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


# ============================================================================ learners
class LGBMPoint:
    name = "LightGBM"

    def __init__(self, params: dict | None = None, objective: str = "l1"):
        base = dict(
            n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, objective=objective,
        )
        base.update(params or {})
        self.params = base
        self.model = None

    def fit(self, F, idx, cols, r, w):
        import lightgbm as lgb

        self.model = lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1, **self.params)
        self.model.fit(F.iloc[idx][cols].to_numpy(), r[idx], sample_weight=w)
        return self

    def predict(self, F, idx, cols):
        return self.model.predict(F.iloc[idx][cols].to_numpy())


class LGBMQuantile(LGBMPoint):
    name = "LightGBM-Quantile"

    def __init__(self, alpha: float, params: dict | None = None):
        p = dict(n_estimators=250, learning_rate=0.07, num_leaves=63, min_child_samples=60)
        p.update(params or {})
        super().__init__(p, objective="quantile")
        self.params["alpha"] = alpha


class CatPoint:
    name = "CatBoost"

    def __init__(self, params: dict | None = None):
        base = dict(loss_function="MAE", iterations=500, depth=6, learning_rate=0.1, l2_leaf_reg=3.0)
        base.update(params or {})
        self.params = base

    def fit(self, F, idx, cols, r, w):
        from catboost import CatBoostRegressor

        self.model = CatBoostRegressor(
            random_seed=SEED, verbose=0, thread_count=-1, allow_writing_files=False, **self.params
        )
        self.model.fit(F.iloc[idx][cols].to_numpy(), r[idx], sample_weight=w)
        return self

    def predict(self, F, idx, cols):
        return self.model.predict(F.iloc[idx][cols].to_numpy())


class SplineRidge:
    """M2 econometric benchmark: cubic B-splines on temperature/hour + scaled linear terms."""

    name = "Spline-Ridge"
    SPLINE_COLS = ("weather_temperature_2m_degc", "hour_of_day", "daily_mean_temp_degc", "residual_load_forecast_mw")

    def fit(self, F, idx, cols, r, w):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler

        spl = [c for c in self.SPLINE_COLS if c in cols]
        lin = [c for c in cols if c not in spl]
        pre = ColumnTransformer(
            [
                ("spline", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                     ("sp", SplineTransformer(n_knots=6, degree=3))]), spl),
                ("lin", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), lin),
            ]
        )
        self.cols = spl + lin
        self.model = Pipeline([("pre", pre), ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 25)))])
        self.model.fit(F.iloc[idx][self.cols], r[idx], ridge__sample_weight=w)
        return self

    def predict(self, F, idx, cols):
        return self.model.predict(F.iloc[idx][self.cols])


# ---------------------------------------------------------------------------- PyTorch 24h net
def _day_tensor(F: pd.DataFrame, idx: np.ndarray, X: np.ndarray, slots: int = 25):
    """Arrange hourly rows into (n_days, slots, n_feat) with a validity mask (DST-safe)."""
    dates = F["delivery_date"].to_numpy()[idx]
    uniq, day_id = np.unique(dates, return_inverse=True)
    pos = np.zeros(len(idx), dtype=int)
    order = np.lexsort((idx, day_id))
    counts = np.zeros(len(uniq), dtype=int)
    for o in order:
        pos[o] = counts[day_id[o]]
        counts[day_id[o]] += 1
    T = np.zeros((len(uniq), slots, X.shape[1]), dtype=np.float32)
    M = np.zeros((len(uniq), slots), dtype=np.float32)
    T[day_id, pos] = X
    M[day_id, pos] = 1.0
    return T, M, day_id, pos


class DayNet24:
    """M3 Deep Multi-Horizon 24h net: each sample is a full delivery day D.

    Conv1d(F, 64, k=3) + GELU -> residual MLP block (64->64) -> Linear(64, 1) per hour,
    HuberLoss(delta=1) on the scaled residual target, AdamW(2e-3, wd=1e-4), <= 40 epochs with
    early stopping on the last 60 training days.
    """

    name = "24h-Neural-Net"

    def __init__(self, epochs: int = 40, hidden: int = 64, patience: int = 6, batch: int = 64):
        self.epochs, self.hidden, self.patience, self.batch = epochs, hidden, patience, batch

    def _build(self, n_feat: int):
        import torch.nn as nn

        h = self.hidden

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(n_feat, h, kernel_size=3, padding=1)
                self.act = nn.GELU()
                self.block = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h))
                self.head = nn.Linear(h, 1)

            def forward(self, x):  # x: (B, T, F)
                z = self.act(self.conv(x.transpose(1, 2)).transpose(1, 2))
                z = z + self.block(z)
                return self.head(z).squeeze(-1)

        return Net()

    def _prep(self, F, idx, cols):
        X = F.iloc[idx][cols].to_numpy(dtype=np.float64)
        X = (X - self.mu) / self.sd
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def fit(self, F, idx, cols, r, w):
        import torch

        set_global_seed()
        torch.set_num_threads(max(1, torch.get_num_threads()))
        Xraw = F.iloc[idx][cols].to_numpy(dtype=np.float64)
        self.mu = np.nanmean(Xraw, axis=0)
        self.sd = np.nanstd(Xraw, axis=0) + 1e-6
        self.y_scale = float(np.nanstd(r[idx])) + 1e-6
        X = self._prep(F, idx, cols)
        T, M, day_id, pos = _day_tensor(F, idx, X)
        Y = np.zeros(M.shape, dtype=np.float32)
        Y[day_id, pos] = (r[idx] / self.y_scale).astype(np.float32)
        Wd = np.zeros(M.shape, dtype=np.float32)
        Wd[day_id, pos] = w.astype(np.float32)
        n_days = T.shape[0]
        n_val = min(60, max(10, n_days // 10))
        tr_days, va_days = np.arange(n_days - n_val), np.arange(n_days - n_val, n_days)
        Tt, Mt, Yt, Wt = map(torch.from_numpy, (T, M, Y, Wd))
        self.net = self._build(T.shape[2])
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = torch.nn.HuberLoss(delta=1.0, reduction="none")
        g = torch.Generator().manual_seed(SEED)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            perm = tr_days[torch.randperm(len(tr_days), generator=g).numpy()]
            for b in range(0, len(perm), self.batch):
                bi = torch.from_numpy(perm[b : b + self.batch])
                pred = self.net(Tt[bi])
                l = (loss_fn(pred, Yt[bi]) * Mt[bi] * Wt[bi]).sum() / (Mt[bi] * Wt[bi]).sum()
                opt.zero_grad()
                l.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vi = torch.from_numpy(va_days)
                pv = self.net(Tt[vi])
                vl = float((torch.abs(pv - Yt[vi]) * Mt[vi]).sum() / Mt[vi].sum())
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, F, idx, cols):
        import torch

        X = self._prep(F, idx, cols)
        T, M, day_id, pos = _day_tensor(F, idx, X)
        self.net.eval()
        with torch.no_grad():
            P = self.net(torch.from_numpy(T)).numpy()
        return P[day_id, pos] * self.y_scale


# ============================================================================ orchestration helpers
@dataclass
class SegmentRun:
    """Predictions (residual scale) of one learner over a list of segments."""

    preds: np.ndarray                     # full-length array, NaN outside the segments' val rows
    models: list = field(default_factory=list)


def run_segments(factory: Callable[[], object], F, cols, r, segments) -> SegmentRun:
    out = np.full(len(F), np.nan)
    models = []
    for seg in segments:
        m = factory().fit(F, seg.train_idx, cols, r, seg.weights)
        out[seg.val_idx] = m.predict(F, seg.val_idx, cols)
        models.append(m)
    return SegmentRun(out, models)


def predict_segments(run: SegmentRun, F, cols, segments) -> np.ndarray:
    """Re-predict with already-fitted segment models (e.g. NWP stress test)."""
    out = np.full(len(F), np.nan)
    for m, seg in zip(run.models, segments):
        out[seg.val_idx] = m.predict(F, seg.val_idx, cols)
    return out


def tune_lgbm_optuna(F, cols, r, folds, n_trials: int = 25, scale: float = 1.0) -> dict:
    """Optuna (TPE, seed 42) search of LightGBM point hyper-parameters.

    Only MAE-consistent losses (L1 / Huber) are searched, so an anchored model is always compared with
    the level-space model under the same robust loss. Tree size is bounded (31-127 leaves, >= 30 rows
    per leaf) to generalise across price regimes, and the folds are averaged with linear recency weights.
    """
    import lightgbm as lgb
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xs = [(F.iloc[f.train_idx][cols].to_numpy(), r[f.train_idx], f.weights,
           F.iloc[f.val_idx][cols].to_numpy(), r[f.val_idx]) for f in folds]

    def objective(trial):
        obj = trial.suggest_categorical("objective", ["l1", "huber"])
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 300, 1200, step=100),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 31, 127, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 30, 200, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            subsample_freq=1,
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            objective=obj,
        )
        if obj == "huber":
            params["alpha"] = scale
        maes = []
        for Xtr, ytr, w, Xva, yva in Xs:
            m = lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1, **params).fit(Xtr, ytr, sample_weight=w)
            maes.append(np.mean(np.abs(m.predict(Xva) - yva)))
        return float(np.average(maes, weights=np.arange(1, len(maes) + 1)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["subsample_freq"] = 1
    if best["objective"] == "huber":
        best["alpha"] = scale
    return {"params": best, "cv_mae": float(study.best_value), "n_trials": n_trials}


def convex_weights(P: np.ndarray, y: np.ndarray, step: float | None = None) -> np.ndarray:
    """Exact MAE-optimal convex combination of the columns of P.

    min_w sum_i |P_i w - y_i|  s.t.  w >= 0, sum(w) = 1  is a linear programme
    (w, e+, e-), solved with HiGHS. ``step`` (optional) rounds the weights to a grid for reporting.
    """
    from scipy.optimize import linprog
    from scipy.sparse import eye, hstack, csr_matrix

    m = np.all(np.isfinite(P), axis=1) & np.isfinite(y)
    P, y = P[m], y[m]
    n, k = P.shape
    c = np.concatenate([np.zeros(k), np.ones(2 * n)])
    A_eq = hstack([csr_matrix(P), eye(n), -eye(n)]).tocsr()
    A_sum = csr_matrix(np.concatenate([np.ones(k), np.zeros(2 * n)])[None, :])
    from scipy.sparse import vstack
    res = linprog(c, A_eq=vstack([A_eq, A_sum]), b_eq=np.concatenate([y, [1.0]]), bounds=(0, None), method="highs")
    w = np.clip(res.x[:k], 0, None) if res.success else np.full(k, 1.0 / k)
    w = w / w.sum()
    if step:
        w = np.round(w / step) * step
        w[np.argmax(w)] += 1.0 - w.sum()
    return w


# ============================================================================ conformal calibration
def monotone(Q: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(Q, axis=1)


def rolling_cqr(
    dates: pd.Series,
    hours: np.ndarray,
    y: np.ndarray,
    Q: np.ndarray,
    eval_mask: np.ndarray,
    window_days: int = CQR_WINDOW_DAYS,
    grid=QUANTILE_GRID,
) -> np.ndarray:
    """Causal rolling 60-day Conformalised Quantile Regression (Romano et al., 2019).

    For each evaluation day D the conformity scores E = max(q_lo - y, y - q_hi) are taken from
    the completed window [D-61, D-2] (realised by the D-1 10:00 cutoff), separately for peak
    (07-22) and off-peak hours, for the symmetric pairs (0.10, 0.90) and (0.25, 0.75). The
    finite-sample quantile at level (1 - a)(1 + 1/n) widens/narrows each pair; the 0.80
    quantile is re-positioned proportionally inside the calibrated [P75, P90] band and the
    whole vector is made monotone.
    """
    g = list(grid)
    i10, i25, i50, i75, i80, i90 = (g.index(t) for t in (0.10, 0.25, 0.50, 0.75, 0.80, 0.90))
    d = pd.to_datetime(dates).to_numpy()
    peak = (hours >= 7) & (hours <= 22)
    out = Q.copy()
    valid_hist = np.isfinite(y) & np.isfinite(Q).all(axis=1)
    eval_days = np.unique(d[eval_mask])
    for D in eval_days:
        lo = D - np.timedelta64(window_days + 1, "D")
        hi = D - np.timedelta64(2, "D")
        win = (d >= lo) & (d <= hi) & valid_hist
        today = (d == D) & eval_mask
        for stratum in (peak, ~peak):
            wmask, tmask = win & stratum, today & stratum
            if not tmask.any() or wmask.sum() < 48:
                continue
            for (a_lo, a_hi, alpha) in ((i10, i90, 0.20), (i25, i75, 0.50)):
                E = np.maximum(Q[wmask, a_lo] - y[wmask], y[wmask] - Q[wmask, a_hi])
                n = len(E)
                level = min(1.0, (1 - alpha) * (1 + 1.0 / n))
                qhat = np.quantile(E, level, method="higher")
                out[tmask, a_lo] = Q[tmask, a_lo] - qhat
                out[tmask, a_hi] = Q[tmask, a_hi] + qhat
    # Re-position P80 inside the calibrated [P75, P90] band (proportional to the raw geometry)
    raw_span = np.maximum(Q[:, i90] - Q[:, i75], 1e-9)
    frac = np.clip((Q[:, i80] - Q[:, i75]) / raw_span, 0.0, 1.0)
    out[eval_mask, i80] = (out[:, i75] + frac * (out[:, i90] - out[:, i75]))[eval_mask]
    out[eval_mask, i50] = Q[eval_mask, i50]
    out[eval_mask] = monotone(out[eval_mask])
    return out


# ============================================================================ metrics
def point_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = np.isfinite(y) & np.isfinite(p)
    e = p[m] - y[m]
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(e)),
        "n": int(m.sum()),
    }


def interval_metrics(y: np.ndarray, Q: np.ndarray, grid=QUANTILE_GRID) -> dict:
    g = list(grid)
    i10, i25, i75, i90 = (g.index(t) for t in (0.10, 0.25, 0.75, 0.90))
    pin = []
    for j, tau in enumerate(grid):
        u = y - Q[:, j]
        pin.append(np.mean(np.maximum(tau * u, (tau - 1) * u)))
    return {
        "picp_80": float(np.mean((y >= Q[:, i10]) & (y <= Q[:, i90]))),
        "picp_50": float(np.mean((y >= Q[:, i25]) & (y <= Q[:, i75]))),
        "mean_width_80": float(np.mean(Q[:, i90] - Q[:, i10])),
        "mean_pinball": float(np.mean(pin)),
        "quantile_crossings": int(np.sum(np.diff(Q, axis=1) < -1e-9)),
        "coverage_by_tau": {str(t): float(np.mean(y <= Q[:, j])) for j, t in enumerate(grid)},
    }
