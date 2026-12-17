"""Engine 3 -- Stochastic MILP flexible dispatch (Pillar 1) & bi-directional quantile hedging (Pillar 2).

Pillar 1: for every 2025 delivery day the HiGHS MILP (``scipy.optimize.milp``) schedules the
+-100 MW / 400 MWh asset against the risk-adjusted price p~_h = 0.2 P10 + 0.6 P50 + 0.2 P90
(forecasts only). A binary mode variable forbids simultaneous charge/discharge. The schedule is
then settled on the *actual* 2025 EPEX SPOT DE-LU prices. A perfect-foresight oracle with the
same solver gives the capture ratio. ``scipy.optimize.linprog(method="highs")`` provides the LP
relaxation bound for reference.

Pillar 2: newsvendor volume hedging of the scaled 1,000 MW portfolio, bidding the conformal
load quantile tau* = clip(c_u / (c_u + c_o), 0.15, 0.85) instead of the median, under a
parametric imbalance-cost model and a 3x3 sensitivity grid.

Both pillars report a 95 % daily block-bootstrap CI (B = 2,000 resamples of 365 days) and
95 % daily VaR / CVaR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from src.config import BOOTSTRAP_SAMPLES, PORTFOLIO_MEAN_MW, QUANTILE_GRID, SEED, FlexAsset

ASSET = FlexAsset()


# ============================================================================ Pillar 1 -- MILP dispatch
def solve_daily_dispatch(prices: np.ndarray, asset: FlexAsset = ASSET, integer: bool = True) -> dict:
    """Optimal (c, d, s) for one delivery day; variables x = [c_0..c_{n-1}, d_.., s_.., u_..]."""
    p = np.asarray(prices, dtype=float)
    n = len(p)
    ec, ed = asset.eta_charge, asset.eta_discharge
    P, E, S0 = asset.power_mw, asset.capacity_mwh, asset.initial_soc_mwh
    nv = 4 * n if integer else 3 * n
    cost = np.zeros(nv)
    cost[:n] = p + asset.wear_cost_eur_mwh
    cost[n : 2 * n] = -p + asset.wear_cost_eur_mwh
    # SoC dynamics: s_h - s_{h-1} - ec*c_h + d_h/ed = 0 (s_{-1} = S0)
    A = np.zeros((n + 1, nv))
    b = np.zeros(n + 1)
    for h in range(n):
        A[h, 2 * n + h] = 1.0
        if h > 0:
            A[h, 2 * n + h - 1] = -1.0
        A[h, h] = -ec
        A[h, n + h] = 1.0 / ed
    b[0] = S0
    A[n, 3 * n - 1] = 1.0  # daily energy neutrality s_{n-1} = S0
    b[n] = S0
    lb = np.zeros(nv)
    ub = np.concatenate([np.full(n, P), np.full(n, P), np.full(n, E)] + ([np.ones(n)] if integer else []))
    if integer:
        # c_h <= P u_h ; d_h <= P (1 - u_h)
        M = np.zeros((2 * n, nv))
        for h in range(n):
            M[h, h], M[h, 3 * n + h] = 1.0, -P
            M[n + h, n + h], M[n + h, 3 * n + h] = 1.0, P
        cons = [LinearConstraint(A, b, b), LinearConstraint(M, -np.inf, np.concatenate([np.zeros(n), np.full(n, P)]))]
        integrality = np.concatenate([np.zeros(3 * n), np.ones(n)])
        res = milp(cost, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
                   options={"disp": False, "mip_rel_gap": 1e-7})
        x = res.x
        ok = res.success
    else:
        res = linprog(cost, A_eq=A, b_eq=b, bounds=list(zip(lb, ub)), method="highs")
        x, ok = res.x, res.success
    if not ok or x is None:  # pragma: no cover - infeasibility cannot occur (idle is feasible)
        x = np.zeros(nv)
        x[2 * n : 3 * n] = S0
    c, d, s = x[:n], x[n : 2 * n], x[2 * n : 3 * n]
    c[c < 1e-9], d[d < 1e-9] = 0.0, 0.0
    return {"charge": c, "discharge": d, "soc": np.clip(s, 0.0, E), "objective": float(res.fun) if ok else 0.0}


def run_pillar1(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Dispatch every 2025 day on forecasts, settle on actual prices, compare to the oracle."""
    pred = pred.sort_values("ts_utc").copy()
    p_tilde = 0.2 * pred["price_q10"] + 0.6 * pred["price_q50"] + 0.2 * pred["price_q90"]
    pred["price_risk_adjusted"] = p_tilde
    charge = np.zeros(len(pred))
    discharge = np.zeros(len(pred))
    soc = np.zeros(len(pred))
    rows = []
    for day, idx in pred.groupby("delivery_date").indices.items():
        idx = np.sort(idx)
        actual = pred["y_price"].to_numpy()[idx]
        sol = solve_daily_dispatch(p_tilde.to_numpy()[idx])
        orc = solve_daily_dispatch(actual)
        lp = solve_daily_dispatch(actual, integer=False)
        charge[idx], discharge[idx], soc[idx] = sol["charge"], sol["discharge"], sol["soc"]
        gain = float(np.sum((sol["discharge"] - sol["charge"]) * actual))
        wear = float(ASSET.wear_cost_eur_mwh * np.sum(sol["charge"] + sol["discharge"]))
        o_gain = float(np.sum((orc["discharge"] - orc["charge"]) * actual))
        rows.append({
            "delivery_date": day, "gain_eur": gain, "gain_net_wear_eur": gain - wear,
            "oracle_gain_eur": o_gain, "lp_relaxation_gain_eur": float(np.sum((lp["discharge"] - lp["charge"]) * actual)),
            "throughput_mwh": float(np.sum(sol["discharge"])),
        })
    pred["bess_charge_mw"], pred["bess_discharge_mw"], pred["bess_soc_mwh"] = charge, discharge, soc
    pred["bess_net_grid_mw"] = charge - discharge
    daily = pd.DataFrame(rows).set_index("delivery_date")
    summary = {
        "annual_gain_eur": float(daily["gain_eur"].sum()),
        "annual_gain_net_wear_eur": float(daily["gain_net_wear_eur"].sum()),
        "oracle_annual_gain_eur": float(daily["oracle_gain_eur"].sum()),
        "lp_relaxation_oracle_eur": float(daily["lp_relaxation_gain_eur"].sum()),
        "oracle_capture_ratio_pct": float(100 * daily["gain_eur"].sum() / daily["oracle_gain_eur"].sum()),
        "equivalent_full_cycles": float(daily["throughput_mwh"].sum() / ASSET.capacity_mwh),
        "positive_days": int((daily["gain_eur"] > 0).sum()),
        "eur_per_mw_year": float(daily["gain_eur"].sum() / ASSET.power_mw),
    }
    summary.update(bootstrap_summary(daily["gain_eur"].to_numpy()))
    summary.update(var_cvar(daily["gain_eur"].to_numpy()))
    return pred, {"summary": summary, "daily": daily}


# ============================================================================ Pillar 2 -- quantile hedge
def interp_quantile(Q: np.ndarray, tau: np.ndarray, grid=QUANTILE_GRID) -> np.ndarray:
    """Row-wise linear interpolation of a monotone quantile matrix at level tau (clamped to grid)."""
    g = np.asarray(grid)
    t = np.clip(tau, g[0], g[-1])
    j = np.clip(np.searchsorted(g, t, side="right") - 1, 0, len(g) - 2)
    w = (t - g[j]) / (g[j + 1] - g[j])
    rows = np.arange(len(Q))
    return Q[rows, j] + w * (Q[rows, j + 1] - Q[rows, j])


def unit_costs(price_p50, price_p10, p_spike, p_neg, pi_base=10.0, asym=1.0):
    """Expected short (c_u) and long (c_o) imbalance costs per MWh (Section 5.4)."""
    c_u = pi_base + asym * (0.25 * np.maximum(price_p50, 0) + 40.0 * p_spike)
    c_o = pi_base + asym * (45.0 * p_neg + 0.50 * np.maximum(-price_p10, 0))
    return c_u, c_o


def realised_penalty(load, bid, price, pi_base=10.0, asym=1.0) -> np.ndarray:
    """Hourly imbalance penalty (EUR) settled on realised prices: the same cost model with
    regime indicators observed ex post."""
    short = np.maximum(load - bid, 0.0)
    long_ = np.maximum(bid - load, 0.0)
    cu = pi_base + asym * (0.25 * np.maximum(price, 0) + 40.0 * (price > 150))
    co = pi_base + asym * (45.0 * (price <= 0) + 0.50 * np.maximum(-price, 0))
    return short * cu + long_ * co


def run_pillar2(pred: pd.DataFrame, national_mean_mw: float, pi_base: float = 10.0, asym: float = 1.0,
                with_bootstrap: bool = True) -> tuple[pd.Series, dict]:
    alpha = PORTFOLIO_MEAN_MW / national_mean_mw
    qcols = [f"load_q{int(round(t * 100)):02d}" for t in QUANTILE_GRID]
    Q = alpha * pred[qcols].to_numpy()
    load = alpha * pred["y_load"].to_numpy()
    price = pred["y_price"].to_numpy()
    c_u, c_o = unit_costs(pred["price_q50"].to_numpy(), pred["price_q10"].to_numpy(),
                          pred["prob_price_spike_gt150"].to_numpy(), pred["prob_price_nonpositive"].to_numpy(),
                          pi_base, asym)
    tau = np.clip(c_u / (c_u + c_o), 0.15, 0.85)
    bid_dyn = interp_quantile(Q, tau)
    bid_p50 = alpha * pred["load_q50"].to_numpy()
    pen_p50 = realised_penalty(load, bid_p50, price, pi_base, asym)
    pen_dyn = realised_penalty(load, bid_dyn, price, pi_base, asym)
    dates = pred["delivery_date"].to_numpy()
    daily = pd.DataFrame({"d": dates, "p50": pen_p50, "dyn": pen_dyn}).groupby("d").sum()
    savings = daily["p50"] - daily["dyn"]
    out = {
        "scale_alpha": float(alpha),
        "annual_penalty_p50_eur": float(daily["p50"].sum()),
        "annual_penalty_dynamic_eur": float(daily["dyn"].sum()),
        "annual_saving_eur": float(savings.sum()),
        "saving_pct_of_penalty": float(100 * savings.sum() / daily["p50"].sum()),
        "mean_tau": float(np.mean(tau)),
        "tau_share_above_median": float(np.mean(tau > 0.5)),
    }
    if with_bootstrap:
        out.update(bootstrap_summary(savings.to_numpy()))
        cv_p50, cv_dyn = var_cvar(-daily["p50"].to_numpy()), var_cvar(-daily["dyn"].to_numpy())
        out["cvar95_daily_penalty_p50_eur"] = -cv_p50["cvar95_daily_eur"]
        out["cvar95_daily_penalty_dynamic_eur"] = -cv_dyn["cvar95_daily_eur"]
        out["cvar95_reduction_pct"] = float(100 * (1 - out["cvar95_daily_penalty_dynamic_eur"] / out["cvar95_daily_penalty_p50_eur"]))
        out.update({f"saving_{k}": v for k, v in var_cvar(savings.to_numpy()).items()})
    series = pd.Series(tau, index=pred.index, name="hedge_tau")
    return series, {"summary": out, "daily": daily.assign(saving=savings), "bid_dyn": bid_dyn, "bid_p50": bid_p50}


def sensitivity_matrix(pred: pd.DataFrame, national_mean_mw: float) -> dict:
    grid = {}
    for pb in (5.0, 10.0, 20.0):
        for a in (0.5, 1.0, 1.5):
            _, r = run_pillar2(pred, national_mean_mw, pb, a, with_bootstrap=False)
            grid[f"pi{int(pb)}_x{a}"] = r["summary"]["annual_saving_eur"]
    return {"pi_base": [5, 10, 20], "asymmetry": [0.5, 1.0, 1.5], "annual_saving_eur": grid}


# ============================================================================ risk statistics
def block_bootstrap_annual(daily: np.ndarray, B: int = BOOTSTRAP_SAMPLES, block: int = 7, seed: int = SEED) -> np.ndarray:
    """Moving-block bootstrap of the 365 daily P&L values -> distribution of the annual total."""
    rng = np.random.default_rng(seed)
    x = np.asarray(daily, dtype=float)
    n = len(x)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    return x[idx].sum(axis=1)


def bootstrap_summary(daily: np.ndarray) -> dict:
    dist = block_bootstrap_annual(daily)
    return {
        "bootstrap_ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
        "bootstrap_mean": float(dist.mean()),
        "bootstrap_B": int(len(dist)),
        "bootstrap_distribution_sample": np.round(dist[:400], 1).tolist(),
    }


def var_cvar(daily: np.ndarray, level: float = 0.95) -> dict:
    x = np.sort(np.asarray(daily, dtype=float))
    k = max(1, int(np.floor((1 - level) * len(x))))
    return {"var95_daily_eur": float(np.quantile(x, 1 - level)), "cvar95_daily_eur": float(x[:k].mean())}
