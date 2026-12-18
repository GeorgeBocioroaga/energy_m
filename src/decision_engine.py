"""Engine 3 -- Stochastic MILP flexible dispatch (Pillar 1) & bi-directional quantile hedging (Pillar 2).

Pillar 1: for every 2025 delivery day the HiGHS MILP (``scipy.optimize.milp``) schedules the
+-100 MW / 400 MWh asset against a forecast price signal. The signal (P50, the 0.2/0.6/0.2
quantile mix, or the quantile-grid mean) is chosen on the Sep-Dec 2024 validation fold, never on
2025; P50 stays unless an alternative earns at least 1% more there. A binary mode variable forbids simultaneous charge/discharge. Schedules are settled on the
*actual* 2025 EPEX SPOT DE-LU prices and compared with (a) the same MILP run on the D-7 weekly
naive price -- the desk's no-model baseline, which isolates the forecasting alpha from the asset's
intrinsic spread value -- and (b) a perfect-foresight oracle. A wear-cost sweep re-solves the year
at 0.5 / 5 / 10 EUR/MWh per leg (LFP degradation).

Pillar 2: newsvendor volume hedging of the scaled 1,000 MW portfolio, bidding the conformal
load quantile tau* = clip(c_u / (c_u + c_o), 0.15, 0.85) instead of the median, under a
parametric imbalance-cost model and a 3x3 sensitivity grid. The static-quantile benchmark that
splits the saving into "one fixed tau" and "regime switching" takes its tau from the 2024 cost
structure, so it is fixed before the 2025 test year starts.

Reference points: the battery uplift is measured against the same MILP on the D-7 price, the
hedge saving against bidding the P50 of the same load forecast. ``financial_summary`` reports the
two separately and adds a single-reference view (a D-7 desk for both: D-7 price for the battery,
D-7 load for the bid), gross and net of the same wear cost.

Both pillars report a 95 % circular block-bootstrap CI (B = 2,000 resamples of 365 days,
7-day blocks wrapped around the year end) and 95 % daily VaR / CVaR.
"""
from __future__ import annotations

from dataclasses import replace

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


def dispatch_signals(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Candidate expected-price signals built from the conformal quantile grid (forecasts only)."""
    g = np.asarray(QUANTILE_GRID)
    Q = df[[f"price_q{int(round(t * 100)):02d}" for t in QUANTILE_GRID]].to_numpy(dtype=float)
    grid_mean = np.trapezoid(Q, g, axis=1) / (g[-1] - g[0])
    return {
        "p50": df["price_q50"].to_numpy(dtype=float),
        "mix_02_06_02": (0.2 * df["price_q10"] + 0.6 * df["price_q50"] + 0.2 * df["price_q90"]).to_numpy(dtype=float),
        "quantile_grid_mean": grid_mean,
    }


def settle_year(df: pd.DataFrame, signal: np.ndarray, asset: FlexAsset = ASSET) -> pd.DataFrame:
    """Dispatch each day on ``signal`` and settle on the realised price; one row per day."""
    actual_all = df["y_price"].to_numpy(dtype=float)
    rows, plans = [], np.zeros((len(df), 3))
    for day, idx in df.groupby("delivery_date").indices.items():
        idx = np.sort(idx)
        sol = solve_daily_dispatch(signal[idx], asset)
        actual = actual_all[idx]
        thr = float(np.sum(sol["charge"] + sol["discharge"]))
        gain = float(np.sum((sol["discharge"] - sol["charge"]) * actual))
        plans[idx, 0], plans[idx, 1], plans[idx, 2] = sol["charge"], sol["discharge"], sol["soc"]
        rows.append({"delivery_date": day, "gain_eur": gain, "wear_eur": asset.wear_cost_eur_mwh * thr,
                     "discharge_mwh": float(np.sum(sol["discharge"]))})
    out = pd.DataFrame(rows).set_index("delivery_date")
    out.attrs["plans"] = plans
    return out


MIN_SIGNAL_EDGE = 0.01   # an alternative to P50 must earn >= 1% more on validation to replace it


def select_dispatch_signal(val: pd.DataFrame | None) -> tuple[str, dict]:
    """Choose the dispatch signal on the Sep-Dec 2024 validation fold.

    P50 is the default. A quantile blend replaces it only if it settles at least ``MIN_SIGNAL_EDGE``
    more on validation: four months of arbitrage cannot separate sub-percent differences from noise.
    """
    if val is None or val.empty:
        return "p50", {}
    sig = dispatch_signals(val)
    scores = {k: float(settle_year(val, v)["gain_eur"].sum()) for k, v in sig.items()}
    best = max(scores, key=scores.get)
    return (best if scores[best] >= (1 + MIN_SIGNAL_EDGE) * scores["p50"] else "p50"), scores


def run_pillar1(pred: pd.DataFrame, validation: pd.DataFrame | None = None,
                wear_grid: tuple[float, ...] = (0.5, 5.0, 10.0)) -> tuple[pd.DataFrame, dict]:
    """Dispatch every 2025 day on forecasts, settle on actual prices, compare to naive and oracle."""
    pred = pred.sort_values("ts_utc").reset_index(drop=True).copy()
    choice, val_scores = select_dispatch_signal(validation)
    signal = dispatch_signals(pred)[choice]
    pred["price_dispatch_signal"] = signal

    ml = settle_year(pred, signal)
    plans = ml.attrs["plans"]
    naive = settle_year(pred, pred["price_B0_Weekly_Naive"].to_numpy(dtype=float))
    p50_gain = float(ml["gain_eur"].sum()) if choice == "p50" else float(settle_year(pred, pred["price_q50"].to_numpy(dtype=float))["gain_eur"].sum())
    actual = pred["y_price"].to_numpy(dtype=float)
    oracle = settle_year(pred, actual)
    lp_gain = 0.0
    for _, idx in pred.groupby("delivery_date").indices.items():
        idx = np.sort(idx)
        lp = solve_daily_dispatch(actual[idx], integer=False)
        lp_gain += float(np.sum((lp["discharge"] - lp["charge"]) * actual[idx]))

    pred["bess_charge_mw"], pred["bess_discharge_mw"], pred["bess_soc_mwh"] = plans[:, 0], plans[:, 1], plans[:, 2]
    pred["bess_net_grid_mw"] = plans[:, 0] - plans[:, 1]
    pred["bess_naive_net_grid_mw"] = naive.attrs["plans"][:, 0] - naive.attrs["plans"][:, 1]
    daily = pd.DataFrame({
        "gain_eur": ml["gain_eur"], "gain_net_wear_eur": ml["gain_eur"] - ml["wear_eur"],
        "naive_gain_eur": naive["gain_eur"], "uplift_vs_naive_eur": ml["gain_eur"] - naive["gain_eur"],
        "oracle_gain_eur": oracle["gain_eur"], "throughput_mwh": ml["discharge_mwh"],
    })
    cap = ASSET.capacity_mwh
    wear_sens = {}
    for wc in wear_grid:
        a = replace(ASSET, wear_cost_eur_mwh=wc)
        r_ml = ml if wc == ASSET.wear_cost_eur_mwh else settle_year(pred, signal, a)
        r_nv = naive if wc == ASSET.wear_cost_eur_mwh else settle_year(pred, pred["price_B0_Weekly_Naive"].to_numpy(dtype=float), a)
        net_ml = float((r_ml["gain_eur"] - r_ml["wear_eur"]).sum())
        net_nv = float((r_nv["gain_eur"] - r_nv["wear_eur"]).sum())
        wear_sens[f"{wc:g}"] = {
            "wear_eur_mwh_per_leg": wc, "roundtrip_eur_mwh": 2 * wc,
            "gross_gain_eur": float(r_ml["gain_eur"].sum()), "wear_cost_eur": float(r_ml["wear_eur"].sum()),
            "net_gain_eur": net_ml, "naive_net_gain_eur": net_nv, "ml_uplift_net_eur": net_ml - net_nv,
            "equivalent_full_cycles": float(r_ml["discharge_mwh"].sum() / cap),
            "active_days": int((r_ml["discharge_mwh"] > 0).sum()),
        }
    total, naive_total, orc_total = daily["gain_eur"].sum(), daily["naive_gain_eur"].sum(), daily["oracle_gain_eur"].sum()
    naive_net = float(naive["gain_eur"].sum() - naive["wear_eur"].sum())
    summary = {
        "dispatch_signal": choice,
        "dispatch_signal_validation_sep_dec_2024_eur": val_scores,
        "annual_gain_eur": float(total),
        "annual_gain_net_wear_eur": float(daily["gain_net_wear_eur"].sum()),
        "naive_dispatch_gain_eur": float(naive_total),
        "p50_dispatch_gain_eur": p50_gain,
        "naive_dispatch_gain_net_wear_eur": naive_net,
        "ml_uplift_vs_naive_eur": float(total - naive_total),
        "ml_uplift_vs_naive_net_wear_eur": float(daily["gain_net_wear_eur"].sum() - naive_net),
        "naive_oracle_capture_pct": float(100 * naive_total / orc_total),
        "oracle_annual_gain_eur": float(orc_total),
        "lp_relaxation_oracle_eur": float(lp_gain),
        "oracle_capture_ratio_pct": float(100 * total / orc_total),
        "equivalent_full_cycles": float(daily["throughput_mwh"].sum() / cap),
        "positive_days": int((daily["gain_eur"] > 0).sum()),
        "uplift_positive_days": int((daily["uplift_vs_naive_eur"] > 0).sum()),
        "eur_per_mw_year": float(total / ASSET.power_mw),
        "wear_sensitivity": wear_sens,
    }
    summary.update(bootstrap_summary(daily["gain_eur"].to_numpy()))
    up = bootstrap_summary(daily["uplift_vs_naive_eur"].to_numpy())
    summary["ml_uplift_bootstrap_ci95"] = up["bootstrap_ci95"]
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


def ex_ante_static_tau(prices: np.ndarray, pi_base: float = 10.0, asym: float = 1.0) -> float:
    """Static newsvendor quantile from a past year's realised cost structure (mean of the clipped hourly ratio).

    Called on 2024 prices, it fixes the static benchmark before the 2025 test year, so the benchmark
    does not borrow the 2025 mean of the dynamic tau.
    """
    p = np.asarray(prices, dtype=float)
    cu = pi_base + asym * (0.25 * np.maximum(p, 0) + 40.0 * (p > 150))
    co = pi_base + asym * (45.0 * (p <= 0) + 0.50 * np.maximum(-p, 0))
    return float(np.mean(np.clip(cu / (cu + co), 0.15, 0.85)))


def run_pillar2(pred: pd.DataFrame, national_mean_mw: float, pi_base: float = 10.0, asym: float = 1.0,
                with_bootstrap: bool = True, static_tau: float | None = None) -> tuple[pd.Series, dict]:
    """Newsvendor hedge on the scaled portfolio. ``static_tau`` is the fixed benchmark quantile; pass the
    ex-ante value from ``ex_ante_static_tau`` (2024). Without it the 2025 mean of the dynamic tau is used,
    which is an in-sample benchmark and is labelled as such in the output."""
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
    tau_static = float(np.mean(tau)) if static_tau is None else float(static_tau)
    bid_static = interp_quantile(Q, np.full(len(Q), tau_static))
    bid_naive = alpha * pred["load_B0_Seasonal_Naive"].to_numpy() if "load_B0_Seasonal_Naive" in pred else None
    pen_p50 = realised_penalty(load, bid_p50, price, pi_base, asym)
    pen_dyn = realised_penalty(load, bid_dyn, price, pi_base, asym)
    pen_static = realised_penalty(load, bid_static, price, pi_base, asym)
    dates = pred["delivery_date"].to_numpy()
    daily = pd.DataFrame({"d": dates, "p50": pen_p50, "dyn": pen_dyn, "static": pen_static}).groupby("d").sum()
    savings = daily["p50"] - daily["dyn"]
    static_saving = float((daily["p50"] - daily["static"]).sum())
    out = {
        "scale_alpha": float(alpha),
        "annual_penalty_p50_eur": float(daily["p50"].sum()),
        "annual_penalty_dynamic_eur": float(daily["dyn"].sum()),
        "annual_saving_eur": float(savings.sum()),
        "saving_pct_of_penalty": float(100 * savings.sum() / daily["p50"].sum()),
        "mean_tau": float(np.mean(tau)),
        "static_tau": tau_static,
        "static_tau_source": ("2024 realised cost structure, fixed before the test year" if static_tau is not None
                              else "2025 mean of the dynamic tau (in-sample)"),
        "static_tau_saving_eur": static_saving,
        "dynamic_regime_uplift_eur": float(savings.sum() - static_saving),
        "dynamic_share_of_saving_pct": float(100 * (savings.sum() - static_saving) / savings.sum()) if savings.sum() else 0.0,
        "tau_share_above_median": float(np.mean(tau > 0.5)),
        "reference_bid": "P50 of the same load forecast",
    }
    if bid_naive is not None:
        out["annual_penalty_naive_d7_bid_eur"] = float(realised_penalty(load, bid_naive, price, pi_base, asym).sum())
        out["annual_saving_vs_naive_d7_bid_eur"] = out["annual_penalty_naive_d7_bid_eur"] - out["annual_penalty_dynamic_eur"]
    if with_bootstrap:
        out.update(bootstrap_summary(savings.to_numpy()))
        cv_p50, cv_dyn = var_cvar(-daily["p50"].to_numpy()), var_cvar(-daily["dyn"].to_numpy())
        out["cvar95_daily_penalty_p50_eur"] = -cv_p50["cvar95_daily_eur"]
        out["cvar95_daily_penalty_dynamic_eur"] = -cv_dyn["cvar95_daily_eur"]
        out["cvar95_reduction_pct"] = float(100 * (1 - out["cvar95_daily_penalty_dynamic_eur"] / out["cvar95_daily_penalty_p50_eur"]))
        out.update({f"saving_{k}": v for k, v in var_cvar(savings.to_numpy()).items()})
    series = pd.Series(tau, index=pred.index, name="hedge_tau")
    return series, {"summary": out, "daily": daily.assign(saving=savings), "bid_dyn": bid_dyn, "bid_p50": bid_p50,
                    "bid_static": bid_static}


def financial_summary(p1: dict, p2: dict, sens: dict, asset: dict) -> dict:
    """Engine 3 money block for metrics_summary.json, with every reference point named.

    ``ml_alpha_vs_naive_desk_eur`` keeps its historical key: it adds the battery uplift (reference: the
    same MILP on the D-7 price) and the hedge saving (reference: the P50 bid of the same forecast), so it
    mixes two references. ``ml_alpha_components`` names both, and ``ml_alpha_single_reference`` restates
    the total against one D-7 desk, gross and net of the same wear cost.
    """
    wear = p1["wear_sensitivity"]
    base_wear = f"{asset['wear_cost_eur_mwh']:g}"
    comp = {
        "battery_uplift_vs_d7_price_plan_eur": p1["ml_uplift_vs_naive_eur"],
        "battery_uplift_vs_d7_price_plan_net_wear_eur": p1["ml_uplift_vs_naive_net_wear_eur"],
        "hedge_saving_vs_p50_bid_eur": p2["annual_saving_eur"],
        "wear_cost_eur_mwh_per_leg": asset["wear_cost_eur_mwh"],
        "references": "battery: same MILP on the D-7 price; hedge: P50 bid of the same load forecast",
    }
    single = None
    if "annual_saving_vs_naive_d7_bid_eur" in p2:
        single = {
            "reference": "one D-7 desk: D-7 price for the battery plan, D-7 load for the bid",
            "gross_eur": p1["ml_uplift_vs_naive_eur"] + p2["annual_saving_vs_naive_d7_bid_eur"],
            "net_wear_eur": p1["ml_uplift_vs_naive_net_wear_eur"] + p2["annual_saving_vs_naive_d7_bid_eur"],
            "by_wear_cost_eur": {k: v["ml_uplift_net_eur"] + p2["annual_saving_vs_naive_d7_bid_eur"] for k, v in wear.items()},
        }
    return {
        "pillar1_spot_arbitrage": p1,
        "pillar2_quantile_hedge": p2,
        "sensitivity_matrix": sens,
        "combined_annual_value_eur": p1["annual_gain_eur"] + p2["annual_saving_eur"],
        "ml_alpha_vs_naive_desk_eur": p1["ml_uplift_vs_naive_eur"] + p2["annual_saving_eur"],
        "ml_alpha_reference_note": "two references: battery vs the D-7 price plan, hedge vs the P50 bid",
        "ml_alpha_components": comp,
        "ml_alpha_single_reference": single,
        "combined_net_wear_range_eur": [
            min(v["net_gain_eur"] for v in wear.values()) + p2["annual_saving_eur"],
            max(v["net_gain_eur"] for v in wear.values()) + p2["annual_saving_eur"]],
        "combined_net_wear_base_eur": wear[base_wear]["net_gain_eur"] + p2["annual_saving_eur"] if base_wear in wear else None,
        "asset": asset,
    }


def engine3_kpis(fin: dict) -> dict:
    """Engine 3 entries of ``headline_kpis`` (shared by the pipeline and ``scripts/refresh_decisions.py``)."""
    p1, p2 = fin["pillar1_spot_arbitrage"], fin["pillar2_quantile_hedge"]
    single = fin.get("ml_alpha_single_reference") or {}
    return {
        "pillar1_annual_eur": p1["annual_gain_eur"],
        "pillar1_ci95_low_eur": p1["bootstrap_ci95"][0],
        "pillar1_ci95_high_eur": p1["bootstrap_ci95"][1],
        "oracle_capture_pct": p1["oracle_capture_ratio_pct"],
        "pillar2_annual_eur": p2["annual_saving_eur"],
        "pillar2_ci95_low_eur": p2["bootstrap_ci95"][0],
        "pillar2_ci95_high_eur": p2["bootstrap_ci95"][1],
        "combined_annual_eur": fin["combined_annual_value_eur"],
        "combined_net_wear_low_eur": fin["combined_net_wear_range_eur"][0],
        "combined_net_wear_high_eur": fin["combined_net_wear_range_eur"][1],
        "pillar1_naive_dispatch_eur": p1["naive_dispatch_gain_eur"],
        "pillar1_ml_uplift_eur": p1["ml_uplift_vs_naive_eur"],
        "pillar1_ml_uplift_net_wear_eur": p1["ml_uplift_vs_naive_net_wear_eur"],
        "pillar1_ml_uplift_ci95_low_eur": p1["ml_uplift_bootstrap_ci95"][0],
        "naive_oracle_capture_pct": p1["naive_oracle_capture_pct"],
        "pillar1_cycles": p1["equivalent_full_cycles"],
        "pillar2_dynamic_uplift_eur": p2["dynamic_regime_uplift_eur"],
        "pillar2_static_tau_eur": p2["static_tau_saving_eur"],
        "pillar2_static_tau": p2["static_tau"],
        "pillar2_saving_vs_naive_d7_bid_eur": p2.get("annual_saving_vs_naive_d7_bid_eur"),
        "ml_alpha_total_eur": fin["ml_alpha_vs_naive_desk_eur"],
        "ml_alpha_single_reference_gross_eur": single.get("gross_eur"),
        "ml_alpha_single_reference_net_wear_eur": single.get("net_wear_eur"),
    }


def sensitivity_matrix(pred: pd.DataFrame, national_mean_mw: float) -> dict:
    grid = {}
    for pb in (5.0, 10.0, 20.0):
        for a in (0.5, 1.0, 1.5):
            _, r = run_pillar2(pred, national_mean_mw, pb, a, with_bootstrap=False)
            grid[f"pi{int(pb)}_x{a}"] = r["summary"]["annual_saving_eur"]
    return {"pi_base": [5, 10, 20], "asymmetry": [0.5, 1.0, 1.5], "annual_saving_eur": grid}


# ============================================================================ risk statistics
def block_bootstrap_annual(daily: np.ndarray, B: int = BOOTSTRAP_SAMPLES, block: int = 7, seed: int = SEED) -> np.ndarray:
    """Circular block bootstrap of the 365 daily P&L values -> distribution of the annual total.

    Blocks wrap around the year end (index mod n), so the first and last days of the year are drawn
    as often as any other day; a plain moving-block scheme under-samples them.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(daily, dtype=float)
    n = len(x)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(B, -1)[:, :n]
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
