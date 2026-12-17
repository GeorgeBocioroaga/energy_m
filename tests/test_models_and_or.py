"""Model & operations-research contracts: CQR non-crossing, calibrated coverage, BESS physics."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import (
    FLEX_CAPACITY_MWH, FLEX_INITIAL_SOC_MWH, FLEX_POWER_MW, METRICS_PATH, PREDICTIONS_PATH, QUANTILE_GRID,
)
from src.econometrics import diebold_mariano
from src.ml_core import monotone, rolling_cqr

QCOLS = {
    "load": [f"load_q{int(round(t * 100)):02d}" for t in QUANTILE_GRID],
    "price": [f"price_q{int(round(t * 100)):02d}" for t in QUANTILE_GRID],
}


def _artifacts():
    if not (PREDICTIONS_PATH.exists() and METRICS_PATH.exists()):
        pytest.skip("pipeline artefacts not generated yet (run scripts/run_pipeline.py)")
    return pd.read_parquet(PREDICTIONS_PATH), json.loads(METRICS_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- synthetic unit tests
def test_rolling_cqr_is_monotone_and_calibrates_synthetic():
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=200, freq="D")
    dates = np.repeat(days, 24)
    hours = np.tile(np.arange(24), len(days))
    y = rng.normal(0, 2.0, len(dates))
    # deliberately mis-calibrated (too narrow) raw quantiles from N(0, 1)
    z = np.array([-1.2816, -0.6745, 0.0, 0.6745, 0.8416, 1.2816])
    Q = np.tile(z, (len(dates), 1))
    ev = dates >= np.datetime64("2024-04-01")
    out = rolling_cqr(pd.Series(dates), hours, y, Q, ev)
    assert np.all(np.diff(out[ev], axis=1) >= -1e-12)
    picp = np.mean((y[ev] >= out[ev, 0]) & (y[ev] <= out[ev, 5]))
    assert 0.75 <= picp <= 0.85
    raw_picp = np.mean((y[ev] >= Q[ev, 0]) & (y[ev] <= Q[ev, 5]))
    assert raw_picp < 0.6


def test_monotone_projection():
    Q = np.array([[3.0, 1.0, 2.0, 5.0, 4.0, 6.0]])
    assert np.all(np.diff(monotone(Q), axis=1) >= 0)


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(1)
    e = rng.normal(size=4000)
    res = diebold_mariano(0.7 * e, e)
    assert res["dm_stat"] < 0 and res["p_value"] < 1e-4


# ----------------------------------------------------------------------------- artefact contracts
@pytest.mark.parametrize("engine", ["load", "price"])
def test_no_quantile_crossings_2025(engine):
    pred, _ = _artifacts()
    Q = pred[QCOLS[engine]].to_numpy()
    assert len(Q) == 8760
    assert np.isfinite(Q).all()
    assert int(np.sum(np.diff(Q, axis=1) < -1e-9)) == 0


def test_demand_headline_gates():
    _, m = _artifacts()
    d = m["demand"]
    assert d["holdout_2025"]["M4_Flagship_Ensemble_CQR"]["mae"] < 1250.0
    assert d["improvement_vs_entsoe_pct"] > 35.0
    assert d["diebold_mariano"]["M4_vs_ENTSOE"]["p_value"] < 1e-4
    assert 0.775 <= d["intervals_2025_calibrated"]["picp_80"] <= 0.825


def test_price_headline_gates():
    _, m = _artifacts()
    p = m["price"]
    flag = p["holdout_2025"]["M5_Flagship_Anchored_Ensemble_CQR"]["mae"]
    assert flag < 15.0
    assert flag < p["holdout_2025"]["B0_Weekly_Naive"]["mae"]
    assert flag < p["holdout_2025"]["M2_Direct_LGBM_Unanchored"]["mae"]
    assert p["classifiers"]["negative"]["roc_auc"] > 0.92


def test_bess_soc_bounds_and_daily_neutrality():
    pred, _ = _artifacts()
    soc = pred["bess_soc_mwh"].to_numpy()
    assert len(soc) == 8760
    assert soc.min() >= -1e-6 and soc.max() <= FLEX_CAPACITY_MWH + 1e-6
    assert np.abs(pred["bess_charge_mw"]).max() <= FLEX_POWER_MW + 1e-6
    assert np.abs(pred["bess_discharge_mw"]).max() <= FLEX_POWER_MW + 1e-6
    end_of_day = pred.groupby("delivery_date")["bess_soc_mwh"].last()
    assert len(end_of_day) == 365
    assert np.abs(end_of_day - FLEX_INITIAL_SOC_MWH).max() < 1e-5


def test_financial_pillars_bootstrap_positive():
    _, m = _artifacts()
    fin = m["financials"]
    assert fin["pillar1_spot_arbitrage"]["bootstrap_ci95"][0] > 0
    assert fin["pillar2_quantile_hedge"]["bootstrap_ci95"][0] > 0


# ----------------------------------------------------------------------------- Engine 4 (Gemini) contracts
def _synthetic_packet():
    from src.gemini_advisor import BlockSummary, DayTradingContextPacket, MilpSchedule, ShapDriver

    blocks = [BlockSummary(block=b, load_p10_mw=900, load_p50_mw=1000, load_p90_mw=1100, price_p10_eur_mwh=-20,
                           price_p50_eur_mwh=40, price_p90_eur_mwh=90, max_prob_nonpositive_price=0.6,
                           max_prob_spike_gt150=0.05, mean_hedge_tau=0.4, flex_net_mw=50.0)
              for b in ["00-06", "06-10", "10-16", "16-21", "21-24"]]
    return DayTradingContextPacket(
        delivery_date="2025-05-11", scenario="solar_negative_cliff", portfolio_mean_mw=1000, flex_power_mw=100,
        blocks=blocks, max_prob_negative_price=0.6, max_prob_scarcity_spike=0.05, srmc_gas_eur=80.0,
        residual_load_min_gw=-5.0, residual_load_max_gw=40.0, solar_peak_gw=45.0, wind_mean_gw=10.0,
        price_anchor_7d_eur_mwh=60.0, top_shap_drivers=[ShapDriver(feature="residual_load_forecast_mw", contribution_eur_mwh=-30.0)],
        milp=MilpSchedule(charge_hours=[11, 12, 13], discharge_hours=[19, 20], expected_gain_eur=12000.0),
    )


def test_deterministic_fallback_without_key_passes_guardrails():
    from src.gemini_advisor import generate_briefing

    out = generate_briefing(_synthetic_packet(), key=None)
    assert out["mode"] == "deterministic_template"
    assert out["guardrail_audit"]["passed"]
    assert "Deterministic Quant Template" in out["memo"]["headline"]


def test_guardrails_reject_out_of_bounds_memo():
    from src.gemini_advisor import deterministic_memo, deterministic_risk_gate, verify_trading_memo_guardrails

    p = _synthetic_packet()
    memo = deterministic_memo(p, deterministic_risk_gate(p)).model_dump()
    memo["block_orders"][0]["limit_price_cap_eur_mwh"] = 5000.0   # above EPEX cap
    memo["block_orders"][1]["flex_dispatch_mw"] = 150.0           # beyond asset rating
    memo["block_orders"][2]["recommended_quantile_tau"] = 0.97    # outside [0.10, 0.90]
    audit = verify_trading_memo_guardrails(memo, p)
    failed = {c["check"] for c in audit["checks"] if not c["passed"]}
    assert not audit["passed"]
    assert {"limit_price_in_EPEX_[-500,4000]", "flex_dispatch_within_+-100MW", "quantile_tau_in_[0.10,0.90]"} <= failed


def test_cached_briefings_pass_guardrails():
    from src.config import GEMINI_CACHE_PATH

    if not GEMINI_CACHE_PATH.exists():
        pytest.skip("Gemini cache not generated yet")
    cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding="utf-8"))
    assert set(cache["briefings"]) == {"solar_negative_cliff", "winter_dunkelflaute_peak", "high_wind_export_surge", "german_brueckentag"}
    for b in cache["briefings"].values():
        assert b["guardrail_audit"]["passed"], b["guardrail_audit"]
        for o in b["memo"]["block_orders"]:
            assert -500.0 <= o["limit_price_cap_eur_mwh"] <= 4000.0
            assert abs(o["flex_dispatch_mw"]) <= 100.0
            assert 0.10 <= o["recommended_quantile_tau"] <= 0.90
