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


def test_circular_bootstrap_is_unbiased():
    from src.decision_engine import block_bootstrap_annual

    rng = np.random.default_rng(3)
    daily = np.concatenate([rng.normal(10, 3, 358), np.full(7, 1.0)])  # low-value year-end week
    dist = block_bootstrap_annual(daily)
    assert abs(dist.mean() - daily.sum()) / daily.sum() < 0.005
    _, m = _artifacts()
    for key, total in (("pillar1_spot_arbitrage", "annual_gain_eur"), ("pillar2_quantile_hedge", "annual_saving_eur")):
        s = m["financials"][key]
        assert abs(s["bootstrap_mean"] - s[total]) / abs(s[total]) < 0.005


def test_dispatch_and_alpha_reporting():
    _, m = _artifacts()
    p1, p2 = m["financials"]["pillar1_spot_arbitrage"], m["financials"]["pillar2_quantile_hedge"]
    assert p1["annual_gain_eur"] >= p1["p50_dispatch_gain_eur"] - 1e-6          # Full AI >= Standard ML P50
    assert p1["ml_uplift_vs_naive_eur"] == pytest.approx(p1["annual_gain_eur"] - p1["naive_dispatch_gain_eur"])
    assert set(p1["wear_sensitivity"]) == {"0.5", "5", "10"}
    cycles = [p1["wear_sensitivity"][k]["equivalent_full_cycles"] for k in ("0.5", "5", "10")]
    assert cycles[0] >= cycles[1] >= cycles[2]                                  # more wear -> fewer cycles
    assert p2["dynamic_regime_uplift_eur"] == pytest.approx(p2["annual_saving_eur"] - p2["static_tau_saving_eur"])
    # the static benchmark tau is fixed from 2024 prices, not from the 2025 mean of the dynamic tau
    assert p2["static_tau_source"].startswith("2024") and p2["static_tau"] != pytest.approx(p2["mean_tau"], abs=1e-6)
    comp, single = m["financials"]["ml_alpha_components"], m["financials"]["ml_alpha_single_reference"]
    assert m["financials"]["ml_alpha_vs_naive_desk_eur"] == pytest.approx(
        comp["battery_uplift_vs_d7_price_plan_eur"] + comp["hedge_saving_vs_p50_bid_eur"])
    assert single["gross_eur"] == pytest.approx(p1["ml_uplift_vs_naive_eur"] + p2["annual_saving_vs_naive_d7_bid_eur"])
    assert single["net_wear_eur"] < single["gross_eur"]


def test_static_tau_is_fixed_from_the_year_before_the_test():
    """Audit 01 P1(c): the static benchmark must not borrow the evaluated year; it comes from 2024 prices alone."""
    from src.config import CLEAN_DATA_PATH
    from src.decision_engine import ex_ante_static_tau

    if not CLEAN_DATA_PATH.exists():
        pytest.skip("clean dataset not built yet")
    clean = pd.read_parquet(CLEAN_DATA_PATH)
    y = clean["ts_local"].dt.year
    tau_2024 = ex_ante_static_tau(clean.loc[y == 2024, "price_eur_mwh"].to_numpy())
    shifted = clean.loc[y == 2025, "price_eur_mwh"].to_numpy() * 3.0      # any 2025 change leaves the 2024 tau alone
    assert ex_ante_static_tau(clean.loc[y == 2024, "price_eur_mwh"].to_numpy()) == tau_2024
    assert ex_ante_static_tau(shifted) != tau_2024
    _, m = _artifacts()
    assert m["financials"]["pillar2_quantile_hedge"]["static_tau"] == pytest.approx(tau_2024)


# ----------------------------------------------------------------------------- Engine 4 (Gemini) contracts
def _synthetic_packet():
    from src.gemini_advisor import BlockSummary, DayTradingContextPacket, MilpSchedule, ShapDriver

    blocks = [BlockSummary(block=b, load_p10_mw=900, load_p50_mw=1000, load_p90_mw=1100, price_p10_eur_mwh=-20,
                           price_p50_eur_mwh=40, price_p90_eur_mwh=90, max_prob_nonpositive_price=0.6,
                           max_prob_spike_gt150=0.05, mean_hedge_tau=0.4, flex_net_mw=f, hours=h)
              # a physical plan: charge 11-13h through the solar block, discharge 19-20h into the evening peak
              for b, f, h in zip(["00-06", "06-10", "10-16", "16-21", "21-24"], [0.0, 0.0, 30.0, -33.1, 0.0], [6, 4, 6, 5, 3])]
    plan = [0.0] * 24
    plan[11] = plan[12] = plan[13] = 60.0
    plan[19] = plan[20] = -82.8        # 180 MWh in x 0.959 x 0.959 = 165.6 MWh out: the day ends at the start level
    return DayTradingContextPacket(
        delivery_date="2025-05-11", scenario="solar_negative_cliff", portfolio_mean_mw=1000, flex_power_mw=100,
        blocks=blocks, max_prob_negative_price=0.6, max_prob_scarcity_spike=0.05, srmc_gas_eur=80.0,
        residual_load_min_gw=-5.0, residual_load_max_gw=40.0, solar_peak_gw=45.0, wind_mean_gw=10.0,
        price_anchor_7d_eur_mwh=60.0, top_shap_drivers=[ShapDriver(feature="residual_load_forecast_mw", contribution_eur_mwh=-30.0)],
        milp=MilpSchedule(charge_hours=[11, 12, 13], discharge_hours=[19, 20], expected_gain_eur=12000.0, hourly_net_mw=plan),
    )


def test_deterministic_fallback_without_key_passes_guardrails():
    from src.gemini_advisor import generate_briefing

    out = generate_briefing(_synthetic_packet(), key=None)
    assert out["mode"] == "deterministic_template"
    assert out["guardrail_audit"]["passed"]
    assert "Template" not in out["memo"]["headline"] and "GEMINI_API_KEY" not in json.dumps(out["memo"])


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
    assert {"limit_price_in_EPEX_[-500,4000]", "flex_dispatch_within_power_limit", "quantile_tau_in_[0.10,0.90]"} <= failed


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


def test_scarcity_cap_guardrail_and_desk_prose():
    from src.gemini_advisor import (
        BlockSummary, deterministic_memo, deterministic_risk_gate, verify_trading_memo_guardrails,
    )

    p = _synthetic_packet()
    p.blocks[3] = BlockSummary(block="16-21", load_p10_mw=1200, load_p50_mw=1300, load_p90_mw=1400, price_p10_eur_mwh=150,
                               price_p50_eur_mwh=230, price_p90_eur_mwh=322.12, max_prob_nonpositive_price=0.0,
                               max_prob_spike_gt150=0.95, mean_hedge_tau=0.80, flex_net_mw=-33.1, hours=5)
    memo = deterministic_memo(p, deterministic_risk_gate(p))
    order = next(o for o in memo.block_orders if o.block == "16-21")
    assert order.action == "BUY_UPPER_QUANTILE" and order.limit_price_cap_eur_mwh == 4000.0
    audit = verify_trading_memo_guardrails(memo, p)
    assert audit["passed"], audit
    bad = memo.model_dump()
    bad["block_orders"][3]["limit_price_cap_eur_mwh"] = 322.12                   # the P90 curtailment trap
    bad["executive_summary"] += " Regime opportunistic_flex with probability 0.9481."
    failed = {c["check"] for c in verify_trading_memo_guardrails(bad, p)["checks"] if not c["passed"]}
    assert {"no_scarcity_curtailment_trap", "no_snake_case_identifiers_in_prose", "no_raw_decimal_probabilities_in_prose"} <= failed


# ----------------------------------------------------------------------------- Pass 2 regression tests
def test_guardrails_reject_energy_infeasible_plans():
    """F01 / audit 01 P1(d): the energy checks run hour by hour on the MILP plan, and the memo's block values must
    match that plan within 1 MW, so a block-average story cannot hide an infeasible schedule."""
    from src.gemini_advisor import deterministic_memo, deterministic_risk_gate, energy_checks, verify_trading_memo_guardrails

    p = _synthetic_packet()
    memo = deterministic_memo(p, deterministic_risk_gate(p)).model_dump()
    assert verify_trading_memo_guardrails(memo, p)["passed"]
    for o in memo["block_orders"]:
        o["flex_dispatch_mw"] = 100.0             # within the power rating, far from the plan
    failed = {c["check"] for c in verify_trading_memo_guardrails(memo, p)["checks"] if not c["passed"]}
    assert "flex_consistent_with_milp_schedule" in failed and "flex_dispatch_within_power_limit" not in failed
    memo = deterministic_memo(p, deterministic_risk_gate(p)).model_dump()
    memo["block_orders"][2]["flex_dispatch_mw"] += 1.5   # 1.5 MW off one block average is already a drift
    assert not verify_trading_memo_guardrails(memo, p)["passed"]
    # an hourly plan that charges flat out all day breaks both energy checks
    bad = p.model_copy(deep=True)
    bad.milp.hourly_net_mw = [100.0] * 24
    failed = {c["check"] for c in verify_trading_memo_guardrails(memo, bad)["checks"] if not c["passed"]}
    assert {"flex_state_of_charge_within_capacity", "flex_daily_energy_balance"} <= failed
    # a packet without an hourly plan cannot be certified; with the asset switched off any dispatch fails
    assert not any(ok for ok, _ in energy_checks([], 100.0).values())
    assert not energy_checks([1.0] + [0.0] * 23, 0.0)["flex_state_of_charge_within_capacity"][0]


def test_milp_hourly_plans_are_feasible_every_day():
    """The real 2025 MILP plans, rounded to 0.1 MW as in the packet, pass the hourly checks on all 365 days."""
    from src.gemini_advisor import energy_checks

    pred, _ = _artifacts()
    for day, g in pred.groupby("delivery_date"):
        plan = [round(float(v), 1) + 0.0 for v in g.sort_values("ts_utc")["bess_net_grid_mw"]]
        assert len(plan) in (23, 24, 25)
        assert all(ok for ok, _ in energy_checks(plan, FLEX_POWER_MW).values()), day


def test_guardrails_reject_invented_figures_in_the_prose():
    """Audit 01 P1(d): a figure that matches nothing in the packet, the risk gate or the orders fails the memo,
    wherever it sits (headline included); rounding to the written precision is accepted."""
    from src.gemini_advisor import deterministic_memo, deterministic_risk_gate, verify_trading_memo_guardrails

    p = _synthetic_packet()
    gate = deterministic_risk_gate(p)
    good = deterministic_memo(p, gate).model_dump()
    assert verify_trading_memo_guardrails(good, p, gate)["passed"]
    for invented in ["Expected value EUR 52,000.", "Peak EUR 987/MWh.", "Spike risk 63%.", "Buy 1,234 MW.", "Worth EUR 1.9m.",
                     "Wind 12.7 GW."]:
        memo = json.loads(json.dumps(good))
        memo["headline"] += " " + invented
        audit = verify_trading_memo_guardrails(memo, p, gate)
        failed = {c["check"]: c["detail"] for c in audit["checks"] if not c["passed"]}
        assert set(failed) == {"numbers_in_prose_traceable_to_packet"}, (invented, failed)
    for quoted in ["Plan value EUR 12,000.", "Solar peaks at 45 GW, P90 EUR 90/MWh.", "Charge 11-13h, risk level 2 of 3.",
                   "Ceiling EUR 4,000/MWh; 60% chance of a non-positive price."]:
        memo = json.loads(json.dumps(good))
        memo["headline"] += " " + quoted
        assert verify_trading_memo_guardrails(memo, p, gate)["passed"], quoted


def test_schema_rejects_unknown_action_and_non_finite_numbers():
    """F03: enum and number parity with the browser validator."""
    from src.gemini_advisor import deterministic_memo, deterministic_risk_gate, verify_trading_memo_guardrails

    p = _synthetic_packet()
    good = deterministic_memo(p, deterministic_risk_gate(p)).model_dump()
    for field, value in [("action", "UNKNOWN"), ("block", "24-25"), ("volume_mw", float("nan")), ("rationale", "")]:
        bad = json.loads(json.dumps(good, allow_nan=True))
        bad["block_orders"][0][field] = value
        audit = verify_trading_memo_guardrails(bad, p)
        assert not audit["passed"] and audit["checks"][0]["check"] == "pydantic_schema_valid", field


def test_cache_is_invalidated_when_the_packet_changes(tmp_path, monkeypatch):
    """F06: a cached memo is served only for the identical packet and only while it still passes every guardrail."""
    import src.gemini_advisor as ga

    monkeypatch.setattr(ga, "GEMINI_CACHE_PATH", tmp_path / "briefings.json")
    monkeypatch.setattr(ga, "load_api_key", lambda: None)   # never call the API from the test suite
    p = _synthetic_packet()
    first = ga.run_briefings({"day": p})
    assert first["served_from"] == "deterministic_template"
    assert first["briefings"]["day"]["packet_hash"] == ga.packet_hash(p)
    assert ga.run_briefings({"day": p})["served_from"] == "verified_cache"

    moved = p.model_copy(deep=True)       # same delivery date, much larger load in the night block
    moved.blocks[0] = moved.blocks[0].model_copy(update={"load_p10_mw": 1900.0, "load_p50_mw": 2000.0, "load_p90_mw": 2100.0})
    old_memo = first["briefings"]["day"]["memo"]
    assert not ga.verify_trading_memo_guardrails(old_memo, moved)["passed"]     # the old memo is now invalid
    again = ga.run_briefings({"day": moved})
    assert again["served_from"] != "verified_cache"
    assert again["briefings"]["day"]["packet_hash"] == ga.packet_hash(moved)
    assert again["briefings"]["day"]["guardrail_audit"]["passed"]
    assert again["briefings"]["day"]["memo"]["block_orders"][0]["volume_mw"] > 1500

    cache = json.loads((tmp_path / "briefings.json").read_text(encoding="utf-8"))   # same hash, tampered memo
    cache["briefings"]["day"]["memo"]["block_orders"][0]["limit_price_cap_eur_mwh"] = 9999.0
    (tmp_path / "briefings.json").write_text(json.dumps(cache), encoding="utf-8")
    healed = ga.run_briefings({"day": moved})
    assert healed["served_from"] != "verified_cache" and healed["briefings"]["day"]["guardrail_audit"]["passed"]


def test_portfolio_scaling_ignores_the_2025_holdout(raw_df, clean_and_report):
    """F07: the 1,000 MW scaling factor uses 2019-2024 load only, so changing 2025 load leaves every 2025 bid unchanged."""
    from src.decision_engine import run_pillar2
    from src.preprocessing import sanitize

    clean, rep = clean_and_report
    pre = clean.loc[clean["ts_local"].dt.year < 2025, "load_actual_mw"].mean()
    assert rep["national_mean_load_mw"] == pytest.approx(round(pre, 2))
    assert rep["national_mean_load_mw"] == rep["national_mean_load_train_2019_2024_mw"] != rep["national_mean_load_all_years_mw"]
    raw = raw_df.copy()
    in_2025 = pd.to_datetime(raw["timestamp_utc"], utc=True).dt.tz_convert("Europe/Berlin").dt.year == 2025
    raw.loc[in_2025, "load_actual_mw"] *= 1.5
    _, rep2 = sanitize(raw, write_report=False)
    assert rep2["national_mean_load_mw"] == rep["national_mean_load_mw"]
    if PREDICTIONS_PATH.exists():
        pred = pd.read_parquet(PREDICTIONS_PATH).sort_values("ts_utc").head(24 * 14).reset_index(drop=True)
        a1 = run_pillar2(pred, rep["national_mean_load_mw"], with_bootstrap=False)[1]["summary"]["scale_alpha"]
        a2 = run_pillar2(pred, rep2["national_mean_load_mw"], with_bootstrap=False)[1]["summary"]["scale_alpha"]
        assert a1 == a2
        assert a1 * pred["load_q50"].iloc[0] == a2 * pred["load_q50"].iloc[0]   # first January 2025 bid


def test_reasoning_model_failover(monkeypatch):
    """A busy primary (503) hands the memo to the fallback model; the memo is live, guardrailed and the log stays concise."""
    import google.genai
    import src.gemini_advisor as ga

    p = _synthetic_packet()
    good = ga.deterministic_memo(p, ga.deterministic_risk_gate(p)).model_dump_json()
    calls = []

    class Busy(Exception):
        status_code = 503

    class FakeClient:
        def __init__(self, http_options=None):
            self.interactions, self.decisions = self, self

        def create(self, model, **kw):
            calls.append(model)
            if model == "gemini-decision-1":
                raise Busy()
            if model == "gemini-4-hydrogen":
                raise Busy()
            return type("R", (), {"output_text": good})()

    monkeypatch.setattr(google.genai, "Client", FakeClient)
    monkeypatch.setattr(ga, "RETRY_BACKOFF_S", 0.0)
    ga._QUOTA_EXHAUSTED.clear()
    out = ga.generate_briefing(p, key="test-key-not-real")
    assert out["mode"] == "live_gemini" and out["reasoning_model_used"] == "gemini-3.5-flash-lite"
    assert out["guardrail_audit"]["passed"]
    assert out["failover_notes"] == ["gemini-4-hydrogen HTTP 503 (high demand), switched to gemini-3.5-flash-lite"]
    assert not any(e.startswith("interactions") for e in out["api_errors"])
    assert calls.count("gemini-4-hydrogen") == 1    # the primary gets one fast attempt, no retries

    # every model busy -> rule-based memo, still guardrailed, with a short reason per model
    monkeypatch.setattr(FakeClient, "create", lambda self, model, **kw: (_ for _ in ()).throw(Busy()))
    out = ga.generate_briefing(p, key="test-key-not-real")
    assert out["mode"] == "deterministic_template" and out["guardrail_audit"]["passed"]
    assert any("gemini-3.5-flash-lite HTTP 503" in e for e in out["api_errors"])
