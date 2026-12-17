"""Engine 4 -- Quant-grounded Gemini 4 Chief Procurement Strategist (google-genai >= 3.5.0).

Call graph for one delivery day D (all inputs are pre-12:00 CET forecasts, never realised data):

1. ``DayTradingContextPacket`` (Pydantic) -- 5 block summaries of CQR P10/P50/P90 demand and price,
   extreme-regime probabilities, SRMC gas, top-5 SHAP drivers (EUR/MWh) and the HiGHS MILP schedule.
2. ``gemini-decision-1`` on ``v1beta`` (``client.decisions.create``) -- three calibrated decisions
   (choice / noul / score) with zero output tokens.
3. ``gemini-4-hydrogen`` on ``v1`` (``client.interactions.create``) -- a JSON-schema constrained
   ``ProcurementAdvisoryMemo``.
4. ``verify_trading_memo_guardrails`` -- deterministic EPEX / physical / numerical-fidelity audit.

Dual mode: live API (key read only from the local ``.env``) with graceful, Pydantic-validated
fallback to the verified cache or a deterministic quant template. The API key is never printed,
logged or persisted.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from src.config import (
    EPEX_MAX_PRICE, EPEX_MIN_PRICE, FLEX_POWER_MW, GEMINI_CACHE_PATH, GEMINI_DECISION_MODEL,
    GEMINI_REASONING_MODEL, PROJECT_ROOT,
)

LOGGER = logging.getLogger(__name__)
TEMPLATE_TAG = "[Deterministic Quant Template — Add GEMINI_API_KEY for Live LLM Synthesis]"
BLOCKS = [("00-06", 0, 6), ("06-10", 6, 10), ("10-16", 10, 16), ("16-21", 16, 21), ("21-24", 21, 24)]
REGIMES = ["standard_execution", "defensive_hedge", "opportunistic_flex", "scarcity_protocol"]


# ============================================================================ schemas
class BlockSummary(BaseModel):
    block: str
    load_p10_mw: float
    load_p50_mw: float
    load_p90_mw: float
    price_p10_eur_mwh: float
    price_p50_eur_mwh: float
    price_p90_eur_mwh: float
    max_prob_nonpositive_price: float
    max_prob_spike_gt150: float
    mean_hedge_tau: float
    flex_net_mw: float = Field(description="MILP schedule, + = charge / consume, - = discharge")


class ShapDriver(BaseModel):
    feature: str
    contribution_eur_mwh: float


class MilpSchedule(BaseModel):
    charge_hours: list[int]
    discharge_hours: list[int]
    expected_gain_eur: float = Field(description="Gain on the risk-adjusted forecast price (ex ante)")


class DayTradingContextPacket(BaseModel):
    delivery_date: str
    scenario: str
    portfolio_mean_mw: float
    flex_power_mw: float
    blocks: list[BlockSummary]
    max_prob_negative_price: float
    max_prob_scarcity_spike: float
    srmc_gas_eur: float
    residual_load_min_gw: float
    residual_load_max_gw: float
    solar_peak_gw: float
    wind_mean_gw: float
    price_anchor_7d_eur_mwh: float
    top_shap_drivers: list[ShapDriver]
    milp: MilpSchedule


class BlockOrder(BaseModel):
    block: Literal["00-06", "06-10", "10-16", "16-21", "21-24"]
    action: Literal["BUY_BASE", "BUY_UPPER_QUANTILE", "REDUCE_TO_LOWER_QUANTILE", "HOLD_MEDIAN"]
    volume_mw: float
    recommended_quantile_tau: float
    limit_price_cap_eur_mwh: float
    flex_dispatch_mw: float = Field(description="+ = charge / consume, - = discharge (MW)")
    rationale: str


class ProcurementAdvisoryMemo(BaseModel):
    headline: str
    market_regime: Literal["solar_cannibalization", "scarcity_dunkelflaute", "wind_surge", "holiday_low_demand", "normal"]
    risk_level: int = Field(ge=0, le=3)
    executive_summary: str
    block_orders: list[BlockOrder]
    hedging_instruction: str
    key_risks: list[str]
    cited_figures: list[str]


class RiskGate(BaseModel):
    desk_execution_regime: str
    desk_execution_probabilities: dict[str, float]
    trigger_industrial_load_shift: float = Field(ge=0.0, le=1.0)
    tail_risk_severity: float = Field(ge=0.0, le=3.0)
    source: str


# ============================================================================ key handling
def load_api_key() -> str | None:
    """Read GEMINI_API_KEY exclusively from the project's local .env (never echoed)."""
    from dotenv import dotenv_values

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return None
    key = (dotenv_values(env_path).get("GEMINI_API_KEY") or "").strip()
    if not key or key == "your_gemini_api_key_here":
        return None
    os.environ["GEMINI_API_KEY"] = key  # consumed implicitly by genai.Client()
    return key


def _sanitize(msg: str, key: str | None) -> str:
    msg = str(msg)
    if key:
        msg = msg.replace(key, "***")
    import re

    msg = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "***", msg)
    msg = re.sub(r"AQ\.[0-9A-Za-z\-_]{20,}", "***", msg)
    return msg[:300]


# ============================================================================ packet
def build_context_packet(day_pred: pd.DataFrame, day_feats: pd.DataFrame, shap_top: list[tuple[str, float]],
                         scenario: str, alpha: float) -> DayTradingContextPacket:
    d = day_pred.sort_values("ts_utc")
    blocks = []
    for name, a, b in BLOCKS:
        m = (d["hour_local"] >= a) & (d["hour_local"] < b)
        x = d[m]
        blocks.append(BlockSummary(
            block=name,
            load_p10_mw=round(float(alpha * x["load_q10"].mean()), 1),
            load_p50_mw=round(float(alpha * x["load_q50"].mean()), 1),
            load_p90_mw=round(float(alpha * x["load_q90"].mean()), 1),
            price_p10_eur_mwh=round(float(x["price_q10"].mean()), 2),
            price_p50_eur_mwh=round(float(x["price_q50"].mean()), 2),
            price_p90_eur_mwh=round(float(x["price_q90"].mean()), 2),
            max_prob_nonpositive_price=round(float(x["prob_price_nonpositive"].max()), 3),
            max_prob_spike_gt150=round(float(x["prob_price_spike_gt150"].max()), 3),
            mean_hedge_tau=round(float(x["hedge_tau"].mean()), 3),
            flex_net_mw=round(float(x["bess_net_grid_mw"].mean()), 1),
        ))
    f = day_feats
    exp_gain = float(np.sum((d["bess_discharge_mw"] - d["bess_charge_mw"]) * d["price_risk_adjusted"]))
    return DayTradingContextPacket(
        delivery_date=str(pd.Timestamp(d["delivery_date"].iloc[0]).date()),
        scenario=scenario,
        portfolio_mean_mw=1000.0,
        flex_power_mw=FLEX_POWER_MW,
        blocks=blocks,
        max_prob_negative_price=round(float(d["prob_price_nonpositive"].max()), 3),
        max_prob_scarcity_spike=round(float(d["prob_price_spike_gt150"].max()), 3),
        srmc_gas_eur=round(float(f["srmc_gas_proxy"].iloc[0]), 2),
        residual_load_min_gw=round(float(f["residual_load_forecast_mw"].min() / 1000), 2),
        residual_load_max_gw=round(float(f["residual_load_forecast_mw"].max() / 1000), 2),
        solar_peak_gw=round(float(f["forecast_solar_mw"].max() / 1000), 2),
        wind_mean_gw=round(float((f["forecast_wind_onshore_mw"] + f["forecast_wind_offshore_mw"]).mean() / 1000), 2),
        price_anchor_7d_eur_mwh=round(float(f["price_anchor_7d_cutoff"].iloc[0]), 2),
        top_shap_drivers=[ShapDriver(feature=k, contribution_eur_mwh=round(float(v), 2)) for k, v in shap_top[:5]],
        milp=MilpSchedule(
            charge_hours=[int(h) for h in d.loc[d["bess_charge_mw"] > 1e-3, "hour_local"]],
            discharge_hours=[int(h) for h in d.loc[d["bess_discharge_mw"] > 1e-3, "hour_local"]],
            expected_gain_eur=round(exp_gain, 0),
        ),
    )


# ============================================================================ deterministic quant fallbacks
def deterministic_risk_gate(p: DayTradingContextPacket) -> RiskGate:
    pn, ps = p.max_prob_negative_price, p.max_prob_scarcity_spike
    spread = max(b.price_p90_eur_mwh - b.price_p10_eur_mwh for b in p.blocks)
    if ps >= 0.5:
        regime = "scarcity_protocol"
    elif pn >= 0.5:
        regime = "opportunistic_flex"
    elif spread > 80 or ps >= 0.2:
        regime = "defensive_hedge"
    else:
        regime = "standard_execution"
    probs = {r: (0.7 if r == regime else 0.1) for r in REGIMES}
    severity = float(np.clip(3 * max(ps, pn * 0.8, min(spread / 200, 1.0)), 0, 3))
    return RiskGate(
        desk_execution_regime=regime, desk_execution_probabilities=probs,
        trigger_industrial_load_shift=float(np.clip(max(pn, ps), 0, 1)),
        tail_risk_severity=round(severity, 2), source="deterministic_quant_rules",
    )


def _regime_label(p: DayTradingContextPacket) -> str:
    if p.max_prob_scarcity_spike >= 0.5:
        return "scarcity_dunkelflaute"
    if p.max_prob_negative_price >= 0.5:
        return "solar_cannibalization" if p.solar_peak_gw > 20 else "wind_surge"
    if p.wind_mean_gw > 35:
        return "wind_surge"
    if "brueckentag" in p.scenario:
        return "holiday_low_demand"
    return "normal"


def deterministic_memo(p: DayTradingContextPacket, gate: RiskGate) -> ProcurementAdvisoryMemo:
    orders = []
    for b in p.blocks:
        tau = float(np.clip(b.mean_hedge_tau, 0.10, 0.90))
        if tau > 0.55:
            action, vol = "BUY_UPPER_QUANTILE", b.load_p50_mw + (tau - 0.5) / 0.4 * (b.load_p90_mw - b.load_p50_mw)
        elif tau < 0.45:
            action, vol = "REDUCE_TO_LOWER_QUANTILE", b.load_p50_mw - (0.5 - tau) / 0.4 * (b.load_p50_mw - b.load_p10_mw)
        else:
            action, vol = "HOLD_MEDIAN", b.load_p50_mw
        cap = float(np.clip(max(b.price_p90_eur_mwh * 1.25, b.price_p90_eur_mwh + 25.0), EPEX_MIN_PRICE, EPEX_MAX_PRICE))
        orders.append(BlockOrder(
            block=b.block, action=action, volume_mw=round(vol, 1), recommended_quantile_tau=round(tau, 2),
            limit_price_cap_eur_mwh=round(cap, 1), flex_dispatch_mw=round(float(np.clip(b.flex_net_mw, -FLEX_POWER_MW, FLEX_POWER_MW)), 1),
            rationale=(f"P50 {b.price_p50_eur_mwh:.1f} EUR/MWh (P10 {b.price_p10_eur_mwh:.1f} / P90 {b.price_p90_eur_mwh:.1f}); "
                       f"P(<=0) {b.max_prob_nonpositive_price:.0%}, P(>150) {b.max_prob_spike_gt150:.0%}; newsvendor tau {tau:.2f}."),
        ))
    cheapest = min(p.blocks, key=lambda b: b.price_p50_eur_mwh)
    dearest = max(p.blocks, key=lambda b: b.price_p50_eur_mwh)
    drivers = ", ".join(f"{d.feature} ({d.contribution_eur_mwh:+.1f})" for d in p.top_shap_drivers[:3])
    return ProcurementAdvisoryMemo(
        headline=f"{TEMPLATE_TAG} {p.delivery_date}: {gate.desk_execution_regime.replace('_', ' ')} — "
                 f"shift flex into {cheapest.block}, discharge into {dearest.block}.",
        market_regime=_regime_label(p),
        risk_level=int(round(gate.tail_risk_severity)),
        executive_summary=(
            f"Residual load spans {p.residual_load_min_gw:.1f}-{p.residual_load_max_gw:.1f} GW with solar peaking at "
            f"{p.solar_peak_gw:.1f} GW and mean wind {p.wind_mean_gw:.1f} GW. Max P(price<=0) {p.max_prob_negative_price:.0%}, "
            f"max P(price>150) {p.max_prob_scarcity_spike:.0%}. The HiGHS MILP charges in hours {p.milp.charge_hours} and "
            f"discharges in hours {p.milp.discharge_hours} (ex-ante value {p.milp.expected_gain_eur:,.0f} EUR). "
            f"Top SHAP drivers: {drivers}."
        ),
        block_orders=orders,
        hedging_instruction=(f"Bid each block at its conformal newsvendor quantile; cap limit prices at the "
                             f"calibrated P90 plus a 25% buffer; SRMC gas reference {p.srmc_gas_eur:.1f} EUR/MWh."),
        key_risks=[
            f"Forecast-error tail: P10-P90 price spread up to {max(b.price_p90_eur_mwh - b.price_p10_eur_mwh for b in p.blocks):.0f} EUR/MWh.",
            "Renewable forecast miss vs. TSO day-ahead (wind/solar) shifting the residual-load merit order.",
            "Imbalance exposure if realised load breaches the P10-P90 conformal band.",
        ],
        cited_figures=[f"srmc_gas_eur={p.srmc_gas_eur}", f"max_prob_negative_price={p.max_prob_negative_price}",
                       f"max_prob_scarcity_spike={p.max_prob_scarcity_spike}", f"milp_expected_gain_eur={p.milp.expected_gain_eur}"],
    )


# ============================================================================ guardrails
def verify_trading_memo_guardrails(memo: dict | ProcurementAdvisoryMemo, packet: DayTradingContextPacket) -> dict:
    """Deterministic audit of an AI memo against EPEX limits, asset physics and the input packet."""
    checks: list[dict] = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    try:
        m = memo if isinstance(memo, ProcurementAdvisoryMemo) else ProcurementAdvisoryMemo.model_validate(memo)
        add("pydantic_schema_valid", True)
    except ValidationError as exc:
        add("pydantic_schema_valid", False, str(exc)[:200])
        return {"passed": False, "checks": checks}
    blocks = {b.block: b for b in packet.blocks}
    add("all_five_blocks_present", sorted(o.block for o in m.block_orders) == sorted(blocks), f"{len(m.block_orders)} orders")
    add("quantile_tau_in_[0.10,0.90]", all(0.10 <= o.recommended_quantile_tau <= 0.90 for o in m.block_orders))
    add("flex_dispatch_within_+-100MW", all(abs(o.flex_dispatch_mw) <= FLEX_POWER_MW + 1e-9 for o in m.block_orders))
    add("limit_price_in_EPEX_[-500,4000]", all(EPEX_MIN_PRICE <= o.limit_price_cap_eur_mwh <= EPEX_MAX_PRICE for o in m.block_orders))
    vol_ok, cap_ok = True, True
    for o in m.block_orders:
        b = blocks.get(o.block)
        if b is None:
            continue
        lo, hi = 0.85 * b.load_p10_mw, 1.15 * b.load_p90_mw
        vol_ok &= lo <= o.volume_mw <= hi
        cap_ok &= o.limit_price_cap_eur_mwh >= b.price_p10_eur_mwh
    add("volume_within_conformal_band_+-15%", vol_ok)
    add("limit_cap_above_block_P10", cap_ok)
    add("risk_level_in_[0,3]", 0 <= m.risk_level <= 3)
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


# ============================================================================ live Gemini 4 calls
DECISION_QUESTIONS = {
    "desk_execution_regime": {
        "type": "choice",
        "instructions": "Given the day-ahead trading context packet (CQR quantiles, extreme-regime probabilities, "
                        "SHAP drivers and the MILP flex schedule), select the execution regime for the 12:00 CET auction.",
        "criteria": {
            "standard_execution": "Benign day: bid median volumes, no special protection.",
            "defensive_hedge": "Wide price uncertainty: bid upper load quantiles and protect with limit caps.",
            "opportunistic_flex": "Negative/very low prices likely: maximise flexible consumption and charging.",
            "scarcity_protocol": "Scarcity spike likely: pre-hedge peak blocks, discharge flex into the evening peak.",
        },
    },
    "trigger_industrial_load_shift": {
        "type": "noul",
        "instructions": "Should the desk activate the industrial demand-response load shift (up to 100 MW) for this day?",
        "criteria": {"true_description": "Expected spread or extreme-regime probability justifies activation.",
                     "false_description": "Spread too small to justify activation costs."},
    },
    "tail_risk_severity": {
        "type": "score",
        "instructions": "Rate the tail-risk severity of this delivery day for a 1,000 MW supplier.",
        "criteria": ["benign", "elevated", "high", "extreme"],
    },
}

SYSTEM_INSTRUCTION = (
    "You are the Chief Procurement Strategist of a 1,000 MW German power supplier with a +-100 MW / 400 MWh "
    "flexible asset. Use ONLY the numbers in the context packet; never invent data. Return one order per block "
    "(00-06, 06-10, 10-16, 16-21, 21-24). Volumes must lie inside the block's P10-P90 conformal load band, the "
    "recommended quantile tau must lie in [0.10, 0.90], flex_dispatch_mw in [-100, 100] (+ = charge) consistent "
    "with the MILP schedule, and limit price caps inside the EPEX SPOT range [-500, 4000] EUR/MWh. "
    "Write in concise, executive consulting-grade English."
)


def _call_decisions(packet_json: str, key: str) -> RiskGate:
    from google import genai

    client_beta = genai.Client(http_options={"api_version": "v1beta"})
    resp = client_beta.decisions.create(model=GEMINI_DECISION_MODEL, input=packet_json, questions=DECISION_QUESTIONS)
    ans = resp.answers or {}
    reg, shift, sev = ans["desk_execution_regime"], ans["trigger_industrial_load_shift"], ans["tail_risk_severity"]
    return RiskGate(
        desk_execution_regime=str(reg.choice),
        desk_execution_probabilities={k: float(v) for k, v in (reg.probabilities or {}).items()},
        trigger_industrial_load_shift=float(shift.noul),
        tail_risk_severity=float(sev.score),
        source=f"{GEMINI_DECISION_MODEL} (v1beta decisions)",
    )


def _call_hydrogen(packet_json: str, gate: RiskGate) -> ProcurementAdvisoryMemo:
    from google import genai

    client = genai.Client()
    prompt = (f"RISK GATE (calibrated): {gate.model_dump_json()}\n\nDAY TRADING CONTEXT PACKET:\n{packet_json}\n\n"
              "Produce the ProcurementAdvisoryMemo JSON.")
    resp = client.interactions.create(
        model=GEMINI_REASONING_MODEL,
        store=False,
        system_instruction=SYSTEM_INSTRUCTION,
        input=prompt,
        response_format={"type": "text", "mime_type": "application/json",
                         "schema": ProcurementAdvisoryMemo.model_json_schema()},
    )
    return ProcurementAdvisoryMemo.model_validate_json(resp.output_text)


def generate_briefing(packet: DayTradingContextPacket, key: str | None) -> dict:
    """Run the 3-call chain with graceful degradation; always returns a guardrail-verified briefing."""
    packet_json = packet.model_dump_json()
    errors: list[str] = []
    gate, memo, mode = None, None, "deterministic_template"
    if key:
        try:
            gate = _call_decisions(packet_json, key)
        except Exception as exc:  # APIError, tier restrictions (e.g. Vertex Express AQ.* keys), network
            errors.append(f"decisions: {type(exc).__name__}: {_sanitize(exc, key)}")
        try:
            memo = _call_hydrogen(packet_json, gate or deterministic_risk_gate(packet))
            mode = "live_gemini"
        except Exception as exc:
            errors.append(f"interactions: {type(exc).__name__}: {_sanitize(exc, key)}")
        if gate is None and memo is not None:
            # derive calibrated-style scores from the hydrogen memo when the decisions API is unavailable
            regime_map = {"scarcity_dunkelflaute": "scarcity_protocol", "solar_cannibalization": "opportunistic_flex",
                          "wind_surge": "opportunistic_flex", "holiday_low_demand": "standard_execution", "normal": "standard_execution"}
            reg = regime_map[memo.market_regime]
            gate = RiskGate(desk_execution_regime=reg, desk_execution_probabilities={r: (0.7 if r == reg else 0.1) for r in REGIMES},
                            trigger_industrial_load_shift=float(any(abs(o.flex_dispatch_mw) > 1 for o in memo.block_orders)),
                            tail_risk_severity=float(memo.risk_level), source=f"derived from {GEMINI_REASONING_MODEL} memo")
    if gate is None:
        gate = deterministic_risk_gate(packet)
    if memo is None:
        memo = deterministic_memo(packet, gate)
        mode = "deterministic_template"
    audit = verify_trading_memo_guardrails(memo, packet)
    if not audit["passed"] and mode == "live_gemini":
        errors.append("guardrails rejected live memo -> deterministic template substituted")
        memo, mode = deterministic_memo(packet, gate), "deterministic_template_after_guardrail_rejection"
        audit = verify_trading_memo_guardrails(memo, packet)
    return {
        "mode": mode,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": {"decision": GEMINI_DECISION_MODEL, "reasoning": GEMINI_REASONING_MODEL},
        "packet": json.loads(packet_json),
        "risk_gate": gate.model_dump(),
        "memo": memo.model_dump(),
        "guardrail_audit": audit,
        "api_errors": errors,
    }


def select_iconic_days(pred: pd.DataFrame, feats_2025: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """The four reference days of 2025 used for the cached briefings."""
    days = {
        "solar_negative_cliff": pd.Timestamp(pred.loc[pred["y_price"].idxmin(), "delivery_date"]),
        "winter_dunkelflaute_peak": pd.Timestamp(pred.loc[pred["y_price"].idxmax(), "delivery_date"]),
    }
    wind = (feats_2025["forecast_wind_onshore_mw"] + feats_2025["forecast_wind_offshore_mw"]).groupby(feats_2025["delivery_date"]).sum()
    days["high_wind_export_surge"] = pd.Timestamp(wind.idxmax())
    bt = feats_2025.loc[(feats_2025["is_brueckentag"] == 1) & feats_2025["delivery_date"].dt.month.isin([5, 10]), "delivery_date"]
    days["german_brueckentag"] = pd.Timestamp(bt.min())
    return days


def run_briefings(packets: dict[str, DayTradingContextPacket], refresh: bool = False) -> dict:
    """Live (key present) -> cache (key absent, cache present) -> deterministic template."""
    key = load_api_key()
    cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding="utf-8")) if GEMINI_CACHE_PATH.exists() else None
    same_days = cache is not None and {k: v["packet"]["delivery_date"] for k, v in cache.get("briefings", {}).items()} == {
        k: p.delivery_date for k, p in packets.items()}
    if cache and same_days and (not key or (not refresh and cache.get("all_live"))):
        cache["served_from"] = "verified_cache"
        for k, p in packets.items():  # re-audit against the current packet
            cache["briefings"][k]["guardrail_audit"] = verify_trading_memo_guardrails(cache["briefings"][k]["memo"], p)
        return cache
    briefings = {k: generate_briefing(p, key) for k, p in packets.items()}
    out = {
        "sdk": "google-genai >= 3.5.0",
        "key_present": bool(key),
        "all_live": all(b["mode"] == "live_gemini" for b in briefings.values()),
        "served_from": "live_api" if key else "deterministic_template",
        "briefings": briefings,
    }
    GEMINI_CACHE_PATH.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
