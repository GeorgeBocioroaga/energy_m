"""Engine 4 -- Quant-grounded Gemini 4 Chief Procurement Strategist (google-genai >= 3.5.0).

Call graph for one delivery day D (all inputs are pre-12:00 CET forecasts, never realised data):

1. ``DayTradingContextPacket`` (Pydantic) -- 5 block summaries of CQR P10/P50/P90 demand and price,
   extreme-regime probabilities, SRMC gas, top-5 SHAP drivers (EUR/MWh) and the HiGHS MILP schedule.
2. ``gemini-decision-1`` on ``v1beta`` (``client.decisions.create``) -- three calibrated decisions
   (choice / noul / score) with zero output tokens.
3. ``gemini-4-hydrogen`` on ``v1`` (``client.interactions.create``) -- a JSON-schema constrained
   ``ProcurementAdvisoryMemo``.
4. ``verify_trading_memo_guardrails`` -- deterministic EPEX / physical / numerical-fidelity checks. The
   battery checks run hour by hour on the MILP plan carried in the packet; the memo's block values are
   averages for reading and must match that plan within 1 MW. Every number in the memo prose must trace
   back to the packet, the risk gate or the memo's own orders.

Dual mode: live API (key read only from the local ``.env``) with graceful, Pydantic-validated
fallback to the cached briefings or a rule-based desk memo. The API key is never printed,
logged or persisted.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import (
    EPEX_MAX_PRICE, EPEX_MIN_PRICE, FLEX_CAPACITY_MWH, FLEX_INITIAL_SOC_MWH, FLEX_POWER_MW, FLEX_ROUNDTRIP_EFF,
    GEMINI_CACHE_PATH, GEMINI_DECISION_MODEL, GEMINI_REASONING_MODEL, GEMINI_REASONING_MODELS, PORTFOLIO_MEAN_MW,
    PROJECT_ROOT,
)
from src.labels import label

LOGGER = logging.getLogger(__name__)
SCARCITY_SPIKE_PROB = 0.30       # P(price > 150) above which firm load is bought price-independently
CURTAILMENT_GUARD_PROB = 0.50     # guardrail: such blocks must carry a cap >= SCARCITY_MIN_CAP
SCARCITY_MIN_CAP = 1500.0
FIRM_LOAD_MIN_CAP = 500.0
REGIME_NAMES = {"standard_execution": "Standard Execution", "defensive_hedge": "Defensive Hedge",
                "opportunistic_flex": "Opportunistic Flex", "scarcity_protocol": "Scarcity Protocol"}
SNAKE_CASE = r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
RAW_PROBABILITY = r"(?<![\d.])0\.\d{3,}\b"
BLOCKS = [("00-06", 0, 6), ("06-10", 6, 10), ("10-16", 10, 16), ("16-21", 16, 21), ("21-24", 21, 24)]
BLOCK_HOURS = {name: b - a for name, a, b in BLOCKS}
# Asset physics, all relative to the power rating P: capacity 4P MWh, start and end-of-day SoC 2P MWh.
STORAGE_HOURS = FLEX_CAPACITY_MWH / FLEX_POWER_MW
START_SOC_HOURS = FLEX_INITIAL_SOC_MWH / FLEX_POWER_MW
ETA = float(np.sqrt(FLEX_ROUNDTRIP_EFF))
# Energy checks run on the hourly MILP plan, not on block averages: a block may discharge two hours and
# charge four, so its average says nothing exact about the state of charge. The only tolerance covers the
# 0.1 MW display rounding of the hourly values (0.06 MWh per hour, about 1.4 MWh on a 24-hour day).
HOURLY_ROUNDING_MWH_PER_H = 0.06
# A memo's block flex value is a reading aid; it must equal the block average of the hourly plan within 1 MW.
FLEX_MATCH_TOL_MW = 1.0
REGIMES = ["standard_execution", "defensive_hedge", "opportunistic_flex", "scarcity_protocol"]


# ============================================================================ schemas
class BlockSummary(BaseModel):
    block: str
    hours: int = Field(default=0, description="Delivery hours in the block (23/25-hour days change the night block)")
    load_p10_mw: float
    load_p50_mw: float
    load_p90_mw: float
    price_p10_eur_mwh: float
    price_p50_eur_mwh: float
    price_p90_eur_mwh: float
    max_prob_nonpositive_price: float
    max_prob_spike_gt150: float
    mean_hedge_tau: float
    flex_net_mw: float = Field(description="Block-average net dispatch of the MILP schedule in MW (a summary: hourly "
                                           "execution follows the MILP plan), + = charge / consume, - = discharge")


class ShapDriver(BaseModel):
    feature: str
    contribution_eur_mwh: float


class MilpSchedule(BaseModel):
    charge_hours: list[int]
    discharge_hours: list[int]
    expected_gain_eur: int = Field(description="Value of the plan on the forecast dispatch signal (ex ante), whole euros")
    hourly_net_mw: list[float] = Field(default_factory=list,
                                       description="Net battery dispatch for every delivery hour, in delivery order (MW, "
                                                   "+ = charge, - = discharge): the plan the battery executes")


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
    model_config = ConfigDict(allow_inf_nan=False)

    block: Literal["00-06", "06-10", "10-16", "16-21", "21-24"]
    action: Literal["BUY_BASE", "BUY_UPPER_QUANTILE", "REDUCE_TO_LOWER_QUANTILE", "HOLD_MEDIAN"]
    volume_mw: float
    recommended_quantile_tau: float
    limit_price_cap_eur_mwh: float
    flex_dispatch_mw: float = Field(description="Block-average net flex dispatch in MW, + = charge / consume, - = discharge; "
                                                "a summary, hourly execution follows the MILP schedule")
    rationale: str = Field(min_length=1)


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
            hours=int(len(x)),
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
    exp_gain = float(np.sum((d["bess_discharge_mw"] - d["bess_charge_mw"]) * d["price_dispatch_signal"]))
    return DayTradingContextPacket(
        delivery_date=str(pd.Timestamp(d["delivery_date"].iloc[0]).date()),
        scenario=scenario,
        portfolio_mean_mw=float(PORTFOLIO_MEAN_MW),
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
            expected_gain_eur=int(round(exp_gain)),
            hourly_net_mw=[round(float(v), 1) + 0.0 for v in d["bess_net_grid_mw"]],
        ),
    )


# ============================================================================ deterministic quant fallbacks
def pretty_feature(name: str) -> str:
    """Desk-readable name of a model feature."""
    return label(name)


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


def firm_load_cap(action: str, b: BlockSummary, scarcity_day: bool) -> float:
    """EPEX limit price for the firm-load buy order of one block.

    A supplier's inelastic load must clear: in scarcity blocks the hedge goes in at the technical ceiling
    (4,000 EUR/MWh, a price-independent bid), otherwise the cap is kept far above the price distribution
    (max(1.5 x P90, 500 EUR/MWh)) so a missed forecast never leaves the book short at reBAP.
    """
    if action == "BUY_UPPER_QUANTILE" and (b.max_prob_spike_gt150 >= SCARCITY_SPIKE_PROB or scarcity_day):
        return float(EPEX_MAX_PRICE)
    return float(np.clip(max(1.5 * b.price_p90_eur_mwh, FIRM_LOAD_MIN_CAP), EPEX_MIN_PRICE, EPEX_MAX_PRICE))


def _pct(x: float) -> str:
    """Probability as desk prose: 'under 1%' / 'over 99%' rather than a spurious 0% or 100%."""
    if x < 0.005:
        return "under 1%"
    if x > 0.995:
        return "over 99%"
    return f"{x:.0%}"


def deterministic_memo(p: DayTradingContextPacket, gate: RiskGate) -> ProcurementAdvisoryMemo:
    scarcity_day = gate.desk_execution_regime == "scarcity_protocol"
    orders = []
    for b in p.blocks:
        tau = float(np.clip(b.mean_hedge_tau, 0.10, 0.90))
        if tau > 0.55:
            action, vol = "BUY_UPPER_QUANTILE", b.load_p50_mw + (tau - 0.5) / 0.4 * (b.load_p90_mw - b.load_p50_mw)
        elif tau < 0.45:
            action, vol = "REDUCE_TO_LOWER_QUANTILE", b.load_p50_mw - (0.5 - tau) / 0.4 * (b.load_p50_mw - b.load_p10_mw)
        else:
            action, vol = "HOLD_MEDIAN", b.load_p50_mw
        cap = firm_load_cap(action, b, scarcity_day)
        why_cap = ("bid at the EPEX ceiling so the hedge cannot be curtailed" if cap >= EPEX_MAX_PRICE
                   else f"cap EUR {cap:,.0f}/MWh, well above P90")
        orders.append(BlockOrder(
            block=b.block, action=action, volume_mw=round(vol, 1), recommended_quantile_tau=round(tau, 2),
            limit_price_cap_eur_mwh=round(cap, 1), flex_dispatch_mw=round(float(np.clip(b.flex_net_mw, -p.flex_power_mw, p.flex_power_mw)), 1),
            rationale=(f"Price P50 EUR {b.price_p50_eur_mwh:,.0f}/MWh (P10 {b.price_p10_eur_mwh:,.0f}, P90 {b.price_p90_eur_mwh:,.0f}); "
                       f"{b.max_prob_nonpositive_price:.0%} chance of a non-positive price, {b.max_prob_spike_gt150:.0%} chance above "
                       f"EUR 150; buy at the {tau:.0%} load quantile, {why_cap}."),
        ))
    cheapest = min(p.blocks, key=lambda b: b.price_p50_eur_mwh)
    dearest = max(p.blocks, key=lambda b: b.price_p50_eur_mwh)
    drivers = ", ".join(f"{pretty_feature(d.feature)} ({d.contribution_eur_mwh:+.0f} EUR/MWh)" for d in p.top_shap_drivers[:3])
    regime = REGIME_NAMES.get(gate.desk_execution_regime, gate.desk_execution_regime)
    hours = lambda hs: ", ".join(f"{h:02d}h" for h in hs) or "none"  # noqa: E731
    return ProcurementAdvisoryMemo(
        headline=f"{p.delivery_date}: {regime} — charge flex in the {cheapest.block} block, discharge into {dearest.block}.",
        market_regime=_regime_label(p),
        risk_level=int(round(gate.tail_risk_severity)),
        executive_summary=(
            f"Residual load runs from {p.residual_load_min_gw:.1f} to {p.residual_load_max_gw:.1f} GW, with solar peaking at "
            f"{p.solar_peak_gw:.1f} GW and wind averaging {p.wind_mean_gw:.1f} GW. At its peak hour the model puts the chance of "
            f"a non-positive price at {_pct(p.max_prob_negative_price)} and of a print above EUR 150/MWh at "
            f"{_pct(p.max_prob_scarcity_spike)}. The battery charges at {hours(p.milp.charge_hours)} and discharges at "
            f"{hours(p.milp.discharge_hours)} (expected value EUR {p.milp.expected_gain_eur:,.0f}). Main price drivers: {drivers}."
        ),
        block_orders=orders,
        hedging_instruction=(f"Buy each block at its newsvendor load quantile. Firm load is never left to clear at a low cap: "
                             f"scarcity blocks go in at the EUR 4,000/MWh ceiling, all others at max(1.5 x P90, EUR 500). "
                             f"Gas SRMC reference EUR {p.srmc_gas_eur:,.1f}/MWh."),
        key_risks=[
            f"Price uncertainty: the P10-P90 spread reaches EUR {max(b.price_p90_eur_mwh - b.price_p10_eur_mwh for b in p.blocks):,.0f}/MWh.",
            "A wind or solar miss against the TSO day-ahead forecast moves residual load along the merit order.",
            "Imbalance exposure if realised load leaves the P10-P90 conformal band.",
        ],
        cited_figures=[f"Gas SRMC EUR {p.srmc_gas_eur:,.1f}/MWh", f"Peak chance of a non-positive price {_pct(p.max_prob_negative_price)}",
                       f"Peak chance of a print above EUR 150/MWh {_pct(p.max_prob_scarcity_spike)}", f"Battery plan value EUR {p.milp.expected_gain_eur:,.0f}"],
    )


# ============================================================================ guardrails
def hourly_soc_path(hourly_net_mw: list[float], flex_limit: float) -> list[float]:
    """State of charge (MWh) at the end of each delivery hour of the MILP plan."""
    soc, path = START_SOC_HOURS * flex_limit, []
    for f in hourly_net_mw:
        soc += f * ETA if f > 0 else f / ETA
        path.append(soc)
    return path


def energy_checks(hourly_net_mw: list[float], flex_limit: float) -> dict[str, tuple[bool, str]]:
    """Hour-by-hour feasibility of the battery plan: power and SoC limits hold, and the day ends at the start level."""
    cap, s0 = STORAGE_HOURS * flex_limit, START_SOC_HOURS * flex_limit
    if not hourly_net_mw:
        return {"flex_state_of_charge_within_capacity": (False, "the packet carries no hourly battery plan"),
                "flex_daily_energy_balance": (False, "the packet carries no hourly battery plan")}
    tol = HOURLY_ROUNDING_MWH_PER_H * len(hourly_net_mw)
    path = hourly_soc_path(hourly_net_mw, flex_limit)
    lo, hi = min(path), max(path)
    power_ok = all(abs(f) <= flex_limit + 0.05 + 1e-9 for f in hourly_net_mw)
    soc_ok = power_ok and lo >= -tol - 1e-9 and hi <= cap + tol + 1e-9
    bal_ok = abs(path[-1] - s0) <= tol + 1e-9
    return {
        "flex_state_of_charge_within_capacity": (soc_ok, f"hourly SoC {lo + 0.0:,.1f}..{hi:,.1f} MWh vs capacity {cap:,.0f} MWh"
                                                 + ("" if power_ok else f"; an hour exceeds +-{flex_limit:,.0f} MW")),
        "flex_daily_energy_balance": (bal_ok, f"end of day {path[-1]:,.1f} MWh vs start {s0:,.0f} MWh"),
    }


def plan_block_means(packet: DayTradingContextPacket) -> dict[str, float]:
    """Block averages of the hourly plan (blocks are consecutive runs of delivery hours, 23/25-hour days included)."""
    plan, out, i = packet.milp.hourly_net_mw, {}, 0
    if len(plan) != sum(b.hours for b in packet.blocks):
        return {b.block: b.flex_net_mw for b in packet.blocks}
    for b in packet.blocks:
        chunk = plan[i:i + b.hours]
        out[b.block] = float(np.mean(chunk)) if chunk else 0.0
        i += b.hours
    return out


# Numbers in the memo prose: every quantity must trace back to a verified field. A quantity is a number
# with a unit or currency next to it, a decimal, a k/m multiplier, or any value above 24; bare integers
# up to 24 (hours, block bounds, counts, the 0-3 risk scale) are labels, not figures.
NUMBER_TOKEN = (r"(?<![\w.,])(?P<sign>[-\u2212+])?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
                r"(?P<suf>[km](?![A-Za-z]))?(?:\s?(?P<word>million|thousand|bn|billion)\b)?")
UNIT_AFTER = r"^\s*(?:%|percent|/MWh|MWh|MW|GW|EUR|\u20ac)"
UNIT_BEFORE = r"(?:EUR|\u20ac)\s*$"
TRACE_CONSTANTS = sorted({0.0, 1.0, 1.5, 7.0, 12.0, 99.0, 100.0, 150.0, 10.0, 15.0, 25.0, 50.0, 75.0, 80.0, 85.0, 90.0,
                          float(EPEX_MIN_PRICE), float(EPEX_MAX_PRICE), SCARCITY_MIN_CAP, FIRM_LOAD_MIN_CAP,
                          100 * SCARCITY_SPIKE_PROB, 100 * CURTAILMENT_GUARD_PROB, 100 * FLEX_ROUNDTRIP_EFF})


def _numeric_leaves(obj) -> list[float]:
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)] if np.isfinite(obj) else []
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numeric_leaves(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in _numeric_leaves(v)]
    return []


def traceable_values(packet: dict, memo: dict, gate: dict | None = None) -> np.ndarray:
    """Every value a memo may quote: packet and risk-gate fields, the memo's own orders, asset and EPEX
    constants, and a few direct readings (block P10-P90 spreads, plan totals, hour counts, the date)."""
    base = _numeric_leaves(packet) + _numeric_leaves(gate or {}) + TRACE_CONSTANTS
    base += _numeric_leaves([{k: v for k, v in o.items() if k != "rationale"} for o in memo.get("block_orders", [])])
    power = float(packet.get("flex_power_mw", 0.0))
    base += [STORAGE_HOURS * power, START_SOC_HOURS * power]
    for b in packet.get("blocks", []):
        base += [b["price_p90_eur_mwh"] - b["price_p10_eur_mwh"], b["load_p90_mw"] - b["load_p10_mw"]]
    milp = packet.get("milp", {})
    plan = milp.get("hourly_net_mw", []) or []
    base += [sum(f for f in plan if f > 0), -sum(f for f in plan if f < 0),
             len(milp.get("charge_hours", [])), len(milp.get("discharge_hours", []))]
    base += [float(x) for x in re.findall(r"\d+", str(packet.get("delivery_date", "")))]
    v = np.abs(np.asarray(base, dtype=float))
    return np.unique(np.concatenate([v, v[v <= 1.0] * 100, v * 1000, v / 1000]))


def untraceable_numbers(texts: list[str], allowed: np.ndarray) -> list[str]:
    """Quantities in the prose that match no allowed value, within the precision the figure is written to:
    half a unit of its last decimal, and for whole numbers of 1,000 or more, rounding to tens or hundreds
    ('EUR 63,200' for 63,199). A k / m multiplier scales the precision with the figure."""
    bad = []
    for txt in texts:
        for m in re.finditer(NUMBER_TOKEN, txt):
            raw = m.group("num")
            x = float(raw.replace(",", ""))
            mult = {"k": 1e3, "m": 1e6, "thousand": 1e3, "million": 1e6, "bn": 1e9, "billion": 1e9}
            scale = mult.get(m.group("suf") or "", 1.0) * mult.get(m.group("word") or "", 1.0)
            unit = bool(re.match(UNIT_AFTER, txt[m.end():m.end() + 8])) or bool(re.search(UNIT_BEFORE, txt[max(0, m.start() - 6):m.start()]))
            decimals = len(raw.split(".")[1]) if "." in raw else 0
            if not (unit or decimals or scale != 1.0 or x > 24):
                continue
            digits = raw.replace(",", "")
            zeros = min(len(digits) - len(digits.rstrip("0")), 2) if not decimals and x >= 1000 else 0
            tol = 0.5 * 10.0 ** (zeros - decimals) * scale + 1e-9
            if not np.any(np.abs(allowed - x * scale) <= tol):
                bad.append(m.group(0).strip())
    return sorted(set(bad))


def verify_trading_memo_guardrails(memo: dict | ProcurementAdvisoryMemo, packet: DayTradingContextPacket,
                                   gate: dict | RiskGate | None = None) -> dict:
    """Deterministic check of an AI memo against EPEX limits, asset physics and the input packet.

    ``gate`` is the risk gate the memo writer saw; its figures may be quoted in the prose.
    """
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
    limit = float(packet.flex_power_mw)
    add("all_five_blocks_present", sorted(o.block for o in m.block_orders) == sorted(blocks), f"{len(m.block_orders)} orders")
    add("quantile_tau_in_[0.10,0.90]", all(0.10 <= o.recommended_quantile_tau <= 0.90 for o in m.block_orders))
    add("flex_dispatch_within_power_limit", all(abs(o.flex_dispatch_mw) <= limit + 1e-9 for o in m.block_orders), f"limit +-{limit:,.0f} MW")
    for check, (ok, detail) in energy_checks(packet.milp.hourly_net_mw, limit).items():
        add(check, ok, detail)
    plan_means = plan_block_means(packet)
    drift = [o.block for o in m.block_orders if o.block in plan_means
             and abs(o.flex_dispatch_mw - plan_means[o.block]) > FLEX_MATCH_TOL_MW + 1e-9]
    add("flex_consistent_with_milp_schedule", not drift,
        f"block values more than {FLEX_MATCH_TOL_MW:g} MW off the hourly plan: {drift}" if drift else "")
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
    traps = [o.block for o in m.block_orders if o.block in blocks and o.action == "BUY_UPPER_QUANTILE"
             and blocks[o.block].max_prob_spike_gt150 >= CURTAILMENT_GUARD_PROB and o.limit_price_cap_eur_mwh < SCARCITY_MIN_CAP]
    add("no_scarcity_curtailment_trap", not traps,
        f"scarcity hedge capped below EUR {SCARCITY_MIN_CAP:,.0f} in {traps}" if traps else "")
    prose = [m.headline, m.executive_summary, m.hedging_instruction, *m.key_risks, *m.cited_figures,
             *(o.rationale for o in m.block_orders)]
    snake = sorted({t for txt in prose for t in re.findall(SNAKE_CASE, txt)})
    raw_p = sorted({t for txt in prose for t in re.findall(RAW_PROBABILITY, txt)})
    add("no_snake_case_identifiers_in_prose", not snake, ", ".join(snake[:5]))
    add("no_raw_decimal_probabilities_in_prose", not raw_p, ", ".join(raw_p[:5]))
    gate_d = gate.model_dump() if isinstance(gate, RiskGate) else gate
    stray = untraceable_numbers(prose, traceable_values(packet.model_dump(), m.model_dump(), gate_d))
    add("numbers_in_prose_traceable_to_packet", not stray, ", ".join(stray[:6]))
    add("risk_level_in_[0,3]", 0 <= m.risk_level <= 3)
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


# ============================================================================ live Gemini 4 calls
DECISION_QUESTIONS_TEMPLATE = {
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
        "instructions": "Should the desk activate the industrial demand-response load shift (up to {power} MW) for this day?",
        "criteria": {"true_description": "Expected spread or extreme-regime probability justifies activation.",
                     "false_description": "Spread too small to justify activation costs."},
    },
    "tail_risk_severity": {
        "type": "score",
        "instructions": "Rate the tail-risk severity of this delivery day for a {portfolio} MW supplier.",
        "criteria": ["benign", "elevated", "high", "extreme"],
    },
}

SYSTEM_INSTRUCTION_TEMPLATE = (
    "You are the Head of Power Trading of a {portfolio} MW German supplier with a +-{power} MW / {capacity} MWh flexible asset, "
    "drafting the morning desk note before the 12:00 CET EPEX SPOT day-ahead auction. Use ONLY the numbers in the "
    "context packet; never invent data. Return one order per block (00-06, 06-10, 10-16, 16-21, 21-24). Volumes must "
    "lie inside the block's P10-P90 conformal load band, the recommended quantile tau in [0.10, 0.90], and "
    "flex_dispatch_mw in [-{power}, {power}] (+ = charge) consistent with the MILP schedule. flex_dispatch_mw is the "
    "block-average net dispatch, a summary only: hourly execution follows the MILP plan, and the block averages must "
    "keep the state of charge between 0 and {capacity} MWh and bring it back to the start level by the end of the day. "
    "Copy each block's flex_dispatch_mw from the block's flex_net_mw: it is an average for reading, not an execution "
    "order, and the battery executes milp.hourly_net_mw hour by hour.\n"
    "Limit prices follow EPEX practice for a supplier's firm (inelastic) load: the buy order must clear, so never cap "
    "it near the forecast. In any block with BUY_UPPER_QUANTILE and P(price > 150) >= 30%, or on a Scarcity Protocol "
    "day, set limit_price_cap_eur_mwh to the technical ceiling 4000 EUR/MWh (a price-independent bid); a cap at P90 "
    "would be curtailed exactly when the hedge is needed. In all other blocks use at least max(1.5 x P90, 500) EUR/MWh. "
    "Caps must stay inside [-500, 4000] EUR/MWh.\n"
    "Write like a human Head of Power Trading drafting a concise morning desk note. NEVER output raw snake_case "
    "variable names (write 'Opportunistic Flex', 'Scarcity Protocol', 'residual load forecast', '7-day price anchor', "
    "never opportunistic_flex or residual_load_forecast_mw), format probabilities as clean percentages (e.g. '95%', "
    "not '0.9481') and EUR figures in whole euros with thousand separators (e.g. 'EUR 63,200', not '63199.0 EUR' or "
    "'EUR 63,199.0').\n"
    "Every figure you write must be a value from the context packet, the risk gate or your own block orders "
    "(display rounding is fine). Do not compute new totals, differences, averages or ratios, and never write a "
    "number you cannot point to in the packet.\n"
    "In executive_summary, spell out the battery plan with its delivery hours: list every consecutive run of hours in "
    "milp.charge_hours and in milp.discharge_hours as a range (hours 2, 3, 4 become '02-04h'; a single hour 6 becomes "
    "'06h'), without dropping or adding any hour, and say why those hours, using the block prices and probabilities."
)


def _fill(template: str, portfolio_mw: float, power_mw: float) -> str:
    return (template.replace("{portfolio}", f"{portfolio_mw:,.0f}").replace("{power}", f"{power_mw:,.0f}")
            .replace("{capacity}", f"{STORAGE_HOURS * power_mw:,.0f}"))


def system_instruction(portfolio_mw: float = PORTFOLIO_MEAN_MW, power_mw: float = FLEX_POWER_MW) -> str:
    """Desk-note instruction for the asset and book actually described by the packet."""
    return _fill(SYSTEM_INSTRUCTION_TEMPLATE, portfolio_mw, power_mw)


def decision_questions(portfolio_mw: float = PORTFOLIO_MEAN_MW, power_mw: float = FLEX_POWER_MW) -> dict:
    return json.loads(_fill(json.dumps(DECISION_QUESTIONS_TEMPLATE), portfolio_mw, power_mw))


SYSTEM_INSTRUCTION = system_instruction()
DECISION_QUESTIONS = decision_questions()


# Every call is bounded: a dropped connection must degrade to the fallback, never hang the daily run.
HTTP_OPTIONS = {"timeout": 90_000, "retry_options": {"attempts": 1}}


def _call_decisions(packet: DayTradingContextPacket, key: str) -> RiskGate:
    from google import genai

    client_beta = genai.Client(http_options={"api_version": "v1beta", **HTTP_OPTIONS})
    resp = client_beta.decisions.create(model=GEMINI_DECISION_MODEL, input=packet.model_dump_json(),
                                        questions=decision_questions(packet.portfolio_mean_mw, packet.flex_power_mw))
    ans = resp.answers or {}
    reg, shift, sev = ans["desk_execution_regime"], ans["trigger_industrial_load_shift"], ans["tail_risk_severity"]
    return RiskGate(
        desk_execution_regime=str(reg.choice),
        desk_execution_probabilities={k: float(v) for k, v in (reg.probabilities or {}).items()},
        trigger_industrial_load_shift=float(shift.noul),
        tail_risk_severity=float(sev.score),
        source=f"{GEMINI_DECISION_MODEL} (v1beta decisions)",
    )


def gate_prose(gate: RiskGate) -> str:
    """The risk gate as the desk would say it: regime names and whole percentages, no identifiers or raw decimals."""
    probs = ", ".join(f"{REGIME_NAMES.get(r, r)} {p:.0%}" for r, p in sorted(gate.desk_execution_probabilities.items(),
                                                                       key=lambda kv: -kv[1]))
    return (f"desk execution regime {REGIME_NAMES.get(gate.desk_execution_regime, gate.desk_execution_regime)} "
            f"(regime odds: {probs or 'n/a'}); industrial load-shift trigger {gate.trigger_industrial_load_shift:.0%}; "
            f"tail-risk severity {gate.tail_risk_severity:.1f} on a 0-3 scale.")


RETRY_BACKOFF_S = 4.0
FEEDBACK_ROUNDS = 2
_QUOTA_EXHAUSTED: set[str] = set()   # models that returned 429 in this process are skipped for the rest of the run


def _failure_reason(exc: Exception) -> str:
    """Short, key-free reason for a failed model call (for the briefing log, not a stack trace)."""
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    name = type(exc).__name__
    if "Timeout" in name:
        return "timed out"
    if code in (429, "429") or "RateLimit" in name:
        return "HTTP 429 (quota or rate limit)"
    if code in (503, "503"):
        return "HTTP 503 (high demand)"
    if isinstance(code, int):
        return f"HTTP {code}"
    if isinstance(exc, ValidationError):
        return "reply did not match the memo schema"
    return name


def _call_reasoning(packet: DayTradingContextPacket, gate: RiskGate, feedback: str = "",
                    models=GEMINI_REASONING_MODELS) -> tuple[ProcurementAdvisoryMemo, str, list[str]]:
    """Write the memo with the first reasoning model that answers; returns (memo, model used, failover notes)."""
    from google import genai

    prompt = (f"RISK GATE (calibrated): {gate_prose(gate)}\n\nDAY TRADING CONTEXT PACKET:\n{packet.model_dump_json()}\n\n"
              "Produce the ProcurementAdvisoryMemo JSON.")
    if feedback:
        prompt += f"\n\nYour previous draft failed these desk checks; fix them: {feedback}"
    notes: list[str] = []
    for i, (model, timeout_ms, attempts) in enumerate(models):
        if model in _QUOTA_EXHAUSTED and i + 1 < len(models):
            notes.append(f"{model} HTTP 429 earlier in this run, switched to {models[i + 1][0]}")
            continue
        client = genai.Client(http_options={"timeout": timeout_ms, "retry_options": {"attempts": 1}})
        for attempt in range(attempts):
            try:
                resp = client.interactions.create(
                    model=model,
                    store=False,
                    system_instruction=system_instruction(packet.portfolio_mean_mw, packet.flex_power_mw),
                    input=prompt,
                    response_format={"type": "text", "mime_type": "application/json",
                                     "schema": ProcurementAdvisoryMemo.model_json_schema()},
                )
                return ProcurementAdvisoryMemo.model_validate_json(resp.output_text), model, notes
            except Exception as exc:  # 429 / 503 / timeout / bad JSON -> retry or next model
                reason = _failure_reason(exc)
                if reason.startswith("HTTP 429"):
                    _QUOTA_EXHAUSTED.add(model)
                transient = reason.startswith("HTTP 503") or reason == "timed out" or reason.startswith("HTTP 50")
                if transient and attempt + 1 < attempts:
                    time.sleep(RETRY_BACKOFF_S * 2 ** attempt)
                    continue
                if i + 1 == len(models):
                    raise RuntimeError("; ".join(notes + [f"{model} {reason}"])) from None
                notes.append(f"{model} {reason}, switched to {models[i + 1][0]}")
                break
    raise RuntimeError("no reasoning model configured")


FEEDBACK = {
    "no_snake_case_identifiers_in_prose": "The prose contains code identifiers ({detail}). Rewrite every one of them in plain "
                                          "English words with spaces (e.g. 'German bridge day', 'holiday low demand'); the "
                                          "market_regime field keeps its enum value, but no text field may contain an underscore.",
    "no_raw_decimal_probabilities_in_prose": "Write these probabilities as whole percentages: {detail}.",
    "numbers_in_prose_traceable_to_packet": "These figures match no value in the packet, the risk gate or your block "
                                            "orders: {detail}. Replace each one with the packet value it refers to, or "
                                            "delete it. Do not compute new numbers.",
    "flex_consistent_with_milp_schedule": "Set flex_dispatch_mw of each block equal to the block's flex_net_mw ({detail}).",
}


def _feedback(check: dict) -> str:
    """Plain-language correction for a failed desk check, sent back with the retry."""
    tmpl = FEEDBACK.get(check["check"])
    return tmpl.format(detail=check["detail"]) if tmpl else f"{check['check']} failed {check['detail']}".strip()


def generate_briefing(packet: DayTradingContextPacket, key: str | None) -> dict:
    """Run the 3-call chain with graceful degradation; always returns a guardrail-verified briefing."""
    packet_json = packet.model_dump_json()
    errors: list[str] = []
    failover: list[str] = []
    gate, memo, mode, used = None, None, "deterministic_template", None
    if key:
        try:
            gate = _call_decisions(packet, key)
        except Exception as exc:  # APIError, tier restrictions (e.g. Vertex Express AQ.* keys), network
            errors.append(f"decisions: {type(exc).__name__}: {_sanitize(exc, key)}")
        try:
            memo, used, failover = _call_reasoning(packet, gate or deterministic_risk_gate(packet))
            mode = "live_gemini"
        except Exception as exc:
            errors.append(f"interactions: {_sanitize(exc, key)}")
        if gate is None and memo is not None:
            # derive calibrated-style scores from the hydrogen memo when the decisions API is unavailable
            regime_map = {"scarcity_dunkelflaute": "scarcity_protocol", "solar_cannibalization": "opportunistic_flex",
                          "wind_surge": "opportunistic_flex", "holiday_low_demand": "standard_execution", "normal": "standard_execution"}
            reg = regime_map[memo.market_regime]
            gate = RiskGate(desk_execution_regime=reg, desk_execution_probabilities={r: (0.7 if r == reg else 0.1) for r in REGIMES},
                            trigger_industrial_load_shift=float(any(abs(o.flex_dispatch_mw) > 1 for o in memo.block_orders)),
                            tail_risk_severity=float(memo.risk_level), source=f"derived from {used} memo")
    if gate is None:
        gate = deterministic_risk_gate(packet)
    if memo is None:
        memo = deterministic_memo(packet, gate)
        mode = "deterministic_template"
    audit = verify_trading_memo_guardrails(memo, packet, gate)
    for _ in range(FEEDBACK_ROUNDS):   # a rejected live draft goes back with plain-language corrections
        if audit["passed"] or mode != "live_gemini":
            break
        failed = "; ".join(_feedback(c) for c in audit["checks"] if not c["passed"])
        try:
            memo, used, notes = _call_reasoning(packet, gate, feedback=failed)
            failover += notes
            audit = verify_trading_memo_guardrails(memo, packet, gate)
        except Exception as exc:
            errors.append(f"interactions retry: {_sanitize(exc, key)}")
    if not audit["passed"] and mode == "live_gemini":
        failed_checks = ", ".join(f"{c['check']} {c['detail']}".strip() for c in audit["checks"] if not c["passed"])
        errors.append(f"guardrails rejected the live memo ({failed_checks}); rule-based memo substituted")
        memo, mode, used = deterministic_memo(packet, gate), "deterministic_template_after_guardrail_rejection", None
        audit = verify_trading_memo_guardrails(memo, packet, gate)
    return {
        "mode": mode,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": {"decision": GEMINI_DECISION_MODEL, "reasoning": GEMINI_REASONING_MODEL,
                   "reasoning_failover": [m[0] for m in GEMINI_REASONING_MODELS]},
        "reasoning_model_used": used,
        "failover_notes": [_sanitize(n, key) for n in failover],
        "packet": json.loads(packet_json),
        "packet_hash": packet_hash(packet),
        "risk_gate": gate.model_dump(),
        "memo": memo.model_dump(),
        "guardrail_audit": audit,
        "api_errors": errors,
    }


def summarize_briefings(gem: dict) -> dict:
    """Compact Gemini block for metrics_summary.json."""
    b = gem["briefings"]
    return {
        "served_from": gem["served_from"], "all_live": gem["all_live"],
        "days": {k: {"date": v["packet"]["delivery_date"], "mode": v["mode"], "guardrails_passed": v["guardrail_audit"]["passed"],
                     "checks_passed": sum(c["passed"] for c in v["guardrail_audit"]["checks"]),
                     "checks_total": len(v["guardrail_audit"]["checks"]), "reasoning_model_used": v.get("reasoning_model_used"),
                     "regime": v["risk_gate"]["desk_execution_regime"], "tail_risk": v["risk_gate"]["tail_risk_severity"],
                     "headline": v["memo"]["headline"]} for k, v in b.items()},
        "all_guardrails_passed": all(v["guardrail_audit"]["passed"] for v in b.values()),
        "models": {"decision": GEMINI_DECISION_MODEL, "reasoning": GEMINI_REASONING_MODEL,
                   "reasoning_failover": [m[0] for m in GEMINI_REASONING_MODELS],
                   "reasoning_used": sorted({v.get("reasoning_model_used") for v in b.values() if v.get("reasoning_model_used")})},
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


def packet_hash(packet: DayTradingContextPacket) -> str:
    """SHA-256 of the canonical packet JSON: a cached memo is only reused for exactly the inputs it was written for."""
    return hashlib.sha256(packet.model_dump_json().encode("utf-8")).hexdigest()


def _reusable(entry: dict | None, packet: DayTradingContextPacket, key: str | None, refresh: bool) -> bool:
    """A cached briefing is served only if its packet is unchanged and its memo still passes every guardrail."""
    if not entry or entry.get("packet_hash") != packet_hash(packet):
        return False
    if key and (refresh or entry.get("mode") != "live_gemini"):
        return False  # with a key, try for a fresh live memo unless the cached one is already live
    audit = verify_trading_memo_guardrails(entry["memo"], packet, entry.get("risk_gate"))
    entry["guardrail_audit"] = audit
    return bool(audit["passed"])


def run_briefings(packets: dict[str, DayTradingContextPacket], refresh: bool = False) -> dict:
    """Per day: verified cache entry (same packet hash, guardrails pass) -> live Gemini (key present) -> rule-based memo."""
    key = load_api_key()
    cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding="utf-8")) if GEMINI_CACHE_PATH.exists() else {}
    cached = cache.get("briefings", {})
    briefings, reused = {}, []
    for k, p in packets.items():
        if _reusable(cached.get(k), p, key, refresh):
            briefings[k] = cached[k]
            reused.append(k)
        else:
            briefings[k] = generate_briefing(p, key)
    out = {
        "sdk": "google-genai >= 3.5.0",
        "key_present": bool(key),
        "all_live": all(b["mode"] == "live_gemini" for b in briefings.values()),
        "served_from": ("verified_cache" if len(reused) == len(packets)
                        else "live_api" if key else "deterministic_template"),
        "briefings": briefings,
    }
    GEMINI_CACHE_PATH.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
