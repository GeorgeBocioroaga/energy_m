"""Compile Deliverable 3: the single-file Interactive Energy Trading & Gemini 4 Simulator (HTML5).

The file is fully self-contained and works offline:

* Plotly.js (the version bundled with the ``plotly`` Python package) is embedded as a gzip + base64
  blob and inflated in the browser with the native ``DecompressionStream`` API (the raw bundle alone
  is 4.8 MB, which would break the < 3.5 MB budget).
* The 8,760 hourly 2025 records (actuals, CQR quantiles, regime probabilities and HiGHS MILP dispatch
  plans at 100 MW for three policies and three wear-cost levels) are embedded as plain JSON, together
  with the headline metrics and the four guardrail-checked Gemini 4 briefings.
* All what-if economics are recomputed in JavaScript over the full year on every slider move.

The MILP dispatch is positively homogeneous in the asset size (power P, 4-hour capacity 4P, start
and end SoC 2P, linear wear cost): if x* is optimal at 100 MW then (P/100) x* is optimal at P MW,
so the browser rescales pre-solved plans exactly instead of re-solving 365 MILPs.

Live mode: an optional API key typed into the page is held only in a JavaScript variable of the
open tab (never stored, logged or sent anywhere except the two Gemini endpoints).
"""
from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from dataclasses import replace  # noqa: E402

from src.decision_engine import ASSET, solve_daily_dispatch  # noqa: E402
from typing import get_args  # noqa: E402

from src.gemini_advisor import (  # noqa: E402
    BLOCKS, CURTAILMENT_GUARD_PROB, DECISION_QUESTIONS_TEMPLATE, FLEX_MATCH_TOL_MW, HOURLY_ROUNDING_MWH_PER_H,
    RAW_PROBABILITY, REGIME_NAMES, SCARCITY_MIN_CAP, SNAKE_CASE, START_SOC_HOURS, STORAGE_HOURS,
    SYSTEM_INSTRUCTION_TEMPLATE, TRACE_CONSTANTS, BlockOrder, ProcurementAdvisoryMemo,
)

WEAR_GRID = (0.5, 5.0, 10.0)
CHECK_LABELS = {
    "pydantic_schema_valid": "Memo matches the JSON schema",
    "all_five_blocks_present": "One order for each of the 5 blocks",
    "quantile_tau_in_[0.10,0.90]": "Quantile τ within [0.10, 0.90]",
    "flex_dispatch_within_power_limit": f"Flex dispatch within ±{C.FLEX_POWER_MW:,.0f} MW",
    "flex_state_of_charge_within_capacity": "Hourly plan keeps the battery between empty and full",
    "flex_daily_energy_balance": "Hourly plan brings the battery back to its start level",
    "flex_consistent_with_milp_schedule": "Block flex values match the hourly plan (±1 MW)",
    "limit_price_in_EPEX_[-500,4000]": "Limit price inside EPEX [−500, 4,000] €/MWh",
    "volume_within_conformal_band_+-15%": "Volume inside the conformal load band (±15%)",
    "limit_cap_above_block_P10": "Limit price above block P10",
    "no_scarcity_curtailment_trap": "Scarcity hedge not capped below €1,500/MWh",
    "no_snake_case_identifiers_in_prose": "No code identifiers in the prose",
    "no_raw_decimal_probabilities_in_prose": "Probabilities written as percentages",
    "risk_level_in_[0,3]": "Risk level within 0-3",
    "numbers_in_prose_traceable_to_packet": "Every figure in the prose traces to the packet",
}

OUT_PATH = C.DELIVERABLES_DIR / "Interactive_Energy_Trading_Gemini_Simulator.html"
MAX_BYTES = 3.5 * 1024 * 1024

SCENARIO_LABELS = {
    "solar_negative_cliff": "Solar negative-price cliff",
    "winter_dunkelflaute_peak": "Winter Dunkelflaute scarcity peak",
    "high_wind_export_surge": "High-wind export surge",
    "german_brueckentag": "German Brückentag (bridge day)",
}


# ============================================================================ payload
def _plans(pred: pd.DataFrame) -> dict[str, list[np.ndarray]]:
    """Net grid schedule (+ charge / - discharge, MW at 100 MW) per policy, one plan per wear-cost level."""
    signals = {"ai": "price_dispatch_signal", "p50": "price_q50", "naive": "price_B0_Weekly_Naive"}
    plans: dict[str, list[np.ndarray]] = {}
    for name, col in signals.items():
        plans[name] = []
        for wc in WEAR_GRID:
            if name == "ai" and wc == ASSET.wear_cost_eur_mwh:
                plans[name].append((pred["bess_charge_mw"] - pred["bess_discharge_mw"]).to_numpy())
                continue
            asset = replace(ASSET, wear_cost_eur_mwh=wc)
            net = np.zeros(len(pred))
            for _, idx in pred.groupby("delivery_date").indices.items():
                idx = np.sort(idx)
                sol = solve_daily_dispatch(pred[col].to_numpy()[idx], asset)
                net[idx] = sol["charge"] - sol["discharge"]
            plans[name].append(net)
    return plans


def build_payload() -> tuple[dict, dict, dict]:
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    gem = json.loads(C.GEMINI_CACHE_PATH.read_text(encoding="utf-8"))
    pred = pd.read_parquet(C.PREDICTIONS_PATH).sort_values("ts_utc").reset_index(drop=True)
    assert len(pred) == 8760, "the simulator embeds exactly the 8,760 hours of 2025"
    plans = _plans(pred)

    days = pd.to_datetime(pred["delivery_date"]).dt.strftime("%Y-%m-%d")
    day_list = sorted(days.unique())
    day_idx = days.map({d: i for i, d in enumerate(day_list)}).to_numpy()
    r1 = lambda s: np.round(np.asarray(s, dtype=float), 1).tolist()  # noqa: E731
    r2 = lambda s: np.round(np.asarray(s, dtype=float), 2).tolist()  # noqa: E731
    ri = lambda s: np.round(np.asarray(s, dtype=float)).astype(int).tolist()  # noqa: E731
    qcols = [f"load_q{int(round(t * 100)):02d}" for t in C.QUANTILE_GRID]
    data = {
        "days": day_list,
        "day": day_idx.astype(int).tolist(),
        "hour": pred["hour_local"].astype(int).tolist(),
        # Realised prices keep full precision (EUR 0.01 tick; hourly averages of 15-minute products since Oct 2025
        # carry 4 decimals, e.g. EUR 0.0025): rounding would move hours across the <= 0 and > 150 thresholds.
        "price": np.round(pred["y_price"].to_numpy(dtype=float), 4).tolist(),
        "pq10": r2(pred["price_q10"]), "pq50": r2(pred["price_q50"]), "pq90": r2(pred["price_q90"]),
        "pnaive": r2(pred["price_B0_Weekly_Naive"]),
        # UTC offset of each delivery hour (CET +1 / CEST +2): keeps the two 02:00 hours of the October DST day apart
        "off": _utc_offsets(pred),
        "pneg": r2(pred["prob_price_nonpositive"]), "pspk": r2(pred["prob_price_spike_gt150"]),
        "load": ri(pred["y_load"]),
        "lq": [ri(pred[c]) for c in qcols],
        "lnaive": ri(pred["load_B0_Seasonal_Naive"]),
        "plans": {name: [r1(x) for x in lst] for name, lst in plans.items()},
    }

    # Exact Python reference numbers the browser engine must reproduce (default settings, unrounded inputs)
    fin = metrics["financials"]
    ref = {
        "pillar1_annual_gain_eur": fin["pillar1_spot_arbitrage"]["annual_gain_eur"],
        "pillar2_annual_saving_eur": fin["pillar2_quantile_hedge"]["annual_saving_eur"],
    }
    k = metrics["headline_kpis"]
    iconic = {name: b["packet"]["delivery_date"] for name, b in gem["briefings"].items()}
    meta = {
        "title": C.PROJECT_TITLE, "author": C.AUTHOR, "dataset": C.KAGGLE_DATASET_SLUG,
        "generated_utc": metrics["project"]["generated_utc"],
        "quantile_grid": list(C.QUANTILE_GRID),
        "national_mean_mw": metrics["data"]["national_mean_load_mw"],
        "portfolio_mean_mw": C.PORTFOLIO_MEAN_MW,
        "pi_base": 10.0,
        "eta": float(np.sqrt(C.FLEX_ROUNDTRIP_EFF)),
        "epex_min": C.EPEX_MIN_PRICE, "epex_max": C.EPEX_MAX_PRICE,
        "reference": ref,
        "wear_grid": list(WEAR_GRID),
        "wear_default": ASSET.wear_cost_eur_mwh,
        "dispatch_signal": fin["pillar1_spot_arbitrage"]["dispatch_signal"],
        "regime_names": REGIME_NAMES,
        "check_labels": CHECK_LABELS,
        "snake_re": SNAKE_CASE, "rawp_re": RAW_PROBABILITY,
        "scarcity_guard_prob": CURTAILMENT_GUARD_PROB, "scarcity_min_cap": SCARCITY_MIN_CAP,
        "iconic": iconic,
        "scenario_labels": SCENARIO_LABELS,
        "kpi_text": _kpi_text(k),
        "models": {"decision": C.GEMINI_DECISION_MODEL, "reasoning": C.GEMINI_REASONING_MODEL,
                   "reasoning_chain": [list(m) for m in C.GEMINI_REASONING_MODELS]},
        "decision_questions_template": DECISION_QUESTIONS_TEMPLATE,
        "system_instruction_template": SYSTEM_INSTRUCTION_TEMPLATE,
        "memo_schema": ProcurementAdvisoryMemo.model_json_schema(),
        "allowed": {"actions": list(get_args(BlockOrder.model_fields["action"].annotation)),
                    "blocks": list(get_args(BlockOrder.model_fields["block"].annotation)),
                    "regimes": list(get_args(ProcurementAdvisoryMemo.model_fields["market_regime"].annotation))},
        "blocks": [list(b) for b in BLOCKS],
        "storage_hours": STORAGE_HOURS, "start_soc_hours": START_SOC_HOURS,
        "hourly_tol_mwh": HOURLY_ROUNDING_MWH_PER_H, "flex_match_tol_mw": FLEX_MATCH_TOL_MW,
        "trace_constants": TRACE_CONSTANTS, "roundtrip_eff": C.FLEX_ROUNDTRIP_EFF,
    }
    if not np.allclose(pred["price_dispatch_signal"], pred["price_q50"]):
        data["psig"] = r2(pred["price_dispatch_signal"])
    briefings = {"served_from": gem.get("served_from"), "all_live": gem.get("all_live"), "briefings": gem["briefings"]}
    return data, meta, briefings


def _utc_offsets(pred: pd.DataFrame) -> list[int]:
    local = pd.to_datetime(pred["ts_utc"], utc=True).dt.tz_convert(C.LOCAL_TZ)
    off = local.map(lambda t: int(t.utcoffset().total_seconds() // 3600))
    return off.astype(int).tolist()


def _kpi_text(k: dict) -> list[dict]:
    """Headline tiles for the 2025 holdout."""
    return [
        {"label": "Demand MAE 2025", "value": f"{k['demand_mae_mw']:,.0f} MW",
         "sub": f"−{k['demand_improvement_vs_entsoe_pct']:.1f}% vs ENTSO-E {k['entsoe_mae_mw']:,.0f} MW"},
        {"label": "Price MAE 2025", "value": f"€{k['price_mae_eur']:.2f}/MWh",
         "sub": f"Weekly naive €{k['naive_price_mae_eur']:.2f} · best single model €{k['unanchored_price_mae_eur']:.2f}"},
        {"label": "Negative-price detector", "value": f"ROC-AUC {k['neg_price_roc_auc']:.3f}",
         "sub": f"{k['nonpositive_hours_2025']:,} hours ≤ €0/MWh in 2025"},
        {"label": "CQR P10–P90 coverage", "value": f"{k['demand_picp80_pct']:.1f}% / {k['price_picp80_pct']:.1f}%",
         "sub": "demand / price, nominal 80%"},
        {"label": "Battery arbitrage (gross)", "value": f"€{k['pillar1_annual_eur'] / 1e6:,.2f}m",
         "sub": f"+€{k['pillar1_ml_uplift_eur'] / 1e6:,.2f}m vs the same MILP on D-7 prices"},
        {"label": "Quantile hedge vs P50", "value": f"€{k['pillar2_annual_eur'] / 1e6:,.2f}m",
         "sub": f"€{k['pillar2_dynamic_uplift_eur'] / 1e6:,.2f}m of it from regime switching"},
    ]


def _plotly_blob() -> str:
    import plotly

    js = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_bytes()
    return base64.b64encode(gzip.compress(js, 9)).decode("ascii")


def _json(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


# ============================================================================ HTML template
CSS = """
:root{--navy:#0F172A;--navy2:#1E293B;--blue:#2563EB;--emerald:#059669;--amber:#D97706;--coral:#DC2626;
--violet:#7C3AED;--band:#93C5FD;--bg:#F1F5F9;--card:#FFFFFF;--grid:#E2E8F0;--slate:#64748B;--text:#0F172A}
*{box-sizing:border-box}
body{margin:0;font-family:"Segoe UI",Calibri,Arial,sans-serif;background:var(--bg);color:var(--text);
font-variant-numeric:tabular-nums}
header{background:var(--navy);color:#F8FAFC;padding:18px 28px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px 24px}
header h1{font-size:20px;margin:0 0 4px 0;font-weight:600}
header .sub{font-size:13px;color:#CBD5E1}
header .badge{font-size:12px;background:#1E293B;border:1px solid #334155;padding:6px 10px;border-radius:6px;white-space:nowrap}
main{display:grid;grid-template-columns:330px minmax(0,1fr) 420px;gap:16px;padding:16px 20px;align-items:start}
main>*,.charts,.card,.left,.right{min-width:0}
.table-wrap{overflow-x:auto;max-width:100%}
.card{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.card h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--slate);margin:0 0 10px 0;font-weight:600}
.kpis{grid-column:1/-1;display:grid;grid-template-columns:repeat(6,1fr);gap:12px}
.kpi .l{font-size:11.5px;color:var(--slate);text-transform:uppercase;letter-spacing:.04em}
.kpi .v{font-size:21px;font-weight:700;margin:4px 0 2px 0}
.kpi .s{font-size:12px;color:var(--slate)}
label{display:block;font-size:12.5px;font-weight:600;margin:12px 0 4px 0}
label span.val{float:right;font-weight:700;color:var(--blue)}
input[type=range]{width:100%}
select,input[type=date],input[type=password],input[type=text],textarea{width:100%;padding:7px 8px;border:1px solid #CBD5E1;border-radius:6px;font:inherit;font-size:13px;background:#fff}
textarea{resize:vertical;min-height:54px}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.seg button{padding:7px 6px;border:1px solid #CBD5E1;background:#fff;border-radius:6px;font:inherit;font-size:12px;cursor:pointer;text-align:left}
.seg button.on{background:var(--navy);color:#fff;border-color:var(--navy)}
.help{font-size:11.5px;color:var(--slate);margin-top:4px;line-height:1.35}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:6px 6px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child{text-align:left}
th{font-size:11px;color:var(--slate);text-transform:uppercase;letter-spacing:.04em;font-weight:600}
tr.sel td{background:#EFF6FF;font-weight:700}
.pos{color:var(--emerald)}.neg{color:var(--coral)}
.chart{height:255px}
.charts .card{padding:10px 12px}.charts .card h2{margin:0 0 2px 4px}
.pill{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11.5px;font-weight:700}
.pill.ok{background:#D1FAE5;color:#065F46}.pill.bad{background:#FEE2E2;color:#991B1B}.pill.info{background:#E0E7FF;color:#3730A3}
.memo h3{font-size:14px;margin:8px 0 6px 0;line-height:1.35}
.memo p{font-size:12.5px;line-height:1.45;margin:6px 0}
.orders td,.orders th{font-size:11.5px;padding:4px 4px}
.gauges{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.gauge{height:140px}
.btn{width:100%;padding:9px;border:0;border-radius:6px;background:var(--blue);color:#fff;font:inherit;font-weight:700;cursor:pointer;margin-top:8px}
.btn:disabled{background:#94A3B8;cursor:wait}
.status{font-size:12px;margin-top:6px;color:var(--slate);min-height:16px}
.week-stats{display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:12.5px}
.week-stats div{background:#F8FAFC;border-radius:6px;padding:6px 8px}
.week-stats b{display:block;font-size:15px}
footer{padding:10px 20px 18px 20px;font-size:11.5px;color:var(--slate)}
#loading{position:fixed;inset:0;background:rgba(241,245,249,.92);display:flex;align-items:center;justify-content:center;font-size:15px;z-index:9}
@media (max-width:1400px){main{grid-template-columns:300px minmax(0,1fr)}.right{grid-column:1/-1}.kpis{grid-template-columns:repeat(3,1fr)}}
@media (max-width:1024px){main{grid-template-columns:minmax(0,1fr);padding:12px}.right{grid-column:auto}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:600px){.kpis{grid-template-columns:minmax(0,1fr)}header{padding:14px 16px}header .badge{white-space:normal}.chart{height:220px}
.gauges{grid-template-columns:minmax(0,1fr)}footer{padding:10px 12px 16px 12px}}
"""

BODY = """
<div id="loading">Loading the 2025 trading year…</div>
<header>
  <div><h1 id="title"></h1><div class="sub" id="subtitle"></div></div>
  <div class="badge">Cutoff D-1 10:00 Europe/Berlin · 2025 out-of-time holdout (8,760 h)</div>
</header>
<main>
  <section class="kpis" id="kpis"></section>

  <aside class="card left">
    <h2>What-if controls</h2>
    <label>Portfolio base load <span class="val" id="vBase"></span></label>
    <input type="range" id="base" min="200" max="3000" step="50" value="1000">
    <label>Flexible BESS / C&amp;I power <span class="val" id="vPow"></span></label>
    <input type="range" id="pow" min="0" max="250" step="5" value="100">
    <div class="help">Energy capacity scales at 4 h (e.g. 100 MW / 400 MWh), round-trip efficiency 92%.</div>
    <label>Cycling wear cost <span class="val" id="vWear"></span></label>
    <input type="range" id="wear" min="0" max="15" step="0.5" value="0.5">
    <div class="help">€/MWh per charge or discharge leg (LFP degradation). The MILP plan is re-optimised at €0.5, €5 and €10/MWh; the nearest plan is used and the slider's cost is deducted from arbitrage.</div>
    <label>Imbalance penalty multiplier <span class="val" id="vMult"></span></label>
    <input type="range" id="mult" min="0.5" max="2.0" step="0.05" value="1.0">
    <div class="help">Scales the regime-dependent imbalance cost component (scarcity &gt;150 €/MWh, surplus at ≤0 €/MWh) on top of the 10 €/MWh base fee.</div>
    <label>Strategy mode</label>
    <div class="seg" id="strategies">
      <button data-s="naive">Naive</button>
      <button data-s="p50">Standard ML P50</button>
      <button data-s="static">Static quantile τ</button>
      <button data-s="ai">Full AI MILP + dynamic quantile</button>
    </div>
    <div id="tauBox"><label>Static quantile τ <span class="val" id="vTau"></span></label>
      <input type="range" id="tau" min="0.10" max="0.90" step="0.01" value="0.60"></div>
    <div class="help" id="stratHelp"></div>
    <label>Iconic 2025 weeks</label>
    <select id="iconic"></select>
    <label>Or pick any 2025 date</label>
    <input type="date" id="date" min="2025-01-01" max="2025-12-31">
    <div class="help" id="recalc"></div>
  </aside>

  <section class="charts">
    <div class="card"><h2 id="tPrice">Day-ahead price · CQR fan vs actual</h2><div id="chPrice" class="chart"></div></div>
    <div class="card" style="margin-top:12px"><h2 id="tLoad"></h2><div id="chLoad" class="chart"></div></div>
    <div class="card" style="margin-top:12px"><h2 id="tBess"></h2><div id="chBess" class="chart"></div></div>
    <div class="card" style="margin-top:12px">
      <h2>Full-year 2025 economics by strategy (settled on actual EPEX SPOT prices)</h2>
      <div class="table-wrap"><table id="stratTable"></table></div>
      <div class="help">Spot arbitrage = Σ (discharge − charge) × actual price. Wear = throughput × wear cost per leg. Imbalance cost = realised short/long volume × regime-dependent penalty. Net = arbitrage − wear − imbalance cost.</div>
      <h2 style="margin-top:14px">Selected week · selected strategy</h2>
      <div class="week-stats" id="weekStats"></div>
    </div>
  </section>

  <aside class="card right">
    <h2>Gemini 4 Chief Procurement Copilot</h2>
    <label>Briefing day</label>
    <select id="scen"></select>
    <div style="margin:8px 0" id="badges"></div>
    <div class="gauges"><div id="gRegime" class="gauge"></div><div id="gSev" class="gauge"></div></div>
    <div id="regimeBars" style="height:130px"></div>
    <div class="memo" id="memo"></div>
    <div class="table-wrap"><table class="orders" id="orders"></table></div>
    <div class="help">Avg flex MW is the block-average net dispatch, a summary only: hourly execution follows the MILP schedule.</div>
    <details style="margin-top:8px"><summary style="font-size:12px;cursor:pointer">Guardrail checks</summary><div class="table-wrap"><table id="checks"></table></div></details>
    <h2 style="margin-top:16px">Live what-if analysis</h2>
    <input type="password" id="apikey" autocomplete="off" placeholder="Optional: Paste GEMINI_API_KEY for live what-if AI...">
    <label>Trader question</label>
    <textarea id="question" placeholder="e.g. How should we bid the 16-21 block if the scarcity probability doubles?"></textarea>
    <button class="btn" id="runLive">Run Live Gemini Analysis</button>
    <div class="status" id="liveStatus">The key stays in this tab's memory only and is sent solely to generativelanguage.googleapis.com.</div>
  </aside>
</main>
<footer id="foot"></footer>
"""

JS = r"""
const D = JSON.parse(document.getElementById('payload').textContent);
const M = JSON.parse(document.getElementById('meta').textContent);
const G = JSON.parse(document.getElementById('briefings').textContent);
const N = D.price.length, NQ = M.quantile_grid.length;
const fmtEur = v => (v < 0 ? '−€' : '€') + Math.abs(v).toLocaleString('en-US', {maximumFractionDigits: 0});
const fmtM = v => (v < 0 ? '−€' : '€') + (Math.abs(v) / 1e6).toFixed(2) + ' M';
const STRAT = {
  naive: {name: 'Naive', help: 'Volume = seasonal-naive load (same hour last week); dispatch = MILP on the weekly-naive price.'},
  p50: {name: 'Standard ML P50', help: 'Volume = calibrated median (P50) load; dispatch = MILP on the P50 price forecast.'},
  static: {name: 'Static quantile τ', help: 'Volume = one fixed conformal load quantile τ for every hour; dispatch = MILP on the P50 price.'},
  ai: {name: 'Full AI MILP + dynamic quantile', help: ''},
};
const SIGNAL_NAMES = {p50: 'the P50 price forecast', mix_02_06_02: 'the 0.2·P10 + 0.6·P50 + 0.2·P90 price mix',
                      quantile_grid_mean: 'the mean of the P10–P90 quantile grid'};
STRAT.ai.help = 'Volume = hourly newsvendor quantile τ* = c_u/(c_u+c_o) clipped to [0.15, 0.85]; dispatch = MILP on ' +
  SIGNAL_NAMES[M.dispatch_signal] + ' (signal chosen on the Sep–Dec 2024 validation fold).';
let state = {base: 1000, pow: 100, mult: 1.0, tau: 0.60, wear: M.wear_default, strat: 'ai', week0: 0, scen: null};
let liveReqSeq = 0, liveAbort = null;   // live-request generation counter and its AbortController

// ----------------------------------------------------------------- economics engine
function interpQ(i, t) {
  const g = M.quantile_grid; t = Math.min(Math.max(t, g[0]), g[NQ - 1]);
  let j = 0; while (j < NQ - 2 && t >= g[j + 1]) j++;
  const w = (t - g[j]) / (g[j + 1] - g[j]);
  return D.lq[j][i] + w * (D.lq[j + 1][i] - D.lq[j][i]);
}
function dynTau(i, asym) {
  const p50 = D.pq50[i], p10 = D.pq10[i];
  const cu = M.pi_base + asym * (0.25 * Math.max(p50, 0) + 40 * D.pspk[i]);
  const co = M.pi_base + asym * (45 * D.pneg[i] + 0.5 * Math.max(-p10, 0));
  return Math.min(Math.max(cu / (cu + co), 0.15), 0.85);
}
function penalty(load, bid, price, asym) {
  const short = Math.max(load - bid, 0), long = Math.max(bid - load, 0);
  const cu = M.pi_base + asym * (0.25 * Math.max(price, 0) + 40 * (price > 150 ? 1 : 0));
  const co = M.pi_base + asym * (45 * (price <= 0 ? 1 : 0) + 0.5 * Math.max(-price, 0));
  return short * cu + long * co;
}
function bidFor(s, i, alpha, st) {
  if (s === 'naive') return alpha * D.lnaive[i];
  if (s === 'p50') return alpha * D.lq[2][i];
  if (s === 'static') return alpha * interpQ(i, st.tau);
  return alpha * interpQ(i, dynTau(i, st.mult));
}
function wearIdx(w) {
  let best = 0;
  M.wear_grid.forEach((g, j) => { if (Math.abs(g - w) < Math.abs(M.wear_grid[best] - w)) best = j; });
  return best;
}
const planFor = (s, w) => D.plans[s === 'static' ? 'p50' : s][wearIdx(w)];
function evaluate(s, st, keepSeries) {
  const alpha = st.base / M.national_mean_mw, k = st.pow / 100, plan = planFor(s, st.wear);
  let spot = 0, pen = 0, wear = 0; const bids = keepSeries ? new Float64Array(N) : null;
  const daySpot = new Float64Array(D.days.length), dayPen = new Float64Array(D.days.length);
  for (let i = 0; i < N; i++) {
    const g = -plan[i] * k * D.price[i], wc = Math.abs(plan[i]) * k * st.wear;
    const b = bidFor(s, i, alpha, st);
    const p = penalty(alpha * D.load[i], b, D.price[i], st.mult);
    spot += g; wear += wc; pen += p; daySpot[D.day[i]] += g - wc; dayPen[D.day[i]] += p;
    if (bids) bids[i] = b;
  }
  return {spot, wear, pen, net: spot - wear - pen, bids, daySpot, dayPen};
}

// ----------------------------------------------------------------- consistency check vs the Python backtest
function audit() {
  // consistency check of the browser engine against the Python backtest (developer console only)
  const st = {base: M.portfolio_mean_mw, pow: 100, mult: 1.0, tau: 0.5, wear: M.wear_default};
  const ai = evaluate('ai', st), p50 = evaluate('p50', st);
  const d1 = ai.spot - M.reference.pillar1_annual_gain_eur;
  const d2 = (p50.pen - ai.pen) - M.reference.pillar2_annual_saving_eur;
  const rel = Math.max(Math.abs(d1) / Math.abs(M.reference.pillar1_annual_gain_eur), Math.abs(d2) / Math.abs(M.reference.pillar2_annual_saving_eur));
  console.info(`Engine check vs Python backtest: battery Δ ${fmtEur(d1)}, hedge Δ ${fmtEur(d2)} (${(100 * rel).toFixed(2)}%)`);
  return rel;
}

// ----------------------------------------------------------------- charts
const PLOT_CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d']};
const LAYOUT = (ytitle) => ({
  margin: {l: 58, r: 58, t: 26, b: 34}, paper_bgcolor: '#fff', plot_bgcolor: '#fff',
  font: {family: 'Segoe UI, Calibri, Arial', size: 11, color: '#334155'},
  xaxis: {type: 'category', gridcolor: '#E2E8F0', tickangle: 0, automargin: true},
  yaxis: {title: {text: ytitle}, gridcolor: '#E2E8F0', zerolinecolor: '#94A3B8'},
  legend: {orientation: 'h', x: 0, xanchor: 'left', y: 1.0, yanchor: 'bottom', font: {size: 10.5}},
  hovermode: 'x unified',
});
function weekIdx() {
  const out = [];
  for (let i = 0; i < N; i++) if (D.day[i] >= state.week0 && D.day[i] < state.week0 + 7) out.push(i);
  return out;
}
const pad = n => String(n).padStart(2, '0');
// Unique local label per delivery hour: the October DST day has two 02:00 hours (CEST, then CET)
const xLabel = i => `${D.days[D.day[i]]} ${pad(D.hour[i])}:00 ${D.off[i] === 2 ? 'CEST' : 'CET'}`;
const WD = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'], MO = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function dayTick(ds) { const d = new Date(ds + 'T12:00:00Z'); return `${WD[d.getUTCDay()]} ${d.getUTCDate()} ${MO[d.getUTCMonth()]}`; }
function weekLayout(ytitle, W) {
  const lay = LAYOUT(ytitle), first = W.filter((i, j) => j === 0 || D.day[i] !== D.day[W[j - 1]]);
  Object.assign(lay.xaxis, {tickmode: 'array', tickvals: first.map(xLabel), ticktext: first.map(i => dayTick(D.days[D.day[i]]))});
  return lay;
}
let syncing = false;
function drawCharts(res) {
  const W = weekIdx(), x = W.map(xLabel), alpha = state.base / M.national_mean_mw, k = state.pow / 100;
  const pick = a => W.map(i => a[i]);
  Plotly.react('chPrice', [
    {x, y: pick(D.pq90), mode: 'lines', line: {width: 0}, hoverinfo: 'skip', showlegend: false},
    {x, y: pick(D.pq10), mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: 'rgba(147,197,253,0.45)', name: 'CQR P10–P90'},
    {x, y: pick(D.pq50), mode: 'lines', line: {color: '#2563EB', width: 2}, name: 'P50 forecast'},
    {x, y: pick(D.price), mode: 'lines', line: {color: '#0F172A', width: 1.6}, name: 'Actual EPEX SPOT'},
    {x: W.filter(i => D.price[i] <= 0).map(xLabel), y: W.filter(i => D.price[i] <= 0).map(i => D.price[i]), mode: 'markers',
     marker: {color: '#7C3AED', size: 5}, name: 'Price ≤ 0'},
  ], weekLayout('€/MWh', W), PLOT_CFG);
  Plotly.react('chLoad', [
    {x, y: W.map(i => alpha * D.lq[NQ - 1][i]), mode: 'lines', line: {width: 0}, hoverinfo: 'skip', showlegend: false},
    {x, y: W.map(i => alpha * D.lq[0][i]), mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: 'rgba(147,197,253,0.45)', name: 'Load P10–P90'},
    {x, y: W.map(i => res.bids[i]), mode: 'lines', line: {color: '#059669', width: 2}, name: `Bid volume · ${STRAT[state.strat].name}`},
    {x, y: W.map(i => alpha * D.load[i]), mode: 'lines', line: {color: '#0F172A', width: 1.6}, name: 'Actual portfolio load'},
  ], weekLayout('MW', W), PLOT_CFG);
  document.getElementById('tLoad').textContent = `Portfolio procurement volume · ${state.base.toLocaleString('en-US')} MW base load`;
  const plan = planFor(state.strat, state.wear), cap = 4 * state.pow;
  let soc = 2 * state.pow; const socs = [];
  let lastDay = -1;
  for (const i of W) {
    if (D.day[i] !== lastDay) { soc = 2 * state.pow; lastDay = D.day[i]; }
    const net = plan[i] * k;
    soc += net > 0 ? M.eta * net : net / M.eta;
    socs.push(Math.min(Math.max(soc, 0), cap));
  }
  const lay = weekLayout('MW (+ charge / − discharge)', W);
  document.getElementById('tBess').textContent = `Flexible asset dispatch · ±${state.pow} MW / ${cap.toLocaleString('en-US')} MWh · ${STRAT[state.strat].name}`;
  lay.yaxis2 = {title: {text: 'State of charge (MWh)'}, overlaying: 'y', side: 'right', showgrid: false, rangemode: 'tozero'};
  Plotly.react('chBess', [
    {x, y: W.map(i => plan[i] * k), type: 'bar', marker: {color: W.map(i => plan[i] > 0 ? '#059669' : '#DC2626')}, name: 'Net dispatch'},
    {x, y: socs, mode: 'lines', line: {color: '#D97706', width: 2}, yaxis: 'y2', name: 'SoC'},
  ], lay, PLOT_CFG);
}
function syncAxes() {
  const ids = ['chPrice', 'chLoad', 'chBess'];
  ids.forEach(id => document.getElementById(id).on('plotly_relayout', ev => {
    if (syncing) return;
    const upd = {};
    if (ev['xaxis.range[0]'] !== undefined) { upd['xaxis.range'] = [ev['xaxis.range[0]'], ev['xaxis.range[1]']]; }
    else if (ev['xaxis.range']) { upd['xaxis.range'] = ev['xaxis.range']; }
    else if (ev['xaxis.autorange']) { upd['xaxis.autorange'] = true; }
    else return;
    syncing = true;
    Promise.all(ids.filter(o => o !== id).map(o => Plotly.relayout(o, upd))).then(() => { syncing = false; });
  }));
}

// ----------------------------------------------------------------- tables
function renderTables(all) {
  const ref = all.p50.net;
  let h = '<tr><th>Strategy</th><th>Spot arbitrage</th><th>Wear</th><th>Imbalance cost</th><th>Net value</th><th>Δ vs ML P50</th></tr>';
  for (const s of ['naive', 'p50', 'static', 'ai']) {
    const r = all[s], d = r.net - ref;
    h += `<tr class="${s === state.strat ? 'sel' : ''}"><td>${STRAT[s].name}${s === 'static' ? ` (τ ${state.tau.toFixed(2)})` : ''}</td>` +
      `<td>${fmtM(r.spot)}</td><td class="neg">${fmtM(-r.wear)}</td><td class="neg">${fmtM(-r.pen)}</td><td>${fmtM(r.net)}</td>` +
      `<td class="${d >= 0 ? 'pos' : 'neg'}">${s === 'p50' ? '—' : (d >= 0 ? '+' : '') + fmtM(d)}</td></tr>`;
  }
  document.getElementById('stratTable').innerHTML = h;
  const r = all[state.strat]; let ws = 0, wp = 0, wpn = 0;
  for (let d = state.week0; d < Math.min(state.week0 + 7, D.days.length); d++) { ws += r.daySpot[d]; wp += r.dayPen[d]; wpn += all.p50.dayPen[d]; }
  document.getElementById('weekStats').innerHTML =
    `<div>Week arbitrage after wear<b>${fmtEur(ws)}</b></div><div>Week imbalance cost<b>${fmtEur(-wp)}</b></div>` +
    `<div>Week net value<b>${fmtEur(ws - wp)}</b></div><div>Imbalance saving vs ML P50<b class="${wpn - wp >= 0 ? 'pos' : 'neg'}">${fmtEur(wpn - wp)}</b></div>`;
}

// ----------------------------------------------------------------- recompute
let plotlyReady = false;
function recompute() {
  const t0 = performance.now();
  const all = {};
  for (const s of ['naive', 'p50', 'static', 'ai']) all[s] = evaluate(s, state, s === state.strat);
  const ms = performance.now() - t0;
  document.getElementById('recalc').textContent = `Full-year recalculation (4 strategies × 8,760 h): ${ms.toFixed(1)} ms`;
  renderTables(all);
  if (plotlyReady) drawCharts(all[state.strat]);
}

// ----------------------------------------------------------------- Gemini panel
const REGIMES = ['standard_execution', 'defensive_hedge', 'opportunistic_flex', 'scarcity_protocol'];
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const title = s => String(s).split('_').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
const ACTIONS = {BUY_BASE: 'Buy base', BUY_UPPER_QUANTILE: 'Buy upper quantile', REDUCE_TO_LOWER_QUANTILE: 'Reduce to lower quantile',
                 HOLD_MEDIAN: 'Hold median'};
function renderBriefing(b, origin) {
  const gate = b.risk_gate, memo = b.memo, auditRes = b.guardrail_audit;
  const modeTxt = {live_gemini: 'Live Gemini memo', deterministic_template: 'Rule-based desk memo',
                   deterministic_template_after_guardrail_rejection: 'Rule-based memo (live draft rejected)'}[b.mode] || b.mode;
  const nPass = auditRes.checks.filter(c => c.passed).length, nAll = auditRes.checks.length;
  document.getElementById('badges').innerHTML =
    `<span class="pill ${auditRes.passed ? 'ok' : 'bad'}">Guardrails: ${nPass}/${nAll} ${auditRes.passed ? 'passed' : 'passed — REJECTED'}</span> ` +
    `<span class="pill info">${esc(modeTxt)}${b.reasoning_model_used ? ' · ' + esc(b.reasoning_model_used) : ''}</span> ` +
    `<span class="pill info">${esc(origin)}</span>`;
  if (plotlyReady) {
    const gl = {margin: {l: 22, r: 22, t: 46, b: 6}, paper_bgcolor: '#fff', font: {family: 'Segoe UI, Calibri, Arial', size: 11}};
    Plotly.react('gRegime', [{type: 'indicator', mode: 'gauge+number', value: 100 * gate.trigger_industrial_load_shift,
      number: {suffix: '%', font: {size: 20}}, title: {text: 'Load-shift trigger', font: {size: 12}},
      gauge: {axis: {range: [0, 100]}, bar: {color: '#059669'}, steps: [{range: [0, 50], color: '#F1F5F9'}, {range: [50, 100], color: '#D1FAE5'}]}}],
      gl, {displayModeBar: false, responsive: true});
    Plotly.react('gSev', [{type: 'indicator', mode: 'gauge+number', value: gate.tail_risk_severity,
      number: {valueformat: '.2f', font: {size: 20}}, title: {text: 'Tail-risk severity (0–3)', font: {size: 12}},
      gauge: {axis: {range: [0, 3]}, bar: {color: '#DC2626'}, steps: [{range: [0, 1], color: '#F1F5F9'}, {range: [1, 2], color: '#FEF3C7'}, {range: [2, 3], color: '#FEE2E2'}]}}],
      gl, {displayModeBar: false, responsive: true});
    const pr = REGIMES.map(r => gate.desk_execution_probabilities[r] || 0);
    Plotly.react('regimeBars', [{type: 'bar', orientation: 'h', y: REGIMES.map(r => M.regime_names[r] || r), x: pr,
      marker: {color: REGIMES.map(r => r === gate.desk_execution_regime ? '#0F172A' : '#CBD5E1')},
      text: pr.map(v => (100 * v).toFixed(0) + '%'), textposition: 'outside', hoverinfo: 'skip'}],
      {margin: {l: 140, r: 36, t: 26, b: 10}, height: 130, paper_bgcolor: '#fff', plot_bgcolor: '#fff',
       title: {text: `Desk execution regime · ${esc(gate.source)}`, font: {size: 11}, x: 0.01, xanchor: 'left'},
       xaxis: {range: [0, 1.15], visible: false}, font: {family: 'Segoe UI, Calibri, Arial', size: 11}},
      {displayModeBar: false, responsive: true});
  }
  document.getElementById('memo').innerHTML =
    `<h3>${esc(memo.headline)}</h3><p><b>Market regime:</b> ${esc(title(memo.market_regime))} · <b>risk level</b> ${memo.risk_level}/3</p>` +
    `<p>${esc(memo.executive_summary)}</p><p><b>Hedging instruction:</b> ${esc(memo.hedging_instruction)}</p>` +
    `<p><b>Key risks:</b> ${memo.key_risks.map(esc).join(' · ')}</p>`;
  let o = '<tr><th>Block</th><th>Action</th><th>MW</th><th>τ</th><th>Cap €/MWh</th><th title="Block-average net dispatch; hourly execution follows the MILP schedule">Avg flex MW</th></tr>';
  for (const r of memo.block_orders) o += `<tr title="${esc(r.rationale)}"><td>${r.block}</td><td>${esc(ACTIONS[r.action] || r.action)}</td>` +
    `<td>${r.volume_mw.toFixed(0)}</td><td>${r.recommended_quantile_tau.toFixed(2)}</td><td>${Math.round(r.limit_price_cap_eur_mwh).toLocaleString('en-US')}</td><td>${r.flex_dispatch_mw.toFixed(0)}</td></tr>`;
  document.getElementById('orders').innerHTML = o;
  document.getElementById('checks').innerHTML = auditRes.checks.map(c =>
    `<tr><td>${esc(c.label || M.check_labels[c.check] || c.check)}</td><td class="${c.passed ? 'pos' : 'neg'}">${c.passed ? 'PASS' : 'FAIL'}</td></tr>`).join('');
}
const REFERENCE = {base: 1000, pow: 100, mult: 1.0, strat: 'ai'};
function showCached() {
  const b = G.briefings[state.scen];
  const atRef = state.base === REFERENCE.base && state.pow === REFERENCE.pow && state.mult === REFERENCE.mult &&
                state.strat === REFERENCE.strat && state.wear === M.wear_default;
  renderBriefing(b, atRef ? `Saved briefing, prepared ${b.generated_utc.slice(0, 10)}`
    : `Saved briefing for the reference settings (1,000 MW book, 100 MW / 400 MWh battery, AI strategy, ` +
      `wear €${M.wear_default}/MWh, penalty ×1.0): it does not follow the current controls`);
}

// Deterministic guardrails -- JavaScript port of verify_trading_memo_guardrails()
const ALLOWED_ACTIONS = new Set(M.allowed.actions), ALLOWED_BLOCKS = new Set(M.allowed.blocks), ALLOWED_REGIMES = new Set(M.allowed.regimes);
const ORDER_NUMBERS = ['volume_mw', 'recommended_quantile_tau', 'limit_price_cap_eur_mwh', 'flex_dispatch_mw'];
function schemaValid(m) {
  const str = v => typeof v === 'string', num = v => typeof v === 'number' && Number.isFinite(v);
  return !!m && typeof m === 'object' && [m.headline, m.executive_summary, m.hedging_instruction].every(str) &&
    ALLOWED_REGIMES.has(m.market_regime) && Number.isInteger(m.risk_level) && m.risk_level >= 0 && m.risk_level <= 3 &&
    Array.isArray(m.key_risks) && m.key_risks.every(str) && Array.isArray(m.cited_figures) && m.cited_figures.every(str) &&
    Array.isArray(m.block_orders) && m.block_orders.every(o => !!o && typeof o === 'object' && ALLOWED_BLOCKS.has(o.block) &&
      ALLOWED_ACTIONS.has(o.action) && ORDER_NUMBERS.every(k => num(o[k])) && str(o.rationale) && o.rationale.length > 0);
}
function energyChecks(plan, flexLimit) {
  // hour-by-hour SoC of the MILP plan; the only tolerance covers the 0.1 MW display rounding of the hourly values
  if (!Array.isArray(plan) || !plan.length) return {soc: false, balance: false};
  const cap = M.storage_hours * flexLimit, s0 = M.start_soc_hours * flexLimit, tol = M.hourly_tol_mwh * plan.length;
  let soc = s0, lo = Infinity, hi = -Infinity;
  plan.forEach(f => { soc += f > 0 ? f * M.eta : f / M.eta; lo = Math.min(lo, soc); hi = Math.max(hi, soc); });
  const power = plan.every(f => Math.abs(f) <= flexLimit + 0.05 + 1e-9);
  return {soc: power && lo >= -tol - 1e-9 && hi <= cap + tol + 1e-9, balance: Math.abs(soc - s0) <= tol + 1e-9};
}
function planBlockMeans(packet) {
  const plan = (packet.milp && packet.milp.hourly_net_mw) || [], out = {};
  if (plan.length !== packet.blocks.reduce((t, b) => t + b.hours, 0)) {
    packet.blocks.forEach(b => { out[b.block] = b.flex_net_mw; }); return out;
  }
  let i = 0;
  packet.blocks.forEach(b => { const c = plan.slice(i, i + b.hours); out[b.block] = c.length ? c.reduce((t, v) => t + v, 0) / c.length : 0; i += b.hours; });
  return out;
}
// Numbers in the prose: the JavaScript twin of untraceable_numbers() in src/gemini_advisor.py
const NUMBER_TOKEN = /(?<![\w.,])([-\u2212+])?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)([km](?![A-Za-z]))?(?:\s?(million|thousand|bn|billion)\b)?/g;
const MULT = {k: 1e3, m: 1e6, thousand: 1e3, million: 1e6, bn: 1e9, billion: 1e9};
function numericLeaves(o, out = []) {
  if (o === null || o === undefined || typeof o === 'boolean') return out;
  if (typeof o === 'number') { if (Number.isFinite(o)) out.push(o); return out; }
  if (Array.isArray(o)) { o.forEach(v => numericLeaves(v, out)); return out; }
  if (typeof o === 'object') { Object.values(o).forEach(v => numericLeaves(v, out)); }
  return out;
}
function traceableValues(packet, memo, gate) {
  const base = numericLeaves(packet).concat(numericLeaves(gate || {}), M.trace_constants);
  numericLeaves((memo.block_orders || []).map(o => { const c = Object.assign({}, o); delete c.rationale; return c; }), base);
  const power = +packet.flex_power_mw || 0;
  base.push(M.storage_hours * power, M.start_soc_hours * power);
  packet.blocks.forEach(b => base.push(b.price_p90_eur_mwh - b.price_p10_eur_mwh, b.load_p90_mw - b.load_p10_mw));
  const milp = packet.milp || {}, plan = milp.hourly_net_mw || [];
  base.push(plan.filter(f => f > 0).reduce((t, f) => t + f, 0), -plan.filter(f => f < 0).reduce((t, f) => t + f, 0),
            (milp.charge_hours || []).length, (milp.discharge_hours || []).length);
  (String(packet.delivery_date || '').match(/\d+/g) || []).forEach(x => base.push(+x));
  const v = base.map(Math.abs);
  return v.concat(v.filter(x => x <= 1).map(x => x * 100), v.map(x => x * 1000), v.map(x => x / 1000));
}
function untraceableNumbers(texts, allowed) {
  const bad = new Set();
  for (const txt of texts.map(String)) {
    for (const m of txt.matchAll(NUMBER_TOKEN)) {
      const raw = m[2], x = +raw.replace(/,/g, ''), end = m.index + m[0].length;
      const scale = (MULT[m[3]] || 1) * (MULT[m[4]] || 1);
      const unit = /^\s*(?:%|percent|\/MWh|MWh|MW|GW|EUR|\u20ac)/.test(txt.slice(end, end + 8)) ||
                   /(?:EUR|\u20ac)\s*$/.test(txt.slice(Math.max(0, m.index - 6), m.index));
      const decimals = raw.includes('.') ? raw.split('.')[1].length : 0;
      if (!(unit || decimals || scale !== 1 || x > 24)) continue;
      const digits = raw.replace(/,/g, '');
      const zeros = (!decimals && x >= 1000) ? Math.min(digits.length - digits.replace(/0+$/, '').length, 2) : 0;
      const tol = 0.5 * Math.pow(10, zeros - decimals) * scale + 1e-9;
      if (!allowed.some(a => Math.abs(a - x * scale) <= tol)) bad.add(m[0].trim());
    }
  }
  return [...bad].sort();
}
function guardrails(memo, packet, flexLimit, gate) {
  const checks = [], add = (check, passed, label) => checks.push({check, passed: !!passed, label});
  const okSchema = schemaValid(memo);
  add('pydantic_schema_valid', okSchema);
  if (!okSchema) return {passed: false, checks};
  const blocks = Object.fromEntries(packet.blocks.map(b => [b.block, b]));
  const orders = memo.block_orders;
  add('all_five_blocks_present', orders.map(o => o.block).sort().join() === Object.keys(blocks).sort().join());
  add('quantile_tau_in_[0.10,0.90]', orders.every(o => o.recommended_quantile_tau >= 0.10 && o.recommended_quantile_tau <= 0.90));
  // exact asset limit: at 0 MW any non-zero dispatch fails
  add('flex_dispatch_within_power_limit', orders.every(o => Math.abs(o.flex_dispatch_mw) <= flexLimit + 1e-9),
      `Flex dispatch within ±${flexLimit} MW`);
  const en = energyChecks((packet.milp || {}).hourly_net_mw, flexLimit), means = planBlockMeans(packet);
  add('flex_state_of_charge_within_capacity', en.soc, `Hourly plan keeps the battery between 0 and ${(M.storage_hours * flexLimit).toLocaleString('en-US')} MWh`);
  add('flex_daily_energy_balance', en.balance);
  add('flex_consistent_with_milp_schedule', orders.every(o => !(o.block in means) ||
      Math.abs(o.flex_dispatch_mw - means[o.block]) <= M.flex_match_tol_mw + 1e-9));
  add('limit_price_in_EPEX_[-500,4000]', orders.every(o => o.limit_price_cap_eur_mwh >= M.epex_min && o.limit_price_cap_eur_mwh <= M.epex_max));
  let vol = true, cap = true;
  for (const o of orders) { const b = blocks[o.block]; if (!b) continue;
    vol = vol && o.volume_mw >= 0.85 * b.load_p10_mw && o.volume_mw <= 1.15 * b.load_p90_mw;
    cap = cap && o.limit_price_cap_eur_mwh >= b.price_p10_eur_mwh; }
  add('volume_within_conformal_band_+-15%', vol);
  add('limit_cap_above_block_P10', cap);
  add('no_scarcity_curtailment_trap', orders.every(o => { const b = blocks[o.block];
    return !b || o.action !== 'BUY_UPPER_QUANTILE' || b.max_prob_spike_gt150 < M.scarcity_guard_prob || o.limit_price_cap_eur_mwh >= M.scarcity_min_cap; }));
  const prose = [memo.headline, memo.executive_summary, memo.hedging_instruction, ...memo.key_risks, ...memo.cited_figures,
                 ...orders.map(o => o.rationale)];
  add('no_snake_case_identifiers_in_prose', prose.every(t => !(String(t).match(new RegExp(M.snake_re)))));
  add('no_raw_decimal_probabilities_in_prose', prose.every(t => !(String(t).match(new RegExp(M.rawp_re)))));
  add('risk_level_in_[0,3]', memo.risk_level >= 0 && memo.risk_level <= 3);
  const stray = untraceableNumbers(prose, traceableValues(packet, memo, gate));
  add('numbers_in_prose_traceable_to_packet', !stray.length, stray.length ? 'Figures not in the packet: ' + stray.slice(0, 6).join(', ') : '');
  return {passed: checks.every(c => c.passed), checks};
}

// What-if packet rebuilt from the active configuration, so Gemini sees exactly what the charts show
function snapshot() { return {scen: state.scen, base: state.base, pow: state.pow, mult: state.mult, strat: state.strat, tau: state.tau, wear: state.wear}; }
function strategyTau(i, st) { return st.strat === 'ai' ? dynTau(i, st.mult) : st.strat === 'static' ? st.tau : 0.5; }
function signalFor(s) { return s === 'naive' ? D.pnaive : (s === 'ai' && D.psig) ? D.psig : D.pq50; }
const fillTemplate = (t, st) => t.split('{portfolio}').join(st.base.toLocaleString('en-US')).split('{power}').join(String(st.pow))
  .split('{capacity}').join((M.storage_hours * st.pow).toLocaleString('en-US'));
const systemInstructionFor = st => fillTemplate(M.system_instruction_template, st);
const decisionQuestionsFor = st => JSON.parse(fillTemplate(JSON.stringify(M.decision_questions_template), st));
function whatIfPacket(st = snapshot()) {
  const p = JSON.parse(JSON.stringify(G.briefings[st.scen].packet));
  const d = D.days.indexOf(p.delivery_date), idx = [];
  for (let i = 0; i < N; i++) if (D.day[i] === d) idx.push(i);
  const s = st.base / M.portfolio_mean_mw, k = st.pow / 100, plan = planFor(st.strat, st.wear), sig = signalFor(st.strat);
  const rng = Object.fromEntries(M.blocks.map(([n, a, b]) => [n, [a, b]]));
  const mean = (hs, f) => hs.length ? hs.reduce((t, i) => t + f(i), 0) / hs.length : 0;
  const r = (v, n) => { const x = +v.toFixed(n); return x === 0 ? 0 : x; };
  p.blocks = p.blocks.map(b => {
    const [a, e] = rng[b.block], hs = idx.filter(i => D.hour[i] >= a && D.hour[i] < e);
    const out = Object.assign({}, b, {hours: hs.length, mean_hedge_tau: r(mean(hs, i => strategyTau(i, st)), 3),
                                      flex_net_mw: r(mean(hs, i => plan[i] * k), 1)});
    for (const kk of ['load_p10_mw', 'load_p50_mw', 'load_p90_mw']) out[kk] = r(b[kk] * s, 1);
    return out;
  });
  p.portfolio_mean_mw = st.base; p.flex_power_mw = st.pow;
  p.milp = {charge_hours: idx.filter(i => plan[i] * k > 1e-3).map(i => D.hour[i]),
            discharge_hours: idx.filter(i => plan[i] * k < -1e-3).map(i => D.hour[i]),
            expected_gain_eur: Math.round(idx.reduce((t, i) => t - plan[i] * k * sig[i], 0)) || 0,
            hourly_net_mw: idx.map(i => r(plan[i] * k, 1))};
  p.what_if = {strategy_mode: STRAT[st.strat].name, battery_power_mw: st.pow, battery_energy_mwh: M.storage_hours * st.pow,
               wear_cost_eur_mwh: st.wear, imbalance_penalty_multiplier: st.mult};
  if (st.strat === 'static') p.what_if.static_tau = st.tau;
  return p;
}
async function postJson(url, body, key, signal) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json', 'x-goog-api-key': key}, body: JSON.stringify(body), signal});
  const txt = await r.text();
  if (!r.ok) throw new Error(`HTTP ${r.status}: ${txt.slice(0, 160)}`);
  return JSON.parse(txt);
}
function interactionText(resp) {
  if (typeof resp.output_text === 'string' && resp.output_text) return resp.output_text;
  const steps = resp.steps || (resp.outputs ? [{type: 'model_output', content: resp.outputs}] : []);
  for (let s = steps.length - 1; s >= 0; s--) {
    if (steps[s].type !== 'model_output' || !Array.isArray(steps[s].content)) continue;
    const t = steps[s].content.filter(c => c.type === 'text').map(c => c.text || '').join('');
    if (t) return t;
  }
  throw new Error('no text output in the interaction response');
}
const scrub = m => String(m).replace(/AIza[0-9A-Za-z\-_]{20,}/g, '***').replace(/AQ\.[0-9A-Za-z\-_]{20,}/g, '***');
// Risk gate as desk prose (mirrors gate_prose in Python): regime names and whole percentages only
function gateProse(g) {
  const nm = r => M.regime_names[r] || r, pct = v => Math.round(100 * v) + '%';
  const odds = Object.entries(g.desk_execution_probabilities || {}).sort((a, b) => b[1] - a[1]).map(([r, v]) => `${nm(r)} ${pct(v)}`).join(', ');
  return `desk execution regime ${nm(g.desk_execution_regime)} (regime odds: ${odds || 'n/a'}); industrial load-shift trigger ` +
         `${pct(g.trigger_industrial_load_shift)}; tail-risk severity ${(+g.tail_risk_severity).toFixed(1)} on a 0-3 scale.`;
}
// Ordered failover for the memo writer, mirroring GEMINI_REASONING_MODELS in Python: each model gets its own
// timeout; a busy model (429 / 503 / timeout) hands over to the next, transient 503s are retried with a short backoff.
async function callReasoning(base, body, key, outer, current, st) {
  const chain = M.models.reasoning_chain, notes = [];
  for (let m = 0; m < chain.length; m++) {
    const [model, timeoutMs, attempts] = chain[m];
    for (let a = 0; a < attempts; a++) {
      if (!current()) throw new Error('superseded');
      st.textContent = `Calling ${model} (v1 interactions)${a ? `, retry ${a}` : ''} …`;
      const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), timeoutMs);
      const relay = () => ctl.abort(); outer.addEventListener('abort', relay);
      try {
        const r = await postJson(`${base}/v1/interactions`, Object.assign({model}, body), key, ctl.signal);
        return {r, model, notes};
      } catch (e) {
        if (outer.aborted || !current()) throw e;
        const reason = ctl.signal.aborted ? 'timed out' : (e.message.match(/HTTP \d+/) || [e.message])[0];
        const transient = reason === 'timed out' || /HTTP 50\d/.test(reason);
        if (transient && reason !== 'timed out' && a + 1 < attempts) { await new Promise(res => setTimeout(res, 2000 * 2 ** a)); continue; }
        if (transient && reason === 'timed out' && a + 1 < attempts) continue;
        notes.push(`${model} ${reason}`);
        if (m + 1 === chain.length) throw new Error(notes.join('; '));
        break;
      } finally { clearTimeout(timer); outer.removeEventListener('abort', relay); }
    }
  }
  throw new Error(notes.join('; ') || 'no reasoning model configured');
}
function invalidateLive() {
  // any change of day, scenario or control retires the request in flight: a late answer must never land on another day
  const busy = liveAbort !== null;
  liveReqSeq++;
  if (liveAbort) { liveAbort.abort(); liveAbort = null; }
  if (busy) {
    document.getElementById('runLive').disabled = false;
    document.getElementById('liveStatus').textContent = 'Live request cancelled because the selection changed. Run it again for the new settings.';
  }
}
async function runLive() {
  const st = document.getElementById('liveStatus'), btn = document.getElementById('runLive'), keyBox = document.getElementById('apikey');
  const key = keyBox.value.trim() || null;   // held only in this call's scope
  keyBox.value = '';
  if (liveAbort) liveAbort.abort();
  const reqId = ++liveReqSeq, ctrl = new AbortController(), current = () => reqId === liveReqSeq;
  liveAbort = ctrl;
  if (!key) { liveAbort = null; st.textContent = 'No key entered — showing the cached briefing for this day.'; showCached(); return; }
  const snap = snapshot(), packet = whatIfPacket(snap), packetJson = JSON.stringify(packet);
  const base = 'https://generativelanguage.googleapis.com', question = document.getElementById('question').value.trim();
  const fallbackGate = G.briefings[snap.scen].risk_gate;
  btn.disabled = true; st.textContent = `Calling ${M.models.decision} (v1beta) …`;
  let gate = null; const errs = [];
  try {
    try {
      const r = await postJson(`${base}/v1beta/decisions`, {model: M.models.decision, input: packetJson, questions: decisionQuestionsFor(snap)}, key, ctrl.signal);
      if (!current()) return;
      const a = r.answers || {};
      gate = {desk_execution_regime: a.desk_execution_regime.choice, desk_execution_probabilities: a.desk_execution_regime.probabilities || {},
              trigger_industrial_load_shift: +a.trigger_industrial_load_shift.noul, tail_risk_severity: +a.tail_risk_severity.score,
              source: `${M.models.decision} (live, v1beta decisions)`};
    } catch (e) { if (!current()) return; errs.push('decisions: ' + scrub(e.message)); }
    try {
      const prompt = `RISK GATE (calibrated): ${gateProse(gate || fallbackGate)}\n\nDAY TRADING CONTEXT PACKET (what-if):\n${packetJson}\n\n` +
        (question ? `TRADER QUESTION: ${question}\nAnswer it explicitly inside executive_summary.\n\n` : '') + 'Produce the ProcurementAdvisoryMemo JSON.';
      const body = {store: false, system_instruction: systemInstructionFor(snap), input: prompt,
                    response_format: {type: 'text', mime_type: 'application/json', schema: M.memo_schema}};
      const {r, model: used, notes} = await callReasoning(base, body, key, ctrl.signal, current, st);
      if (notes.length) errs.push('failover: ' + notes.join('; ') + ` → answered by ${used}`);
      if (!current()) return;
      let memo = null; try { memo = JSON.parse(interactionText(r)); } catch (e) { memo = null; }
      const g = gate || Object.assign({}, fallbackGate, {source: fallbackGate.source + ' (cached; live decisions unavailable)'});
      const res = guardrails(memo, packet, snap.pow, g);
      if (!schemaValid(memo)) {
        showCached();
        st.textContent = 'Live memo REJECTED: the reply does not match the memo schema. Showing the cached briefing for this day.';
        return;
      }
      renderBriefing({mode: 'live_gemini', reasoning_model_used: used, risk_gate: g, memo, guardrail_audit: res}, 'Live what-if');
      st.textContent = res.passed ? `Live memo from ${used} received and checked against the EPEX guardrails.`
                                  : 'Live memo received but REJECTED by the guardrails — do not execute; the cached briefing remains the reference.';
      if (errs.length) st.textContent += ' Note: ' + errs.join(' | ');
    } catch (e) {
      if (!current()) return;
      errs.push('interactions: ' + scrub(e.message));
      showCached();
      st.textContent = 'Live call unavailable (' + errs.join(' | ') + '). Showing the cached briefing for this day.';
    }
  } finally {
    if (current()) { btn.disabled = false; liveAbort = null; }
  }
}

// ----------------------------------------------------------------- wiring
function weekStartFor(dateStr) {
  let d = D.days.indexOf(dateStr); if (d < 0) d = 0;
  const wd = (new Date(dateStr + 'T12:00:00Z').getUTCDay() + 6) % 7;  // Monday = 0
  return Math.min(Math.max(d - wd, 0), D.days.length - 7);
}
function setLabels() {
  document.getElementById('vBase').textContent = state.base.toLocaleString('en-US') + ' MW';
  document.getElementById('vPow').textContent = state.pow + ' MW';
  document.getElementById('vMult').textContent = state.mult.toFixed(2) + '×';
  document.getElementById('vWear').textContent = '€' + state.wear.toFixed(1) + '/MWh';
  document.getElementById('vTau').textContent = state.tau.toFixed(2);
  document.getElementById('tauBox').style.display = state.strat === 'static' ? 'block' : 'none';
  document.getElementById('stratHelp').textContent = STRAT[state.strat].help;
  document.querySelectorAll('#strategies button').forEach(b => b.classList.toggle('on', b.dataset.s === state.strat));
}
function init() {
  document.getElementById('title').textContent = 'Interactive Energy Trading & Gemini 4 Simulator · EPEX SPOT DE-LU 2025';
  document.getElementById('subtitle').textContent = `${M.author} · 8,760 out-of-time hours · forecasts frozen at D-1 10:00 Europe/Berlin`;
  document.getElementById('kpis').innerHTML = M.kpi_text.map(k => `<div class="card kpi"><div class="l">${k.label}</div><div class="v">${k.value}</div><div class="s">${k.sub}</div></div>`).join('');
  document.getElementById('foot').textContent = 'Data: ENTSO-E / EPEX SPOT DE-LU 2019–2025 via Kaggle williamdennis/de-lu-electricity-market. ' +
    'Out-of-time 2025 backtest for a 1,000 MW supplier book; the imbalance penalty model is illustrative.';
  const iconic = document.getElementById('iconic'), scen = document.getElementById('scen');
  for (const [k, day] of Object.entries(M.iconic)) {
    iconic.add(new Option(`${M.scenario_labels[k] || k} · ${day}`, k));
    scen.add(new Option(`${M.scenario_labels[k] || k} · ${day}`, k));
  }
  const first = Object.keys(M.iconic)[0];
  state.scen = first; state.week0 = weekStartFor(M.iconic[first]); document.getElementById('date').value = M.iconic[first];
  const bind = (id, key, parse) => document.getElementById(id).addEventListener('input', e => { invalidateLive(); state[key] = parse(e.target.value); setLabels(); recompute(); if (plotlyReady) showCached(); });
  bind('base', 'base', Number); bind('pow', 'pow', Number); bind('mult', 'mult', Number); bind('tau', 'tau', Number); bind('wear', 'wear', Number);
  document.querySelectorAll('#strategies button').forEach(b => b.addEventListener('click', () => { invalidateLive(); state.strat = b.dataset.s; setLabels(); recompute(); if (plotlyReady) showCached(); }));
  iconic.addEventListener('change', e => { invalidateLive(); const k = e.target.value; state.week0 = weekStartFor(M.iconic[k]); state.scen = k; scen.value = k;
    document.getElementById('date').value = M.iconic[k]; showCached(); recompute(); });
  document.getElementById('date').addEventListener('change', e => { invalidateLive(); if (e.target.value) { state.week0 = weekStartFor(e.target.value); recompute(); } });
  scen.addEventListener('change', e => { invalidateLive(); state.scen = e.target.value; showCached(); });
  document.getElementById('runLive').addEventListener('click', runLive);
  setLabels(); audit(); recompute();
}
async function loadPlotly() {
  const b64 = document.getElementById('plotly-gz').textContent.trim();
  const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const code = await new Response(stream).text();
  const s = document.createElement('script'); s.textContent = code; document.head.appendChild(s);
}
init();
loadPlotly().then(() => { plotlyReady = true; recompute(); showCached(); syncAxes(); })
  .catch(err => { document.getElementById('recalc').textContent += ' · Charts unavailable in this browser: ' + err.message; })
  .finally(() => { document.getElementById('loading').style.display = 'none'; });
"""


def build() -> Path:
    data, meta, briefings = build_payload()
    html = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>Interactive Energy Trading &amp; Gemini 4 Simulator — EPEX SPOT DE-LU 2025</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n{BODY}\n"
        f"<script type=\"application/json\" id=\"payload\">{_json(data)}</script>\n"
        f"<script type=\"application/json\" id=\"meta\">{_json(meta)}</script>\n"
        f"<script type=\"application/json\" id=\"briefings\">{_json(briefings)}</script>\n"
        f"<script type=\"application/octet-stream\" id=\"plotly-gz\">{_plotly_blob()}</script>\n"
        f"<script>{JS}</script>\n</body>\n</html>\n"
    )
    C.DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(html, encoding="utf-8")
    size = OUT_PATH.stat().st_size
    assert size < MAX_BYTES, f"simulator is {size / 1e6:.2f} MB (budget 3.5 MB)"
    assert len(data["price"]) == 8760
    print(f"Simulator written: {OUT_PATH.relative_to(ROOT)} ({size / 1024 / 1024:.2f} MB, 8,760 h)")
    return OUT_PATH


if __name__ == "__main__":
    build()
