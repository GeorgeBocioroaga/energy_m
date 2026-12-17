"""Compile Deliverable 3: the single-file Interactive Energy Trading & Gemini 4 Simulator (HTML5).

The file is fully self-contained and works offline:

* Plotly.js (the version bundled with the ``plotly`` Python package) is embedded as a gzip + base64
  blob and inflated in the browser with the native ``DecompressionStream`` API (the raw bundle alone
  is 4.8 MB, which would break the < 3.5 MB budget).
* The 8,760 hourly 2025 records (actuals, CQR quantiles, regime probabilities and three pre-solved
  HiGHS MILP dispatch plans at 100 MW) are embedded as plain JSON, together with the audited
  headline metrics from ``reports/metrics_summary.json`` and the four verified Gemini 4 briefings
  from ``reports/gemini_cached_briefings.json``.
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
from src.decision_engine import solve_daily_dispatch  # noqa: E402
from src.gemini_advisor import DECISION_QUESTIONS, SYSTEM_INSTRUCTION, ProcurementAdvisoryMemo  # noqa: E402

OUT_PATH = C.DELIVERABLES_DIR / "Interactive_Energy_Trading_Gemini_Simulator.html"
MAX_BYTES = 3.5 * 1024 * 1024

SCENARIO_LABELS = {
    "solar_negative_cliff": "Solar negative-price cliff",
    "winter_dunkelflaute_peak": "Winter Dunkelflaute scarcity peak",
    "high_wind_export_surge": "High-wind export surge",
    "german_brueckentag": "German Brückentag (bridge day)",
}


# ============================================================================ payload
def _plans(pred: pd.DataFrame) -> dict[str, np.ndarray]:
    """Net grid schedule (+ charge / - discharge, MW at 100 MW) for the three dispatch policies."""
    plans = {"ai": (pred["bess_charge_mw"] - pred["bess_discharge_mw"]).to_numpy()}
    for name, col in (("p50", "price_q50"), ("naive", "price_B0_Weekly_Naive")):
        net = np.zeros(len(pred))
        for _, idx in pred.groupby("delivery_date").indices.items():
            idx = np.sort(idx)
            sol = solve_daily_dispatch(pred[col].to_numpy()[idx])
            net[idx] = sol["charge"] - sol["discharge"]
        plans[name] = net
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
        "price": r1(pred["y_price"]),
        "pq10": r1(pred["price_q10"]), "pq50": r1(pred["price_q50"]), "pq90": r1(pred["price_q90"]),
        "pneg": r2(pred["prob_price_nonpositive"]), "pspk": r2(pred["prob_price_spike_gt150"]),
        "load": ri(pred["y_load"]),
        "lq": [ri(pred[c]) for c in qcols],
        "lnaive": ri(pred["load_B0_Seasonal_Naive"]),
        "plan_ai": r1(plans["ai"]), "plan_p50": r1(plans["p50"]), "plan_naive": r1(plans["naive"]),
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
        "iconic": iconic,
        "scenario_labels": SCENARIO_LABELS,
        "kpi_text": _kpi_text(k),
        "models": {"decision": C.GEMINI_DECISION_MODEL, "reasoning": C.GEMINI_REASONING_MODEL},
        "decision_questions": DECISION_QUESTIONS,
        "system_instruction": SYSTEM_INSTRUCTION,
        "memo_schema": ProcurementAdvisoryMemo.model_json_schema(),
    }
    briefings = {"served_from": gem.get("served_from"), "all_live": gem.get("all_live"), "briefings": gem["briefings"]}
    return data, meta, briefings


def _kpi_text(k: dict) -> list[dict]:
    """Headline tiles, formatted once in Python from the audited metrics JSON."""
    return [
        {"label": "Demand MAE 2025 (M4 ensemble)", "value": f"{k['demand_mae_mw']:,.0f} MW",
         "sub": f"-{k['demand_improvement_vs_entsoe_pct']:.1f}% vs ENTSO-E {k['entsoe_mae_mw']:,.0f} MW"},
        {"label": "Price MAE 2025 (M5 ensemble)", "value": f"{k['price_mae_eur']:.2f} €/MWh",
         "sub": f"Weekly naive {k['naive_price_mae_eur']:.2f} · unanchored LGBM {k['unanchored_price_mae_eur']:.2f}"},
        {"label": "Negative-price detector", "value": f"ROC-AUC {k['neg_price_roc_auc']:.3f}",
         "sub": f"{k['nonpositive_hours_2025']:,} hours ≤ 0 €/MWh in 2025"},
        {"label": "CQR P10–P90 coverage", "value": f"{k['demand_picp80_pct']:.1f}% / {k['price_picp80_pct']:.1f}%",
         "sub": "demand / price, nominal 80%"},
        {"label": "Pillar 1 · MILP spot arbitrage", "value": f"€{k['pillar1_annual_eur'] / 1e6:,.2f} M",
         "sub": f"95% CI €{k['pillar1_ci95_low_eur'] / 1e6:,.2f}–{k['pillar1_ci95_high_eur'] / 1e6:,.2f} M"},
        {"label": "Pillar 2 · quantile hedge", "value": f"€{k['pillar2_annual_eur'] / 1e6:,.2f} M",
         "sub": f"95% CI €{k['pillar2_ci95_low_eur'] / 1e6:,.2f}–{k['pillar2_ci95_high_eur'] / 1e6:,.2f} M"},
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
header{background:var(--navy);color:#F8FAFC;padding:18px 28px;display:flex;justify-content:space-between;align-items:flex-end;gap:24px}
header h1{font-size:20px;margin:0 0 4px 0;font-weight:600}
header .sub{font-size:13px;color:#CBD5E1}
header .badge{font-size:12px;background:#1E293B;border:1px solid #334155;padding:6px 10px;border-radius:6px;white-space:nowrap}
main{display:grid;grid-template-columns:330px 1fr 420px;gap:16px;padding:16px 20px;align-items:start}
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
@media (max-width:1400px){main{grid-template-columns:300px 1fr}.right{grid-column:1/-1}.kpis{grid-template-columns:repeat(3,1fr)}}
"""

BODY = """
<div id="loading">Loading the 2025 trading year…</div>
<header>
  <div><h1 id="title"></h1><div class="sub" id="subtitle"></div></div>
  <div class="badge" id="auditBadge">JS engine audit: pending</div>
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
      <table id="stratTable"></table>
      <div class="help">Spot arbitrage = Σ (discharge − charge) × actual price. Imbalance cost = realised short/long volume × regime-dependent penalty. Net = arbitrage − imbalance cost.</div>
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
    <table class="orders" id="orders"></table>
    <details style="margin-top:8px"><summary style="font-size:12px;cursor:pointer">Guardrail audit detail</summary><table id="checks"></table></details>
    <h2 style="margin-top:16px">Live what-if analysis</h2>
    <input type="password" id="apikey" autocomplete="off" placeholder="Optional: Paste GEMINI_API_KEY for live what-if AI...">
    <label>Trader question</label>
    <textarea id="question" placeholder="e.g. How should we bid the 16-21 block if the scarcity probability doubles?"></textarea>
    <button class="btn" id="runLive">Run Live Gemini 4 Analysis</button>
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
  ai: {name: 'Full AI MILP + dynamic quantile', help: 'Volume = hourly newsvendor quantile τ* = c_u/(c_u+c_o) clipped to [0.15, 0.85]; dispatch = MILP on the risk-adjusted price 0.2·P10 + 0.6·P50 + 0.2·P90.'},
};
let state = {base: 1000, pow: 100, mult: 1.0, tau: 0.60, strat: 'ai', week0: 0, scen: null};
let apiKey = null;   // held only in this tab's memory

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
const planFor = s => s === 'naive' ? D.plan_naive : (s === 'ai' ? D.plan_ai : D.plan_p50);
function evaluate(s, st, keepSeries) {
  const alpha = st.base / M.national_mean_mw, k = st.pow / 100, plan = planFor(s);
  let spot = 0, pen = 0; const bids = keepSeries ? new Float64Array(N) : null;
  const daySpot = new Float64Array(D.days.length), dayPen = new Float64Array(D.days.length);
  for (let i = 0; i < N; i++) {
    const g = -plan[i] * k * D.price[i];
    const b = bidFor(s, i, alpha, st);
    const p = penalty(alpha * D.load[i], b, D.price[i], st.mult);
    spot += g; pen += p; daySpot[D.day[i]] += g; dayPen[D.day[i]] += p;
    if (bids) bids[i] = b;
  }
  return {spot, pen, net: spot - pen, bids, daySpot, dayPen};
}

// ----------------------------------------------------------------- audit vs Python pipeline
function audit() {
  const st = {base: M.portfolio_mean_mw, pow: 100, mult: 1.0, tau: 0.5};
  const ai = evaluate('ai', st), p50 = evaluate('p50', st);
  const d1 = ai.spot - M.reference.pillar1_annual_gain_eur;
  const d2 = (p50.pen - ai.pen) - M.reference.pillar2_annual_saving_eur;
  const rel = Math.max(Math.abs(d1) / Math.abs(M.reference.pillar1_annual_gain_eur), Math.abs(d2) / Math.abs(M.reference.pillar2_annual_saving_eur));
  const el = document.getElementById('auditBadge');
  el.textContent = `JS engine vs audited pipeline: Pillar 1 Δ ${fmtEur(d1)} · Pillar 2 Δ ${fmtEur(d2)} (${(100 * rel).toFixed(2)}%, payload rounding)`;
  el.style.borderColor = rel < 0.01 ? '#059669' : '#DC2626';
}

// ----------------------------------------------------------------- charts
const PLOT_CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d']};
const LAYOUT = (ytitle) => ({
  margin: {l: 58, r: 58, t: 26, b: 34}, paper_bgcolor: '#fff', plot_bgcolor: '#fff',
  font: {family: 'Segoe UI, Calibri, Arial', size: 11, color: '#334155'},
  xaxis: {type: 'date', gridcolor: '#E2E8F0', tickformat: '%a %d %b\n%H:%M'},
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
const xLabel = i => `${D.days[D.day[i]]} ${pad(D.hour[i])}:00`;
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
  ], LAYOUT('€/MWh'), PLOT_CFG);
  Plotly.react('chLoad', [
    {x, y: W.map(i => alpha * D.lq[NQ - 1][i]), mode: 'lines', line: {width: 0}, hoverinfo: 'skip', showlegend: false},
    {x, y: W.map(i => alpha * D.lq[0][i]), mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: 'rgba(147,197,253,0.45)', name: 'Load P10–P90'},
    {x, y: W.map(i => res.bids[i]), mode: 'lines', line: {color: '#059669', width: 2}, name: `Bid volume · ${STRAT[state.strat].name}`},
    {x, y: W.map(i => alpha * D.load[i]), mode: 'lines', line: {color: '#0F172A', width: 1.6}, name: 'Actual portfolio load'},
  ], LAYOUT('MW'), PLOT_CFG);
  document.getElementById('tLoad').textContent = `Portfolio procurement volume · ${state.base.toLocaleString('en-US')} MW base load`;
  const plan = planFor(state.strat), cap = 4 * state.pow;
  let soc = 2 * state.pow; const socs = [];
  let lastDay = -1;
  for (const i of W) {
    if (D.day[i] !== lastDay) { soc = 2 * state.pow; lastDay = D.day[i]; }
    const net = plan[i] * k;
    soc += net > 0 ? M.eta * net : net / M.eta;
    socs.push(Math.min(Math.max(soc, 0), cap));
  }
  const lay = LAYOUT('MW (+ charge / − discharge)');
  document.getElementById('tBess').textContent = `Flexible asset dispatch · ±${state.pow} MW / ${cap} MWh · ${STRAT[state.strat].name}`;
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
  let h = '<tr><th>Strategy</th><th>Spot arbitrage</th><th>Imbalance cost</th><th>Net value</th><th>Δ vs ML P50</th></tr>';
  for (const s of ['naive', 'p50', 'static', 'ai']) {
    const r = all[s], d = r.net - ref;
    h += `<tr class="${s === state.strat ? 'sel' : ''}"><td>${STRAT[s].name}${s === 'static' ? ` (τ ${state.tau.toFixed(2)})` : ''}</td>` +
      `<td>${fmtM(r.spot)}</td><td class="neg">${fmtM(-r.pen)}</td><td>${fmtM(r.net)}</td>` +
      `<td class="${d >= 0 ? 'pos' : 'neg'}">${s === 'p50' ? '—' : (d >= 0 ? '+' : '') + fmtM(d)}</td></tr>`;
  }
  document.getElementById('stratTable').innerHTML = h;
  const r = all[state.strat]; let ws = 0, wp = 0, wpn = 0;
  for (let d = state.week0; d < Math.min(state.week0 + 7, D.days.length); d++) { ws += r.daySpot[d]; wp += r.dayPen[d]; wpn += all.p50.dayPen[d]; }
  document.getElementById('weekStats').innerHTML =
    `<div>Week spot arbitrage<b>${fmtEur(ws)}</b></div><div>Week imbalance cost<b>${fmtEur(-wp)}</b></div>` +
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
function renderBriefing(b, origin) {
  const gate = b.risk_gate, memo = b.memo, auditRes = b.guardrail_audit;
  const modeTxt = {live_gemini: 'Live Gemini 4 synthesis', deterministic_template: 'Deterministic quant template',
                   deterministic_template_after_guardrail_rejection: 'Template (live memo rejected by guardrails)'}[b.mode] || b.mode;
  document.getElementById('badges').innerHTML =
    `<span class="pill ${auditRes.passed ? 'ok' : 'bad'}">AI Guardrail Audit: ${auditRes.passed ? 'PASSED' : 'FAILED'}</span> ` +
    `<span class="pill info">${esc(origin)}</span> <span class="pill info">${esc(modeTxt)}</span>`;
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
    Plotly.react('regimeBars', [{type: 'bar', orientation: 'h', y: REGIMES.map(r => r.replace(/_/g, ' ')), x: pr,
      marker: {color: REGIMES.map(r => r === gate.desk_execution_regime ? '#0F172A' : '#CBD5E1')},
      text: pr.map(v => (100 * v).toFixed(0) + '%'), textposition: 'outside', hoverinfo: 'skip'}],
      {margin: {l: 140, r: 36, t: 26, b: 10}, height: 130, paper_bgcolor: '#fff', plot_bgcolor: '#fff',
       title: {text: `Desk execution regime · ${esc(gate.source)}`, font: {size: 11}, x: 0.01, xanchor: 'left'},
       xaxis: {range: [0, 1.15], visible: false}, font: {family: 'Segoe UI, Calibri, Arial', size: 11}},
      {displayModeBar: false, responsive: true});
  }
  document.getElementById('memo').innerHTML =
    `<h3>${esc(memo.headline)}</h3><p><b>Regime:</b> ${esc(memo.market_regime.replace(/_/g, ' '))} · <b>risk level</b> ${memo.risk_level}/3</p>` +
    `<p>${esc(memo.executive_summary)}</p><p><b>Hedging instruction:</b> ${esc(memo.hedging_instruction)}</p>` +
    `<p><b>Key risks:</b> ${memo.key_risks.map(esc).join(' · ')}</p>`;
  let o = '<tr><th>Block</th><th>Action</th><th>MW</th><th>τ</th><th>Cap €/MWh</th><th>Flex MW</th></tr>';
  for (const r of memo.block_orders) o += `<tr title="${esc(r.rationale)}"><td>${r.block}</td><td>${esc(r.action.replace(/_/g, ' ').toLowerCase())}</td>` +
    `<td>${r.volume_mw.toFixed(0)}</td><td>${r.recommended_quantile_tau.toFixed(2)}</td><td>${r.limit_price_cap_eur_mwh.toFixed(0)}</td><td>${r.flex_dispatch_mw.toFixed(0)}</td></tr>`;
  document.getElementById('orders').innerHTML = o;
  document.getElementById('checks').innerHTML = auditRes.checks.map(c =>
    `<tr><td>${esc(c.check)}</td><td class="${c.passed ? 'pos' : 'neg'}">${c.passed ? 'PASS' : 'FAIL'}</td></tr>`).join('');
}
function showCached() {
  const b = G.briefings[state.scen];
  renderBriefing(b, G.served_from === 'verified_cache' || G.served_from === 'live_api' ? 'Verified cache' : 'Pipeline output');
}

// Deterministic guardrails -- JavaScript port of verify_trading_memo_guardrails()
function guardrails(memo, packet, flexLimit) {
  const checks = [], add = (check, passed) => checks.push({check, passed: !!passed});
  const okSchema = memo && Array.isArray(memo.block_orders) && typeof memo.headline === 'string' &&
    typeof memo.executive_summary === 'string' && Number.isInteger(memo.risk_level) && Array.isArray(memo.key_risks);
  add('pydantic_schema_valid', okSchema);
  if (!okSchema) return {passed: false, checks};
  const blocks = Object.fromEntries(packet.blocks.map(b => [b.block, b]));
  add('all_five_blocks_present', memo.block_orders.map(o => o.block).sort().join() === Object.keys(blocks).sort().join());
  add('quantile_tau_in_[0.10,0.90]', memo.block_orders.every(o => o.recommended_quantile_tau >= 0.10 && o.recommended_quantile_tau <= 0.90));
  add(`flex_dispatch_within_+-${flexLimit}MW`, memo.block_orders.every(o => Math.abs(o.flex_dispatch_mw) <= flexLimit + 1e-9));
  add('limit_price_in_EPEX_[-500,4000]', memo.block_orders.every(o => o.limit_price_cap_eur_mwh >= M.epex_min && o.limit_price_cap_eur_mwh <= M.epex_max));
  let vol = true, cap = true;
  for (const o of memo.block_orders) { const b = blocks[o.block]; if (!b) continue;
    vol = vol && o.volume_mw >= 0.85 * b.load_p10_mw && o.volume_mw <= 1.15 * b.load_p90_mw;
    cap = cap && o.limit_price_cap_eur_mwh >= b.price_p10_eur_mwh; }
  add('volume_within_conformal_band_+-15%', vol);
  add('limit_cap_above_block_P10', cap);
  add('risk_level_in_[0,3]', memo.risk_level >= 0 && memo.risk_level <= 3);
  return {passed: checks.every(c => c.passed), checks};
}
function whatIfPacket() {
  const p = JSON.parse(JSON.stringify(G.briefings[state.scen].packet));
  const s = state.base / M.portfolio_mean_mw, f = state.pow / 100;
  for (const b of p.blocks) { for (const kk of ['load_p10_mw', 'load_p50_mw', 'load_p90_mw']) b[kk] = +(b[kk] * s).toFixed(1); b.flex_net_mw = +(b.flex_net_mw * f).toFixed(1); }
  p.portfolio_mean_mw = state.base; p.flex_power_mw = state.pow; p.milp.expected_gain_eur = Math.round(p.milp.expected_gain_eur * f);
  p.what_if = {strategy_mode: STRAT[state.strat].name, imbalance_penalty_multiplier: state.mult, static_tau: state.tau};
  return p;
}
async function postJson(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json', 'x-goog-api-key': apiKey}, body: JSON.stringify(body)});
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
async function runLive() {
  const st = document.getElementById('liveStatus'), btn = document.getElementById('runLive');
  apiKey = document.getElementById('apikey').value.trim() || null;
  document.getElementById('apikey').value = '';
  if (!apiKey) { st.textContent = 'No key entered — showing the verified cached briefing.'; showCached(); return; }
  btn.disabled = true; st.textContent = `Calling ${M.models.decision} (v1beta) …`;
  const packet = whatIfPacket(), packetJson = JSON.stringify(packet), base = 'https://generativelanguage.googleapis.com';
  const question = document.getElementById('question').value.trim();
  const fallbackGate = G.briefings[state.scen].risk_gate;
  let gate = null; const errs = [];
  try {
    const r = await postJson(`${base}/v1beta/decisions`, {model: M.models.decision, input: packetJson, questions: M.decision_questions});
    const a = r.answers || {};
    gate = {desk_execution_regime: a.desk_execution_regime.choice, desk_execution_probabilities: a.desk_execution_regime.probabilities || {},
            trigger_industrial_load_shift: +a.trigger_industrial_load_shift.noul, tail_risk_severity: +a.tail_risk_severity.score,
            source: `${M.models.decision} (live, v1beta decisions)`};
  } catch (e) { errs.push('decisions: ' + scrub(e.message)); }
  st.textContent = `Calling ${M.models.reasoning} (v1 interactions) …`;
  try {
    const prompt = `RISK GATE (calibrated): ${JSON.stringify(gate || fallbackGate)}\n\nDAY TRADING CONTEXT PACKET (what-if):\n${packetJson}\n\n` +
      (question ? `TRADER QUESTION: ${question}\nAnswer it explicitly inside executive_summary.\n\n` : '') + 'Produce the ProcurementAdvisoryMemo JSON.';
    const r = await postJson(`${base}/v1/interactions`, {model: M.models.reasoning, store: false, system_instruction: M.system_instruction,
      input: prompt, response_format: {type: 'text', mime_type: 'application/json', schema: M.memo_schema}});
    const memo = JSON.parse(interactionText(r));
    const res = guardrails(memo, packet, Math.max(state.pow, 1));
    const g = gate || Object.assign({}, fallbackGate, {source: fallbackGate.source + ' (cached; live decisions unavailable)'});
    renderBriefing({mode: 'live_gemini', risk_gate: g, memo, guardrail_audit: res}, 'Live what-if');
    st.textContent = res.passed ? 'Live memo received and verified by the deterministic EPEX guardrails.'
                                : 'Live memo received but REJECTED by the guardrails — do not execute; the cached verified briefing remains the reference.';
    if (errs.length) st.textContent += ' Note: ' + errs.join(' | ');
  } catch (e) {
    errs.push('interactions: ' + scrub(e.message));
    showCached();
    st.textContent = 'Live call unavailable (' + errs.join(' | ') + '). Showing the verified cached briefing.';
  }
  apiKey = null; btn.disabled = false;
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
  document.getElementById('vTau').textContent = state.tau.toFixed(2);
  document.getElementById('tauBox').style.display = state.strat === 'static' ? 'block' : 'none';
  document.getElementById('stratHelp').textContent = STRAT[state.strat].help;
  document.querySelectorAll('#strategies button').forEach(b => b.classList.toggle('on', b.dataset.s === state.strat));
}
function init() {
  document.getElementById('title').textContent = 'Interactive Energy Trading & Gemini 4 Simulator · EPEX SPOT DE-LU 2025';
  document.getElementById('subtitle').textContent = `${M.author} · 8,760 out-of-time hours · forecasts frozen at D-1 10:00 Europe/Berlin`;
  document.getElementById('kpis').innerHTML = M.kpi_text.map(k => `<div class="card kpi"><div class="l">${k.label}</div><div class="v">${k.value}</div><div class="s">${k.sub}</div></div>`).join('');
  document.getElementById('foot').textContent = `Source: Kaggle ${M.dataset} (ENTSO-E / EPEX SPOT DE-LU). Metrics injected from reports/metrics_summary.json generated ${M.generated_utc}. ` +
    'Penalty model and dispatch economics are illustrative of a 1,000 MW supplier; not investment advice.';
  const iconic = document.getElementById('iconic'), scen = document.getElementById('scen');
  for (const [k, day] of Object.entries(M.iconic)) {
    iconic.add(new Option(`${M.scenario_labels[k] || k} · ${day}`, k));
    scen.add(new Option(`${M.scenario_labels[k] || k} · ${day}`, k));
  }
  const first = Object.keys(M.iconic)[0];
  state.scen = first; state.week0 = weekStartFor(M.iconic[first]); document.getElementById('date').value = M.iconic[first];
  const bind = (id, key, parse) => document.getElementById(id).addEventListener('input', e => { state[key] = parse(e.target.value); setLabels(); recompute(); });
  bind('base', 'base', Number); bind('pow', 'pow', Number); bind('mult', 'mult', Number); bind('tau', 'tau', Number);
  document.querySelectorAll('#strategies button').forEach(b => b.addEventListener('click', () => { state.strat = b.dataset.s; setLabels(); recompute(); }));
  iconic.addEventListener('change', e => { const k = e.target.value; state.week0 = weekStartFor(M.iconic[k]); state.scen = k; scen.value = k;
    document.getElementById('date').value = M.iconic[k]; showCached(); recompute(); });
  document.getElementById('date').addEventListener('change', e => { if (e.target.value) { state.week0 = weekStartFor(e.target.value); recompute(); } });
  scen.addEventListener('change', e => { state.scen = e.target.value; showCached(); });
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
