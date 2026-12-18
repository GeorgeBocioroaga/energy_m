"""Build and execute the two notebooks.

* ``notebooks/DE_LU_Energy_Forecasting_and_Gemini_Trading_Copilot.ipynb`` reads the pipeline outputs
  through ``src/`` and walks through the 14 figures.
* ``notebooks/Standalone_Submission_Notebook.ipynb`` needs no other project file: it carries the
  project's modules inline and reruns the full pipeline, from the Kaggle download to the Gemini memos.

Numbers in the Markdown cells are read from ``reports/metrics_summary.json``.
"""
from __future__ import annotations

import ast
import json
import pprint
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import GEMINI_CACHE_PATH, METRICS_PATH, NOTEBOOKS_DIR  # noqa: E402
from src.plotting import FIG_FILES  # noqa: E402
from src.preprocessing import STRICT_CUTOFF_ONLY_COLS  # noqa: E402

MODULAR = NOTEBOOKS_DIR / "DE_LU_Energy_Forecasting_and_Gemini_Trading_Copilot.ipynb"
STANDALONE = NOTEBOOKS_DIR / "Standalone_Submission_Notebook.ipynb"


def eur(x: float) -> str:
    return f"€{x / 1e6:,.2f}m" if abs(x) >= 1e6 else f"€{x:,.0f}"


def pval(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.2f}"


def fig_cell(n: int) -> nbformat.NotebookNode:
    return new_code_cell(f'show_fig({n})')


# ============================================================================ modular notebook
def build_modular(m: dict) -> nbformat.NotebookNode:
    k, d, p, fin, g = m["headline_kpis"], m["demand"], m["price"], m["financials"], m["gemini"]
    st = {s["series"]: s for s in m["econometrics"]["stationarity"]}
    p1, p2 = fin["pillar1_spot_arbitrage"], fin["pillar2_quantile_hedge"]
    w10 = p1["wear_sensitivity"]["10"]
    comp, single = fin["ml_alpha_components"], fin["ml_alpha_single_reference"]
    seen = ", ".join(f"{r['train_hours_from_test_year']:,}" for r in m["holdout_refits"])
    n_checks = max(d["checks_total"] for d in g["days"].values())
    md = new_markdown_cell
    cells = []
    cells.append(md(
        f"# {m['project']['title']}\n\n**{m['project']['author']}**  \n"
        f"Data: Kaggle `{m['project']['dataset']}` · decision cutoff **D-1 10:00 Europe/Berlin** · out-of-time holdout **2025 (8,760 h)**\n\n"
        "## Summary\n\n"
        "| Engine | 2025 result | Benchmark |\n|---|---|---|\n"
        f"| Demand | MAE **{k['demand_mae_mw']:,.0f} MW**, P10-P90 coverage **{k['demand_picp80_pct']:.1f}%** | ENTSO-E {k['entsoe_mae_mw']:,.0f} MW (−{k['demand_improvement_vs_entsoe_pct']:.1f}%, Diebold-Mariano {pval(k['demand_dm_pvalue'])}) |\n"
        f"| Price | MAE **€{k['price_mae_eur']:.2f}/MWh**, ROC-AUC **{k['neg_price_roc_auc']:.3f}** on hours ≤ €0 | last week's price €{k['naive_price_mae_eur']:.2f}/MWh (−{k['price_improvement_vs_naive_pct']:.1f}%) |\n"
        f"| Battery arbitrage | **{eur(k['pillar1_annual_eur'])}** gross, {eur(w10['net_gain_eur'])} after €10/MWh wear | same MILP on D-7 prices: {eur(k['pillar1_naive_dispatch_eur'])} |\n"
        f"| Quantile hedge | **{eur(k['pillar2_annual_eur'])}** lower imbalance cost | P50 bid of the same load forecast |\n"
        f"| Gemini 4 copilot | {len(g['days'])} reference days, all guardrails passed: **{'yes' if g['all_guardrails_passed'] else 'no'}** | rule-based memo |\n\n"
        f"Total 2025 value is {eur(k['combined_annual_eur'])} gross. The forecasting alpha of {eur(fin['ml_alpha_vs_naive_desk_eur'])} adds "
        f"two numbers with different reference points: {eur(comp['battery_uplift_vs_d7_price_plan_eur'])} on the battery against the same "
        f"MILP on D-7 prices, and {eur(comp['hedge_saving_vs_p50_bid_eur'])} on the hedge against a P50 bid. Against one D-7 desk for both "
        f"pillars the stack is worth {eur(single['gross_eur'])}.\n\n"
        f"No model or setting was tuned on 2025. The 2025 forecasts come from four quarterly refits; each refit also trains on "
        f"the 2025 hours delivered before its quarter ({seen} hours), with a 48-hour gap (47 h in UTC in April)."
    ))
    cells.append(new_code_cell(
        "import json, sys, warnings\nfrom pathlib import Path\nwarnings.filterwarnings('ignore')\n"
        "ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'config.py').exists()), None)\n"
        "if ROOT is None:\n"
        "    raise SystemExit('This notebook reads the project package in src/. Outside the repository, open '\n"
        "                     'Standalone_Submission_Notebook.ipynb instead.')\n"
        "sys.path.insert(0, str(ROOT))\n"
        "import numpy as np, pandas as pd\nfrom IPython.display import Image, Markdown, display\n"
        "from src.config import METRICS_PATH, PREDICTIONS_PATH, GEMINI_CACHE_PATH, FIGURES_DIR\n"
        "from src.plotting import FIG_FILES\n"
        "M = json.loads(METRICS_PATH.read_text(encoding='utf-8'))\n"
        "pred = pd.read_parquet(PREDICTIONS_PATH)\n"
        "pd.set_option('display.float_format', lambda v: f'{v:,.0f}' if float(v).is_integer() else f'{v:,.2f}')\n"
        "def show_fig(n):\n    display(Image(filename=str(FIGURES_DIR / FIG_FILES[n]), width=1000))\n"
        "print(f\"Pipeline results from {M['project']['generated_utc'][:10]}: {len(pred):,} hourly 2025 predictions.\")"
    ))
    cells.append(md(
        "## 1 · The problem and the architecture\n\n"
        "A German supplier with a 1,000 MW book (1.81% of DE-LU load) and a ±100 MW / 400 MWh flexible asset sends 24 hourly bids "
        "before the **12:00 CET EPEX SPOT gate closure**. The pipeline runs at 11:00 CET and sees realised data only up to "
        "**D-1 10:00 Europe/Berlin**, so every forecast covers 14 to 37 hours ahead (38 on the October clock change).\n\n"
        "```mermaid\nflowchart LR\n  RAW[Kaggle DE-LU 2019-2025<br/>causal cleaning<br/>cutoff D-1 10:00] --> E1[Demand<br/>ensemble + rolling CQR]\n"
        "  RAW --> E2[Price<br/>blend + CQR<br/>P(≤0) / P(>150)]\n  E1 --> E3[HiGHS MILP<br/>+ quantile hedge]\n  E2 --> E3\n"
        "  E1 --> E4[Gemini 4<br/>decision-1 + hydrogen<br/>+ EPEX guardrails]\n  E2 --> E4\n  E3 --> E4\n```"
    ))
    dd = m["data"]
    cells.append(md(
        "## 2 · Data hygiene and market-coupling causality\n\n"
        f"The raw Kaggle frame has **{dd['raw_rows']:,} rows × 76 columns**. One UTC row belongs to local 2026 and is dropped, which "
        f"leaves **{dd['clean_rows']:,} complete local hours**. NTC gaps after flow-based market coupling are flagged rather than "
        f"dropped, the {dd['D5_load_forecast_nulls']} missing TSO forecasts are filled from the same hour a week earlier, and the "
        f"nuclear phase-out ({dd['D6_nuclear_phaseout']['phaseout_utc'][:10]}) enters as a structural-break indicator."
    ))
    cells.append(new_code_cell(
        "reg = pd.DataFrame(M['data']['annual_regimes']).T\n"
        "reg = reg[['hours', 'mean_price', 'min_price', 'max_price', 'negative_hours', 'non_positive_hours', 'spike_hours_gt_200', 'mean_gas_usd']]\n"
        "counts = ['hours', 'negative_hours', 'non_positive_hours', 'spike_hours_gt_200']\n"
        "reg[counts] = reg[counts].astype(int)\n"
        "reg.columns = ['Hours', 'Mean price (EUR/MWh)', 'Min', 'Max', 'Hours < 0', 'Hours ≤ 0', 'Hours > 200', 'Gas (USD)']\n"
        "reg.style.format({c: '{:,.0f}' for c in ['Hours', 'Hours < 0', 'Hours ≤ 0', 'Hours > 200']} | "
        "{c: '{:,.2f}' for c in ['Mean price (EUR/MWh)', 'Min', 'Max', 'Gas (USD)']})"
    ))
    cells.append(new_code_cell(
        "from src.preprocessing import STRICT_CUTOFF_ONLY_COLS, EX_ANTE_DA_FORECAST_COLS, WEATHER_COLS, TARGET_COLS\n"
        "pd.DataFrame({'Availability at the cutoff': ['Targets', 'Day-ahead forecasts (known for hour t)', 'Weather (known for hour t)',\n"
        "                                             'Realised or coupled series (only up to D-1 10:00)'],\n"
        "              'Columns': [len(TARGET_COLS), len(EX_ANTE_DA_FORECAST_COLS), len(WEATHER_COLS), len(STRICT_CUTOFF_ONLY_COLS)]}).set_index('Availability at the cutoff')"
    ))
    cells.append(md(
        f"`tests/test_no_leakage.py` overwrites every value of the {len(STRICT_CUTOFF_ONLY_COLS)} cutoff-only columns and both targets after D-1 10:00 with "
        "999,999 for five random days, rebuilds the features and requires them to be bit-for-bit identical. A negative control "
        "confirms the test would catch a same-hour price feature."
    ))
    reg25, reg22 = dd["annual_regimes"]["2025"], dd["annual_regimes"]["2022"]
    cells.append(md(
        "## 3 · Exploratory analysis\n\n### 3.1 Seven years, several markets\n\n"
        f"2022 averaged €{reg22['mean_price']:.2f}/MWh with {reg22['spike_hours_gt_200']:,} hours above €200. 2025 averaged "
        f"€{reg25['mean_price']:.2f}/MWh but had {reg25['negative_hours']} negative and {reg25['non_positive_hours']} non-positive hours, "
        f"from €{reg25['min_price']:.2f} to €{reg25['max_price']:,.2f}/MWh. Both tails now come back every year, so a procurement "
        "model has to price them rather than treat them as outliers."
    ))
    cells.append(fig_cell(1))
    e = m["econometrics"]
    cells.append(md(
        "### 3.2 Merit order and solar cannibalisation\n\n"
        f"Residual load (load minus wind and solar forecasts) explains most of the price: Spearman ρ = "
        f"{e['spearman_resload_price_2023_2025']:.3f} on 2023-2025 hours, with a convex S-shape that a linear model misses. "
        "Non-positive prices cluster between 10:00 and 16:00 from April to September, which is where the battery charges and "
        "the book leans its volumes down."
    ))
    cells.append(fig_cell(2))
    cells.append(fig_cell(3))
    cells.append(md(
        "### 3.3 Demand and the TSO forecast\n\n"
        f"The official ENTSO-E forecast misses by {k['entsoe_mae_mw']:,.0f} MW on average in 2025, and its bias moves with the hour "
        "of day and with the year (Fig. 4b). Bridge days sit below the temperature U-curve. Modelling the TSO error, with bias "
        "statistics known at the cutoff, is the cheapest route to a better demand forecast."
    ))
    cells.append(fig_cell(4))
    raw_s, res_s = st["price_eur_mwh (raw)"], st["price_residual (7d anchor)"]
    cells.append(md(
        "## 4 · Econometrics and feature selection\n\n"
        f"The two unit-root tests disagree on the raw price: ADF rejects a unit root (statistic {raw_s['adf_stat']:.1f}), but KPSS "
        f"rejects stationarity (statistic {raw_s['kpss_stat']:.2f}, p = {raw_s['kpss_pvalue']:.2f}), which is what a level shifting between "
        f"regimes looks like. The gap to the causal 7-day anchor passes both (ADF statistic {res_s['adf_stat']:.1f}, KPSS p = "
        f"{res_s['kpss_pvalue']:.2f}), so linear and neural members learn that residual while tree members may also work in level space."
    ))
    cells.append(new_code_cell(
        "stat = pd.DataFrame(M['econometrics']['stationarity'])\n"
        "stat['series'] = stat['series'].map({'price_eur_mwh (raw)': 'Day-ahead price', 'price_residual (7d anchor)': 'Price minus 7-day anchor',\n"
        "                                     'load_actual_mw (raw)': 'Actual load', 'tso_residual (load - TSO forecast)': 'Load minus TSO forecast'})\n"
        "stat['adf_pvalue'] = stat['adf_pvalue'].map(lambda p: '< 0.0001' if p < 1e-4 else f'{p:.4f}')\n"
        "stat[['series', 'n_obs', 'adf_stat', 'adf_pvalue', 'kpss_stat', 'kpss_pvalue']].set_index('series')"))
    cells.append(fig_cell(5))
    fs = m["feature_selection"]
    cells.append(md(
        "Features go through three filters: Spearman clustering of the nine coupled borders, an out-of-fold permutation test "
        f"against Gaussian noise probes (demand keeps {fs['load']['n_selected_shadow']} of {fs['load']['n_candidates']}, price "
        f"{fs['price']['n_selected_shadow']} of {fs['price']['n_candidates']}), and an ablation curve that sets the final size "
        f"(demand {fs['load']['final_k']}, price {fs['price']['final_k']})."))
    cells.append(fig_cell(6))
    cells.append(md(
        "## 5 · Demand forecasting\n\n"
        f"The ensemble scores {k['demand_mae_mw']:,.1f} MW against {k['entsoe_mae_mw']:,.1f} MW for ENTSO-E, a "
        f"{k['demand_improvement_vs_entsoe_pct']:.1f}% reduction (HAC Diebold-Mariano DM = {d['diebold_mariano']['M4_vs_ENTSOE']['dm_stat']:.1f}, "
        f"{pval(k['demand_dm_pvalue'])}). Raw quantiles cover only {100 * d['intervals_2025_uncalibrated']['picp_80']:.1f}% of hours "
        f"inside P10-P90; the rolling 60-day conformal step brings that to {k['demand_picp80_pct']:.1f}% without a single crossing. "
        f"Replacing perfect weather with realistic forecast noise changes MAE by {d['nwp_stress_test']['degradation_pct']:+.2f}%."
    ))
    cells.append(new_code_cell(
        "lad = pd.DataFrame({k: {'2025 MAE (MW)': v['mae'], '2025 RMSE (MW)': v['rmse'], '2025 MAPE (%)': v['mape_pct'],\n"
        "                        'CV 2023-24 MAE (MW)': M['demand']['cv_2023_2024'][k]['mae']}\n"
        "                    for k, v in M['demand']['holdout_2025'].items()}).T.sort_values('2025 MAE (MW)')\nlad.round(2)"))
    cells.append(fig_cell(7))
    dmu = p["diebold_mariano"]["M5_vs_Unanchored"]
    cells.append(md(
        "## 6 · Price forecasting and extreme regimes\n\n"
        f"The blend reaches €{k['price_mae_eur']:.2f}/MWh against €{k['naive_price_mae_eur']:.2f} for last week's price and "
        f"€{k['unanchored_price_mae_eur']:.2f} for the best single model, a level-space LightGBM (Diebold-Mariano vs that model {pval(dmu['p_value'])}). "
        f"Its P10-P90 band covers {k['price_picp80_pct']:.1f}% of hours. The classifiers separate hours at or below zero with "
        f"ROC-AUC {k['neg_price_roc_auc']:.3f} (PR-AUC {p['classifiers']['negative']['pr_auc']:.3f}) and hours above €150 with "
        f"ROC-AUC {k['spike_roc_auc']:.3f}; those probabilities feed both the hedge and the Gemini risk gate."
    ))
    cells.append(md(
        f"**On anchoring.** {p['anchoring_finding']['note']} Blend weights, fixed out of fold: "
        + ", ".join(f"{a.replace('_', ' ')} {b:.2f}" for a, b in p["ensemble_weights"].items()) + "."))
    cells.append(new_code_cell(
        "lad = pd.DataFrame({k: {'2025 MAE (EUR/MWh)': v['mae'], '2025 RMSE (EUR/MWh)': v['rmse'], 'CV 2023-24 MAE (EUR/MWh)': M['price']['cv_2023_2024'][k]['mae']}\n"
        "                    for k, v in M['price']['holdout_2025'].items()}).T.sort_values('2025 MAE (EUR/MWh)')\ndisplay(lad.round(2))\n"
        "clf = pd.DataFrame(M['price']['classifiers']).T[['roc_auc', 'pr_auc', 'brier', 'brier_climatology', 'f1_at_threshold', 'positives_2025']]\n"
        "clf['positives_2025'] = clf['positives_2025'].astype(int)\n"
        "clf.rename(index={'negative': 'Price ≤ 0', 'spike': 'Price > 150'}).style.format(precision=3).format({'positives_2025': '{:,.0f}'})"))
    cells.append(fig_cell(8))
    cells.append(fig_cell(9))
    cells.append(md(
        "## 7 · Battery dispatch and quantile hedging\n\n"
        f"Settled on real 2025 prices, the MILP earns {eur(p1['annual_gain_eur'])} (95% circular block-bootstrap CI "
        f"{eur(p1['bootstrap_ci95'][0])} to {eur(p1['bootstrap_ci95'][1])}), {p1['oracle_capture_ratio_pct']:.1f}% of the perfect-foresight "
        f"oracle. Run on last week's prices instead, the same optimiser earns {eur(p1['naive_dispatch_gain_eur'])} "
        f"({p1['naive_oracle_capture_pct']:.1f}% of the oracle), so the forecast adds {eur(p1['ml_uplift_vs_naive_eur'])}. "
        f"Wear matters: at €10/MWh per leg the net figure is {eur(w10['net_gain_eur'])} and cycling drops to {w10['equivalent_full_cycles']:.0f} full cycles.\n\n"
        f"Bidding the newsvendor quantile instead of P50 saves {eur(p2['annual_saving_eur'])} of imbalance cost under the parametric "
        f"penalty model ({p2['saving_pct_of_penalty']:.1f}% of the P50 cost; CI {eur(p2['bootstrap_ci95'][0])} to {eur(p2['bootstrap_ci95'][1])}). "
        f"One τ fixed in advance from 2024 prices (τ = {p2['static_tau']:.3f}) captures {eur(p2['static_tau_saving_eur'])}; switching τ by "
        f"regime adds {eur(p2['dynamic_regime_uplift_eur'])}. At higher wear the optimiser re-plans, so the gross and net figures are "
        "different schedules."
    ))
    cells.append(new_code_cell(
        "from src.decision_engine import solve_daily_dispatch\n"
        "day = pred.loc[pred['y_price'].idxmin(), 'delivery_date']\nd = pred[pred['delivery_date'] == day]\n"
        "sol = solve_daily_dispatch(d['price_dispatch_signal'].to_numpy())\n"
        "print(f\"{pd.Timestamp(day):%d %b %Y}: state of charge between {sol['soc'].min():.0f} and {sol['soc'].max():.0f} MWh, \"\n"
        "      f\"back to {sol['soc'][-1]:.0f} MWh at midnight; settled value EUR {float(((sol['discharge'] - sol['charge']) * d['y_price'].to_numpy()).sum()):,.0f}\")\n"
        "ws = M['financials']['pillar1_spot_arbitrage']['wear_sensitivity']\n"
        "display(pd.DataFrame({f'EUR {k}/MWh per leg': {'Net arbitrage (EUR m)': v['net_gain_eur'] / 1e6, 'Uplift vs D-7 plan, net (EUR m)': v['ml_uplift_net_eur'] / 1e6,\n"
        "                                                'Full cycles': round(v['equivalent_full_cycles']), 'Active days': v['active_days']}\n"
        "                      for k, v in ws.items()}).round(2))\n"
        "sm = M['financials']['sensitivity_matrix']\n"
        "pd.DataFrame([[sm['annual_saving_eur'][f'pi{pb}_x{a}'] / 1e6 for a in sm['asymmetry']] for pb in sm['pi_base']],\n"
        "             index=[f'penalty {pb} EUR/MWh' for pb in sm['pi_base']], columns=[f'asymmetry x{a}' for a in sm['asymmetry']]).round(2)"))
    cells.append(fig_cell(10))
    cells.append(fig_cell(11))
    wf = m["explainability"]["waterfalls"]
    top5 = [__import__("src.labels", fromlist=["label"]).label(c) for c in list(m["explainability"]["price_top15_mean_abs_shap"])[:5]]
    cells.append(md(
        "## 8 · Explainability\n\n"
        f"TreeSHAP is weighted by the blend, so it explains the flagship forecast itself. The largest drivers are {', '.join(top5[:-1])} "
        f"and {top5[-1]}. The residual-load dependence reproduces the merit-order S-curve, and the waterfalls break down the "
        f"€{wf['solar_cannibalization_min_price']['actual_price']:.2f} and €{wf['dunkelflaute_max_price']['actual_price']:,.2f}/MWh "
        "hours driver by driver, which is what a trader needs to challenge a bid."
    ))
    cells.append(fig_cell(12))
    cells.append(fig_cell(13))
    cells.append(md(
        "## 9 · Robustness\n\n"
        f"With autocorrelated forecast noise on the weather inputs (σ 1.2 °C on temperature, 2 km/h on wind at 100 m, 12% on irradiance) "
        f"MAE moves by {d['nwp_stress_test']['degradation_pct']:+.2f}% for demand and {p['nwp_stress_test']['degradation_pct']:+.2f}% for price, "
        "so production performance with ECMWF inputs should stay close to the backtest."
    ))
    cells.append(fig_cell(14))
    cells.append(md(
        "## 10 · Gemini 4 trading copilot\n\n"
        f"`{g['models']['decision']}` (v1beta Decisions API) sets the risk gate and `{g['models']['reasoning']}` (v1 Interactions API, "
        "JSON-schema output) writes the order memo; when it is busy (429, 503 or a timeout) `gemini-3.5-flash-lite` takes over. "
        f"The four memos below were written by {', '.join(f'`{u}`' for u in g['models'].get('reasoning_used', [])) or 'the rule-based fallback'}. {n_checks} deterministic checks then test EPEX limits (−500 to 4,000 €/MWh), "
        "the ±100 MW power rating, the hourly battery plan (state of charge between empty and 400 MWh, back to its start level "
        "at midnight), τ between 0.10 and 0.90, volumes inside the conformal band and the scarcity cap rule. The flex column is "
        "the block average of the hourly plan, for reading only; it must match the plan within 1 MW, and the battery executes the "
        "hourly plan. A last check traces every figure in the memo prose to the packet, the risk gate or the orders. It proves "
        "that a figure exists in the inputs, not that the sentence uses it with the right meaning."))
    cells.append(new_code_cell(
        "from src.gemini_advisor import REGIME_NAMES\n"
        "cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding='utf-8'))\n"
        "rows = []\nfor name, b in cache['briefings'].items():\n"
        "    checks = b['guardrail_audit']['checks']\n"
        "    rows.append({'Scenario': name.replace('_', ' ').capitalize(), 'Date': b['packet']['delivery_date'],\n"
        "                 'Desk regime': REGIME_NAMES.get(b['risk_gate']['desk_execution_regime'], b['risk_gate']['desk_execution_regime']),\n"
        "                 'P(load shift)': round(b['risk_gate']['trigger_industrial_load_shift'], 2), 'Tail risk (0-3)': round(b['risk_gate']['tail_risk_severity'], 2),\n"
        "                 'Guardrails': f\"{sum(c['passed'] for c in checks)}/{len(checks)} passed\"})\npd.DataFrame(rows).set_index('Scenario')"))
    cells.append(new_code_cell(
        "b = cache['briefings']['winter_dunkelflaute_peak']\ndisplay(Markdown(f\"**{b['memo']['headline']}**\\n\\n{b['memo']['executive_summary']}\"))\n"
        "orders = pd.DataFrame(b['memo']['block_orders'])[['block', 'action', 'volume_mw', 'recommended_quantile_tau', 'limit_price_cap_eur_mwh', 'flex_dispatch_mw']]\n"
        "orders['action'] = orders['action'].str.replace('_', ' ').str.capitalize()\n"
        "orders.columns = ['Block', 'Action', 'Volume (MW)', 'Quantile tau', 'Limit price (EUR/MWh)', 'Avg flex (MW)']\norders.set_index('Block')"))
    cells.append(new_code_cell(
        "# Re-run the chain for one day. With GEMINI_API_KEY in the local .env this calls Gemini; otherwise the rule-based memo\n"
        "# goes through the same guardrails. The key itself is never displayed.\n"
        "from src.gemini_advisor import DayTradingContextPacket, generate_briefing, load_api_key\n"
        "packet = DayTradingContextPacket.model_validate(cache['briefings']['solar_negative_cliff']['packet'])\n"
        "live = generate_briefing(packet, load_api_key())\n"
        "source = live['reasoning_model_used'] if live['mode'] == 'live_gemini' else 'rule-based memo'\n"
        "print(f\"{source} | guardrails passed: {live['guardrail_audit']['passed']} | desk regime: \"\n"
        "      f\"{REGIME_NAMES.get(live['risk_gate']['desk_execution_regime'], live['risk_gate']['desk_execution_regime'])}\")\n"
        "print(live['memo']['headline'])"))
    cells.append(md(
        "## 11 · Production on GCP\n\n```mermaid\nflowchart LR\n  A[ENTSO-E / EPEX / ECMWF feeds] --> B[(BigQuery feature store)]\n"
        "  B --> C[Cloud Run job 10:45 CET<br/>forecasts + MILP]\n  C --> D[Gemini API<br/>decision-1 + hydrogen]\n  D --> E[Guardrails + decision log]\n"
        "  E --> F[Trader dashboard 11:05 CET]\n  C --> G[Drift and coverage monitor]\n  G -->|alert| C\n```\n\n"
        "This is a proposed design, not a running service. Cloud Scheduler would start the job at 10:45 CET, and bids would reach "
        "the desk at 11:05 CET, 55 minutes before gate closure."))
    cells.append(md(
        "## 12 · Conclusions and next 90 days\n\n"
        f"1. **Demand:** −{k['demand_improvement_vs_entsoe_pct']:.1f}% MAE against the official ENTSO-E forecast, with {k['demand_picp80_pct']:.1f}% P10-P90 coverage.\n"
        f"2. **Price:** €{k['price_mae_eur']:.2f}/MWh MAE and ROC-AUC {k['neg_price_roc_auc']:.3f} on hours at or below zero, in a year with {k['nonpositive_hours_2025']} such hours.\n"
        f"3. **Value:** {eur(k['combined_annual_eur'])} gross in 2025 ({eur(k['combined_net_wear_low_eur'])} to {eur(k['combined_net_wear_high_eur'])} "
        f"net of wear). The models add {eur(comp['battery_uplift_vs_d7_price_plan_eur'])} on the battery against a D-7 price plan and "
        f"{eur(comp['hedge_saving_vs_p50_bid_eur'])} on the hedge against a P50 bid.\n\n"
        "Next: intraday re-optimisation on SIDC, multi-step EPEX bid curves, and ECMWF ensemble weather as model input."))
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


# ============================================================================ standalone notebook
# The standalone notebook is assembled from the project's own modules, so it reproduces the pipeline
# exactly; only imports between modules and file-writing helpers are dropped.
SRC_DIR = PROJECT_ROOT / "src"
CONFIG_PATH_NAMES = {
    "PROJECT_ROOT", "DATA_DIR", "RAW_DIR", "PROCESSED_DIR", "REPORTS_DIR", "FIGURES_DIR", "DELIVERABLES_DIR",
    "NOTEBOOKS_DIR", "FEATURE_STORE_PATH", "CLEAN_DATA_PATH", "FORENSIC_REPORT_PATH", "METRICS_PATH",
    "PREDICTIONS_PATH", "GEMINI_CACHE_PATH", "ensure_dirs",
}


def module_source(name: str, drop: set[str] = frozenset(), renames: dict[str, str] | None = None) -> str:
    """Source of ``src/<name>.py`` without its docstring, intra-project imports and the listed definitions."""
    text = (SRC_DIR / f"{name}.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines()
    cut: set[int] = set()
    for i, node in enumerate(tree.body):
        kill = False
        if i == 0 and isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
            kill = True
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in ("src", "__future__"):
            kill = True
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in drop:
            kill = True
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in drop for t in node.targets):
            kill = True
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "matplotlib.use":
            kill = True
        elif isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            kill = True
        if kill:
            start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno) - 1
            cut.update(range(start, node.end_lineno))
    keep = [re.sub(r"\s+# noqa.*$", "", ln) for i, ln in enumerate(lines) if i not in cut]
    code = re.sub(r"\n{4,}", "\n\n\n", "\n".join(keep)).strip() + "\n"
    for a, b in (renames or {}).items():
        code = re.sub(rf"\b{a}\b", b, code)
    assert not re.search(r"\bfrom src\b|\bimport src\b", code), f"{name}: project import left in the inlined source"
    return code


def pylit(obj) -> str:
    return pprint.pformat(obj, width=118, sort_dicts=False)


SA_SETUP = r'''import importlib.util, subprocess, sys

def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False

REQUIRED = {"numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "scipy": "scipy", "statsmodels": "statsmodels",
            "sklearn": "scikit-learn", "lightgbm": "lightgbm", "catboost": "catboost", "torch": "torch", "shap": "shap",
            "holidays": "holidays", "pydantic": "pydantic", "dotenv": "python-dotenv", "matplotlib": "matplotlib",
            "requests": "requests", "google.genai": "google-genai>=3.5.0"}
missing = [pip for module, pip in REQUIRED.items() if not _installed(module)]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import io, itertools, json, logging, os, pickle, random, shutil, time, warnings, zipfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import holidays
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from pydantic import BaseModel, Field, ValidationError
from scipy import stats
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)


def _num(v):
    if pd.isna(v):
        return ""
    if float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.3f}" if abs(v) < 1 else f"{v:,.2f}"


def pval(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


pd.set_option("display.float_format", _num)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 120)
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__)'''


def sa_config(tuned: dict, sel: dict) -> str:
    cfg = module_source("config", drop=CONFIG_PATH_NAMES)
    tuned_clean = {eng: {"params": tuned[eng]["params"], "cv_mae": round(tuned[eng]["cv_mae"], 3)} for eng in ("load", "price")}
    return (
        cfg
        + "\n\n# Data location: a copy next to this notebook, the repository layout, or a fresh Kaggle download.\n"
        "WORK_DIR = Path.cwd()\n"
        "RAW_DIR = next((d for d in (WORK_DIR, WORK_DIR / 'data' / 'raw', WORK_DIR.parent / 'data' / 'raw')\n"
        "                if any((d / f'dataset_de_lu.{ext}').exists() for ext in ('parquet', 'csv'))), WORK_DIR / 'data')\n\n"
        "# Hyper-parameters found by Optuna on the 2023-2024 walk-forward folds (never on 2025).\n"
        f"TUNED_PARAMS = {pylit(tuned_clean)}\n\n"
        "# Feature sets kept by the three-stage selection (Spearman clustering, shadow-noise filter, ablation).\n"
        f"SELECTED_FEATURES = {pylit({'load': sel['load']['final_features'], 'price': sel['price']['final_features']})}\n"
        "print(f\"Data folder: {RAW_DIR.name} | demand features: {len(SELECTED_FEATURES['load'])} | \"\n"
        "      f\"price features: {len(SELECTED_FEATURES['price'])}\")"
    )


SA_LOAD_RUN = r'''

raw = load_raw_dataset(RAW_DIR)
print(f"Raw frame: {len(raw):,} hourly rows x {raw.shape[1]} columns, "
      f"{raw['timestamp_utc'].min():%Y-%m-%d %H:%M} to {raw['timestamp_utc'].max():%Y-%m-%d %H:%M} UTC")'''

SA_CLEAN_RUN = r'''

clean, report = sanitize(raw)
ntc_gap = max(report["D3_ntc_null_pct"].values())
anomalies = pd.DataFrame([
    ("D1", "Realised and market-coupled series are only known up to the morning of D-1",
     f"{len(STRICT_CUTOFF_ONLY_COLS)} columns read only at D-1 10:00"),
    ("D2", "One UTC row belongs to local 2026", f"{report['D2_boundary_rows_dropped']} row dropped"),
    ("D3", "NTC gaps after flow-based market coupling", f"flagged, never dropped (up to {ntc_gap:.1f}% missing)"),
    ("D4", "Gas and carbon prices missing on non-trading days",
     f"{sum(report['D4_commodity_nulls_before'].values()):,} values forward-filled"),
    ("D5", "Missing TSO load forecasts", f"{report['D5_load_forecast_nulls']} hours filled from D-7, flag kept"),
    ("D6", "Nuclear phase-out on 15 April 2023", "structural-break indicator"),
], columns=["#", "Issue in the raw data", "How it is handled"]).set_index("#")
print(f"Clean frame: {report['clean_rows']:,} complete local hours, 2019-2025")
anomalies'''

SA_FEATURES_RUN = r'''

F = build_features(clean)
print(f"Feature store: {len(F):,} rows, {len(feature_columns(F))} candidate features")'''

SA_LEAK = r'''# Corrupt everything observed after the cutoff of five random delivery days and rebuild the features from scratch.
rng = np.random.default_rng(SEED)
test_days = sorted(rng.choice(pd.date_range("2024-01-20", "2025-12-31", freq="D"), size=5, replace=False))
cols = feature_columns(F)
ts_local = pd.to_datetime(raw["timestamp_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
rows = []
for day in map(pd.Timestamp, test_days):
    corrupted = raw.copy()
    corrupted.loc[(ts_local > cutoff_timestamp_local(day)).to_numpy(), STRICT_CUTOFF_ONLY_COLS + TARGET_COLS] = 999999.0
    F_bad = build_features(sanitize(corrupted)[0])
    a = F.loc[F["delivery_date"] == day, cols].to_numpy(dtype=float)
    b = F_bad.loc[F_bad["delivery_date"] == day, cols].to_numpy(dtype=float)
    np.testing.assert_allclose(a, b, rtol=0, atol=0, equal_nan=True)
    assert (F_bad.loc[F_bad["delivery_date"] == day, "y_price"] == 999999.0).all()   # the corruption is real
    rows.append({"Delivery day": day.date(), "Hours": len(a), "Features": len(cols), "Identical": bool(np.array_equal(a, b, equal_nan=True))})
pd.DataFrame(rows).set_index("Delivery day")'''

SA_ECON_RUN = r'''

hist = (F["delivery_date"] >= "2019-01-15") & (F["delivery_date"] <= "2024-12-31")
price_resid = (F["y_price"] - F["price_anchor_7d_cutoff"])[hist]
stationarity = [
    stationarity_tests(F.loc[hist, "y_price"], "price_eur_mwh (raw)"),
    stationarity_tests(price_resid, "price_residual (7d anchor)"),
    stationarity_tests(F.loc[hist, "y_load"], "load_actual_mw (raw)"),
    stationarity_tests((F["y_load"] - F["load_forecast_mw"])[hist], "tso_residual (load - TSO forecast)"),
]
recent = F["delivery_date"] >= "2023-01-01"
econ = {
    "stationarity": stationarity,
    "ljung_box_price_residual": ljung_box(price_resid),
    "spearman_resload_price_2023_2025": float(F.loc[recent, ["residual_load_forecast_mw", "y_price"]].corr(method="spearman").iloc[0, 1]),
    "pearson_resload_price_2023_2025": float(F.loc[recent, ["residual_load_forecast_mw", "y_price"]].corr().iloc[0, 1]),
}
daily_price = F.groupby("delivery_date")["y_price"].mean()
M = {"data": {k: report[k] for k in ("raw_rows", "clean_rows", "D2_boundary_rows_dropped", "D3_ntc_nulls", "D3_ntc_null_pct",
                                     "D4_commodity_nulls_before", "D5_load_forecast_nulls", "D6_nuclear_phaseout",
                                     "annual_regimes", "national_mean_load_mw", "national_mean_load_all_years_mw")},
     "econometrics": econ}
ctx = {"metrics": M, "stl": stl_decomposition(daily_price.loc["2019-01-01":"2025-12-31"]),
       "acf_raw": acf_pacf(F.loc[hist, "y_price"], nlags=168), "acf_res": acf_pacf(price_resid, nlags=168),
       "clean_subset": clean, "F_plot": F}
names = {"price_eur_mwh (raw)": "Day-ahead price", "price_residual (7d anchor)": "Price minus 7-day anchor",
         "load_actual_mw (raw)": "Actual load", "tso_residual (load - TSO forecast)": "Load minus TSO forecast"}
tab = pd.DataFrame(stationarity)
tab = pd.DataFrame({"Series": tab["series"].map(names), "Observations": tab["n_obs"], "ADF statistic": tab["adf_stat"],
                    "ADF p-value": tab["adf_pvalue"].map(pval), "KPSS statistic": tab["kpss_stat"],
                    "KPSS p-value": tab["kpss_pvalue"].map(lambda p: f"{p:.2f}")}).set_index("Series")
print(f"Residual load vs price, 2023-2025: Pearson r = {econ['pearson_resload_price_2023_2025']:.3f}, "
      f"Spearman rho = {econ['spearman_resload_price_2023_2025']:.3f}")
tab'''

SA_PLOT_SAVE = r'''

def _save(fig, num: int, suptitle: str | None = None):
    """Render a finished figure inline at print resolution."""
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=13.5, fontweight="bold", color=P["navy"])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=144, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(data=buf.getvalue(), width=1100))


set_style()'''

SA_DEMAND_RUN = r'''set_global_seed()
dem = run_demand_engine(F, clean, SELECTED_FEATURES["load"], tuned=TUNED_PARAMS["load"])
dm = dem["metrics"]
M["demand"] = dm
ladder = pd.DataFrame({name: {"2025 MAE (MW)": v["mae"], "2025 RMSE (MW)": v["rmse"], "2025 MAPE (%)": v["mape_pct"],
                              "CV 2023-24 MAE (MW)": dm["cv_2023_2024"][name]["mae"]}
                       for name, v in dm["holdout_2025"].items()}).T.sort_values("2025 MAE (MW)")
print(f"Flagship vs ENTSO-E: -{dm['improvement_vs_entsoe_pct']:.1f}% MAE, HAC Diebold-Mariano p {pval(dm['diebold_mariano']['M4_vs_ENTSOE']['p_value'])}; "
      f"P10-P90 coverage {100 * dm['intervals_2025_uncalibrated']['picp_80']:.1f}% raw -> {100 * dm['intervals_2025_calibrated']['picp_80']:.1f}% after rolling CQR")
ladder.round(2)'''

SA_PRICE_RUN = r'''pri = run_price_engine(F, clean, SELECTED_FEATURES["price"], tuned=TUNED_PARAMS["price"])
pm = pri["metrics"]
M["price"] = pm
ladder = pd.DataFrame({name: {"2025 MAE (EUR/MWh)": v["mae"], "2025 RMSE (EUR/MWh)": v["rmse"],
                              "CV 2023-24 MAE (EUR/MWh)": pm["cv_2023_2024"][name]["mae"]}
                       for name, v in pm["holdout_2025"].items()}).T.sort_values("2025 MAE (EUR/MWh)")
weights = pd.Series(pm["ensemble_weights"], name="Blend weight").map(lambda w: f"{w:.2f}")
clf = pd.DataFrame({k: {"ROC-AUC": v["roc_auc"], "PR-AUC": v["pr_auc"], "Brier": v["brier"],
                        "Brier (climatology)": v["brier_climatology"], "Positive hours 2025": v["positives_2025"]}
                    for k, v in pm["classifiers"].items()}).T.rename(index={"negative": "Price <= 0", "spike": "Price > 150"})
display(ladder.round(2), weights.to_frame().T, clf.round(3))
print(pm["anchoring_finding"]["note"])'''

SA_MERGE_FIGS = r'''pred = dem["predictions"].merge(pri["predictions"].drop(columns=["delivery_date", "hour_local"]), on="ts_utc", how="inner")
pred = pred.sort_values("ts_utc").reset_index(drop=True)
assert len(pred) == 8760
ctx["pred"] = pred
for fig in (fig03, fig07, fig08, fig09):
    fig(ctx)'''

SA_DECISION_RUN = r'''pred, p1 = run_pillar1(pred, pri["validation"])
# the static benchmark tau is fixed from 2024 prices, before the test year
tau_2024 = ex_ante_static_tau(clean.loc[clean["ts_local"].dt.year == TEST_YEAR - 1, "price_eur_mwh"].to_numpy())
tau, p2 = run_pillar2(pred, report["national_mean_load_mw"], static_tau=tau_2024)
pred["hedge_tau"] = tau.values
pred["portfolio_load_mw"] = p2["summary"]["scale_alpha"] * pred["y_load"]
pred["bid_p50_mw"], pred["bid_dynamic_mw"] = p2["bid_p50"], p2["bid_dyn"]
s1, s2 = p1["summary"], p2["summary"]
fin = financial_summary(s1, s2, sensitivity_matrix(pred, report["national_mean_load_mw"]),
                        {"power_mw": ASSET.power_mw, "capacity_mwh": ASSET.capacity_mwh,
                         "roundtrip_eff": ASSET.roundtrip_eff, "wear_cost_eur_mwh": ASSET.wear_cost_eur_mwh})
M["financials"] = fin
ctx.update({"pred": pred, "boot_p1": s1["bootstrap_distribution_sample"], "boot_p2": s2["bootstrap_distribution_sample"],
            "p2_daily": p2["daily"],
            "daily_fin": pd.DataFrame({"pillar1_gain_eur": p1["daily"]["gain_eur"], "pillar1_oracle_eur": p1["daily"]["oracle_gain_eur"],
                                       "pillar1_naive_eur": p1["daily"]["naive_gain_eur"], "pillar2_saving_eur": p2["daily"]["saving"]})})
m = lambda x: f"EUR {x / 1e6:,.2f}m"
value = pd.DataFrame([
    ("Battery arbitrage, gross", m(s1["annual_gain_eur"]), f"{m(s1['bootstrap_ci95'][0])} to {m(s1['bootstrap_ci95'][1])}"),
    ("Same MILP on D-7 prices", m(s1["naive_dispatch_gain_eur"]), ""),
    ("Battery uplift vs the D-7 plan", m(s1["ml_uplift_vs_naive_eur"]),
     f"{m(s1['ml_uplift_bootstrap_ci95'][0])} to {m(s1['ml_uplift_bootstrap_ci95'][1])}"),
    ("Quantile hedge vs a P50 bid", m(s2["annual_saving_eur"]), f"{m(s2['bootstrap_ci95'][0])} to {m(s2['bootstrap_ci95'][1])}"),
    (f"  of which one tau fixed from 2024 ({s2['static_tau']:.3f})", m(s2["static_tau_saving_eur"]), ""),
    ("  of which regime switching", m(s2["dynamic_regime_uplift_eur"]), ""),
    ("Combined value, gross", m(fin["combined_annual_value_eur"]), ""),
    ("Forecasting alpha (battery vs D-7 + hedge vs P50)", m(fin["ml_alpha_vs_naive_desk_eur"]), ""),
    ("Same stack vs one D-7 desk, gross", m(fin["ml_alpha_single_reference"]["gross_eur"]), ""),
], columns=["2025 out-of-time result", "Value", "95% CI (circular block bootstrap)"]).set_index("2025 out-of-time result")
wear = pd.DataFrame({f"EUR {k}/MWh per leg": {"Net arbitrage": m(v["net_gain_eur"]), "Uplift vs D-7 plan (net)": m(v["ml_uplift_net_eur"]),
                                                "Full cycles": f"{v['equivalent_full_cycles']:.0f}", "Active days": v["active_days"]}
                     for k, v in s1["wear_sensitivity"].items()})
print(f"Dispatch signal chosen on Sep-Dec 2024: {s1['dispatch_signal']} | oracle capture {s1['oracle_capture_ratio_pct']:.1f}% "
      f"(naive {s1['naive_oracle_capture_pct']:.1f}%) | bootstrap mean within "
      f"{100 * abs(s1['bootstrap_mean'] - s1['annual_gain_eur']) / s1['annual_gain_eur']:.2f}% of the realised total")
display(value, wear)'''

SA_SHAP_RUN = r'''

anchor_all = F["price_anchor_7d_cutoff"].to_numpy(dtype=float)
ex_p = shap_ensemble(pri["runs"], dict(zip(pri["members"], pri["weights"])), F, pri["cols"], pri["segments"], anchor_all,
                     level_members={"direct", "cat_level"}, tree_members={"lgbm", "direct", "cat", "cat_level"})
order = np.argsort(ex_p["rows"])
rows_p, shap_p, base_p, nontree_p = ex_p["rows"][order], ex_p["phi"][order], ex_p["base"][order], ex_p["non_tree"][order]
recon = anchor_all[rows_p] + base_p + nontree_p + shap_p.sum(axis=1)
recon_err = float(np.max(np.abs(recon - pred["price_M5_Flagship_Anchored_Ensemble_CQR"].to_numpy())))
assert recon_err < 0.05
waterfalls = {}
for name, i in (("solar_cannibalization_min_price", int(pred["y_price"].idxmin())), ("dunkelflaute_max_price", int(pred["y_price"].idxmax()))):
    top = np.argsort(-np.abs(shap_p[i]))[:10]
    waterfalls[name] = {"ts_local": str(pred.loc[i, "ts_local"]), "actual_price": float(pred.loc[i, "y_price"]),
                        "anchor_7d": float(pred.loc[i, "price_anchor_7d_cutoff"]), "shap_base_value": float(base_p[i]),
                        "non_tree_members": float(nontree_p[i]), "ensemble_reconstruction": float(recon[i]),
                        "flagship_p50": float(pred.loc[i, "price_M5_Flagship_Anchored_Ensemble_CQR"]),
                        "top_contributions": {pri["cols"][j]: float(shap_p[i, j]) for j in top}}
imp = global_importance(shap_p, pri["cols"])
M["explainability"] = {"waterfalls": waterfalls, "price_tree_weight_share": ex_p["tree_weight_share"],
                       "price_top15_mean_abs_shap": imp.head(15).to_dict()}
ctx.update({"shap_price": shap_p, "price_cols": pri["cols"], "X_price_2025": F.iloc[rows_p][pri["cols"]].to_numpy(),
            "heat_price": error_heatmap(pred["delivery_date"], pred["hour_local"].to_numpy(), pred["y_price"].to_numpy(),
                                        pred["price_M5_Flagship_Anchored_Ensemble_CQR"].to_numpy()),
            "heat_load": error_heatmap(pred["delivery_date"], pred["hour_local"].to_numpy(), pred["y_load"].to_numpy(),
                                       pred["load_M4_Flagship_Ensemble_CQR"].to_numpy())})
print(f"Blend-weighted TreeSHAP rebuilds the flagship forecast to within {recon_err:.4f} EUR/MWh on all 8,760 hours "
      f"(tree members carry {100 * ex_p['tree_weight_share']:.0f}% of the blend weight).")
for fig in (fig12, fig13, fig14):
    fig(ctx)'''

SA_GEMINI_KEY = r'''

def load_api_key() -> str | None:
    """GEMINI_API_KEY from a local .env (this folder or a parent); the value is never displayed."""
    from dotenv import dotenv_values, find_dotenv

    path = find_dotenv(usecwd=True)
    key = (dotenv_values(path).get("GEMINI_API_KEY") or "").strip() if path else ""
    if not key or key == "your_gemini_api_key_here":
        return None
    os.environ["GEMINI_API_KEY"] = key
    return key'''

SA_GEMINI_RUN = r'''F25 = F[F["delivery_date"].dt.year == TEST_YEAR]
key = load_api_key()
briefings = {}
for scenario, day in select_iconic_days(pred, F25).items():
    sel = (pred["delivery_date"] == day).to_numpy()
    packet = build_context_packet(pred[sel], F25[F25["delivery_date"] == day], daily_top_drivers(shap_p, pri["cols"], sel, 5),
                                  scenario, p2["summary"]["scale_alpha"])
    for attempt in range(3):   # the hosted models shed load with 503s at busy times; give each day a few tries
        briefings[scenario] = generate_briefing(packet, key)
        if not key or briefings[scenario]["mode"] == "live_gemini":
            break
        time.sleep(20)
mode_names = {"live_gemini": "Live Gemini", "deterministic_template": "Rule-based desk memo",
              "deterministic_template_after_guardrail_rejection": "Rule-based (live draft rejected)"}
overview = pd.DataFrame([{"Scenario": s.replace("_", " ").capitalize(), "Date": b["packet"]["delivery_date"],
                          "Memo": mode_names.get(b["mode"], b["mode"]), "Written by": b.get("reasoning_model_used") or "desk rules",
                          "Desk regime": REGIME_NAMES.get(b["risk_gate"]["desk_execution_regime"], b["risk_gate"]["desk_execution_regime"]),
                          "Tail risk (0-3)": round(b["risk_gate"]["tail_risk_severity"], 2),
                          "Guardrails": f"{sum(c['passed'] for c in b['guardrail_audit']['checks'])}/{len(b['guardrail_audit']['checks'])} passed"}
                         for s, b in briefings.items()]).set_index("Scenario")
memo = briefings["winter_dunkelflaute_peak"]["memo"]
orders = pd.DataFrame(memo["block_orders"])[["block", "action", "volume_mw", "recommended_quantile_tau", "limit_price_cap_eur_mwh", "flex_dispatch_mw"]]
orders.columns = ["Block", "Action", "Volume (MW)", "Quantile tau", "Limit price (EUR/MWh)", "Avg flex (MW)"]  # block average; hourly MILP
orders["Action"] = orders["Action"].str.replace("_", " ").str.capitalize()
display(overview, Markdown(f"**{memo['headline']}**\n\n{memo['executive_summary']}"), orders.set_index("Block"))'''


def build_standalone(m: dict) -> nbformat.NotebookNode:
    k, fin = m["headline_kpis"], m["financials"]
    p1, p2 = fin["pillar1_spot_arbitrage"], fin["pillar2_quantile_hedge"]
    tuned = json.loads((PROJECT_ROOT / "reports" / "tuned_params.json").read_text(encoding="utf-8"))
    sel = json.loads((PROJECT_ROOT / "reports" / "feature_selection.json").read_text(encoding="utf-8"))
    w10 = p1["wear_sensitivity"]["10"]
    md, code = new_markdown_cell, new_code_cell
    cells = [
        md(f"# {m['project']['title']}\n\n**{m['project']['author']}**\n\n"
           "A German supplier buying for a 1,000 MW book has to send 24 hourly bids to EPEX SPOT before the 12:00 CET gate "
           "closure, knowing realised market data only up to 10:00 the day before. This notebook builds the whole decision chain "
           "on the public ENTSO-E / EPEX data (2019-2025) and judges it on 2025. No model or setting is tuned on 2025; the 2025 "
           "forecasts come from four quarterly refits that also train on the 2025 hours before each quarter.\n\n"
           "| | 2025 out-of-time result |\n|---|---|\n"
           f"| Demand forecast | MAE {k['demand_mae_mw']:,.0f} MW vs {k['entsoe_mae_mw']:,.0f} MW for the official ENTSO-E forecast (−{k['demand_improvement_vs_entsoe_pct']:.1f}%) |\n"
           f"| Price forecast | MAE €{k['price_mae_eur']:.2f}/MWh vs €{k['naive_price_mae_eur']:.2f}/MWh for last week's price; ROC-AUC {k['neg_price_roc_auc']:.3f} on hours at or below zero |\n"
           f"| Battery arbitrage (100 MW / 400 MWh) | {eur(k['pillar1_annual_eur'])} gross, {eur(w10['net_gain_eur'])} after €10/MWh wear per leg; {eur(k['pillar1_ml_uplift_eur'])} more than the same optimiser fed with D-7 prices |\n"
           f"| Quantile hedging | {eur(k['pillar2_annual_eur'])} lower imbalance cost than a P50 bid, {eur(k['pillar2_dynamic_uplift_eur'])} of it from regime switching |\n"
           f"| Forecasting alpha | {eur(fin['ml_alpha_vs_naive_desk_eur'])}: battery vs a D-7 price plan plus hedge vs a P50 bid (two reference points) |\n\n"
           "**Running it.** The notebook needs no other project file. It installs missing packages, looks for `dataset_de_lu.parquet` "
           "next to it (or in `data/raw/`) and otherwise downloads it from Kaggle. A full run takes about 15 minutes on a laptop CPU. "
           "With a `GEMINI_API_KEY` in a local `.env` the trading memos are written live by Gemini (`gemini-4-hydrogen`, or "
           "`gemini-3.5-flash-lite` when it is busy); without one, the same guardrails check a rule-based memo."),
        code(SA_SETUP),
        md("Model settings are fixed up front: the hyper-parameters and feature lists below were chosen on the 2023-2024 "
           "walk-forward folds, so nothing in this notebook is tuned on 2025."),
        code(sa_config(tuned, sel)),
        md("## 1 · Data\n\nThe Kaggle dataset `williamdennis/de-lu-electricity-market` holds 76 hourly columns for the DE-LU bidding "
           "zone: load and its TSO forecast, wind and solar forecasts, generation by fuel, neighbour prices, cross-border flows, "
           "NTCs, gas and carbon prices, and ERA5 weather."),
        code(module_source("data_loader") + SA_LOAD_RUN),
        md("## 2 · Cleaning without peeking\n\nSix things in the raw data need care. The important one is D1: at 10:00 on D-1 the "
           "desk knows realised generation, flows and neighbour prices only up to that hour, and the coupled neighbour prices of "
           "day D do not exist yet. Every such column is therefore read through one function that returns the value observed at "
           "or before the cutoff."),
        code(module_source("preprocessing", drop={"build_clean_dataset"}) + SA_CLEAN_RUN),
        md("## 3 · Features\n\nThe features follow the physics of the merit order: residual load (load minus wind and solar), the gas "
           "short-run marginal cost, renewable ramps, thermal comfort, holidays and bridge days. Anything realised comes from the "
           "D-1 10:00 snapshot or from lags of 48 hours and more."),
        code(module_source("labels") + "\n\n" + module_source("features", drop={
            "spearman_border_clustering", "shadow_noise_filter", "ablation_curve", "save_selection",
            "run_three_stage_selection", "SELECTION_TARGETS"}) + SA_FEATURES_RUN),
        md("### Leakage check\n\nIf a single feature used information from after the cutoff, overwriting the future with 999,999 "
           "would change it. The check below does exactly that for five random days and requires the feature rows to stay "
           "bit-for-bit identical."),
        code(SA_LEAK),
        md("## 4 · What drives the price\n\nADF and KPSS disagree on the raw price: ADF rejects a unit root, but KPSS rejects "
           "stationarity, the signature of a level that shifts between regimes. The gap to a causal 7-day anchor passes both tests. Model comparisons use the Diebold-Mariano test with a Newey-West "
           "bandwidth of 37 hours, the longest horizon of a normal 24-hour day."),
        code(module_source("econometrics") + "\n\n" + module_source("validation") + SA_ECON_RUN),
        md("The charts below reuse one plotting module, so they match the figures in the slide deck."),
        code(module_source("plotting", drop={"_save", "load_context", "generate_all_figures"}) + SA_PLOT_SAVE
             + "\n\nfor fig in (fig01, fig02, fig05):\n    fig(ctx)"),
        md("## 5 · Modelling toolkit\n\nShared pieces for both engines: walk-forward segments with a 48-hour embargo and "
           "recency weights, LightGBM / CatBoost / spline-ridge members, a 24-hour multi-output network in PyTorch, an exact "
           "convex blend solved as a linear programme, and conformalised quantiles recalibrated on a rolling 60-day window."),
        code(module_source("ml_core")),
        md("## 6 · Demand\n\nThe models learn the error of the TSO forecast rather than the load itself, using bias statistics "
           "observed at the cutoff. The 2025 holdout is scored with four quarterly refits."),
        code(module_source("models_demand", renames={"MODEL_LABELS": "DEMAND_MODEL_LABELS"})),
        code(SA_DEMAND_RUN),
        md("## 7 · Price\n\nSix members are blended with out-of-fold weights: spline ridge, LightGBM and CatBoost on the anchored "
           "residual and in level space, and the 24-hour network. Isotonic-calibrated classifiers give the probability of a "
           "price at or below zero and above €150/MWh."),
        code(module_source("models_price", renames={"MODEL_LABELS": "PRICE_MODEL_LABELS"})),
        code(SA_PRICE_RUN),
        md("The fan charts and calibration plots use the full 2025 year; calibration uses ten equal-width probability bins."),
        code(SA_MERGE_FIGS),
        md("## 8 · From forecasts to money\n\nA HiGHS MILP schedules a 100 MW / 400 MWh battery each day on the forecast and is "
           "settled on the real price. The same optimiser fed with last week's prices is the battery benchmark, so the difference "
           "is what forecasting adds there. The supply book bids the newsvendor quantile of demand instead of the median; its "
           "benchmark is the P50 bid, and the one-τ comparison uses a τ fixed from 2024 prices. "
           "Confidence intervals come from a circular 7-day block bootstrap."),
        code(module_source("decision_engine")),
        code(SA_DECISION_RUN + "\nfor fig in (fig10, fig11):\n    fig(ctx)"),
        md("## 9 · Why the model says what it says\n\nTreeSHAP is computed for each tree member and weighted by its blend weight; "
           "the spline-ridge and network members enter as one combined term, so every hourly forecast decomposes exactly."),
        code(module_source("explainability", drop={"shap_holdout"}) + SA_SHAP_RUN),
        md("## 10 · Gemini 4 trading copilot\n\nFor four characteristic days the forecasts, probabilities, SHAP drivers and the "
           "battery plan go to `gemini-decision-1` (risk gate) and `gemini-4-hydrogen` (order memo), with `gemini-3.5-flash-lite` taking "
           "over when hydrogen is busy (429, 503 or a timeout). Deterministic guardrails check "
           "every memo against EPEX limits, the battery's power limit, the hourly battery plan, the conformal band and the scarcity cap "
           "rule before a trader sees it, and trace every figure in the prose to the inputs. The flex figure per block is an average "
           "for reading; it must match the hourly plan within 1 MW, and the battery executes the hourly plan."),
        code(module_source("gemini_advisor", drop={"load_api_key", "run_briefings", "_reusable"}) + SA_GEMINI_KEY),
        code(SA_GEMINI_RUN),
        md("## Conclusions\n\n"
           f"* The demand ensemble cuts the official forecast error by {k['demand_improvement_vs_entsoe_pct']:.0f}%, and its P10-P90 band covers "
           f"{k['demand_picp80_pct']:.1f}% of 2025 hours.\n"
           f"* The price blend holds up in a year with {k['nonpositive_hours_2025']} hours at or below zero, and the classifier ranks those hours with ROC-AUC {k['neg_price_roc_auc']:.3f}.\n"
           f"* Most of the battery value comes from the optimiser itself; the forecast adds {eur(k['pillar1_ml_uplift_eur'])} on top, "
           f"and the hedge adds {eur(k['pillar2_annual_eur'])}.\n"
           f"* At €10/MWh wear per leg the battery still nets {eur(w10['net_gain_eur'])} with {w10['equivalent_full_cycles']:.0f} full cycles.\n\n"
           "Next steps: intraday re-optimisation on SIDC, multi-step EPEX bid curves, and ECMWF ensemble weather as model input."),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


# ============================================================================ execution & QA
FORBIDDEN = [re.compile(r"[A-Za-z]:\\\\?Users\\\\?", re.I), re.compile(r"/Users/|/home/", re.I)]


def execute(nb, path: Path, timeout: int = 1800) -> dict:
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS_DIR)}})
    client.execute()
    nbformat.write(nb, path)
    code = [c for c in nb.cells if c.cell_type == "code"]
    counts = [c.execution_count for c in code]
    errors = sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error")
    stderr = sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "stream" and o.get("name") == "stderr")
    text = path.read_text(encoding="utf-8")
    local_paths = sum(len(p.findall(text)) for p in FORBIDDEN)
    report = {"cells": len(nb.cells), "code_cells": len(code), "consecutive": counts == list(range(1, len(code) + 1)),
              "errors": errors, "stderr_streams": stderr, "local_paths": local_paths}
    assert report["consecutive"] and errors == 0 and stderr == 0 and local_paths == 0, report
    return report


def main() -> None:
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    missing = [f for f in FIG_FILES.values() if not (PROJECT_ROOT / "reports" / "figures" / f).exists()]
    assert not missing, f"figures missing: {missing}"
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    for nb, path, limit in ((build_modular(m), MODULAR, 1800), (build_standalone(m), STANDALONE, 5400)):
        t0 = time.time()
        rep = execute(nb, path, timeout=limit)
        rep["runtime_s"] = round(time.time() - t0, 1)
        print(f"{path.name}: {rep}")


if __name__ == "__main__":
    main()
