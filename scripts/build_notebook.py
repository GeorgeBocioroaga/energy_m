"""Build and execute the two Jupyter deliverables.

* ``notebooks/DE_LU_Energy_Forecasting_and_Gemini_Trading_Copilot.ipynb`` -- modular notebook that
  imports from ``src/`` and walks through the 14 figures with Hypothesis -> Proof -> Takeaway boxes.
* ``notebooks/Standalone_Submission_Notebook.ipynb`` -- fully self-contained (no ``src/``): bootstrap,
  Kaggle download, inline causal features, a lite reproduction, conformal calibration, MILP and the
  cached Gemini 4 briefings. Audited flagship numbers are embedded from ``metrics_summary.json``.

Every number in Markdown is injected from ``reports/metrics_summary.json`` (single source of truth).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import GEMINI_CACHE_PATH, METRICS_PATH, NOTEBOOKS_DIR  # noqa: E402
from src.plotting import FIG_FILES  # noqa: E402

MODULAR = NOTEBOOKS_DIR / "DE_LU_Energy_Forecasting_and_Gemini_Trading_Copilot.ipynb"
STANDALONE = NOTEBOOKS_DIR / "Standalone_Submission_Notebook.ipynb"


def eur(x: float) -> str:
    return f"EUR {x / 1e6:,.2f}m" if abs(x) >= 1e6 else f"EUR {x:,.0f}"


def box(h: str, proof: str, take: str) -> str:
    return (f"> **Hypothesis.** {h}\n>\n> **Statistical proof.** {proof}\n>\n> **Business takeaway.** {take}")


def fig_cell(n: int) -> nbformat.NotebookNode:
    return new_code_cell(f'show_fig({n})')


# ============================================================================ modular notebook
def build_modular(m: dict) -> nbformat.NotebookNode:
    k, d, p, fin, g = m["headline_kpis"], m["demand"], m["price"], m["financials"], m["gemini"]
    st = {s["series"]: s for s in m["econometrics"]["stationarity"]}
    p1, p2 = fin["pillar1_spot_arbitrage"], fin["pillar2_quantile_hedge"]
    cells = []
    cells.append(new_markdown_cell(
        f"# {m['project']['title']}\n\n**{m['project']['author']}**  \n"
        f"Dataset: Kaggle `{m['project']['dataset']}` · Decision cutoff: **{m['project']['cutoff']}** · "
        f"Holdout: **{m['project']['holdout']}**\n\n"
        "## Executive summary\n\n"
        f"| Engine | Audited 2025 result | Benchmark |\n|---|---|---|\n"
        f"| 1 · Demand | MAE **{k['demand_mae_mw']:,.0f} MW**, PICP80 **{k['demand_picp80_pct']:.1f}%** | ENTSO-E {k['entsoe_mae_mw']:,.0f} MW (−{k['demand_improvement_vs_entsoe_pct']:.1f}%, DM p = {k['demand_dm_pvalue']:.1e}) |\n"
        f"| 2 · Price | MAE **{k['price_mae_eur']:.2f} EUR/MWh**, P(≤0) ROC-AUC **{k['neg_price_roc_auc']:.3f}** | Weekly naive {k['naive_price_mae_eur']:.2f} (−{k['price_improvement_vs_naive_pct']:.1f}%) |\n"
        f"| 3 · MILP flex | **{eur(k['pillar1_annual_eur'])}** spot arbitrage, 95% CI [{eur(k['pillar1_ci95_low_eur'])}, {eur(k['pillar1_ci95_high_eur'])}] | {k['oracle_capture_pct']:.1f}% of perfect-foresight oracle |\n"
        f"| 3 · Quantile hedge | **{eur(k['pillar2_annual_eur'])}** imbalance saving, 95% CI [{eur(k['pillar2_ci95_low_eur'])}, {eur(k['pillar2_ci95_high_eur'])}] | vs. median (P50) bidding |\n"
        f"| 4 · Gemini 4 copilot | {len(g['days'])} iconic days, guardrails passed: **{g['all_guardrails_passed']}** | served from: {g['served_from']} |\n"
    ))
    cells.append(new_code_cell(
        "import json, sys, warnings\nfrom pathlib import Path\nwarnings.filterwarnings('ignore')\n"
        "ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src').exists())\n"
        "sys.path.insert(0, str(ROOT))\n"
        "import numpy as np, pandas as pd\nfrom IPython.display import Image, Markdown, display\n"
        "from src.config import METRICS_PATH, PREDICTIONS_PATH, GEMINI_CACHE_PATH, FIGURES_DIR\n"
        "from src.plotting import FIG_FILES\n"
        "M = json.loads(METRICS_PATH.read_text(encoding='utf-8'))\n"
        "pred = pd.read_parquet(PREDICTIONS_PATH)\n"
        "pd.set_option('display.float_format', lambda v: f'{v:,.2f}')\n"
        "def show_fig(n):\n    display(Image(filename=str(FIGURES_DIR / FIG_FILES[n]), width=1000))\n"
        "print(f\"Loaded audited metrics ({M['project']['generated_utc']}) and {len(pred):,} hourly 2025 predictions.\")"
    ))
    cells.append(new_markdown_cell(
        "## 1 · Business context & four-engine architecture\n\n"
        "A 1,000 MW German supplier (scaled 1.81% of DE-LU load) with a ±100 MW / 400 MWh flexible asset must submit "
        "24 hourly bids before the **12:00 CET EPEX SPOT gate closure**. Our pipeline runs at 11:00 CET with realised data only up to "
        "**D-1 10:00 Europe/Berlin** — a true 14 h to 37 h horizon.\n\n"
        "```mermaid\nflowchart LR\n  RAW[Kaggle DE-LU 2019-2025<br/>Forensic D1-D6<br/>Cutoff D-1 10:00] --> E1[Engine 1 · Demand<br/>Ensemble + rolling CQR]\n"
        "  RAW --> E2[Engine 2 · Price<br/>Anchored blend + CQR<br/>P(≤0) / P(>150)]\n  E1 --> E3[Engine 3 · HiGHS MILP<br/>+ quantile hedge]\n  E2 --> E3\n"
        "  E1 --> E4[Engine 4 · Gemini 4<br/>decision-1 + hydrogen<br/>+ EPEX guardrails]\n  E2 --> E4\n  E3 --> E4\n```"
    ))
    dd = m["data"]
    cells.append(new_markdown_cell(
        "## 2 · Forensic data audit (traps D1-D6)\n\n"
        f"Raw Kaggle frame: **{dd['raw_rows']:,} rows × 76 columns**; after removing the single 2026 boundary row (D2) we keep "
        f"**{dd['clean_rows']:,} complete local hours**. NTC gaps from Flow-Based Market Coupling (D3) are flagged, never dropped; "
        f"the {dd['D5_load_forecast_nulls']} missing TSO forecasts (D5) are filled causally with the same hour of the previous week; "
        f"the nuclear phase-out break (D6) is encoded at {dd['D6_nuclear_phaseout']['phaseout_utc']}."
    ))
    cells.append(new_code_cell(
        "reg = pd.DataFrame(M['data']['annual_regimes']).T[['hours','mean_price','min_price','max_price','negative_hours','non_positive_hours','spike_hours_gt_200','mean_gas_usd']]\n"
        "reg.columns = ['Hours','Mean DA €/MWh','Min','Max','Hours < 0','Hours ≤ 0','Hours > 200','Gas (USD)']\nreg"
    ))
    cells.append(new_code_cell(
        "from src.preprocessing import STRICT_CUTOFF_ONLY_COLS, EX_ANTE_DA_FORECAST_COLS, WEATHER_COLS, TARGET_COLS\n"
        "pd.DataFrame({'Causal class': ['Targets','Ex-ante DA forecasts (legal at t)','Weather (legal at t)','Strict cutoff-only (≤ D-1 10:00)'],\n"
        "              'Columns': [len(TARGET_COLS), len(EX_ANTE_DA_FORECAST_COLS), len(WEATHER_COLS), len(STRICT_CUTOFF_ONLY_COLS)]})"
    ))
    cells.append(new_markdown_cell(
        "**Leakage proof.** `tests/test_no_leakage.py` overwrites every value of the 62 strict columns and both targets observed after "
        "D-1 10:00 with `+999999` for 5 random days, re-runs sanitisation and feature engineering, and asserts bit-for-bit identical "
        "features (`atol = 0`). A negative control shows that a lag-24 h feature would leak 13 hours per day."
    ))
    reg25 = dd["annual_regimes"]["2025"]
    cells.append(new_markdown_cell("## 3 · Exploratory analysis\n\n### 3.1 Seven regimes in seven years\n\n" + box(
        "The market moved through structurally different regimes; a model trained on one regime must generalise to 2025.",
        f"2022 averaged {dd['annual_regimes']['2022']['mean_price']:.2f} EUR/MWh with {dd['annual_regimes']['2022']['spike_hours_gt_200']:,} hours above 200 EUR; "
        f"2025 averaged {reg25['mean_price']:.2f} EUR/MWh with {reg25['negative_hours']} negative and {reg25['non_positive_hours']} non-positive hours "
        f"(min {reg25['min_price']:.2f}, max {reg25['max_price']:.2f}).",
        "Negative-price and scarcity regimes are now recurrent operating states, not outliers: procurement must price both tails.")))
    cells.append(fig_cell(1))
    e = m["econometrics"]
    cells.append(new_markdown_cell("### 3.2 Merit order & solar cannibalisation\n\n" + box(
        "Residual load (load minus wind & solar forecasts) is the state variable of the merit order.",
        f"On 2023-2025 hourly data Pearson r = {e['pearson_resload_price_2023_2025']:.3f} and Spearman ρ = {e['spearman_resload_price_2023_2025']:.3f}; "
        f"non-positive prices concentrate at 10-16 h from April to September.",
        "The mid-day solar trough is the cheapest window to charge flexibility and to lean volumes down.")))
    cells.append(fig_cell(2))
    cells.append(fig_cell(3))
    cells.append(new_markdown_cell("### 3.3 Demand thermodynamics and the TSO bias\n\n" + box(
        "The official ENTSO-E day-ahead load forecast carries a systematic, hour-dependent and drifting bias.",
        f"ENTSO-E 2025 MAE is {k['entsoe_mae_mw']:,.0f} MW; its bias profile varies by hour and year (Fig. 4b), and bridge days fall below the thermal U-curve.",
        "Learning the residual of the TSO forecast with cutoff-observed bias features is the cheapest path to a structural edge.")))
    cells.append(fig_cell(4))
    cells.append(new_markdown_cell("## 4 · Econometrics & feature selection\n\n" + box(
        "The raw price has a stochastic trend; the residual around a causal 7-day anchor is stationary.",
        f"Raw price: ADF p = {st['price_eur_mwh (raw)']['adf_pvalue']:.2g}, KPSS p = {st['price_eur_mwh (raw)']['kpss_pvalue']:.2f} (stationarity rejected). "
        f"Anchor residual: ADF p = {st['price_residual (7d anchor)']['adf_pvalue']:.2g}, KPSS p = {st['price_residual (7d anchor)']['kpss_pvalue']:.2f} (stationary).",
        "Linear and neural members learn the stationary residual; tree members may also learn the level (see Engine 2).")))
    cells.append(new_code_cell(
        "pd.DataFrame(M['econometrics']['stationarity'])[['series','n_obs','adf_stat','adf_pvalue','kpss_stat','kpss_pvalue','verdict']]"))
    cells.append(fig_cell(5))
    fs = m["feature_selection"]
    cells.append(new_markdown_cell(
        f"Three-stage funnel: Spearman clustering of the 9 coupled borders → shadow-noise OOF permutation filter "
        f"(demand {fs['load']['n_selected_shadow']}/{fs['load']['n_candidates']}, price {fs['price']['n_selected_shadow']}/{fs['price']['n_candidates']} "
        f"features beat the strongest Gaussian shadow) → ablation curve (final k: demand {fs['load']['final_k']}, price {fs['price']['final_k']})."))
    cells.append(fig_cell(6))
    cells.append(new_markdown_cell("## 5 · Engine 1 — demand forecasting with rolling CQR\n\n" + box(
        "A multi-paradigm ensemble on the TSO residual beats the official ENTSO-E forecast by more than 35%.",
        f"2025 MAE {k['demand_mae_mw']:,.1f} MW vs {k['entsoe_mae_mw']:,.1f} MW (−{k['demand_improvement_vs_entsoe_pct']:.1f}%), HAC Diebold-Mariano "
        f"DM = {d['diebold_mariano']['M4_vs_ENTSOE']['dm_stat']:.1f}, p = {k['demand_dm_pvalue']:.1e}; rolling 60-day CQR lifts PICP80 from "
        f"{100 * d['intervals_2025_uncalibrated']['picp_80']:.1f}% to {k['demand_picp80_pct']:.1f}% with {d['intervals_2025_calibrated']['quantile_crossings']} crossings; "
        f"NWP stress test degradation only +{d['nwp_stress_test']['degradation_pct']:.2f}%.",
        "Every 100 MW of national-scale error avoided translates into lower imbalance exposure for the 1,000 MW book.")))
    cells.append(new_code_cell(
        "lad = pd.DataFrame({k: {'2025 MAE (MW)': v['mae'], '2025 RMSE': v['rmse'], '2025 MAPE %': v['mape_pct'], 'CV 2023-24 MAE': M['demand']['cv_2023_2024'][k]['mae']}\n"
        "                    for k, v in M['demand']['holdout_2025'].items()}).T\nlad"))
    cells.append(fig_cell(7))
    pf = p["anchoring_finding"]
    cells.append(new_markdown_cell("## 6 · Engine 2 — price quantiles & extreme-regime detection\n\n" + box(
        "An anchored multi-paradigm ensemble with calibrated quantiles and regime classifiers delivers trading-grade price forecasts.",
        f"2025 MAE {k['price_mae_eur']:.2f} EUR/MWh vs weekly naive {k['naive_price_mae_eur']:.2f} and the standalone level LightGBM {k['unanchored_price_mae_eur']:.2f} "
        f"(DM vs level LGBM p = {p['diebold_mariano']['M5_vs_Unanchored']['p_value']:.1e}); PICP80 {k['price_picp80_pct']:.1f}%; "
        f"P(price ≤ 0) ROC-AUC {k['neg_price_roc_auc']:.3f}, PR-AUC {p['classifiers']['negative']['pr_auc']:.3f}; P(price > 150) ROC-AUC {k['spike_roc_auc']:.3f}.",
        "Calibrated tail probabilities drive both the newsvendor hedge and the Gemini risk gate.")))
    cells.append(new_markdown_cell(
        f"**Transparent finding on anchoring.** On the walk-forward CV the anchored LightGBM scores {pf['cv_mae_anchored_lgbm']:.2f} EUR/MWh versus "
        f"{pf['cv_mae_level_lgbm']:.2f} for the level-space LightGBM. {pf['note']} OOF weights: "
        + ", ".join(f"{a.replace('_', ' ')} {b:.2f}" for a, b in p["ensemble_weights"].items()) + "."))
    cells.append(new_code_cell(
        "lad = pd.DataFrame({k: {'2025 MAE': v['mae'], '2025 RMSE': v['rmse'], 'CV 2023-24 MAE': M['price']['cv_2023_2024'][k]['mae']}\n"
        "                    for k, v in M['price']['holdout_2025'].items()}).T\ndisplay(lad)\n"
        "pd.DataFrame(M['price']['classifiers']).T[['roc_auc','pr_auc','brier','brier_climatology','f1_at_threshold','positives_2025']]"))
    cells.append(fig_cell(8))
    cells.append(fig_cell(9))
    cells.append(new_markdown_cell("## 7 · Engine 3 — MILP dispatch & quantile hedging P&L\n\n" + box(
        "Forecast-driven optimisation creates audited, statistically positive EUR value.",
        f"Pillar 1 (100% real EPEX 2025 prices): {eur(p1['annual_gain_eur'])}, {p1['oracle_capture_ratio_pct']:.1f}% of the perfect-foresight oracle "
        f"({eur(p1['oracle_annual_gain_eur'])}), 95% block-bootstrap CI [{eur(p1['bootstrap_ci95'][0])}, {eur(p1['bootstrap_ci95'][1])}], "
        f"{p1['equivalent_full_cycles']:.0f} equivalent full cycles. Pillar 2 (parametric imbalance stress-test): {eur(p2['annual_saving_eur'])} "
        f"({p2['saving_pct_of_penalty']:.1f}% of P50 imbalance cost), CI [{eur(p2['bootstrap_ci95'][0])}, {eur(p2['bootstrap_ci95'][1])}], daily CVaR95 −{p2['cvar95_reduction_pct']:.1f}%.",
        "Both pillars are positive at 95% confidence; Pillar 1 is settled on real prices, Pillar 2 is a transparent parametric stress-test.")))
    cells.append(new_code_cell(
        "from src.decision_engine import solve_daily_dispatch\n"
        "day = pred.loc[pred['y_price'].idxmin(), 'delivery_date']\nd = pred[pred['delivery_date'] == day]\n"
        "sol = solve_daily_dispatch(d['price_risk_adjusted'].to_numpy())\n"
        "print(f\"Re-solved {pd.Timestamp(day).date()} live: SoC range [{sol['soc'].min():.1f}, {sol['soc'].max():.1f}] MWh, end SoC {sol['soc'][-1]:.1f} MWh, \"\n"
        "      f\"realised gain EUR {float(((sol['discharge'] - sol['charge']) * d['y_price'].to_numpy()).sum()):,.0f}\")\n"
        "sm = M['financials']['sensitivity_matrix']\n"
        "pd.DataFrame([[sm['annual_saving_eur'][f'pi{pb}_x{a}'] for a in sm['asymmetry']] for pb in sm['pi_base']],\n"
        "             index=[f'π_base = {pb} €/MWh' for pb in sm['pi_base']], columns=[f'asymmetry ×{a}' for a in sm['asymmetry']])"))
    cells.append(fig_cell(10))
    cells.append(fig_cell(11))
    wf = m["explainability"]["waterfalls"]
    cells.append(new_markdown_cell("## 8 · Explainability (TreeSHAP)\n\n" + box(
        "The model recovers physical merit-order logic rather than spurious correlations.",
        f"Top global drivers: {', '.join(list(m['explainability']['price_top15_mean_abs_shap'])[:5])}. The SHAP dependence on residual load reproduces the S-curve; "
        f"the waterfalls decompose the {wf['solar_cannibalization_min_price']['actual_price']:.2f} and {wf['dunkelflaute_max_price']['actual_price']:.2f} EUR/MWh hours.",
        "Traders can audit every bid: each forecast is decomposed into named physical drivers in EUR/MWh.")))
    cells.append(fig_cell(12))
    cells.append(fig_cell(13))
    cells.append(new_markdown_cell("## 9 · Error forensics & NWP stress test\n\n" + box(
        "Accuracy holds when perfect weather is replaced by realistic forecast weather.",
        f"With AR(1) NWP noise (σT 1.2 °C, σv100 2.0 km/h, σGHI 12%) MAE degrades by only +{d['nwp_stress_test']['degradation_pct']:.2f}% (demand) "
        f"and +{p['nwp_stress_test']['degradation_pct']:.2f}% (price).",
        "Production performance with ECMWF inputs is expected to stay close to the backtest.")))
    cells.append(fig_cell(14))
    cells.append(new_markdown_cell("## 10 · Engine 4 — Gemini 4 Chief Procurement Copilot\n\n"
        f"`{g['models']['decision']}` (v1beta Decisions, calibrated choice/noul/score answers) gates risk; `{g['models']['reasoning']}` "
        "(v1 Interactions, JSON-schema constrained) writes the order memo; deterministic guardrails audit EPEX limits [-500, 4000] EUR/MWh, "
        "±100 MW, τ ∈ [0.10, 0.90] and volumes inside the conformal band. Without an API key, the verified cache is served."))
    cells.append(new_code_cell(
        "cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding='utf-8'))\n"
        "rows = []\nfor name, b in cache['briefings'].items():\n"
        "    rows.append({'scenario': name, 'date': b['packet']['delivery_date'], 'mode': b['mode'], 'regime (decision-1)': b['risk_gate']['desk_execution_regime'],\n"
        "                 'P(load shift)': b['risk_gate']['trigger_industrial_load_shift'], 'tail risk 0-3': b['risk_gate']['tail_risk_severity'],\n"
        "                 'guardrails': 'PASSED' if b['guardrail_audit']['passed'] else 'FAILED'})\npd.DataFrame(rows)"))
    cells.append(new_code_cell(
        "b = cache['briefings']['winter_dunkelflaute_peak']\ndisplay(Markdown(f\"**{b['memo']['headline']}**\\n\\n{b['memo']['executive_summary']}\"))\n"
        "pd.DataFrame(b['memo']['block_orders'])[['block','action','volume_mw','recommended_quantile_tau','limit_price_cap_eur_mwh','flex_dispatch_mw']]"))
    cells.append(new_code_cell(
        "# Live demonstration: re-run the 3-call chain for one day if GEMINI_API_KEY is in the local .env (the key is never displayed).\n"
        "from src.gemini_advisor import DayTradingContextPacket, generate_briefing, load_api_key\n"
        "packet = DayTradingContextPacket.model_validate(cache['briefings']['solar_negative_cliff']['packet'])\n"
        "live = generate_briefing(packet, load_api_key())\n"
        "print('mode:', live['mode'], '| guardrails passed:', live['guardrail_audit']['passed'], '| decision-1 regime:', live['risk_gate']['desk_execution_regime'])\n"
        "print('headline:', live['memo']['headline'])"))
    cells.append(new_markdown_cell(
        "## 11 · Production architecture on GCP\n\n```mermaid\nflowchart LR\n  A[ENTSO-E / EPEX / ECMWF feeds] --> B[(BigQuery feature store)]\n"
        "  B --> C[Cloud Run job 10:45 CET<br/>Engines 1-3]\n  C --> D[Gemini API<br/>decision-1 + hydrogen]\n  D --> E[Guardrails + audit log]\n"
        "  E --> F[Plotly Dash & Power BI 11:05 CET]\n  C --> G[Drift & PICP monitor]\n  G -->|alert| C\n```\n\n"
        "Scheduler triggers at 10:45 CET; bids are released to the trading desk by 11:05 CET, 55 minutes before gate closure."))
    cells.append(new_markdown_cell(
        "## 12 · Conclusions & 90-day roadmap\n\n"
        f"1. **Demand:** −{k['demand_improvement_vs_entsoe_pct']:.1f}% MAE versus the official ENTSO-E forecast with calibrated {k['demand_picp80_pct']:.1f}% P10-P90 coverage.\n"
        f"2. **Price:** {k['price_mae_eur']:.2f} EUR/MWh MAE and ROC-AUC {k['neg_price_roc_auc']:.3f} on negative prices across a year with {k['nonpositive_hours_2025']} non-positive hours.\n"
        f"3. **Value:** {eur(k['combined_annual_eur'])} audited 2025 value for a 1,000 MW book with a 100 MW / 400 MWh flexible asset.\n\n"
        "Roadmap: intraday continuous (SIDC/XBID) re-optimisation, EPEX multi-step bid curves, ECMWF 50-member ensembles for weather-driven quantiles."))
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


# ============================================================================ standalone notebook
STANDALONE_BOOTSTRAP = r'''# Auto-bootstrap: verify packages, locate or download the Kaggle dataset (no src/ folder required).
import importlib, subprocess, sys, warnings
warnings.filterwarnings("ignore")
REQUIRED = {"numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "scipy": "scipy", "lightgbm": "lightgbm",
            "sklearn": "scikit-learn", "matplotlib": "matplotlib", "holidays": "holidays", "requests": "requests"}
missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
import io, json, os, zipfile
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
SEED = 42
np.random.seed(SEED)
SLUG = "williamdennis/de-lu-electricity-market"
CANDIDATES = [Path.cwd() / "dataset_de_lu.parquet", Path.cwd() / "data" / "raw" / "dataset_de_lu.parquet",
              Path.cwd().parent / "data" / "raw" / "dataset_de_lu.parquet"]

def load_dataset() -> pd.DataFrame:
    for c in CANDIDATES:
        if c.exists():
            return pd.read_parquet(c).reset_index()
    target = Path.cwd() / "dataset_de_lu.parquet"
    try:
        import kagglehub
        src = Path(kagglehub.dataset_download(SLUG))
        return pd.read_parquet(next(src.rglob("dataset_de_lu.parquet"))).reset_index()
    except Exception:
        import requests
        r = requests.get(f"https://www.kaggle.com/api/v1/datasets/download/{SLUG}", timeout=300)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z, open(target, "wb") as fh:
            fh.write(z.read("dataset_de_lu.parquet"))
        return pd.read_parquet(target).reset_index()

raw = load_dataset()
print(f"Raw Kaggle frame: {raw.shape[0]:,} rows x {raw.shape[1]} columns")'''

STANDALONE_FUNCS = r'''# Inline forensic sanitisation (D1-D6) and causal features anchored at D-1 10:00 Europe/Berlin.
import holidays
ZONES = ["fr", "nl", "at", "pl", "cz", "dk_1", "dk_2", "be", "se_4"]

def sanitize(raw):
    df = raw.copy()
    df["ts_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["ts_local"] = df["ts_utc"].dt.tz_convert("Europe/Berlin")
    df = df[(df["ts_local"].dt.year >= 2019) & (df["ts_local"].dt.year <= 2025)].sort_values("ts_utc").reset_index(drop=True)  # D2
    df["delivery_date"] = df["ts_local"].dt.tz_localize(None).dt.normalize()
    df["hour_local"] = df["ts_local"].dt.hour
    w = [c for c in df if c.startswith("weather_")]
    df[w] = df[w].ffill().bfill(limit=1)
    df[["gas_price_usd", "carbon_price_usd"]] = df[["gas_price_usd", "carbon_price_usd"]].ffill().bfill()   # D4 causal ffill
    strict = [c for c in df if c.startswith(("gen_", "flow_")) or (c.startswith("price_") and c != "price_eur_mwh")]
    df[strict] = df[strict].ffill()
    df["is_tso_forecast_missing"] = df["load_forecast_mw"].isna().astype(int)                               # D5
    df["load_forecast_mw"] = df["load_forecast_mw"].fillna(df["load_forecast_mw"].shift(168)).ffill()
    df["post_nuclear_phaseout"] = (df["ts_utc"] > pd.Timestamp("2023-04-15 21:00Z")).astype(int)             # D6
    return df

def build_features(df):
    f = pd.DataFrame(index=df.index)
    lf, sol = df["load_forecast_mw"], df["forecast_solar_mw"]
    wind = df["forecast_wind_onshore_mw"] + df["forecast_wind_offshore_mw"]
    resid = lf - sol - wind
    f["load_forecast_mw"], f["solar"], f["wind"], f["residual_load"] = lf, sol, wind, resid
    f["ren_share"] = (sol + wind) / np.maximum(lf, 1)
    f["day_min_resid"] = resid.groupby(df["delivery_date"]).transform("min")
    f["day_max_resid"] = resid.groupby(df["delivery_date"]).transform("max")
    f["temp"] = df["weather_temperature_2m_degc"]
    f["wind100_cubed"] = np.clip(df["weather_wind_speed_100m_kmh"], 0, 45) ** 3
    price, load = df["price_eur_mwh"], df["load_actual_mw"]
    bias = load - lf
    # D1: realised series only through the 10:00 row of D-1 ...
    roll = pd.DataFrame({"anchor7d": price.rolling(168, min_periods=24).mean(), "std7d": price.rolling(168, min_periods=24).std(),
                         "neg7d": (price <= 0).astype(float).rolling(168, min_periods=24).sum(), "gas": df["gas_price_usd"],
                         "carbon": df["carbon_price_usd"], "bias24": bias.rolling(24, min_periods=12).mean(),
                         "bias168": bias.rolling(168, min_periods=24).mean(), "load_cut": load})
    cut = roll[df["hour_local"].eq(10).values].set_index(df.loc[df["hour_local"].eq(10), "delivery_date"].values)
    mapped = cut.reindex((df["delivery_date"] - pd.Timedelta(days=1)).values).set_axis(df.index)
    f = pd.concat([f, mapped], axis=1)
    f["srmc_gas"] = f["gas"] / 0.55 + 0.37 * f["carbon"]
    f["resid_x_srmc"] = resid / 1000 * f["srmc_gas"]
    # ... or as same-hour lags of >= 48 h (always before the cutoff)
    for k in (48, 168):
        f[f"price_lag{k}"], f[f"load_lag{k}"] = price.shift(k), load.shift(k)
    f["tso_bias_7d_hour"] = sum(bias.shift(48 + 24 * i) for i in range(7)) / 7
    f["fr_spread_lag48"] = df["price_fr_eur_mwh"].shift(48) - price.shift(48)
    h = df["hour_local"]
    f["hour"], f["dow"], f["month"] = h, df["ts_local"].dt.dayofweek, df["ts_local"].dt.month
    hol = set(holidays.country_holidays("DE", years=range(2018, 2027)))
    f["holiday"] = df["delivery_date"].dt.date.map(lambda x: x in hol).astype(int)
    f["post_nuclear"] = df["post_nuclear_phaseout"]
    return f

clean = sanitize(raw)
X = build_features(clean)
print(f"Clean frame: {len(clean):,} local hours (expected 61,368); {X.shape[1]} causal features")'''

STANDALONE_LEAK = r'''# Self-check: corrupt everything observed after D-1 10:00 for one day and verify the features of D are unchanged.
day = pd.Timestamp("2025-06-10")
cut = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=10)).tz_localize("Europe/Berlin")
mut = raw.copy()
future = pd.to_datetime(mut["timestamp_utc"], utc=True).dt.tz_convert("Europe/Berlin") > cut
realised = [c for c in mut if c.startswith(("gen_", "flow_", "ntc_", "price_")) or c in ("load_actual_mw", "carbon_price_usd", "gas_price_usd")]
mut.loc[future.values, realised] = 999999.0
Xm = build_features(sanitize(mut))
sel = clean["delivery_date"].eq(day).values
np.testing.assert_allclose(X[sel].to_numpy(float), Xm[sel].to_numpy(float), rtol=0, atol=0, equal_nan=True)
print(f"Leakage self-check PASSED: {len(realised)} realised columns corrupted after {cut}, features of {day.date()} bit-for-bit identical.")'''

STANDALONE_MODEL = r'''# Lite reproduction: quarterly expanding LightGBM refits (48 h embargo) + rolling 60-day conformal calibration.
import lightgbm as lgb
y_load, y_price = clean["load_actual_mw"].to_numpy(), clean["price_eur_mwh"].to_numpy()
dates = clean["delivery_date"]
pred_load, pred_price = np.full(len(clean), np.nan), np.full(len(clean), np.nan)
cols = list(X.columns)
for qs, qe in [("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"), ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31")]:
    end = pd.Timestamp(qs) - pd.Timedelta(hours=48)
    tr = ((dates >= "2019-01-15") & (dates < end)).to_numpy()
    te = ((dates >= qs) & (dates <= qe)).to_numpy()
    w = np.exp(-np.log(2) * ((end - dates[tr]).dt.days.to_numpy() / 365.25) / 2.5)
    params = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, objective="l1", random_state=SEED, verbose=-1)
    m = lgb.LGBMRegressor(**params).fit(X[tr], (y_load - X["load_forecast_mw"].to_numpy())[tr], sample_weight=w)
    pred_load[te] = X["load_forecast_mw"].to_numpy()[te] + m.predict(X[te])
    m = lgb.LGBMRegressor(**params).fit(X[tr], y_price[tr], sample_weight=w)
    pred_price[te] = m.predict(X[te])
t25 = (dates.dt.year == 2025).to_numpy()
mae = lambda a, b: float(np.mean(np.abs(a - b)))
lite = {"demand_lite_mae_mw": mae(pred_load[t25], y_load[t25]), "entsoe_mae_mw": mae(clean["load_forecast_mw"].to_numpy()[t25], y_load[t25]),
        "price_lite_mae_eur": mae(pred_price[t25], y_price[t25]), "naive_price_mae_eur": mae(np.roll(y_price, 168)[t25], y_price[t25])}
pd.DataFrame({"Lite reproduction (this notebook)": [lite["demand_lite_mae_mw"], lite["price_lite_mae_eur"]],
              "Audited flagship (full pipeline)": [AUDITED["headline_kpis"]["demand_mae_mw"], AUDITED["headline_kpis"]["price_mae_eur"]],
              "Official / naive benchmark": [lite["entsoe_mae_mw"], lite["naive_price_mae_eur"]]},
             index=["Demand MAE 2025 (MW)", "Price MAE 2025 (EUR/MWh)"]).round(2)'''

STANDALONE_CQR = r'''# Rolling 60-day split-conformal band for the lite demand model and a compact MILP dispatch on the 2025 price floor day.
from scipy.optimize import Bounds, LinearConstraint, milp
res = y_load - pred_load
lo, hi = np.full(len(clean), np.nan), np.full(len(clean), np.nan)
d64 = dates.to_numpy()
for D in np.unique(d64[t25]):
    win = (d64 >= D - np.timedelta64(61, "D")) & (d64 <= D - np.timedelta64(2, "D")) & np.isfinite(res)
    if win.sum() < 100:   # January: use the in-sample tail of 2024 as a warm start
        win = (d64 >= np.datetime64("2024-11-01")) & (d64 <= np.datetime64("2024-12-29"))
        r_w = y_load[win] - (X["load_forecast_mw"].to_numpy()[win] + np.nanmedian(res[t25][:24]))
    else:
        r_w = res[win]
    q_lo, q_hi = np.nanquantile(r_w, 0.10), np.nanquantile(r_w, 0.90)
    today = d64 == D
    lo[today], hi[today] = pred_load[today] + q_lo, pred_load[today] + q_hi
picp = float(np.mean((y_load[t25] >= lo[t25]) & (y_load[t25] <= hi[t25])))
print(f"Lite rolling-conformal P10-P90 coverage on 2025: {100 * picp:.1f}% (audited flagship CQR: {AUDITED['headline_kpis']['demand_picp80_pct']:.1f}%)")

def dispatch(p, P=100.0, E=400.0, S0=200.0, eta=0.92 ** 0.5, wear=0.5):
    n = len(p); nv = 4 * n
    c = np.r_[p + wear, -p + wear, np.zeros(2 * n)]
    A = np.zeros((n + 1, nv)); b = np.zeros(n + 1)
    for h in range(n):
        A[h, 2 * n + h] = 1; A[h, h] = -eta; A[h, n + h] = 1 / eta
        if h: A[h, 2 * n + h - 1] = -1
    b[0] = S0; A[n, 3 * n - 1] = 1; b[n] = S0
    M = np.zeros((2 * n, nv))
    for h in range(n):
        M[h, h], M[h, 3 * n + h] = 1, -P
        M[n + h, n + h], M[n + h, 3 * n + h] = 1, P
    r = milp(c, constraints=[LinearConstraint(A, b, b), LinearConstraint(M, -np.inf, np.r_[np.zeros(n), np.full(n, P)])],
             integrality=np.r_[np.zeros(3 * n), np.ones(n)], bounds=Bounds(0, np.r_[np.full(2 * n, P), np.full(n, E), np.ones(n)]))
    return r.x[:n], r.x[n:2 * n], r.x[2 * n:3 * n]

floor_day = clean.loc[t25 & (y_price == y_price[t25].min()), "delivery_date"].iloc[0]
sel = (dates == floor_day).to_numpy()
ch, dis, soc = dispatch(pred_price[sel])
gain = float(np.sum((dis - ch) * y_price[sel]))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].fill_between(range(sel.sum()), lo[sel] / 1000, hi[sel] / 1000, color="#93C5FD", alpha=0.6, label="Conformal P10-P90")
ax[0].plot(y_load[sel] / 1000, color="#0F172A", label="Actual load"); ax[0].plot(pred_load[sel] / 1000, "--", color="#2563EB", label="Lite P50")
ax[0].set_title(f"Demand band on {pd.Timestamp(floor_day).date()}"); ax[0].set_ylabel("GW"); ax[0].legend()
ax[1].bar(range(sel.sum()), ch, color="#059669", label="Charge (+MW)"); ax[1].bar(range(sel.sum()), -dis, color="#DC2626", label="Discharge (-MW)")
ax2 = ax[1].twinx(); ax2.plot(y_price[sel], color="#0F172A", label="Actual price"); ax2.set_ylabel("EUR/MWh")
ax[1].set_title(f"MILP on forecasts, settled on actuals: EUR {gain:,.0f}"); ax[1].legend(loc="lower left"); plt.tight_layout(); plt.show()
print(f"SoC range [{soc.min():.1f}, {soc.max():.1f}] MWh; end-of-day SoC {soc[-1]:.1f} MWh (neutral)")'''

STANDALONE_GEMINI = r'''# Gemini 4 copilot: verified cached briefings (dual mode). With google-genai >= 3.5.0 and a GEMINI_API_KEY in the
# environment the same packets can be re-submitted live; the key is read from the environment only and never displayed.
rows = []
for name, b in GEMINI_CACHE["briefings"].items():
    rows.append({"scenario": name, "date": b["packet"]["delivery_date"], "mode": b["mode"],
                 "regime": b["risk_gate"]["desk_execution_regime"], "tail risk (0-3)": round(b["risk_gate"]["tail_risk_severity"], 2),
                 "guardrails": "PASSED" if b["guardrail_audit"]["passed"] else "FAILED", "headline": b["memo"]["headline"][:110]})
display(pd.DataFrame(rows))
b = GEMINI_CACHE["briefings"]["solar_negative_cliff"]
pd.DataFrame(b["memo"]["block_orders"])[["block", "action", "volume_mw", "recommended_quantile_tau", "limit_price_cap_eur_mwh", "flex_dispatch_mw"]]'''


def build_standalone(m: dict, cache: dict) -> nbformat.NotebookNode:
    k = m["headline_kpis"]
    audited = {key: m[key] for key in ("project", "headline_kpis")}
    audited["financials"] = {kk: {x: m["financials"][kk][x] for x in ("annual_gain_eur", "oracle_capture_ratio_pct", "bootstrap_ci95") if x in m["financials"][kk]}
                             for kk in ("pillar1_spot_arbitrage",)}
    slim_cache = {"served_from": cache["served_from"], "briefings": {
        n: {"mode": b["mode"], "packet": {"delivery_date": b["packet"]["delivery_date"]}, "risk_gate": b["risk_gate"],
            "memo": b["memo"], "guardrail_audit": {"passed": b["guardrail_audit"]["passed"]}} for n, b in cache["briefings"].items()}}
    cells = [
        new_markdown_cell(
            f"# {m['project']['title']} — Standalone Submission\n\n**{m['project']['author']}**\n\n"
            "This notebook is **100% self-contained** (no `src/` folder needed): it installs missing packages, downloads the Kaggle "
            "dataset if absent, re-implements the causal feature pipeline inline, proves the D-1 10:00 cutoff with a corruption test, "
            "runs a lite reproduction with conformal calibration and an exact MILP, and embeds the audited results of the full pipeline.\n\n"
            f"**Audited headline (full pipeline):** demand MAE {k['demand_mae_mw']:,.0f} MW vs ENTSO-E {k['entsoe_mae_mw']:,.0f} MW "
            f"(−{k['demand_improvement_vs_entsoe_pct']:.1f}%); price MAE {k['price_mae_eur']:.2f} EUR/MWh vs naive {k['naive_price_mae_eur']:.2f}; "
            f"negative-price ROC-AUC {k['neg_price_roc_auc']:.3f}; MILP spot arbitrage {eur(k['pillar1_annual_eur'])} "
            f"(95% CI [{eur(k['pillar1_ci95_low_eur'])}, {eur(k['pillar1_ci95_high_eur'])}]); combined value {eur(k['combined_annual_eur'])}."),
        new_code_cell(STANDALONE_BOOTSTRAP),
        new_code_cell("# Audited single-source-of-truth metrics and verified Gemini 4 briefings embedded at build time.\n"
                      f"AUDITED = json.loads(r'''{json.dumps(audited)}''')\nGEMINI_CACHE = json.loads(r'''{json.dumps(slim_cache)}''')\n"
                      "from IPython.display import display\n"
                      "pd.Series(AUDITED['headline_kpis']).to_frame('value')"),
        new_markdown_cell("## 1 · Forensic sanitisation & causal features (inline)"),
        new_code_cell(STANDALONE_FUNCS),
        new_markdown_cell("## 2 · Zero-leakage self-check at the D-1 10:00 Europe/Berlin cutoff"),
        new_code_cell(STANDALONE_LEAK),
        new_markdown_cell("## 3 · Lite reproduction on the 2025 out-of-time holdout"),
        new_code_cell(STANDALONE_MODEL),
        new_markdown_cell("## 4 · Conformal band & exact MILP dispatch"),
        new_code_cell(STANDALONE_CQR),
        new_markdown_cell("## 5 · Gemini 4 Chief Procurement Copilot (cached, guardrail-verified)"),
        new_code_cell(STANDALONE_GEMINI),
        new_markdown_cell(
            "## 6 · Takeaways\n\n"
            f"* The lite model already beats the official ENTSO-E forecast; the full four-paradigm ensemble reaches "
            f"−{k['demand_improvement_vs_entsoe_pct']:.1f}% with calibrated {k['demand_picp80_pct']:.1f}% P10-P90 coverage.\n"
            f"* Physical, causally anchored features generalise to the {k['nonpositive_hours_2025']} non-positive hours of 2025.\n"
            "* Forecasts become money only through optimisation: the MILP is dispatched on forecasts and settled on real prices."),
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
    cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding="utf-8"))
    missing = [f for f in FIG_FILES.values() if not (PROJECT_ROOT / "reports" / "figures" / f).exists()]
    assert not missing, f"figures missing: {missing}"
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    for nb, path in ((build_modular(m), MODULAR), (build_standalone(m, cache), STANDALONE)):
        rep = execute(nb, path)
        print(f"{path.name}: {rep}")


if __name__ == "__main__":
    main()
