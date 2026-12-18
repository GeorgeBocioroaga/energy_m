"""Write ``README.md`` from the pipeline results in ``reports/metrics_summary.json``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402


def build() -> Path:
    M = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    k = M["headline_kpis"]
    dm, pm, fin = M["demand"], M["price"], M["financials"]
    p1, p2 = fin["pillar1_spot_arbitrage"], fin["pillar2_quantile_hedge"]
    dh, ph = dm["holdout_2025"], pm["holdout_2025"]
    gem = M["gemini"]
    rt = M.get("runtime_s", {})
    af = pm.get("anchoring_finding", {})

    def rows(table: dict, unit: str, fmt: str) -> str:
        out = []
        for name, r in sorted(table.items(), key=lambda kv: kv[1]["mae"]):
            out.append(f"| `{name}` | {r['mae']:{fmt}} {unit} | {r.get('rmse', float('nan')):{fmt}} {unit} |")
        return "\n".join(out)

    from src.gemini_advisor import REGIME_NAMES

    modes = {"live_gemini": "live Gemini", "deterministic_template": "rule-based memo",
             "deterministic_template_after_guardrail_rejection": "rule-based (live draft rejected)"}
    days = "\n".join(
        f"| {d['date']} | {name.replace('_', ' ').capitalize()} | {REGIME_NAMES.get(d['regime'], d['regime'])} | {d['tail_risk']:.2f} | "
        f"{d.get('checks_passed', '')}/{d.get('checks_total', '')} passed | {modes.get(d['mode'], d['mode'])}"
        f"{' (`' + d['reasoning_model_used'] + '`)' if d.get('reasoning_model_used') else ''} |"
        for name, d in gem["days"].items()
    )
    w10 = p1["wear_sensitivity"]["10"]
    refits = M["holdout_refits"]
    seen = ", ".join(f"{r['train_hours_from_test_year']:,}" for r in refits)
    short_gap = [r for r in refits if r["gap_hours_utc"] < 48]
    gap_note = (f" ({short_gap[0]['gap_hours_utc']:.0f} h in UTC for the refit that starts on "
                f"{short_gap[0]['val_start']}, because of the clock change)") if short_gap else ""
    comp, single = fin["ml_alpha_components"], fin["ml_alpha_single_reference"]
    n_checks = max(d["checks_total"] for d in gem["days"].values())
    bf = M["data"]["D4_warmup_backfilled_hours"]
    pv = lambda x: "p < 0.0001" if x < 1e-4 else f"p = {x:.2f}"
    m = lambda x: f"€{x / 1e6:,.2f}m"
    text = f"""# {C.PROJECT_TITLE}

**{C.AUTHOR}** · Dataset: Kaggle [`{C.KAGGLE_DATASET_SLUG}`](https://www.kaggle.com/datasets/{C.KAGGLE_DATASET_SLUG}) · Out-of-time test year: **2025 ({k['test_hours_2025']:,} hours)**

## Summary

A German supplier with a 1,000 MW book and a ±{fin['asset']['power_mw']:.0f} MW / {fin['asset']['capacity_mwh']:.0f} MWh
flexible asset has to send its day-ahead EPEX SPOT DE-LU bids by 12:00 CET, knowing realised data only up to
**D-1 10:00 Europe/Berlin**. Results are judged on 2025. No model or hyperparameter was tuned on 2025. The 2025
forecasts come from four quarterly refits, and each refit also trains on the 2025 hours delivered before its quarter
({seen} hours), with a 48-hour gap{gap_note}:

| | 2025 result | Benchmark |
|---|---|---|
| **Demand** (spline ridge, LightGBM, CatBoost and a 24h network; rolling CQR) | MAE **{k['demand_mae_mw']:,.0f} MW**, {k['demand_improvement_vs_entsoe_pct']:.1f}% lower (Diebold-Mariano {pv(k['demand_dm_pvalue'])}) | ENTSO-E day-ahead forecast {k['entsoe_mae_mw']:,.0f} MW |
| **Price** (six-member blend; rolling CQR) | MAE **€{k['price_mae_eur']:.2f}/MWh**, {k['price_improvement_vs_naive_pct']:.1f}% lower than last week's price | last week's price €{k['naive_price_mae_eur']:.2f} · best single model €{k['unanchored_price_mae_eur']:.2f}/MWh |
| **Hours at or below €0** (isotonic-calibrated LightGBM) | ROC-AUC **{k['neg_price_roc_auc']:.3f}** on {k['nonpositive_hours_2025']:,} such hours | hours above €150: ROC-AUC {k['spike_roc_auc']:.3f} |
| **Uncertainty** (60-day rolling conformal) | P10–P90 coverage {k['demand_picp80_pct']:.1f}% (demand) / {k['price_picp80_pct']:.1f}% (price) | nominal 80% |
| **Battery arbitrage** (HiGHS MILP) | **{m(k['pillar1_annual_eur'])}** gross, 95% CI {m(k['pillar1_ci95_low_eur'])} to {m(k['pillar1_ci95_high_eur'])}; {m(w10['net_gain_eur'])} after €10/MWh wear | same MILP on D-7 prices: {m(k['pillar1_naive_dispatch_eur'])} |
| **Quantile hedge** (newsvendor τ by regime) | **{m(k['pillar2_annual_eur'])}** lower imbalance cost, 95% CI {m(k['pillar2_ci95_low_eur'])} to {m(k['pillar2_ci95_high_eur'])}; one fixed τ = {p2['static_tau']:.3f}, set from 2024 prices, gives {m(p2['static_tau_saving_eur'])} of it | P50 bid of the same load forecast |
| **Gemini 4 copilot** | {len(gem['days'])} reference-day memos, guardrails {'all passed' if gem['all_guardrails_passed'] else 'FAILED'} | `{gem['models']['decision']}` + `{gem['models']['reasoning']}` |

Total 2025 value is **{m(k['combined_annual_eur'])}** gross, or {m(k['combined_net_wear_low_eur'])} to {m(k['combined_net_wear_high_eur'])}
net of battery wear (€10 down to €0.5/MWh per leg). The **{m(fin['ml_alpha_vs_naive_desk_eur'])}** of forecasting alpha adds two
numbers with different reference points:

* battery: {m(comp['battery_uplift_vs_d7_price_plan_eur'])} more than the same MILP run on last week's (D-7) prices
  ({m(comp['battery_uplift_vs_d7_price_plan_net_wear_eur'])} after €{comp['wear_cost_eur_mwh_per_leg']:g}/MWh wear);
* hedge: {m(comp['hedge_saving_vs_p50_bid_eur'])} less imbalance cost than a P50 bid of the same load forecast.

Against one D-7 desk for both (D-7 prices for the battery, D-7 load for the bid), the same stack is worth
{m(single['gross_eur'])} gross or {m(single['net_wear_eur'])} after the same wear. The headline uses the P50 reference because it isolates
the hedge rule from the forecast. The rest of the battery value comes from owning the asset and running an optimiser,
which the D-7 desk also captures ({k['naive_oracle_capture_pct']:.1f}% of the perfect-foresight oracle, against
{k['oracle_capture_pct']:.1f}% with the forecast).

## Deliverables

| File | What it is |
|---|---|
| `notebooks/DE_LU_Energy_Forecasting_and_Gemini_Trading_Copilot.ipynb` | Modular, fully executed narrative notebook (imports `src/`) |
| `notebooks/Standalone_Submission_Notebook.ipynb` | Single-file version that reruns the whole pipeline without `src/` |
| `deliverables/Executive_Presentation_Energy_AI_Trading.pptx` | 12-slide 16:9 executive deck (first version) |
| `deliverables/Executive_Presentation_Energy_AI_Trading_v2_STE80.pptx` | 14-slide deck in plain technical English, with a market primer |
| `deliverables/Interactive_Energy_Trading_Gemini_Simulator.html` | Offline single-file what-if simulator with optional live Gemini 4 analysis |
| `reports/metrics_summary.json` | Every reported number, read by the notebooks, deck and simulator |
| `reports/figures/` | The 14 figures at 300 DPI |

## Data hygiene and market-coupling causality

* {M['data']['raw_rows']:,} raw rows → {M['data']['clean_rows']:,} clean local hours (2019-2025); boundary rows outside the local calendar removed ({M['data']['D2_boundary_rows_dropped']}).
* Six market-data anomalies (D1–D6) handled causally, including the FBMC NTC regime change (NTC nulls kept as information), commodity warm-up gaps, {M['data']['D5_load_forecast_nulls']} TSO forecast gaps and the April 2023 nuclear phase-out.
* **Zero operational leakage:** all 62 realised/coupled columns (generation, cross-border flows, NTCs, commodities and the
  simultaneous EUPHEMIA neighbour prices) enter features only as values observed at or before D-1 10:00 Europe/Berlin.
  `tests/test_no_leakage.py` corrupts every value after the cutoff and proves the feature matrix is bit-for-bit unchanged.
* One exception: the first {bf['carbon_price_usd']} h (carbon) and {bf['gas_price_usd']} h (gas) of 2019 have no earlier value and are back-filled.
  They sit in the 14-day warm-up before training starts on 15 January 2019 and reach the features only through a few
  mid-January lag values.

## Model scoreboards (2025 holdout, quarterly expanding refits with a 48 h embargo)

**Demand (MW)**

| Model | MAE | RMSE |
|---|---|---|
{rows(dh, 'MW', ',.0f')}

**Price (€/MWh)**

| Model | MAE | RMSE |
|---|---|---|
{rows(ph, '€', '.2f')}

**On anchoring.** {af.get('note', '')}

## Gemini 4 briefings (reference days of 2025)

| Delivery day | Scenario | Desk regime | Tail-risk severity | Guardrails | Memo |
|---|---|---|---|---|---|
{days}

The copilot uses only the modern `google-genai` SDK: `client.decisions.create(model="{gem['models']['decision']}")` on `v1beta`
for calibrated regime / load-shift / severity decisions and `client.interactions.create(...)` on `v1` with a
JSON-schema-constrained `ProcurementAdvisoryMemo`. The memo writer fails over in order
({' → '.join(f'`{m}`' for m in gem['models'].get('reasoning_failover', [gem['models']['reasoning']]))}): a model that answers
429, 503 or times out hands over to the next, and every draft still goes through the same guardrails. Every memo goes through the {n_checks} checks of `verify_trading_memo_guardrails`:
EPEX price limits {C.EPEX_MIN_PRICE:,.0f} to {C.EPEX_MAX_PRICE:,.0f} €/MWh, the conformal volume band, τ between 0.10 and 0.90, a €1,500/MWh floor on
scarcity hedges, plain-language prose, battery power, and the battery plan hour by hour (state of charge between empty and
full, back to the start level at midnight). The memo's block flex values are averages for reading, not execution orders:
they must match the hourly MILP plan within 1 MW, and the battery executes the hourly plan. A last check traces every
figure in the prose (headline included) to the packet, the risk gate or the memo's own orders. It confirms that each
figure exists in the verified inputs, not that the sentence uses it with the right meaning. Without an API key the pipeline serves the cached briefings
(`reports/gemini_cached_briefings.json`) or a rule-based desk memo; `scripts/refresh_gemini.py` rewrites the four
reference memos from the stored packets, and `scripts/refresh_decisions.py` recomputes the battery, the hedge and the
memos from the saved 2025 forecasts. Neither script re-trains a model.

## Known limits

* **Final-day information.** The 1,000 MW scaling mean ({M['data']['national_mean_load_mw']:,.2f} MW) and the ensemble weights use all
  of 31 December 2024, including the hours after the 10:00 cutoff for 1 January 2025. The effect on one six-year mean is
  negligible, but the clean fix freezes both at the cutoff. It needs a re-training run and is not done yet.
* **Embargo in local days.** The 48-hour gap is set in local delivery days, so it is 47 h in UTC for the April refit.
* **Forecast vintages.** The dataset has no publication times for the weather and TSO forecasts. The pipeline assumes
  they are known by 10:00 on D-1; a production run needs archives with publication times.
* **One validation period.** Feature selection, ensemble weights and the internal scores share the 2023-2024 folds.
  2025 is the only period outside them.
* **Conformal rank.** The quantile of the conformity scores uses "higher" interpolation, which can take the next rank.
  The bands are then slightly wider than the exact split-conformal rank.
* **Imbalance cost.** The hedge is scored with a parametric cost model, not settled reBAP prices.

## How to run

```powershell
uv venv --python 3.12
uv sync
copy .env.example .env    # optional: add GEMINI_API_KEY for live briefings
uv run python scripts/run_pipeline.py          # data → features → engines 1-4 → metrics → 14 figures
uv run python scripts/build_notebook.py        # builds and executes both notebooks
uv run python scripts/build_presentation.py    # 12-slide deck with overlap audit
uv run python scripts/build_dashboard.py       # offline HTML simulator
uv run python scripts/build_readme.py          # this README
uv run python scripts/build_presentation_v2.py # 14-slide plain-English deck
uv run python scripts/refresh_gemini.py        # optional: rewrite the four Gemini memos, no re-training
uv run python scripts/refresh_decisions.py     # optional: recompute battery, hedge and memos, no re-training
uv run python scripts/package_submission.py    # copy the three deliverables into submission_email_ready/
uv run pytest                                  # data quality, leakage, models/OR, secrets scan
```

The dataset is downloaded automatically into `data/raw/` (kagglehub, or the public Kaggle API v1 HTTPS endpoint).
The API key is read only from `.env` (git-ignored) and is never printed, logged or written to any output;
`tests/test_security_no_secrets.py` scans every generated deliverable.

Measured pipeline runtime on a CPU laptop with cached Optuna parameters and cached feature selection:
**{rt.get('total', float('nan')) / 60:.1f} minutes**; the 4 quarterly refits × 5 learners and the TreeSHAP pass dominate.

## Repository layout

```
src/            config, data loading, causal cleaning, features, validation, econometrics,
                ML core (learners, CQR, DM test), demand & price engines, MILP/hedge decision engine,
                SHAP explainability, Gemini advisor, plotting
scripts/        run_pipeline, build_notebook, build_presentation, build_dashboard, build_readme
tests/          data quality, no-leakage proof, models & operations research, secrets scan
reports/        metrics_summary.json, cached Gemini briefings, feature selection, tuned parameters, figures
deliverables/   executive deck and HTML simulator
notebooks/      modular and standalone executed notebooks
```
"""
    out = ROOT / "README.md"
    out.write_text(text, encoding="utf-8")
    print(f"README written ({len(text):,} chars)")
    return out


if __name__ == "__main__":
    build()
