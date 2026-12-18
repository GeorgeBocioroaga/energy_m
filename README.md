# Day-Ahead European Power Forecasting & AI-Guided Procurement Optimization (EPEX SPOT DE-LU 2019-2025)

**George Bocioroagă · Senior Data Scientist** · Dataset: Kaggle [`williamdennis/de-lu-electricity-market`](https://www.kaggle.com/datasets/williamdennis/de-lu-electricity-market) · Out-of-time test year: **2025 (8,760 hours)**

## Summary

A German supplier with a 1,000 MW book and a ±100 MW / 400 MWh
flexible asset has to send its day-ahead EPEX SPOT DE-LU bids by 12:00 CET, knowing realised data only up to
**D-1 10:00 Europe/Berlin**. Judged on 2025, a year no model saw during training or tuning:

| | 2025 result | Benchmark |
|---|---|---|
| **Demand** (spline ridge, LightGBM, CatBoost and a 24h network; rolling CQR) | MAE **1,117 MW**, 42.5% lower (Diebold-Mariano p < 0.0001) | ENTSO-E day-ahead forecast 1,944 MW |
| **Price** (six-member blend; rolling CQR) | MAE **€12.07/MWh**, 63.2% lower than last week's price | last week's price €32.83 · best single model €12.13/MWh |
| **Hours at or below €0** (isotonic-calibrated LightGBM) | ROC-AUC **0.984** on 654 such hours | hours above €150: ROC-AUC 0.986 |
| **Uncertainty** (60-day rolling conformal) | P10–P90 coverage 80.2% (demand) / 81.4% (price) | nominal 80% |
| **Battery arbitrage** (HiGHS MILP) | **€13.81m** gross, 95% CI €12.33m to €15.30m; €9.77m after €10/MWh wear | same MILP on D-7 prices: €12.49m |
| **Quantile hedge** (newsvendor τ by regime) | **€1.48m** lower imbalance cost, 95% CI €1.14m to €1.85m | P50 bidding |
| **Gemini 4 copilot** | 4 reference-day memos, guardrails all passed | `gemini-decision-1` + `gemini-4-hydrogen` |

Total 2025 value is **€15.30m** gross, or €11.25m to €15.05m
net of battery wear (€10 down to €0.5/MWh per leg). Of that, **€2.81m** is forecasting alpha: the
arbitrage uplift over a naive-price desk (€1.33m) plus the hedge. The rest comes from owning the asset and
running an optimiser, which a naive desk would also capture (87.7% of the perfect-foresight oracle,
against 97.1% with the forecast).

## Deliverables

| File | What it is |
|---|---|
| `notebooks/DE_LU_Energy_Forecasting_and_Gemini_Trading_Copilot.ipynb` | Modular, fully executed narrative notebook (imports `src/`) |
| `notebooks/Standalone_Submission_Notebook.ipynb` | Single-file version that reruns the whole pipeline without `src/` |
| `deliverables/Executive_Presentation_Energy_AI_Trading.pptx` | 12-slide 16:9 executive deck |
| `deliverables/Interactive_Energy_Trading_Gemini_Simulator.html` | Offline single-file what-if simulator with optional live Gemini 4 analysis |
| `reports/metrics_summary.json` | Every reported number, read by the notebooks, deck and simulator |
| `reports/figures/` | The 14 figures at 300 DPI |

## Data hygiene and market-coupling causality

* 61,369 raw rows → 61,368 clean local hours (2019-2025); boundary rows outside the local calendar removed (1).
* Six market-data anomalies (D1–D6) handled causally, including the FBMC NTC regime change (NTC nulls kept as information), commodity warm-up gaps, 42 TSO forecast gaps and the April 2023 nuclear phase-out.
* **Zero operational leakage:** all 62 realised/coupled columns (generation, cross-border flows, NTCs, commodities and the
  simultaneous EUPHEMIA neighbour prices) enter features only as values observed at or before D-1 10:00 Europe/Berlin.
  `tests/test_no_leakage.py` corrupts every value after the cutoff and proves the feature matrix is bit-for-bit unchanged.

## Model scoreboards (2025 holdout, quarterly expanding refits with a 48 h embargo)

**Demand (MW)**

| Model | MAE | RMSE |
|---|---|---|
| `M4_Flagship_Ensemble_CQR` | 1,117 MW | 1,444 MW |
| `M2_Econometric_Spline_Ridge` | 1,170 MW | 1,535 MW |
| `Optuna_LGBM` | 1,183 MW | 1,528 MW |
| `M3_Deep_MultiHorizon_24h_Net` | 1,206 MW | 1,543 MW |
| `M1_Pure_Causal_LGBM_No_TSO` | 1,208 MW | 1,601 MW |
| `CatBoost_MAE` | 1,213 MW | 1,565 MW |
| `B1_Official_ENTSOE_TSO` | 1,944 MW | 2,470 MW |
| `B0_Seasonal_Naive` | 2,639 MW | 3,984 MW |

**Price (€/MWh)**

| Model | MAE | RMSE |
|---|---|---|
| `M5_Flagship_Anchored_Ensemble_CQR` | 12.07 € | 21.10 € |
| `M2_Direct_LGBM_Unanchored` | 12.13 € | 21.64 € |
| `Level_CatBoost` | 12.52 € | 21.06 € |
| `Optuna_LGBM_Anchored` | 13.54 € | 22.65 € |
| `M4_Anchored_CatBoost` | 14.04 € | 22.41 € |
| `M3_Deep_MultiHorizon_24h_PriceNet` | 15.00 € | 22.94 € |
| `M1_Econometric_Ridge` | 15.43 € | 23.42 € |
| `B0_Weekly_Naive` | 32.83 € | 49.33 € |

**On anchoring.** The 7-day anchor makes the target stationary, which the linear and neural members need; the tree models extrapolate well enough in level space, so the blend uses both and lets out-of-fold weights decide. Walk-forward CV MAE is 12.76 for the blend against 13.26 EUR/MWh for the best single model (level-space LightGBM). On 2025 the blend scores 12.07 vs 12.13 EUR/MWh MAE and 21.10 vs 21.64 RMSE; the MAE gap alone is not statistically significant (DM p = 0.49), but the blend is better on every error measure and across both validation periods.

## Gemini 4 briefings (reference days of 2025)

| Delivery day | Scenario | Desk regime | Tail-risk severity | Guardrails | Memo |
|---|---|---|---|---|---|
| 2025-05-11 | Solar negative cliff | Opportunistic Flex | 1.22 | 14/14 passed | live Gemini (`gemini-3.5-flash-lite`) |
| 2025-01-20 | Winter dunkelflaute peak | Scarcity Protocol | 2.56 | 14/14 passed | live Gemini (`gemini-3.5-flash-lite`) |
| 2025-10-24 | High wind export surge | Opportunistic Flex | 1.14 | 14/14 passed | live Gemini (`gemini-3.5-flash-lite`) |
| 2025-05-02 | German brueckentag | Opportunistic Flex | 1.94 | 14/14 passed | live Gemini (`gemini-3.5-flash-lite`) |

The copilot uses only the modern `google-genai` SDK: `client.decisions.create(model="gemini-decision-1")` on `v1beta`
for calibrated regime / load-shift / severity decisions and `client.interactions.create(...)` on `v1` with a
JSON-schema-constrained `ProcurementAdvisoryMemo`. The memo writer fails over in order
(`gemini-4-hydrogen` → `gemini-3.5-flash-lite`): a model that answers
429, 503 or times out hands over to the next, and every draft still goes through the same guardrails. Every memo is checked by `verify_trading_memo_guardrails`
(EPEX price limits -500 to 4,000 €/MWh, battery power and state-of-charge limits, conformal volume band, τ between 0.10 and 0.90,
a €1,500/MWh floor on scarcity hedges, and plain-language prose). Without an API key the pipeline serves the cached briefings
(`reports/gemini_cached_briefings.json`) or a rule-based desk memo; `scripts/refresh_gemini.py` rewrites the four
reference memos from the stored packets without re-training any model.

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
uv run python scripts/refresh_gemini.py        # optional: rewrite the four Gemini memos, no re-training
uv run python scripts/package_submission.py    # copy the three deliverables into submission_email_ready/
uv run pytest                                  # data quality, leakage, models/OR, secrets scan
```

The dataset is downloaded automatically into `data/raw/` (kagglehub, or the public Kaggle API v1 HTTPS endpoint).
The API key is read only from `.env` (git-ignored) and is never printed, logged or written to any output;
`tests/test_security_no_secrets.py` scans every generated deliverable.

Measured pipeline runtime on a CPU laptop with cached Optuna parameters and cached feature selection:
**14.0 minutes**; the 4 quarterly refits × 5 learners and the TreeSHAP pass dominate.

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
