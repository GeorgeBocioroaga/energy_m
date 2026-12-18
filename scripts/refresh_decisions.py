"""Recompute Engine 3 (battery and hedge) and Engine 4 (Gemini memos) from the saved 2025 forecasts.

No model is re-trained. The script reads the 2025 predictions, the SHAP values and the figure context that
the last full run of ``scripts/run_pipeline.py`` wrote, then:

1. re-runs the Pillar 2 hedge with the static benchmark quantile fixed from 2024 data (ex ante);
2. rebuilds the Engine 3 money block of ``reports/metrics_summary.json`` with each reference point named;
3. rebuilds the four Gemini context packets (now with the hourly battery plan) and their memos;
4. redraws the figures.

Pillar 1 (the battery MILP) is not re-solved: its dispatch signal was chosen on the Sep-Dec 2024 validation
fold, which only the full pipeline holds, and nothing in this refresh changes it.

    uv run python scripts/refresh_decisions.py
    uv run python scripts/refresh_decisions.py --refresh-gemini --no-figures
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.decision_engine import (  # noqa: E402
    engine3_kpis, ex_ante_static_tau, financial_summary, run_pillar2, sensitivity_matrix,
)
from src.explainability import daily_top_drivers  # noqa: E402
from src.gemini_advisor import build_context_packet, run_briefings, select_iconic_days, summarize_briefings  # noqa: E402
from src.validation import holdout_refit_report  # noqa: E402

FIGURE_CONTEXT_PATH = C.PROCESSED_DIR / "figure_context.pkl"
HOLDOUT_NOTE = ("2025 (8,760 h), quarterly expanding refits: each refit also trains on the 2025 hours before its "
                "quarter, with a 48 h embargo")
LOG = logging.getLogger("refresh_decisions")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh-gemini", action="store_true", help="force fresh live Gemini calls")
    ap.add_argument("--no-figures", action="store_true", help="skip the figure redraw")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    with open(FIGURE_CONTEXT_PATH, "rb") as fh:
        ctx = pickle.load(fh)
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    pred = pd.read_parquet(C.PREDICTIONS_PATH).sort_values("ts_utc").reset_index(drop=True)
    clean = pd.read_parquet(C.CLEAN_DATA_PATH)
    national_mean = metrics["data"]["national_mean_load_mw"]

    # ------------------------------------------------------------------ Engine 3
    tau_2024 = ex_ante_static_tau(clean.loc[clean["ts_local"].dt.year == C.TEST_YEAR - 1, "price_eur_mwh"].to_numpy())
    tau, p2 = run_pillar2(pred, national_mean, static_tau=tau_2024)
    old_p2 = metrics["financials"]["pillar2_quantile_hedge"]
    assert np.allclose(tau.to_numpy(), pred["hedge_tau"].to_numpy()), "hedge tau differs from the saved run"
    assert abs(p2["summary"]["annual_saving_eur"] - old_p2["annual_saving_eur"]) < 1.0, "hedge saving differs from the saved run"
    sens = sensitivity_matrix(pred, national_mean)
    p1 = metrics["financials"]["pillar1_spot_arbitrage"]
    fin = financial_summary(p1, p2["summary"], sens, metrics["financials"]["asset"])
    metrics["financials"] = fin
    metrics["headline_kpis"].update(engine3_kpis(fin))
    metrics["project"]["holdout"] = HOLDOUT_NOTE
    F = pd.read_parquet(C.FEATURE_STORE_PATH)
    metrics["holdout_refits"] = holdout_refit_report(F)
    forensic = json.loads(C.FORENSIC_REPORT_PATH.read_text(encoding="utf-8"))
    metrics["data"]["D4_warmup_backfilled_hours"] = forensic["D4_warmup_backfilled_hours"]
    LOG.info("static tau fixed from 2024: %.4f (2025 mean of the dynamic tau: %.4f)", tau_2024, p2["summary"]["mean_tau"])
    LOG.info("hedge saving %.0f EUR = static tau %.0f + regime switching %.0f", p2["summary"]["annual_saving_eur"],
             p2["summary"]["static_tau_saving_eur"], p2["summary"]["dynamic_regime_uplift_eur"])

    # ------------------------------------------------------------------ Engine 4
    F25 = F[F["delivery_date"].dt.year == C.TEST_YEAR]
    shap_p, cols = ctx["shap_price"], ctx["price_cols"]
    alpha = p2["summary"]["scale_alpha"]
    packets = {}
    for scen, day in select_iconic_days(pred, F25).items():
        m = (pred["delivery_date"] == day).to_numpy()
        packets[scen] = build_context_packet(pred[m], F25[F25["delivery_date"] == day],
                                             daily_top_drivers(shap_p, cols, m, 5), scen, alpha)
    gem = run_briefings(packets, refresh=args.refresh_gemini)
    metrics["gemini"] = summarize_briefings(gem)
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    ctx.update({"metrics": metrics, "gemini": gem, "p2_daily": p2["daily"]})
    with open(FIGURE_CONTEXT_PATH, "wb") as fh:
        pickle.dump(ctx, fh)
    if not args.no_figures:
        from src.plotting import generate_all_figures

        generate_all_figures(ctx)
    for k, b in gem["briefings"].items():
        a = b["guardrail_audit"]
        LOG.info("%-26s %s  %-16s %-22s %d/%d checks", k, b["packet"]["delivery_date"], b["mode"],
                 b.get("reasoning_model_used") or "-", sum(c["passed"] for c in a["checks"]), len(a["checks"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
