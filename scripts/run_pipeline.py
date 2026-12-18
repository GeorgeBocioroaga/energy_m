"""Master orchestrator: data -> features -> 4 engines -> audited JSON artefacts -> 14 figures.

Usage::

    uv run python scripts/run_pipeline.py [--retune] [--reselect] [--refresh-gemini] [--no-figures]

Outputs (all paths relative to the project root):
    data/processed/features_de_lu_2019_2025.parquet, data/processed/forensic_audit_report.json
    reports/metrics_summary.json, reports/predictions_2025_hourly.parquet,
    reports/gemini_cached_briefings.json, reports/feature_selection.json, reports/tuned_params.json,
    reports/figures/fig01..fig14 (300 DPI)
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.decision_engine import run_pillar1, run_pillar2, sensitivity_matrix  # noqa: E402
from src.econometrics import acf_pacf, ljung_box, stationarity_tests, stl_decomposition  # noqa: E402
from src.explainability import daily_top_drivers, error_heatmap, global_importance, hourly_top_drivers, shap_ensemble  # noqa: E402
from src.features import build_features, feature_columns, run_three_stage_selection, save_selection  # noqa: E402
from src.gemini_advisor import build_context_packet, run_briefings, select_iconic_days, summarize_briefings  # noqa: E402
from src.ml_core import set_global_seed  # noqa: E402
from src.models_demand import run_demand_engine  # noqa: E402
from src.models_price import run_price_engine  # noqa: E402
from src.preprocessing import build_clean_dataset  # noqa: E402
from src.validation import walk_forward_folds  # noqa: E402

FIGURE_CONTEXT_PATH = C.PROCESSED_DIR / "figure_context.pkl"
SELECTION_PATH = C.REPORTS_DIR / "feature_selection.json"
TUNED_PATH = C.REPORTS_DIR / "tuned_params.json"
LOG = logging.getLogger("pipeline")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    raise TypeError(type(o))


def stage(name: str, t0: float, timings: dict) -> float:
    now = time.time()
    timings[name] = round(now - t0, 1)
    LOG.info("%-34s %6.1f s", name, now - t0)
    return now


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--retune", action="store_true", help="re-run the Optuna searches (ignore cache)")
    ap.add_argument("--reselect", action="store_true", help="re-run the 3-stage feature selection")
    ap.add_argument("--refresh-gemini", action="store_true", help="force fresh live Gemini calls")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    C.ensure_dirs()
    set_global_seed()
    timings: dict[str, float] = {}
    T0 = t = time.time()

    # ---------------------------------------------------------------- Wave 1-2: data & features
    clean = build_clean_dataset()
    forensic = json.loads(C.FORENSIC_REPORT_PATH.read_text(encoding="utf-8"))
    F = build_features(clean)
    F.to_parquet(C.FEATURE_STORE_PATH, index=False)
    t = stage("data_and_features", t, timings)

    cands = feature_columns(F)
    sel = json.loads(SELECTION_PATH.read_text(encoding="utf-8")) if SELECTION_PATH.exists() else None
    if args.reselect or sel is None or sorted(sel["price"]["ranking"]) != sorted(cands):
        sel = run_three_stage_selection(F, clean, walk_forward_folds(F))
        save_selection(sel)
    t = stage("feature_selection", t, timings)

    # econometric suite (2019-2024 training history)
    hist = (F["delivery_date"] >= "2019-01-15") & (F["delivery_date"] <= "2024-12-31")
    price_resid = (F["y_price"] - F["price_anchor_7d_cutoff"])[hist]
    stat = [
        stationarity_tests(F.loc[hist, "y_price"], "price_eur_mwh (raw)"),
        stationarity_tests(price_resid, "price_residual (7d anchor)"),
        stationarity_tests(F.loc[hist, "y_load"], "load_actual_mw (raw)"),
        stationarity_tests((F["y_load"] - F["load_forecast_mw"])[hist], "tso_residual (load - TSO forecast)"),
    ]
    daily_price = F.groupby("delivery_date")["y_price"].mean()
    stl = stl_decomposition(daily_price.loc["2019-01-01":"2025-12-31"])
    acf_raw = acf_pacf(F.loc[hist, "y_price"], nlags=168)
    acf_res = acf_pacf(price_resid, nlags=168)
    econ = {
        "stationarity": stat,
        "ljung_box_price_residual": ljung_box(price_resid),
        "spearman_resload_price_2023_2025": float(
            F.loc[F["delivery_date"] >= "2023-01-01", ["residual_load_forecast_mw", "y_price"]].corr(method="spearman").iloc[0, 1]),
        "pearson_resload_price_2023_2025": float(
            F.loc[F["delivery_date"] >= "2023-01-01", ["residual_load_forecast_mw", "y_price"]].corr().iloc[0, 1]),
    }
    t = stage("econometrics", t, timings)

    # ---------------------------------------------------------------- Wave 3-4: engines 1 & 2
    tuned = json.loads(TUNED_PATH.read_text(encoding="utf-8")) if TUNED_PATH.exists() and not args.retune else {}
    dem = run_demand_engine(F, clean, sel["load"]["final_features"], tuned=tuned.get("load"))
    t = stage("engine1_demand", t, timings)
    pri = run_price_engine(F, clean, sel["price"]["final_features"], tuned=tuned.get("price"))
    t = stage("engine2_price", t, timings)
    TUNED_PATH.write_text(json.dumps({"load": dem["tuned"], "price": pri["tuned"]}, indent=2), encoding="utf-8")

    pred = dem["predictions"].merge(
        pri["predictions"].drop(columns=["delivery_date", "hour_local"]), on="ts_utc", how="inner"
    ).sort_values("ts_utc").reset_index(drop=True)
    assert len(pred) == 8760

    # ---------------------------------------------------------------- Wave 5: engine 3
    pred, p1 = run_pillar1(pred, pri["validation"])
    tau, p2 = run_pillar2(pred, forensic["national_mean_load_mw"])
    pred["hedge_tau"] = tau.values
    pred["portfolio_load_mw"] = p2["summary"]["scale_alpha"] * pred["y_load"]
    pred["bid_p50_mw"], pred["bid_dynamic_mw"] = p2["bid_p50"], p2["bid_dyn"]
    sens = sensitivity_matrix(pred, forensic["national_mean_load_mw"])
    daily_fin = pd.DataFrame({"pillar1_gain_eur": p1["daily"]["gain_eur"], "pillar1_oracle_eur": p1["daily"]["oracle_gain_eur"],
                              "pillar1_naive_eur": p1["daily"]["naive_gain_eur"],
                              "pillar2_saving_eur": p2["daily"]["saving"]})
    t = stage("engine3_milp_and_hedge", t, timings)

    # ---------------------------------------------------------------- explainability
    anchor_all = F["price_anchor_7d_cutoff"].to_numpy(dtype=float)
    ex_p = shap_ensemble(pri["runs"], dict(zip(pri["members"], pri["weights"])), F, pri["cols"], pri["segments"],
                         anchor_all, level_members={"direct", "cat_level"},
                         tree_members={"lgbm", "direct", "cat", "cat_level"})
    ex_d = shap_ensemble(dem["runs"], dict(zip(dem["members"], dem["weights"])), F, dem["cols"], dem["segments"],
                         F["load_forecast_mw"].to_numpy(dtype=float), tree_members={"lgbm", "cat"})
    order_p, order_d = np.argsort(ex_p["rows"]), np.argsort(ex_d["rows"])
    te_rows_p, shap_p = ex_p["rows"][order_p], ex_p["phi"][order_p]
    base_p, nontree_p = ex_p["base"][order_p], ex_p["non_tree"][order_p]
    te_rows_d, shap_d = ex_d["rows"][order_d], ex_d["phi"][order_d]
    recon = anchor_all[te_rows_p] + base_p + nontree_p + shap_p.sum(axis=1)
    flag_p = pred["price_M5_Flagship_Anchored_Ensemble_CQR"].to_numpy()
    shap_recon_err = float(np.max(np.abs(recon - flag_p)))
    assert shap_recon_err < 0.05, f"ensemble SHAP does not reconstruct the flagship ({shap_recon_err:.3f})"
    drivers = hourly_top_drivers(shap_p, pri["cols"], k=3)
    for c in drivers.columns:
        pred[f"price_{c}"] = drivers[c].values
    imp_p = global_importance(shap_p, pri["cols"])
    imp_d = global_importance(shap_d, dem["cols"])
    i_min, i_max = int(pred["y_price"].idxmin()), int(pred["y_price"].idxmax())
    waterfalls = {}
    for name, i in (("solar_cannibalization_min_price", i_min), ("dunkelflaute_max_price", i_max)):
        sv = shap_p[i]
        top = np.argsort(-np.abs(sv))[:10]
        waterfalls[name] = {
            "ts_local": str(pred.loc[i, "ts_local"]), "actual_price": float(pred.loc[i, "y_price"]),
            "anchor_7d": float(pred.loc[i, "price_anchor_7d_cutoff"]), "shap_base_value": float(base_p[i]),
            "non_tree_members": float(nontree_p[i]),
            "ensemble_reconstruction": float(recon[i]),
            "flagship_p50": float(pred.loc[i, "price_M5_Flagship_Anchored_Ensemble_CQR"]),
            "top_contributions": {pri["cols"][j]: float(sv[j]) for j in top},
        }
    heat_p = error_heatmap(pred["delivery_date"], pred["hour_local"].to_numpy(), pred["y_price"].to_numpy(),
                           pred["price_M5_Flagship_Anchored_Ensemble_CQR"].to_numpy())
    heat_d = error_heatmap(pred["delivery_date"], pred["hour_local"].to_numpy(), pred["y_load"].to_numpy(),
                           pred["load_M4_Flagship_Ensemble_CQR"].to_numpy())
    t = stage("explainability_shap", t, timings)

    # ---------------------------------------------------------------- engine 4: Gemini 4 copilot
    F25 = F[F["delivery_date"].dt.year == C.TEST_YEAR]
    days = select_iconic_days(pred, F25)
    alpha = p2["summary"]["scale_alpha"]
    packets = {}
    for scen, day in days.items():
        m = (pred["delivery_date"] == day).to_numpy()
        packets[scen] = build_context_packet(pred[m], F25[F25["delivery_date"] == day],
                                             daily_top_drivers(shap_p, pri["cols"], m, 5), scen, alpha)
    gem = run_briefings(packets, refresh=args.refresh_gemini)
    t = stage("engine4_gemini", t, timings)

    # ---------------------------------------------------------------- metrics summary
    dm, pm = dem["metrics"], pri["metrics"]
    fin = {
        "pillar1_spot_arbitrage": p1["summary"],
        "pillar2_quantile_hedge": p2["summary"],
        "sensitivity_matrix": sens,
        "combined_annual_value_eur": p1["summary"]["annual_gain_eur"] + p2["summary"]["annual_saving_eur"],
        "ml_alpha_vs_naive_desk_eur": p1["summary"]["ml_uplift_vs_naive_eur"] + p2["summary"]["annual_saving_eur"],
        "combined_net_wear_range_eur": [
            min(v["net_gain_eur"] for v in p1["summary"]["wear_sensitivity"].values()) + p2["summary"]["annual_saving_eur"],
            max(v["net_gain_eur"] for v in p1["summary"]["wear_sensitivity"].values()) + p2["summary"]["annual_saving_eur"]],
        "asset": {"power_mw": C.FLEX_POWER_MW, "capacity_mwh": C.FLEX_CAPACITY_MWH, "roundtrip_eff": C.FLEX_ROUNDTRIP_EFF,
                  "wear_cost_eur_mwh": C.WEAR_COST_EUR_MWH},
    }
    gem_summary = summarize_briefings(gem)
    y25 = forensic["annual_regimes"]["2025"]
    kpis = {
        "demand_mae_mw": dm["holdout_2025"]["M4_Flagship_Ensemble_CQR"]["mae"],
        "entsoe_mae_mw": dm["holdout_2025"]["B1_Official_ENTSOE_TSO"]["mae"],
        "naive_load_mae_mw": dm["holdout_2025"]["B0_Seasonal_Naive"]["mae"],
        "demand_improvement_vs_entsoe_pct": dm["improvement_vs_entsoe_pct"],
        "demand_dm_pvalue": dm["diebold_mariano"]["M4_vs_ENTSOE"]["p_value"],
        "demand_picp80_pct": 100 * dm["intervals_2025_calibrated"]["picp_80"],
        "price_mae_eur": pm["holdout_2025"]["M5_Flagship_Anchored_Ensemble_CQR"]["mae"],
        "naive_price_mae_eur": pm["holdout_2025"]["B0_Weekly_Naive"]["mae"],
        "unanchored_price_mae_eur": pm["holdout_2025"]["M2_Direct_LGBM_Unanchored"]["mae"],
        "price_improvement_vs_naive_pct": pm["improvement_vs_naive_pct"],
        "price_picp80_pct": 100 * pm["intervals_2025_calibrated"]["picp_80"],
        "neg_price_roc_auc": pm["classifiers"]["negative"]["roc_auc"],
        "spike_roc_auc": pm["classifiers"]["spike"]["roc_auc"],
        "pillar1_annual_eur": p1["summary"]["annual_gain_eur"],
        "pillar1_ci95_low_eur": p1["summary"]["bootstrap_ci95"][0],
        "pillar1_ci95_high_eur": p1["summary"]["bootstrap_ci95"][1],
        "oracle_capture_pct": p1["summary"]["oracle_capture_ratio_pct"],
        "pillar2_annual_eur": p2["summary"]["annual_saving_eur"],
        "pillar2_ci95_low_eur": p2["summary"]["bootstrap_ci95"][0],
        "pillar2_ci95_high_eur": p2["summary"]["bootstrap_ci95"][1],
        "combined_annual_eur": fin["combined_annual_value_eur"],
        "combined_net_wear_low_eur": fin["combined_net_wear_range_eur"][0],
        "combined_net_wear_high_eur": fin["combined_net_wear_range_eur"][1],
        "pillar1_naive_dispatch_eur": p1["summary"]["naive_dispatch_gain_eur"],
        "pillar1_ml_uplift_eur": p1["summary"]["ml_uplift_vs_naive_eur"],
        "pillar1_ml_uplift_ci95_low_eur": p1["summary"]["ml_uplift_bootstrap_ci95"][0],
        "naive_oracle_capture_pct": p1["summary"]["naive_oracle_capture_pct"],
        "pillar1_cycles": p1["summary"]["equivalent_full_cycles"],
        "pillar2_dynamic_uplift_eur": p2["summary"]["dynamic_regime_uplift_eur"],
        "pillar2_static_tau_eur": p2["summary"]["static_tau_saving_eur"],
        "ml_alpha_total_eur": fin["ml_alpha_vs_naive_desk_eur"],
        "nonpositive_hours_2025": y25["non_positive_hours"],
        "negative_hours_2025": y25["negative_hours"],
        "mean_price_2025": y25["mean_price"],
        "min_price_2025": y25["min_price"],
        "max_price_2025": y25["max_price"],
        "test_hours_2025": int(len(pred)),
    }
    summary = {
        "project": {"title": C.PROJECT_TITLE, "author": C.AUTHOR, "dataset": C.KAGGLE_DATASET_SLUG,
                    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": C.SEED,
                    "cutoff": "D-1 10:00 Europe/Berlin", "holdout": "2025 (8,760 h), quarterly expanding refits, 48 h embargo"},
        "headline_kpis": kpis,
        "data": {k: forensic[k] for k in ("raw_rows", "clean_rows", "D2_boundary_rows_dropped", "D3_ntc_nulls", "D3_ntc_null_pct",
                                          "D4_commodity_nulls_before", "D5_load_forecast_nulls", "D6_nuclear_phaseout",
                                          "annual_regimes", "national_mean_load_mw",
                                          "national_mean_load_all_years_mw")},
        "econometrics": econ,
        "feature_selection": {
            k: {"n_candidates": sel[k]["stage2"]["n_candidates"], "n_selected_shadow": sel[k]["stage2"]["n_selected"],
                "shadow_max_importance": sel[k]["stage2"]["shadow_max"], "final_k": sel[k]["final_k"],
                "ablation_cv_mae": sel[k]["stage3_ablation_mae"], "top10": sel[k]["ranking"][:10]}
            for k in ("load", "price")
        } | {"border_clusters_k4": sel["stage1_border_clustering"]["clusters_k4"]},
        "demand": dm,
        "price": pm,
        "financials": fin,
        "explainability": {"price_top15_mean_abs_shap": imp_p.head(15).to_dict(), "load_top15_mean_abs_shap": imp_d.head(15).to_dict(),
                           "waterfalls": waterfalls, "price_tree_weight_share": ex_p["tree_weight_share"],
                           "load_tree_weight_share": ex_d["tree_weight_share"], "price_reconstruction_max_abs_err": shap_recon_err},
        "gemini": gem_summary,
        "runtime_s": {},
    }
    pred.to_parquet(C.PREDICTIONS_PATH, index=False)
    C.METRICS_PATH.write_text(json.dumps(summary, indent=2, default=_jsonable), encoding="utf-8")
    t = stage("artefacts", t, timings)

    ctx = {
        "clean_subset": clean[["ts_utc", "ts_local", "delivery_date", "hour_local", "price_eur_mwh", "gas_price_usd",
                                              "load_actual_mw", "load_forecast_mw", "weather_temperature_2m_degc",
                                              "forecast_solar_mw", "gen_nuclear_mw", "post_nuclear_phaseout"]
                                             + [f"price_{z}_eur_mwh" for z in ["fr", "nl", "at", "pl", "cz", "dk_1", "dk_2", "be", "se_4"]]],
        "F_plot": F[["delivery_date", "hour_local", "y_price", "y_load", "residual_load_forecast_mw", "srmc_gas_proxy",
                     "price_anchor_7d_cutoff", "load_forecast_mw", "weather_temperature_2m_degc", "is_brueckentag",
                     "is_non_working_day", "is_de_holiday"]],
        "pred": pred, "selection": sel, "stl": stl, "acf_raw": acf_raw, "acf_res": acf_res,
        "shap_price": shap_p, "shap_load": shap_d, "price_cols": pri["cols"], "load_cols": dem["cols"],
        "X_price_2025": F.iloc[te_rows_p][pri["cols"]].to_numpy(), "X_load_2025": F.iloc[te_rows_d][dem["cols"]].to_numpy(),
        "heat_price": heat_p, "heat_load": heat_d, "daily_fin": daily_fin,
        "boot_p1": p1["summary"]["bootstrap_distribution_sample"], "boot_p2": p2["summary"]["bootstrap_distribution_sample"],
        "p2_daily": p2["daily"], "metrics": summary, "gemini": gem,
    }
    with open(FIGURE_CONTEXT_PATH, "wb") as fh:
        pickle.dump(ctx, fh)
    if not args.no_figures:
        from src.plotting import generate_all_figures

        generate_all_figures(ctx)
        t = stage("figures_300dpi", t, timings)
    timings["total"] = round(time.time() - T0, 1)
    summary["runtime_s"] = timings | {"engine1_internal": dm["timings_s"], "engine2_internal": pm["timings_s"]}
    C.METRICS_PATH.write_text(json.dumps(summary, indent=2, default=_jsonable), encoding="utf-8")
    LOG.info("Pipeline finished in %.1f s", timings["total"])
    return summary


if __name__ == "__main__":
    main()
