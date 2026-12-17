"""Publication-grade figures (300 DPI) for the notebook, the executive deck and the README.

All numbers annotated on the charts are read from the pipeline context / ``metrics_summary.json``.
Run ``python -m src.plotting`` to regenerate the 14 figures from the cached figure context
without re-training any model.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from src.config import FIGURES_DIR, PALETTE, PROCESSED_DIR, QUANTILE_GRID  # noqa: E402

P = PALETTE
DPI = 300
FIG_FILES = {
    1: "fig01_market_regimes_2019_2025.png",
    2: "fig02_merit_order_s_curve.png",
    3: "fig03_duck_curve_and_negative_hours.png",
    4: "fig04_demand_thermodynamics_tso_bias.png",
    5: "fig05_econometrics_stl_stationarity.png",
    6: "fig06_feature_selection_ablation.png",
    7: "fig07_demand_benchmark_and_cqr_fan.png",
    8: "fig08_price_quantiles_extremes_2025.png",
    9: "fig09_negative_price_roc_calibration.png",
    10: "fig10_milp_bess_arbitrage_dispatch.png",
    11: "fig11_cumulative_pnl_and_bootstrap.png",
    12: "fig12_shap_global_and_dependence.png",
    13: "fig13_shap_waterfalls_case_studies.png",
    14: "fig14_error_forensics_heatmap.png",
}
PRETTY = {
    "residual_load_forecast_mw": "Residual load forecast",
    "price_anchor_7d_cutoff": "7-day price anchor",
    "srmc_gas_proxy": "SRMC gas proxy",
    "interaction_resload_x_srmc": "Residual load × SRMC gas",
    "neg_hours_count_7d_cutoff": "Non-positive hours (7d)",
    "price_profile_7d_vs_anchor": "Same-hour profile vs anchor",
    "resid_vs_daily_mean_mw": "Residual load vs daily mean",
    "ren_penetration_pct": "Renewable penetration",
    "price_max_7d_cutoff": "Max price (7d)",
    "price_min_7d_cutoff": "Min price (7d)",
    "forecast_solar_mw": "Solar forecast",
    "solar_share_pct": "Solar share of load",
    "daily_min_residual_load_mw": "Daily min residual load",
    "daily_max_residual_load_mw": "Daily max residual load",
    "price_diff_lag48": "Price lag 48h vs anchor",
    "tso_bias_28d_hour_mean": "TSO bias (28d, same hour)",
    "tso_bias_7d_hour_mean": "TSO bias (7d, same hour)",
    "tso_bias_24h_cutoff": "TSO bias (24h to cutoff)",
    "load_forecast_mw": "TSO load forecast",
    "daily_mean_temp_degc": "Daily mean temperature",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " ").replace(" mw", " (MW)").replace(" pct", " %"))


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": DPI, "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.labelsize": 10, "axes.edgecolor": "#94A3B8",
        "axes.labelcolor": P["navy"], "axes.titlecolor": P["navy"], "xtick.color": "#334155", "ytick.color": "#334155",
        "axes.grid": True, "grid.color": P["grid"], "grid.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8.5, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.titlelocation": "left", "axes.axisbelow": True,
    })


def _save(fig, num: int, suptitle: str | None = None) -> Path:
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=13.5, fontweight="bold", color=P["navy"])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / FIG_FILES[num]
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _box(ax, text, loc=(0.02, 0.96), fs=8.5):
    ax.text(*loc, text, transform=ax.transAxes, va="top", ha="left", fontsize=fs, color=P["navy"],
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=P["grid"], alpha=0.95))


# ============================================================================ figures
def fig01(ctx):
    c, m = ctx["clean_subset"], ctx["metrics"]
    daily = c.groupby("delivery_date").agg(price=("price_eur_mwh", "mean"), gas=("gas_price_usd", "mean"))
    fig = plt.figure(figsize=(12.5, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(daily.index, daily["price"], color=P["blue"], lw=0.6, alpha=0.55, label="Daily mean DA price")
    ax.plot(daily.index, daily["price"].rolling(30).mean(), color=P["navy"], lw=1.6, label="30-day rolling mean")
    ax.set_ylabel("EUR/MWh")
    ax2 = ax.twinx()
    ax2.plot(daily.index, daily["gas"], color=P["amber"], lw=1.2, label="Gas price (USD, right)")
    ax2.set_ylabel("Gas (USD)", color=P["amber"])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ph = pd.Timestamp("2023-04-15 23:00")
    ax.axvline(ph, color=P["coral"], ls="--", lw=1.2)
    ax.annotate("15 Apr 2023\nNuclear phase-out", xy=(ph, daily["price"].max() * 0.82), xytext=(pd.Timestamp("2023-09-01"), daily["price"].max() * 0.85),
                fontsize=8.5, color=P["coral"], arrowprops=dict(arrowstyle="->", color=P["coral"]))
    ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"), color=P["band_fill"], alpha=0.18)
    ax.text(pd.Timestamp("2025-02-01"), daily["price"].max() * 0.93, "2025 out-of-time\nholdout", fontsize=8.5, color=P["blue"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3)
    ax.set_title("(a) DE-LU day-ahead price & gas: crisis, normalisation and the post-nuclear regime")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    reg = m["data"]["annual_regimes"]
    years = sorted(reg)
    neg = [reg[y]["negative_hours"] for y in years]
    spk = [reg[y]["spike_hours_gt_200"] for y in years]
    for k, (vals, title, col) in enumerate([(neg, "(b) Hours with negative price (< 0 EUR/MWh)", P["violet"]),
                                            (spk, "(c) Scarcity hours (> 200 EUR/MWh)", P["coral"])]):
        a = fig.add_subplot(gs[1, k])
        colors = [col if y == "2025" else "#CBD5E1" for y in years]
        bars = a.bar(np.arange(len(years)), vals, color=colors)
        a.set_xticks(np.arange(len(years)), [str(y) for y in years])
        a.bar_label(bars, labels=[f"{v:,}" for v in vals], fontsize=8, padding=2)
        a.set_title(title)
        a.set_ylim(0, max(vals) * 1.18)
        a.set_ylabel("hours / year")
    return _save(fig, 1, "Fig 1 · Seven market regimes in seven years (EPEX SPOT DE-LU 2019-2025)")


def fig02(ctx):
    F, m = ctx["F_plot"], ctx["metrics"]
    d = F[F["delivery_date"] >= "2023-01-01"].dropna(subset=["srmc_gas_proxy"])
    fig, ax = plt.subplots(figsize=(11.5, 6.4), constrained_layout=True)
    hb = ax.hexbin(d["residual_load_forecast_mw"] / 1000, d["y_price"], C=d["srmc_gas_proxy"], reduce_C_function=np.mean,
                   gridsize=70, cmap="viridis", mincnt=3, linewidths=0)
    cb = fig.colorbar(hb, ax=ax, pad=0.01)
    cb.set_label("Mean SRMC gas proxy (cutoff)")
    ax.axhspan(-500, 0, color=P["violet"], alpha=0.08)
    ax.axhspan(200, 1000, color=P["coral"], alpha=0.07)
    bins = np.arange(-25, 75, 2.5)
    gb = d.assign(b=pd.cut(d["residual_load_forecast_mw"] / 1000, bins)).groupby("b", observed=True)["y_price"]
    g = gb.median()[gb.size() >= 100]  # only well-populated bins
    ax.plot([i.mid for i in g.index], g.values, color=P["coral"], lw=2.4, label="Median price by residual-load bin (S-curve)")
    ax.set_ylim(-260, 650)
    ax.set_xlabel("Residual load forecast = load - (solar + wind) forecast (GW)")
    ax.set_ylabel("Day-ahead price (EUR/MWh)")
    ax.text(0.30, 0.03, "Solar/wind cannibalisation zone (< 0 EUR)", transform=ax.transAxes, color=P["violet"], fontsize=9, fontweight="bold")
    ax.text(0.01, 0.80, "Dunkelflaute scarcity zone (> 200 EUR)", transform=ax.transAxes, color=P["coral"], fontsize=9, fontweight="bold")
    e = m["econometrics"]
    _box(ax, f"2023-2025 hourly, n = {len(d):,}\nPearson r = {e['pearson_resload_price_2023_2025']:.3f}\n"
             f"Spearman ρ = {e['spearman_resload_price_2023_2025']:.3f}", loc=(0.70, 0.30))
    ax.legend(loc="upper left")
    ax.set_title("Residual load is the merit-order state variable; gas sets the slope of the upper branch")
    return _save(fig, 2, "Fig 2 · The merit-order S-curve (2023-2025)")


def fig03(ctx):
    pred = ctx["pred"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.15]})
    mon = pd.to_datetime(pred["delivery_date"]).dt.month
    seasons = {"Winter (DJF)": [12, 1, 2], "Spring (MAM)": [3, 4, 5], "Summer (JJA)": [6, 7, 8], "Autumn (SON)": [9, 10, 11]}
    cols = [P["navy"], P["emerald"], P["amber"], P["violet"]]
    for (name, ms), col in zip(seasons.items(), cols):
        prof = pred[mon.isin(ms)].groupby("hour_local")["y_price"].mean()
        axes[0].plot(prof.index, prof.values, marker="o", ms=3, lw=2, color=col, label=name)
    axes[0].axhline(0, color="#94A3B8", lw=0.8)
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set_xlabel("Delivery hour (Europe/Berlin)")
    axes[0].set_ylabel("Mean DA price 2025 (EUR/MWh)")
    axes[0].set_title("(a) The 2025 duck curve deepens from spring to summer")
    axes[0].legend(loc="lower left", ncol=2)
    hm = pred.assign(month=mon, neg=(pred["y_price"] <= 0).astype(float)).pivot_table(index="month", columns="hour_local", values="neg")
    cmap = LinearSegmentedColormap.from_list("v", ["#FFFFFF", "#DDD6FE", P["violet"], "#3B0764"])
    im = axes[1].imshow(hm.values, aspect="auto", cmap=cmap, vmin=0, vmax=max(0.6, float(np.nanmax(hm.values))))
    axes[1].set_yticks(range(12), MONTHS)
    axes[1].set_xticks(range(0, 24, 2), range(0, 24, 2))
    axes[1].set_xlabel("Delivery hour")
    axes[1].grid(False)
    cb = fig.colorbar(im, ax=axes[1], pad=0.01)
    cb.set_label("Empirical P(price ≤ 0)")
    n = int((pred["y_price"] <= 0).sum())
    axes[1].set_title(f"(b) {n} non-positive hours in 2025 cluster at 10-16 h, Apr-Sep")
    return _save(fig, 3, "Fig 3 · Solar cannibalisation: duck curve & negative-price map (2025)")


def fig04(ctx):
    F = ctx["F_plot"]
    d = F[F["delivery_date"] >= "2023-01-01"]
    daily = d.groupby("delivery_date").agg(load=("y_load", "mean"), temp=("weather_temperature_2m_degc", "mean"),
                                          nwd=("is_non_working_day", "max"), bt=("is_brueckentag", "max"), hol=("is_de_holiday", "max"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.3), constrained_layout=True)
    ax = axes[0]
    wd = daily[daily["nwd"] == 0]
    ax.scatter(wd["temp"], wd["load"] / 1000, s=9, color=P["blue"], alpha=0.45, label="Working days")
    nw = daily[(daily["nwd"] == 1) & (daily["bt"] == 0)]
    ax.scatter(nw["temp"], nw["load"] / 1000, s=9, color="#94A3B8", alpha=0.6, label="Weekends & holidays")
    bt = daily[daily["bt"] == 1]
    ax.scatter(bt["temp"], bt["load"] / 1000, s=40, color=P["coral"], marker="D", label="Brückentage (bridge days)")
    z = np.polyfit(wd["temp"], wd["load"] / 1000, 2)
    xs = np.linspace(daily["temp"].min(), daily["temp"].max(), 100)
    ax.plot(xs, np.polyval(z, xs), color=P["navy"], lw=2, label="Quadratic U-curve (working days)")
    ax.set_xlabel("Daily mean temperature (°C)")
    ax.set_ylabel("Daily mean load (GW)")
    ax.set_title("(a) Thermal U-curve & the calendar gap (2023-2025)")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    e = (F["y_load"] - F["load_forecast_mw"])
    yr = F["delivery_date"].dt.year
    for y, col in zip([2023, 2024, 2025], [P["slate"], P["amber"], P["coral"]]):
        g = e[yr == y].groupby(F["hour_local"][yr == y])
        ax.plot(g.mean().index, g.mean().values / 1000, color=col, lw=2, label=f"{y} mean error")
        ax.fill_between(g.mean().index, g.quantile(0.25).values / 1000, g.quantile(0.75).values / 1000, color=col, alpha=0.12)
    ax.axhline(0, color="#94A3B8", lw=0.8)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Delivery hour")
    ax.set_ylabel("Actual - ENTSO-E forecast (GW)")
    ax.set_title("(b) Systematic, hour-dependent and drifting TSO bias (IQR shaded)")
    ax.legend(loc="lower right")
    return _save(fig, 4, "Fig 4 · Demand thermodynamics & the exploitable ENTSO-E forecast bias")


def fig05(ctx):
    stl, m, F = ctx["stl"], ctx["metrics"], ctx["F_plot"]
    st = {s["series"]: s for s in m["econometrics"]["stationarity"]}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(stl.index, stl["observed"], color="#94A3B8", lw=0.6, label="Observed daily mean")
    ax.plot(stl.index, stl["trend"], color=P["navy"], lw=1.8, label="STL trend")
    ax.set_title("(a) STL: trend component (robust, weekly period)")
    ax.set_ylabel("EUR/MWh")
    ax.legend(loc="upper right")
    ax = axes[0, 1]
    ax.plot(stl.index, stl["resid"], color=P["coral"], lw=0.5, alpha=0.7, label="Remainder")
    ax.plot(stl.index, stl["seasonal"], color=P["emerald"], lw=0.6, label="Weekly seasonal")
    ax.set_title("(b) STL: weekly seasonality & heavy-tailed remainder")
    ax.legend(loc="upper right")
    d = F[(F["delivery_date"] >= "2024-01-01") & (F["delivery_date"] <= "2024-12-31")]
    for ax, series, key, col, title in [
        (axes[1, 0], d["y_price"], "price_eur_mwh (raw)", P["blue"], "(c) Raw hourly price 2024"),
        (axes[1, 1], d["y_price"] - d["price_anchor_7d_cutoff"], "price_residual (7d anchor)", P["emerald"], "(d) 7-day-anchor residual 2024 (model target)"),
    ]:
        ax.plot(d["delivery_date"] + pd.to_timedelta(d["hour_local"], unit="h"), series, color=col, lw=0.35)
        s = st[key]
        _box(ax, f"ADF p {'< 0.001' if s['adf_pvalue'] < 1e-3 else '= ' + format(s['adf_pvalue'], '.3f')}  (H0: unit root)\nKPSS p = {s['kpss_pvalue']:.2f}  (H0: stationary)\n"
                 f"Verdict 2019-2024: {s['verdict']}", loc=(0.02, 0.97))
        ax.set_title(title)
        ax.set_ylabel("EUR/MWh")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    return _save(fig, 5, "Fig 5 · Econometric foundation: decomposition & the stationary 7-day-anchor residual")


def fig06(ctx):
    from scipy.cluster.hierarchy import dendrogram

    sel = ctx["selection"]
    st1 = sel["stage1_border_clustering"]
    fig = plt.figure(figsize=(13, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.8, 1.2], height_ratios=[1.6, 1])
    ax = fig.add_subplot(gs[:, 0])
    dendrogram(np.array(st1["linkage"]), labels=st1["labels"], orientation="left", ax=ax, color_threshold=0.25,
               above_threshold_color="#94A3B8")
    ax.set_xlabel("1 - |Spearman ρ| (average linkage)")
    ax.set_title("(a) Stage 1: clustering of DE + 9 coupled zones")
    ax.grid(False)
    ax = fig.add_subplot(gs[0, 1])
    imp = pd.Series(sel["price"]["stage2"]["importance_mean"])
    top = imp.drop([c for c in imp.index if c.startswith("shadow")]).head(18)
    sh = imp[[c for c in imp.index if c.startswith("shadow")]]
    show = pd.concat([top, sh]).sort_values()
    colors = [P["coral"] if c.startswith("shadow") else P["blue"] for c in show.index]
    ax.barh([pretty(c) for c in show.index], show.values, color=colors)
    ax.axvline(sel["price"]["stage2"]["shadow_max"], color=P["coral"], ls="--", lw=1)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlabel("OOF permutation importance (Δ MAE, EUR/MWh)")
    ax.set_title(f"(b) Stage 2 (price): {sel['price']['stage2']['n_selected']}/{sel['price']['stage2']['n_candidates']} features beat the best of 3 Gaussian shadows")
    ax = fig.add_subplot(gs[1, 1])
    for key, col, unit in [("price", P["blue"], "EUR/MWh"), ("load", P["emerald"], "MW")]:
        ab = {int(k): v for k, v in sel[key]["stage3_ablation_mae"].items()}
        ks = sorted(ab)
        rel = [ab[k] / min(ab.values()) for k in ks]
        ax.plot(ks, rel, marker="o", color=col, lw=2, label=f"{'Price' if key == 'price' else 'Demand'} (best k = {sel[key]['final_k']}, MAE {min(ab.values()):,.1f} {unit})")
    ax.set_xlabel("Number of features (ranked)")
    ax.set_ylabel("CV MAE / best")
    ax.set_title("(c) Stage 3: ablation curve on 5-fold walk-forward CV")
    ax.legend(loc="upper right")
    return _save(fig, 6, "Fig 6 · Three-stage feature selection funnel")


def fig07(ctx):
    pred, m = ctx["pred"], ctx["metrics"]["demand"]
    fig = plt.figure(figsize=(13, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[:, 0])
    ladder = [("B0_Seasonal_Naive", "Weekly naive"), ("B1_Official_ENTSOE_TSO", "ENTSO-E official"),
              ("M1_Pure_Causal_LGBM_No_TSO", "Causal LGBM\n(no TSO input)"), ("M2_Econometric_Spline_Ridge", "Spline Ridge"),
              ("M3_Deep_MultiHorizon_24h_Net", "24h Neural Net"), ("M4_Flagship_Ensemble_CQR", "Flagship\nEnsemble + CQR")]
    vals = [m["holdout_2025"][k]["mae"] for k, _ in ladder]
    cols = ["#CBD5E1", P["amber"], "#93C5FD", "#93C5FD", "#93C5FD", P["blue"]]
    bars = ax.barh([l for _, l in ladder][::-1], vals[::-1], color=cols[::-1])
    ax.bar_label(bars, labels=[f"{v:,.0f} MW" for v in vals[::-1]], padding=3, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("MAE on 2025 holdout (8,760 h)")
    dmv = m["diebold_mariano"]["M4_vs_ENTSOE"]
    _box(ax, f"−{m['improvement_vs_entsoe_pct']:.1f}% vs ENTSO-E\nHAC Diebold-Mariano\nDM = {dmv['dm_stat']:.1f}, p = {dmv['p_value']:.1e}", loc=(0.60, 0.62))
    ax.set_title("(a) 2025 benchmark ladder")
    ax = fig.add_subplot(gs[0, 1])
    wk = pred[(pred["delivery_date"] >= "2025-11-17") & (pred["delivery_date"] <= "2025-11-23")]
    x = wk["ts_local"].dt.tz_localize(None)
    ax.fill_between(x, wk["load_q10"] / 1000, wk["load_q90"] / 1000, color=P["band_fill"], alpha=0.45, label="CQR P10-P90")
    ax.fill_between(x, wk["load_q25"] / 1000, wk["load_q75"] / 1000, color=P["band_fill"], alpha=0.9, label="CQR P25-P75")
    ax.plot(x, wk["y_load"] / 1000, color=P["navy"], lw=1.5, label="Actual")
    ax.plot(x, wk["load_M4_Flagship_Ensemble_CQR"] / 1000, color=P["blue"], lw=1.2, ls="--", label="Ensemble P50")
    ax.plot(x, wk["load_forecast_mw"] / 1000, color=P["amber"], lw=1.1, label="ENTSO-E forecast")
    ax.set_ylabel("GW")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    ax.legend(loc="upper left", ncol=5, fontsize=7.5)
    ax.set_ylim(None, (wk["load_q90"].max() / 1000) * 1.12)
    ax.set_title("(b) Conformal fan chart, week of 17 Nov 2025")
    ax = fig.add_subplot(gs[1, 1])
    cal, unc = m["intervals_2025_calibrated"]["coverage_by_tau"], m["intervals_2025_uncalibrated"]["coverage_by_tau"]
    taus = [float(t) for t in cal]
    ax.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1)
    ax.plot(taus, [unc[k] for k in unc], marker="s", color=P["amber"], label=f"Raw quantiles (PICP80 {100 * m['intervals_2025_uncalibrated']['picp_80']:.1f}%)")
    ax.plot(taus, [cal[k] for k in cal], marker="o", color=P["blue"], label=f"Rolling 60-day CQR (PICP80 {100 * m['intervals_2025_calibrated']['picp_80']:.1f}%)")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Nominal quantile level τ")
    ax.set_ylabel("Empirical P(y ≤ q̂τ)")
    ax.legend(loc="upper left")
    ax.set_title("(c) Quantile reliability on 2025")
    return _save(fig, 7, "Fig 7 · Engine 1: beating the official ENTSO-E forecast with calibrated uncertainty")


def _week_window(pred, center_idx, days=3):
    d = pd.Timestamp(pred.loc[center_idx, "delivery_date"])
    return pred[(pred["delivery_date"] >= d - pd.Timedelta(days=days)) & (pred["delivery_date"] <= d + pd.Timedelta(days=days))]


def fig08(ctx):
    pred = ctx["pred"]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.4), constrained_layout=True)
    cases = [(int(pred["y_price"].idxmin()), "(a) Solar cannibalisation week", True),
             (int(pred["y_price"].idxmax()), "(b) Winter Dunkelflaute week", False)]
    for ax, (i, title, neg) in zip(axes, cases):
        w = _week_window(pred, i)
        x = w["ts_local"].dt.tz_localize(None)
        ax.fill_between(x, w["price_q10"], w["price_q90"], color=P["band_fill"], alpha=0.5, label="CQR P10-P90")
        ax.plot(x, w["y_price"], color=P["navy"], lw=1.5, label="Actual EPEX DA")
        ax.plot(x, w["price_M5_Flagship_Anchored_Ensemble_CQR"], color=P["blue"], lw=1.2, ls="--", label="Flagship P50")
        ax.plot(x, w["price_anchor_7d_cutoff"], color=P["slate"], lw=1, ls=":", label="7-day anchor")
        ax.axhline(0, color="#94A3B8", lw=0.8)
        ax.annotate(f"{pred.loc[i, 'y_price']:+.2f} EUR/MWh\n{pd.Timestamp(pred.loc[i, 'ts_local']).strftime('%d %b %H:%M')}",
                    xy=(pd.Timestamp(pred.loc[i, "ts_local"]).tz_localize(None), pred.loc[i, "y_price"]),
                    xytext=(30, 30 if neg else -40), textcoords="offset points", fontsize=8.5, color=P["coral"],
                    arrowprops=dict(arrowstyle="->", color=P["coral"]))
        ax.set_ylabel("EUR/MWh")
        ax2 = ax.twinx()
        prob = w["prob_price_nonpositive"] if neg else w["prob_price_spike_gt150"]
        ax2.fill_between(x, 0, prob, color=P["violet"] if neg else P["coral"], alpha=0.15, step="mid",
                         label="P(price ≤ 0)" if neg else "P(price > 150)")
        ax2.set_ylim(0, 1.45)
        ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.35 * (hi - lo))
        ax2.set_ylabel("probability", color=P["violet"] if neg else P["coral"])
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=5, fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
        ax.set_title(title)
    return _save(fig, 8, "Fig 8 · Engine 2: anchored price quantiles across the two 2025 extremes")


def fig09(ctx):
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve, roc_curve

    pred, m = ctx["pred"], ctx["metrics"]["price"]["classifiers"]
    y = (pred["y_price"] <= 0).astype(int).to_numpy()
    p = pred["prob_price_nonpositive"].to_numpy()
    ys = (pred["y_price"] > 150).astype(int).to_numpy()
    ps = pred["prob_price_spike_gt150"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    pr, rc, _ = precision_recall_curve(y, p)
    prs, rcs, _ = precision_recall_curve(ys, ps)
    axes[0].plot(rc, pr, color=P["violet"], lw=2, label=f"P(≤0): PR-AUC {m['negative']['pr_auc']:.3f}")
    axes[0].plot(rcs, prs, color=P["coral"], lw=1.5, ls="--", label=f"P(>150): PR-AUC {m['spike']['pr_auc']:.3f}")
    axes[0].axhline(y.mean(), color="#94A3B8", ls=":", lw=1)
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.08))
    axes[0].set_title("(a) Precision-recall")
    fpr, tpr, _ = roc_curve(y, p)
    fs, ts, _ = roc_curve(ys, ps)
    axes[1].plot(fpr, tpr, color=P["violet"], lw=2, label=f"P(≤0): ROC-AUC {m['negative']['roc_auc']:.3f}")
    axes[1].plot(fs, ts, color=P["coral"], lw=1.5, ls="--", label=f"P(>150): ROC-AUC {m['spike']['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], color="#94A3B8", ls=":")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].legend(loc="lower right")
    axes[1].set_title("(b) ROC")
    fr, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
    axes[2].plot([0, 1], [0, 1], color="#94A3B8", ls=":")
    axes[2].plot(mp, fr, marker="o", color=P["violet"], lw=2, label=f"Isotonic-calibrated (Brier {m['negative']['brier']:.3f})")
    axes[2].set_xlabel("Predicted P(price ≤ 0)")
    axes[2].set_ylabel("Observed frequency")
    axes[2].legend(loc="upper left")
    axes[2].set_title("(c) Reliability diagram")
    return _save(fig, 9, f"Fig 9 · Negative-price detector on the {m['negative']['positives_2025']} non-positive hours of 2025")


def fig10(ctx):
    pred = ctx["pred"]
    i = int(pred["y_price"].idxmin())
    d = pd.Timestamp(pred.loc[i, "delivery_date"])
    w = pred[(pred["delivery_date"] >= d - pd.Timedelta(days=1)) & (pred["delivery_date"] <= d)]
    x = w["ts_local"].dt.tz_localize(None)
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 7.6), sharex=True, constrained_layout=True, gridspec_kw={"height_ratios": [1.3, 1, 0.9]})
    axes[0].plot(x, w["y_price"], color=P["navy"], lw=1.8, label="Actual EPEX DA price (settlement)")
    axes[0].plot(x, w["price_risk_adjusted"], color=P["blue"], lw=1.4, ls="--", label="Risk-adjusted forecast 0.2·P10 + 0.6·P50 + 0.2·P90 (dispatch)")
    axes[0].axhline(0, color="#94A3B8", lw=0.8)
    axes[0].set_ylabel("EUR/MWh")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[0].set_title("(a) Prices: the MILP sees only forecasts; P&L is settled on actuals")
    axes[1].bar(x, w["bess_charge_mw"], width=0.035, color=P["emerald"], label="Charge / consume (+MW)")
    axes[1].bar(x, -w["bess_discharge_mw"], width=0.035, color=P["coral"], label="Discharge (−MW)")
    axes[1].set_ylabel("MW")
    axes[1].set_ylim(-115, 150)
    axes[1].legend(loc="upper left", ncol=2)
    axes[1].set_title("(b) HiGHS MILP schedule (±100 MW, no simultaneous charge/discharge)")
    # SoC is an end-of-hour state: start at the 200 MWh initial level and step at each hour end
    xs = pd.concat([pd.Series([x.iloc[0]]), x + pd.Timedelta(hours=1)], ignore_index=True)
    socs = np.concatenate([[200.0], w["bess_soc_mwh"].to_numpy()])
    axes[2].plot(xs, socs, color=P["violet"], lw=2, drawstyle="steps-pre")
    axes[2].axhline(400, color="#94A3B8", ls=":", lw=1)
    axes[2].axhline(200, color="#94A3B8", ls="--", lw=0.8)
    axes[2].set_ylim(-10, 430)
    axes[2].set_ylabel("SoC (MWh)")
    axes[2].set_title("(c) State of charge in [0, 400] MWh with daily neutrality SoC₂₄ = 200 MWh")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    return _save(fig, 10, "Fig 10 · Engine 3: 48-hour HiGHS MILP arbitrage around the 2025 price floor")


def fig11(ctx):
    m = ctx["metrics"]["financials"]
    daily = ctx["daily_fin"].sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    x = pd.to_datetime(daily.index)
    ax.plot(x, daily["pillar1_oracle_eur"].cumsum() / 1e6, color="#94A3B8", ls="--", lw=1.2, label="Perfect-foresight oracle (Pillar 1)")
    ax.plot(x, daily["pillar1_gain_eur"].cumsum() / 1e6, color=P["emerald"], lw=2.2, label="Pillar 1 · MILP spot arbitrage (real prices)")
    ax.plot(x, daily["pillar2_saving_eur"].cumsum() / 1e6, color=P["blue"], lw=2.2, label="Pillar 2 · quantile hedge vs P50 bidding")
    ax.plot(x, (daily["pillar1_gain_eur"] + daily["pillar2_saving_eur"]).cumsum() / 1e6, color=P["navy"], lw=2.6, label="Combined")
    ax.set_ylabel("Cumulative EUR million (2025)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(loc="upper left")
    p1, p2 = m["pillar1_spot_arbitrage"], m["pillar2_quantile_hedge"]
    ax.set_title(f"(a) Oracle capture {p1['oracle_capture_ratio_pct']:.1f}% · combined EUR {m['combined_annual_value_eur'] / 1e6:.2f}m")
    ax = axes[1]
    for dist, s, col, lab in [(ctx["boot_p1"], p1, P["emerald"], "Pillar 1"), (ctx["boot_p2"], p2, P["blue"], "Pillar 2")]:
        ax.hist(np.asarray(dist) / 1e6, bins=40, color=col, alpha=0.55, label=f"{lab}: 95% CI [{s['bootstrap_ci95'][0] / 1e6:.2f}, {s['bootstrap_ci95'][1] / 1e6:.2f}] m")
        for v in s["bootstrap_ci95"]:
            ax.axvline(v / 1e6, color=col, ls="--", lw=1)
    ax.axvline(0, color=P["coral"], lw=1)
    ax.set_xlabel("Annual value (EUR million), daily block bootstrap B = 2,000")
    ax.set_ylabel("resamples (first 400 shown)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.20, 1.0), fontsize=8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    _box(ax, f"Pillar 2 daily CVaR95 of imbalance cost\n{p2['cvar95_daily_penalty_p50_eur']:,.0f} → {p2['cvar95_daily_penalty_dynamic_eur']:,.0f} EUR "
             f"(−{p2['cvar95_reduction_pct']:.1f}%)", loc=(0.22, 0.80), fs=8)
    ax.set_title("(b) Both pillars strictly positive at 95%")
    return _save(fig, 11, "Fig 11 · Audited 2025 P&L: cumulative value & bootstrap confidence")


def _beeswarm(ax, sv, X, cols, top=15):
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)[::-1][:top][::-1]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(sv), size=min(2500, len(sv)), replace=False)
    for row, j in enumerate(order):
        x = sv[idx, j]
        v = X[idx, j]
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        cv = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
        jitter = rng.normal(0, 0.12, len(x))
        ax.scatter(x, row + jitter, c=cv, cmap="coolwarm", s=3, alpha=0.7, linewidths=0, rasterized=True)
    ax.set_yticks(range(len(order)), [pretty(cols[j]) for j in order], fontsize=8)
    ax.axvline(0, color="#94A3B8", lw=0.8)


def fig12(ctx):
    sv, X, cols = ctx["shap_price"], ctx["X_price_2025"], ctx["price_cols"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1]})
    _beeswarm(axes[0], sv, X, cols)
    axes[0].set_xlabel("SHAP value on the price residual (EUR/MWh)")
    axes[0].set_title("(a) Global drivers 2025 (blue = low, red = high value)")
    j, k = cols.index("residual_load_forecast_mw"), cols.index("srmc_gas_proxy")
    sc = axes[1].scatter(X[:, j] / 1000, sv[:, j], c=X[:, k], cmap="viridis", s=4, alpha=0.6, rasterized=True)
    cb = fig.colorbar(sc, ax=axes[1], pad=0.01)
    cb.set_label("SRMC gas proxy")
    axes[1].axhline(0, color="#94A3B8", lw=0.8)
    axes[1].set_xlabel("Residual load forecast (GW)")
    axes[1].set_ylabel("SHAP(residual load) EUR/MWh")
    axes[1].set_title("(b) SHAP dependence recovers the S-curve")
    return _save(fig, 12, "Fig 12 · Explainability: TreeSHAP on the anchored LightGBM price model")


def fig13(ctx):
    wf = ctx["metrics"]["explainability"]["waterfalls"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.0), constrained_layout=True)
    for ax, key, title in [(axes[0], "solar_cannibalization_min_price", "(a) Solar cannibalisation hour"),
                           (axes[1], "dunkelflaute_max_price", "(b) Dunkelflaute scarcity hour")]:
        w = wf[key]
        start = w["anchor_7d"] + w["shap_base_value"]
        items = sorted(w["top_contributions"].items(), key=lambda kv: abs(kv[1]))
        other = w["lgbm_prediction"] - start - sum(v for _, v in items)
        items = [("all other features", other)] + items
        cum = start
        path = [start]
        for row, (name, val) in enumerate(items):
            ax.barh(row, val, left=cum, color=P["emerald"] if val >= 0 else P["coral"], height=0.65)
            ax.text(cum + val + (4 if val >= 0 else -4), row, f"{val:+.0f}", va="center", ha="left" if val >= 0 else "right", fontsize=7.5)
            cum += val
            path.append(cum)
        lo = min(path + [w["actual_price"]])
        hi = max(path + [w["actual_price"]])
        ax.set_xlim(lo - 0.12 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.set_yticks(range(len(items)), [pretty(n) for n, _ in items], fontsize=8)
        ax.axvline(start, color=P["slate"], ls=":", lw=1)
        ax.axvline(w["lgbm_prediction"], color=P["blue"], ls="--", lw=1.2)
        ax.axvline(w["actual_price"], color=P["navy"], lw=1.5)
        _box(ax, f"{pd.Timestamp(w['ts_local']).strftime('%d %b %Y %H:%M')}\nAnchor + base: {start:,.1f}\n"
                 f"LGBM prediction: {w['lgbm_prediction']:,.1f}\nFlagship P50: {w['flagship_p50']:,.1f}\nActual: {w['actual_price']:,.1f} EUR/MWh",
             loc=(0.45, 0.42) if key.startswith("dunkel") else (0.12, 0.42), fs=8)
        ax.set_xlabel("EUR/MWh")
        ax.set_title(title)
    return _save(fig, 13, "Fig 13 · Local SHAP waterfalls: the two 2025 extremes explained")


def fig14(ctx):
    m = ctx["metrics"]
    hp = ctx["heat_price"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1]})
    im = axes[0].imshow(hp.values, aspect="auto", cmap="YlOrRd")
    axes[0].set_yticks(range(len(hp.index)), [MONTHS[i - 1] for i in hp.index])
    axes[0].set_xticks(range(0, 24, 2), range(0, 24, 2))
    axes[0].set_xlabel("Delivery hour")
    axes[0].grid(False)
    cb = fig.colorbar(im, ax=axes[0], pad=0.01)
    cb.set_label("Price MAE (EUR/MWh)")
    axes[0].set_title("(a) Where the price model errs: evening ramps & winter scarcity")
    ax = axes[1]
    d, p = m["demand"]["nwp_stress_test"], m["price"]["nwp_stress_test"]
    labels = ["Demand\n(MAE, MW / 10)", "Price\n(MAE, EUR/MWh)"]
    era = [d["mae_era5"] / 10, p["mae_era5"]]
    nwp = [d["mae_perturbed_nwp"] / 10, p["mae_perturbed_nwp"]]
    xx = np.arange(2)
    b1 = ax.bar(xx - 0.18, era, 0.36, color=P["blue"], label="ERA5-like observed weather")
    b2 = ax.bar(xx + 0.18, nwp, 0.36, color=P["amber"], label="Perturbed 24-36 h NWP (AR(1) noise)")
    ax.bar_label(b2, labels=[f"+{d['degradation_pct']:.1f}%", f"+{p['degradation_pct']:.1f}%"], padding=2, fontsize=9)
    ax.set_xticks(xx, labels)
    ax.set_ylim(0, max(nwp + era) * 1.25)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("(b) NWP stress test: robust to forecast weather")
    return _save(fig, 14, "Fig 14 · Error forensics & robustness to numerical-weather-prediction noise")


FIGURE_FUNCS = [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12, fig13, fig14]


def generate_all_figures(ctx: dict) -> list[Path]:
    set_style()
    return [f(ctx) for f in FIGURE_FUNCS]


def load_context() -> dict:
    with open(PROCESSED_DIR / "figure_context.pkl", "rb") as fh:
        return pickle.load(fh)


if __name__ == "__main__":
    for p in generate_all_figures(load_context()):
        print(p.name)
