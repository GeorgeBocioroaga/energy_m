"""Causal, physics-informed feature engineering anchored at the D-1 10:00 Europe/Berlin cutoff.

Design guarantees (verified by ``tests/test_no_leakage.py``):

* Realised series (targets, ``gen_*``, neighbour prices, flows, NTCs, commodities) enter the
  feature matrix only as (a) statistics evaluated on the 10:00 local row of D-1 and mapped
  through :func:`src.preprocessing.lookup_at_or_before_cutoff`, or (b) same-hour lags of at
  least 48 h on the gap-free UTC grid (always >= 36 h before the cutoff, DST included).
* Day-ahead TSO forecasts and weather inputs are used at delivery hour ``t`` (ex-ante legal).
"""
from __future__ import annotations

import json
from typing import Iterable

import holidays
import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, SEED
from src.preprocessing import cutoff_rows, cutoff_timestamp_local, lookup_at_or_before_cutoff

META_COLS = ["ts_utc", "ts_local", "delivery_date", "hour_local"]
TARGETS = {"load": "y_load", "price": "y_price"}

WEST, NORDIC, EAST, ALPINE = ["fr", "be"], ["dk_1", "dk_2", "se_4"], ["pl", "cz"], ["at", "nl"]
ALL_ZONES = WEST + NORDIC + EAST + ALPINE


# ----------------------------------------------------------------------------- building blocks
def _cutoff_table(df: pd.DataFrame) -> pd.DataFrame:
    """Statistics of realised series evaluated on the 10:00 local row, indexed by that date."""
    price, load = df["price_eur_mwh"], df["load_actual_mw"]
    gas, carbon = df["gas_price_usd"], df["carbon_price_usd"]
    s: dict[str, pd.Series] = {
        "price_at_cutoff": price,
        "price_anchor_7d_cutoff": price.rolling(168, min_periods=24).mean(),
        "price_anchor_30d_cutoff": price.rolling(720, min_periods=24).mean(),
        "price_std_7d_cutoff": price.rolling(168, min_periods=24).std(),
        "price_max_7d_cutoff": price.rolling(168, min_periods=24).max(),
        "price_min_7d_cutoff": price.rolling(168, min_periods=24).min(),
        "neg_hours_count_7d_cutoff": (price <= 0).astype(float).rolling(168, min_periods=24).sum(),
        "price_rolling_24h_mean_cutoff": price.rolling(24, min_periods=12).mean(),
        "load_at_cutoff": load,
        "load_rolling_24h_mean_cutoff": load.rolling(24, min_periods=12).mean(),
        "load_rolling_168h_mean_cutoff": load.rolling(168, min_periods=24).mean(),
        "gas_cutoff": gas,
        "carbon_cutoff": carbon,
        "gas_ret_7d_cutoff": gas / gas.shift(168) - 1.0,
        "is_fbmc_regime_cutoff": df["ntc_nl_import_mw"].isna().astype(float),
        "gen_nuclear_24h_cutoff": df["gen_nuclear_mw"].rolling(24, min_periods=12).mean(),
        "gen_lignite_24h_cutoff": df["gen_fossil_brown_coal_lignite_mw"].rolling(24, min_periods=12).mean(),
        "gen_gas_24h_cutoff": df["gen_fossil_gas_mw"].rolling(24, min_periods=12).mean(),
    }
    tso_bias = load - df["load_forecast_mw"]
    s["tso_bias_at_cutoff"] = tso_bias
    s["tso_bias_6h_cutoff"] = tso_bias.rolling(6, min_periods=3).mean()
    s["tso_bias_24h_cutoff"] = tso_bias.rolling(24, min_periods=12).mean()
    s["tso_bias_168h_cutoff"] = tso_bias.rolling(168, min_periods=24).mean()
    s["tso_abs_err_168h_cutoff"] = tso_bias.abs().rolling(168, min_periods=24).mean()
    wind_act = df["gen_wind_onshore_mw"] + df["gen_wind_offshore_mw"]
    wind_fc = df["forecast_wind_onshore_mw"] + df["forecast_wind_offshore_mw"]
    s["wind_forecast_error_24h_cutoff"] = (wind_act - wind_fc).rolling(24, min_periods=12).mean()
    s["solar_forecast_error_24h_cutoff"] = (df["gen_solar_mw"] - df["forecast_solar_mw"]).rolling(
        24, min_periods=12
    ).mean()

    def net(zones: Iterable[str]) -> pd.Series:
        return sum(df[f"flow_{z}_net_import_mw"] for z in zones)

    s["west_net_import_24h_cutoff"] = net(WEST).rolling(24, min_periods=12).mean()
    s["nordic_net_import_24h_cutoff"] = net(NORDIC).rolling(24, min_periods=12).mean()
    s["east_net_import_24h_cutoff"] = net(EAST).rolling(24, min_periods=12).mean()
    s["total_9border_net_import_24h_cutoff"] = net(ALL_ZONES).rolling(24, min_periods=12).mean()
    s["pumped_storage_net_cycle_24h_cutoff"] = (
        df["gen_hydro_pumped_storage_mw"] - df["gen_hydro_pumped_storage_consumption_mw"]
    ).rolling(24, min_periods=12).mean()
    s["neighbour_mean_price_24h_cutoff"] = (
        sum(df[f"price_{z}_eur_mwh"] for z in ALL_ZONES) / len(ALL_ZONES)
    ).rolling(24, min_periods=12).mean()

    tbl = pd.DataFrame(s)
    mask = cutoff_rows(df)
    tbl = tbl.loc[mask.values]
    tbl.index = pd.DatetimeIndex(df.loc[mask, "delivery_date"].values, name="cutoff_date")
    return tbl


def forecast_horizon_hours(ts_utc: pd.Series, delivery_date: pd.Series) -> np.ndarray:
    """Hours between the D-1 10:00 Europe/Berlin cutoff and each delivery hour, exact across DST changes."""
    days = pd.to_datetime(delivery_date).dt.normalize()
    cut = {d: cutoff_timestamp_local(d).tz_convert("UTC") for d in days.drop_duplicates()}
    cut_utc = pd.to_datetime(days.map(cut), utc=True)
    return ((pd.to_datetime(ts_utc, utc=True) - cut_utc).dt.total_seconds() / 3600.0).to_numpy()


def _brueckentag(dates: pd.Series, hol: set) -> pd.Series:
    d = pd.to_datetime(dates)
    nxt = (d + pd.Timedelta(days=1)).dt.date.map(lambda x: x in hol)
    prv = (d - pd.Timedelta(days=1)).dt.date.map(lambda x: x in hol)
    return (((d.dt.dayofweek == 0) & nxt) | ((d.dt.dayofweek == 4) & prv)).astype(int)


def german_holidays(years: Iterable[int]) -> set:
    return set(holidays.country_holidays("DE", years=list(years)).keys())


# ----------------------------------------------------------------------------- main builder
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the causal feature store aligned row-by-row with the clean frame ``df``."""
    df = df.sort_values("ts_utc").reset_index(drop=True)
    out = df[META_COLS].copy()
    out["y_load"] = df["load_actual_mw"].values
    out["y_price"] = df["price_eur_mwh"].values
    f: dict[str, pd.Series | np.ndarray] = {}

    # ---- 1. Merit-order, duck-curve & Dunkelflaute (public DA forecasts, legal at t)
    lf = df["load_forecast_mw"]
    solar, won, woff = df["forecast_solar_mw"], df["forecast_wind_onshore_mw"], df["forecast_wind_offshore_mw"]
    ren = solar + won + woff
    resid = lf - ren
    f["load_forecast_mw"] = lf
    f["forecast_solar_mw"] = solar
    f["forecast_wind_onshore_mw"] = won
    f["forecast_wind_offshore_mw"] = woff
    f["ren_forecast_total_mw"] = ren
    f["residual_load_forecast_mw"] = resid
    f["ren_penetration_pct"] = ren / np.maximum(lf, 1.0)
    f["solar_share_pct"] = solar / np.maximum(lf, 1.0)
    f["wind_total_share_pct"] = (won + woff) / np.maximum(lf, 1.0)
    f["residual_ramp_1h"] = resid.diff(1)
    f["residual_ramp_3h"] = resid.diff(3)
    by_day = resid.groupby(df["delivery_date"])
    f["daily_min_residual_load_mw"] = by_day.transform("min")
    f["daily_max_residual_load_mw"] = by_day.transform("max")
    f["daily_mean_residual_load_mw"] = by_day.transform("mean")
    f["daily_solar_peak_mw"] = solar.groupby(df["delivery_date"]).transform("max")
    f["daily_wind_mean_mw"] = (won + woff).groupby(df["delivery_date"]).transform("mean")
    f["resid_vs_daily_mean_mw"] = resid - f["daily_mean_residual_load_mw"]
    f["is_tso_forecast_missing"] = df["is_tso_forecast_missing"]

    # ---- 4.1 Cutoff-anchored statistics of realised series (D-1 10:00 Europe/Berlin)
    cut = lookup_at_or_before_cutoff(_cutoff_table(df), df["delivery_date"])
    for c in cut.columns:
        f[c] = cut[c].values

    # ---- 2. Plant thermodynamics & fuel switching (cutoff commodity prices)
    srmc_gas = cut["gas_cutoff"] / 0.55 + 0.37 * cut["carbon_cutoff"]
    srmc_coal = 0.95 * cut["carbon_cutoff"]
    f["srmc_gas_proxy"] = srmc_gas.values
    f["srmc_lignite_coal_proxy"] = srmc_coal.values
    f["clean_spark_vs_dark_ratio"] = (srmc_gas / np.maximum(srmc_coal, 1.0)).values
    f["interaction_resload_x_srmc"] = (resid / 1000.0).values * srmc_gas.values

    # ---- 3. Wind (100 m) & thermal physics (weather at t)
    t2m = df["weather_temperature_2m_degc"]
    v100, v10 = df["weather_wind_speed_100m_kmh"], df["weather_wind_speed_10m_kmh"]
    for c in [
        "weather_temperature_2m_degc", "weather_relative_humidity_2m_pct", "weather_wind_speed_10m_kmh",
        "weather_wind_speed_100m_kmh", "weather_shortwave_radiation_wm2",
        "weather_direct_normal_irradiance_wm2", "weather_precipitation_mm",
    ]:
        f[c] = df[c]
    f["wind_100m_cubed"] = np.clip(v100, 0, 45) ** 3
    f["wind_shear_100m_10m"] = v100 / (v10 + 1.0)
    f["hdh_15c"] = np.maximum(0.0, 15.5 - t2m)
    f["cdh_21c"] = np.maximum(0.0, t2m - 21.0)
    f["temp_ema_24h"] = t2m.ewm(span=24, adjust=False).mean()
    f["temp_ema_72h"] = t2m.ewm(span=72, adjust=False).mean()
    f["dni_to_ghi_ratio"] = df["weather_direct_normal_irradiance_wm2"] / (df["weather_shortwave_radiation_wm2"] + 10.0)
    f["daily_mean_temp_degc"] = t2m.groupby(df["delivery_date"]).transform("mean")

    # ---- 4. Four orthogonal regional factors from the 9 coupled borders (lag 48h)
    de48 = df["price_eur_mwh"].shift(48)
    p48 = {z: df[f"price_{z}_eur_mwh"].shift(48) for z in ALL_ZONES}
    f["west_nuclear_spread_lag48"] = 0.7 * (p48["fr"] - de48) + 0.3 * (p48["be"] - de48)
    f["nordic_spread_lag48"] = (p48["dk_1"] + p48["dk_2"] + p48["se_4"]) / 3.0 - de48
    f["east_spread_lag48"] = (p48["pl"] + p48["cz"]) / 2.0 - de48
    f["alpine_nl_spread_lag48"] = (p48["at"] + p48["nl"]) / 2.0 - de48

    # ---- 5. Causal lags, TSO bias correction & calendar
    load, price = df["load_actual_mw"], df["price_eur_mwh"]
    for k in (48, 72, 168, 336):
        f[f"load_lag_{k}h"] = load.shift(k)
        f[f"price_lag_{k}h"] = price.shift(k)
    f["load_4wk_same_hour_mean"] = sum(load.shift(168 * k) for k in range(1, 5)) / 4.0
    bias = load - lf
    f["tso_bias_lag48_same_hour"] = bias.shift(48)
    f["tso_bias_7d_hour_mean"] = sum(bias.shift(48 + 24 * k) for k in range(7)) / 7.0
    f["tso_bias_28d_hour_mean"] = sum(bias.shift(48 + 24 * k) for k in range(28)) / 28.0
    f["tso_bias_lag168_same_hour"] = bias.shift(168)
    f["price_7d_same_hour_mean_lag48"] = sum(price.shift(48 + 24 * k) for k in range(7)) / 7.0
    anchor = cut["price_anchor_7d_cutoff"].values
    f["price_diff_lag48"] = f["price_lag_48h"] - anchor
    f["price_diff_lag168"] = f["price_lag_168h"] - anchor
    f["price_profile_7d_vs_anchor"] = f["price_7d_same_hour_mean_lag48"] - anchor
    f["load_forecast_vs_lag168"] = lf - f["load_lag_168h"]

    # Calendar (Europe/Berlin)
    ts_local = df["ts_local"]
    h = df["hour_local"].astype(float)
    dow = ts_local.dt.dayofweek.astype(float)
    how = dow * 24 + h
    doy_h = (ts_local.dt.dayofyear - 1) * 24 + h
    for k in (1, 2, 3):
        f[f"fourier_24h_sin{k}"] = np.sin(2 * np.pi * k * h / 24)
        f[f"fourier_24h_cos{k}"] = np.cos(2 * np.pi * k * h / 24)
    for k in (1, 2):
        f[f"fourier_168h_sin{k}"] = np.sin(2 * np.pi * k * how / 168)
        f[f"fourier_168h_cos{k}"] = np.cos(2 * np.pi * k * how / 168)
        f[f"fourier_8766h_sin{k}"] = np.sin(2 * np.pi * k * doy_h / 8766)
        f[f"fourier_8766h_cos{k}"] = np.cos(2 * np.pi * k * doy_h / 8766)
    hol = german_holidays(range(2018, 2027))
    dates = df["delivery_date"]
    f["hour_of_day"] = h
    f["day_of_week"] = dow
    f["month"] = ts_local.dt.month.astype(float)
    f["is_weekend"] = (dow >= 5).astype(int)
    f["is_de_holiday"] = dates.dt.date.map(lambda x: x in hol).astype(int)
    f["is_brueckentag"] = _brueckentag(dates, hol)
    md = ts_local.dt.month * 100 + ts_local.dt.day
    f["is_christmas_ny_period"] = ((md >= 1223) | (md <= 102)).astype(int)
    f["is_non_working_day"] = ((dow >= 5) | (f["is_de_holiday"] == 1) | (f["is_brueckentag"] == 1)).astype(int)
    f["post_nuclear_phaseout"] = df["post_nuclear_phaseout"]
    # Exact elapsed time from the D-1 10:00 Europe/Berlin cutoff to the start of the delivery hour, measured in UTC
    # (the two 02:00 hours of the October DST day are 16 h and 17 h ahead; 14 + local hour would give 16 h twice).
    f["forecast_horizon_h"] = forecast_horizon_hours(df["ts_utc"], df["delivery_date"])

    feats = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in f.items()}, index=out.index)
    return pd.concat([out, feats], axis=1)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """All candidate model inputs (excludes meta columns and targets)."""
    return [c for c in frame.columns if c not in META_COLS and c not in TARGETS.values()]


# Features derived from the official TSO load forecast (excluded from the "No-TSO" demand model).
TSO_DERIVED = {
    "load_forecast_mw", "residual_load_forecast_mw", "ren_penetration_pct", "solar_share_pct",
    "wind_total_share_pct", "residual_ramp_1h", "residual_ramp_3h", "daily_min_residual_load_mw",
    "daily_max_residual_load_mw", "daily_mean_residual_load_mw", "resid_vs_daily_mean_mw",
    "tso_bias_lag48_same_hour", "tso_bias_7d_hour_mean", "tso_bias_28d_hour_mean",
    "tso_bias_lag168_same_hour", "interaction_resload_x_srmc", "load_forecast_vs_lag168",
    "is_tso_forecast_missing", "tso_bias_at_cutoff", "tso_bias_6h_cutoff", "tso_bias_24h_cutoff",
    "tso_bias_168h_cutoff", "tso_abs_err_168h_cutoff",
}

SHADOW_COLS = ["shadow_gauss_1", "shadow_gauss_2", "shadow_gauss_3"]


# ----------------------------------------------------------------------------- 3-stage selection
def spearman_border_clustering(clean: pd.DataFrame, start: str = "2019-01-15", end: str = "2024-12-31") -> dict:
    """Stage 1: hierarchical clustering on |Spearman rho| of the DE + 9 coupled zone prices."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    cols = ["price_eur_mwh"] + [f"price_{z}_eur_mwh" for z in ALL_ZONES]
    m = (clean["delivery_date"] >= start) & (clean["delivery_date"] <= end)
    rho = clean.loc[m, cols].corr(method="spearman").abs()
    dist = 1.0 - rho.values
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    labels = ["DE"] + [z.upper().replace("_", "") for z in ALL_ZONES]
    clusters = fcluster(Z, t=4, criterion="maxclust")
    # VIF proxy: mean |rho| inside vs across factor groups
    return {
        "labels": labels,
        "linkage": Z.tolist(),
        "spearman_abs": rho.round(4).values.tolist(),
        "clusters_k4": dict(zip(labels, clusters.astype(int).tolist())),
    }


def shadow_noise_filter(
    frame: pd.DataFrame,
    target: str,
    candidates: list[str],
    folds: list,
    n_repeats: int = 2,
    residual_base: str | None = None,
) -> dict:
    """Stage 2: OOF permutation importance vs. three Gaussian shadow features.

    Keeps features whose mean importance exceeds the strongest shadow feature.
    ``residual_base`` (optional) is subtracted from the target (e.g. the 7-day price anchor).
    """
    import lightgbm as lgb

    rng = np.random.default_rng(SEED)
    X = frame[candidates].copy()
    for s in SHADOW_COLS:
        X[s] = rng.standard_normal(len(X))
    cols = candidates + SHADOW_COLS
    y = frame[target].values - (frame[residual_base].values if residual_base else 0.0)
    imps = np.zeros((len(folds), len(cols)))
    for fi, fold in enumerate(folds):
        tr, va = fold.train_idx, fold.val_idx
        model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.06, num_leaves=63, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="l1",
            random_state=SEED, verbose=-1, n_jobs=-1,
        )
        model.fit(X.iloc[tr][cols].to_numpy(), y[tr], sample_weight=fold.weights)
        Xv = X.iloc[va][cols].to_numpy(copy=True)
        base = np.mean(np.abs(model.predict(Xv) - y[va]))
        for j in range(len(cols)):
            orig = Xv[:, j].copy()
            deltas = []
            for _ in range(n_repeats):
                Xv[:, j] = rng.permutation(orig)
                deltas.append(np.mean(np.abs(model.predict(Xv) - y[va])) - base)
            Xv[:, j] = orig
            imps[fi, j] = np.mean(deltas)
    mean_imp = pd.Series(imps.mean(axis=0), index=cols).sort_values(ascending=False)
    shadow_max = float(mean_imp[SHADOW_COLS].max())
    selected = [c for c in mean_imp.index if c not in SHADOW_COLS and mean_imp[c] > max(shadow_max, 0.0)]
    return {
        "importance_mean": mean_imp.round(6).to_dict(),
        "shadow_max": shadow_max,
        "selected": selected,
        "n_candidates": len(candidates),
        "n_selected": len(selected),
    }


def ablation_curve(
    frame: pd.DataFrame,
    target: str,
    ranking: list[str],
    all_features: list[str],
    k_values: list[int],
    folds: list,
    residual_base: str | None = None,
) -> dict:
    """Stage 3: CV MAE for the top-k ranked features, k in {10, 20, selected_k, all}."""
    import lightgbm as lgb

    y = frame[target].values - (frame[residual_base].values if residual_base else 0.0)
    out = {}
    for k in k_values:
        cols = all_features if k >= len(all_features) else ranking[:k]
        maes = []
        for fold in folds:
            m = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.06, num_leaves=63, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="l1",
                random_state=SEED, verbose=-1, n_jobs=-1,
            )
            m.fit(frame.iloc[fold.train_idx][cols].to_numpy(), y[fold.train_idx], sample_weight=fold.weights)
            maes.append(np.mean(np.abs(m.predict(frame.iloc[fold.val_idx][cols].to_numpy()) - y[fold.val_idx])))
        out[int(min(k, len(all_features)))] = float(np.mean(maes))
    return out


def save_selection(result: dict, name: str = "feature_selection.json") -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / name).write_text(json.dumps(result, indent=2), encoding="utf-8")


SELECTION_TARGETS = {
    # target column, residual base (stationary decomposition), excluded candidates
    "price": ("y_price", "price_anchor_7d_cutoff", set()),
    "load": ("y_load", "load_forecast_mw", set()),
}


def run_three_stage_selection(frame: pd.DataFrame, clean: pd.DataFrame, folds: list) -> dict:
    """Run Stage 1 (Spearman clustering), Stage 2 (shadow-noise OOF filter) and
    Stage 3 (ablation) for both engines; returns a JSON-serialisable dict."""
    result: dict = {"stage1_border_clustering": spearman_border_clustering(clean)}
    all_feats = feature_columns(frame)
    for key, (target, base, excl) in SELECTION_TARGETS.items():
        cands = [c for c in all_feats if c not in excl]
        st2 = shadow_noise_filter(frame, target, cands, folds, residual_base=base)
        ranking = [c for c in st2["importance_mean"] if c not in SHADOW_COLS]
        k_sel = st2["n_selected"]
        ks = sorted({10, 20, k_sel, len(cands)})
        st3 = ablation_curve(frame, target, ranking, cands, ks, folds, residual_base=base)
        best_k = min(st3, key=st3.get)
        final = cands if best_k >= len(cands) else ranking[:best_k]
        result[key] = {
            "stage2": st2,
            "stage3_ablation_mae": {str(k): v for k, v in st3.items()},
            "selected": st2["selected"],
            "ranking": ranking,
            "final_k": int(best_k),
            "final_features": final,
        }
    return result


# ----------------------------------------------------------------------------- NWP stress test
NWP_NOISE = {
    # column: (kind, sigma) -- additive in native units or multiplicative (relative)
    "weather_temperature_2m_degc": ("add", 1.2),
    "weather_wind_speed_100m_kmh": ("add", 2.0),
    "weather_wind_speed_10m_kmh": ("add", 1.5),
    "weather_shortwave_radiation_wm2": ("mul", 0.12),
    "weather_direct_normal_irradiance_wm2": ("mul", 0.15),
    "weather_relative_humidity_2m_pct": ("add", 5.0),
    "weather_precipitation_mm": ("mul", 0.25),
}


def perturb_weather_nwp(clean: pd.DataFrame, seed: int = SEED, phi: float = 0.9) -> pd.DataFrame:
    """Replace ERA5-like 'perfect' weather with a realistic 24-36 h NWP forecast proxy:
    AR(1) autocorrelated Gaussian errors (phi = 0.9 hourly) with ECMWF-like marginal sigmas."""
    rng = np.random.default_rng(seed)
    out = clean.copy()
    n = len(out)
    for col, (kind, sigma) in NWP_NOISE.items():
        eps = rng.standard_normal(n) * np.sqrt(1 - phi**2)
        z = np.empty(n)
        z[0] = rng.standard_normal()
        for i in range(1, n):
            z[i] = phi * z[i - 1] + eps[i]
        x = out[col].to_numpy(dtype=float)
        x = x + sigma * z if kind == "add" else x * (1.0 + sigma * z)
        lo, hi = (0.0, 100.0) if "humidity" in col else ((0.0, np.inf) if "temperature" not in col else (-np.inf, np.inf))
        out[col] = np.clip(x, lo, hi)
    return out
