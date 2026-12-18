"""Formal econometric suite: stationarity (ADF/KPSS), STL, ACF/PACF, Ljung-Box and HAC Diebold-Mariano."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def stationarity_verdict(adf_p: float, kpss_p: float) -> str:
    """Plain-language reading of the ADF (H0 unit root) / KPSS (H0 stationary) pair at the 5% level."""
    if adf_p < 0.05 and kpss_p >= 0.05:
        return "stationary"
    if adf_p >= 0.05 and kpss_p < 0.05:
        return "unit root"
    if adf_p < 0.05 and kpss_p < 0.05:
        return "tests disagree: shifting level"
    return "inconclusive"


def stationarity_tests(series: pd.Series, name: str, maxlag: int = 48) -> dict:
    """ADF (H0: unit root) and KPSS (H0: stationary) on an hourly series."""
    from statsmodels.tsa.stattools import adfuller, kpss

    x = pd.Series(series).dropna().to_numpy(dtype=float)
    adf = adfuller(x, maxlag=maxlag, autolag="AIC", result_object=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS p-values are table-bounded to [0.01, 0.10]
        kp = kpss(x, regression="c", nlags="auto")
    return {
        "series": name,
        "n_obs": int(len(x)),
        "adf_stat": float(adf[0]),
        "adf_pvalue": float(adf[1]),
        "adf_lags": int(adf[2]),
        "kpss_stat": float(kp[0]),
        "kpss_pvalue": float(kp[1]),
        "verdict": stationarity_verdict(float(adf[1]), float(kp[1])),
    }


def stl_decomposition(daily: pd.Series, period: int = 7) -> pd.DataFrame:
    """Robust STL decomposition of a daily series (weekly seasonality)."""
    from statsmodels.tsa.seasonal import STL

    res = STL(daily.astype(float), period=period, robust=True).fit()
    return pd.DataFrame({"observed": daily, "trend": res.trend, "seasonal": res.seasonal, "resid": res.resid})


def acf_pacf(series: pd.Series, nlags: int = 168) -> dict:
    from statsmodels.tsa.stattools import acf, pacf

    x = pd.Series(series).dropna().to_numpy(dtype=float)
    return {
        "acf": acf(x, nlags=nlags, fft=True).tolist(),
        "pacf": pacf(x, nlags=min(nlags, 72), method="ywadjusted").tolist(),
    }


def ljung_box(series: pd.Series, lags=(24, 48, 168)) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    x = pd.Series(series).dropna().to_numpy(dtype=float)
    lb = acorr_ljungbox(x, lags=list(lags), return_df=True)
    return {int(k): {"lb_stat": float(r["lb_stat"]), "lb_pvalue": float(r["lb_pvalue"])} for k, r in lb.iterrows()}


def newey_west_lrv(d: np.ndarray, bandwidth: int) -> float:
    """Bartlett-kernel (Newey-West) long-run variance."""
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    lrv = np.dot(d, d) / n
    for k in range(1, bandwidth + 1):
        gamma = np.dot(d[k:], d[:-k]) / n
        lrv += 2.0 * (1.0 - k / (bandwidth + 1.0)) * gamma
    return float(lrv)


def diebold_mariano(e_a: np.ndarray, e_b: np.ndarray, bandwidth: int = 37) -> dict:
    """HAC Diebold-Mariano test on absolute-error loss differential d_t = |e_A| - |e_B|.

    Negative DM => model A has lower loss. Two-sided p-value from N(0, 1).
    """
    d = np.abs(np.asarray(e_a, dtype=float)) - np.abs(np.asarray(e_b, dtype=float))
    mask = np.isfinite(d)
    d = d[mask]
    n = len(d)
    lrv = newey_west_lrv(d, bandwidth)
    dm = float(np.mean(d) / np.sqrt(lrv / n))
    p = float(2.0 * stats.norm.sf(abs(dm)))
    return {"dm_stat": dm, "p_value": p, "mean_loss_diff": float(np.mean(d)), "n": int(n), "bandwidth": bandwidth}
