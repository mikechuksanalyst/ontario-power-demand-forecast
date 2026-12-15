"""Accuracy measures for hourly forecasts, daily peaks and prediction intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mape(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    m = ~(np.isnan(a) | np.isnan(p))
    return float(np.mean(np.abs(a[m] - p[m]) / a[m]) * 100)


def mae(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    m = ~(np.isnan(a) | np.isnan(p))
    return float(np.mean(np.abs(a[m] - p[m])))


def rmse(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    m = ~(np.isnan(a) | np.isnan(p))
    return float(np.sqrt(np.mean((a[m] - p[m]) ** 2)))


def bias(actual, predicted) -> float:
    """Mean of forecast minus actual. Positive values mean the forecast ran high."""
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    m = ~(np.isnan(a) | np.isnan(p))
    return float(np.mean(p[m] - a[m]))


def peak_metrics(frame: pd.DataFrame, actual: str = "actual", predicted: str = "forecast") -> dict:
    """Errors in each day's peak level and in the hour the peak lands."""
    f = frame.dropna(subset=[actual, predicted]).copy()
    f["day"] = f.index.normalize()
    rows = []
    for _, g in f.groupby("day"):
        if len(g) < 24:
            continue
        a_idx, p_idx = g[actual].idxmax(), g[predicted].idxmax()
        rows.append(
            {
                "actual_peak": g[actual].max(),
                "forecast_peak": g[predicted].max(),
                "hour_gap": abs((a_idx - p_idx) / pd.Timedelta(hours=1)),
            }
        )
    d = pd.DataFrame(rows)
    if d.empty:
        return {"days": 0}
    return {
        "days": len(d),
        "peak_mape": mape(d["actual_peak"], d["forecast_peak"]),
        "peak_mae": mae(d["actual_peak"], d["forecast_peak"]),
        "peak_hour_exact": float((d["hour_gap"] == 0).mean() * 100),
        "peak_hour_within_1h": float((d["hour_gap"] <= 1).mean() * 100),
    }


def interval_metrics(actual, lower, upper) -> dict:
    a, lo, hi = (np.asarray(x, float) for x in (actual, lower, upper))
    m = ~(np.isnan(a) | np.isnan(lo) | np.isnan(hi))
    return {
        "coverage": float(np.mean((a[m] >= lo[m]) & (a[m] <= hi[m])) * 100),
        "mean_width": float(np.mean(hi[m] - lo[m])),
    }


def summary(actual, predicted) -> dict:
    return {
        "mape": mape(actual, predicted),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "bias": bias(actual, predicted),
    }
