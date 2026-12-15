"""Peak watch for the Industrial Conservation Initiative (ICI).

Large Class A customers in Ontario pay the Global Adjustment according to their share of the
five highest hours of Ontario demand in a base period that runs from 1 May to 30 April. From
the base period that began on 1 May 2022, IESO sets those hours from Ontario Demand values,
the same series this project forecasts. Only one hour per day can count, so the five peaks are
the daily peak hours of the five highest days. IESO's live ICI tracker ranks hours the same way.
A customer that knows a day may become one of those days can cut load and lower its costs for
the following year.

This module tracks the top days in the current base period and turns each day's forecast peak
into a probability that the day beats the current fifth-highest daily peak. The probability comes
from past peak errors: how often the actual daily peak landed above or below the forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# first base period in which IESO used Ontario Demand to choose the peak hours
FIRST_ONTARIO_DEMAND_BASE_PERIOD = 2022


def base_period_start(ts: pd.Timestamp) -> pd.Timestamp:
    year = ts.year if ts.month >= 5 else ts.year - 1
    return pd.Timestamp(year=year, month=5, day=1)


def base_period_label(start: pd.Timestamp) -> str:
    return f"{start:%d %b %Y} to {start + pd.DateOffset(years=1) - pd.Timedelta(days=1):%d %b %Y}"


def daily_peaks(demand: pd.Series) -> pd.Series:
    """The highest hour of each day, indexed by the timestamp of that hour."""
    demand = demand.dropna()
    idx = demand.groupby(demand.index.normalize()).idxmax()
    return demand.loc[idx.to_numpy()]


def top_hours(demand: pd.Series, start: pd.Timestamp, end: pd.Timestamp, n: int = 10) -> pd.DataFrame:
    """The `n` highest daily peak hours in a window, at most one hour per day."""
    window = demand[(demand.index >= start) & (demand.index < end)]
    top = daily_peaks(window).sort_values(ascending=False).head(n)
    out = top.rename("ontario_demand").to_frame()
    out["rank"] = range(1, len(out) + 1)
    out.index.name = "timestamp"
    return out.reset_index()


def peak_ratio_sample(backtest: pd.DataFrame, column: str, horizon: int) -> np.ndarray:
    """Actual daily peak divided by forecast daily peak, one value per backtest day."""
    b = backtest[backtest["horizon"] == horizon].dropna(subset=["actual", column])
    daily = b.groupby(b.index.normalize()).agg(actual=("actual", "max"), forecast=(column, "max"),
                                               n=("actual", "size"))
    daily = daily[daily["n"] == 24]
    return (daily["actual"] / daily["forecast"]).to_numpy()


def exceed_probability(forecast_peak: float, threshold: float, ratios: np.ndarray) -> float:
    if len(ratios) == 0 or np.isnan(forecast_peak):
        return float("nan")
    return float(np.mean(forecast_peak * ratios > threshold))


def risk_label(probability: float) -> str:
    if np.isnan(probability):
        return "unknown"
    if probability >= 0.5:
        return "high"
    if probability >= 0.15:
        return "elevated"
    return "low"


def evaluate_alerts(
    demand: pd.Series,
    backtest: pd.DataFrame,
    column: str,
    horizon: int = 1,
    alert_probability: float = 0.15,
    ratio_window_days: int = 365,
) -> pd.DataFrame:
    """Replay peak alerts day by day through each complete base period in the backtest.

    For each day the threshold is the fifth-highest daily peak of the base period up to the issue
    cutoff, and the error sample uses only backtest days before that day. The result has one
    row per day with the probability, whether an alert fired, and whether the day turned out
    to hold one of the base period's final top five hours.
    """
    b = backtest[backtest["horizon"] == horizon].dropna(subset=["actual", column])
    daily = b.groupby(b.index.normalize()).agg(actual_peak=("actual", "max"),
                                               forecast_peak=(column, "max"), n=("actual", "size"))
    daily = daily[daily["n"] == 24]
    peaks_by_day = b.groupby(b.index.normalize())["actual"].max()
    rows = []
    for day, rec in daily.iterrows():
        start = base_period_start(day)
        if start.year < FIRST_ONTARIO_DEMAND_BASE_PERIOD:
            continue
        cutoff = day - pd.Timedelta(days=horizon)  # last known hour starts at 00:00 on issue day
        known = daily_peaks(demand[(demand.index >= start) & (demand.index <= cutoff)])
        threshold = known.nlargest(5).min() if len(known) >= 5 else np.nan
        past = peaks_by_day.index[(peaks_by_day.index < day - pd.Timedelta(days=horizon))
                                  & (peaks_by_day.index >= day - pd.Timedelta(days=ratio_window_days))]
        ratios = (daily.loc[daily.index.isin(past), "actual_peak"]
                  / daily.loc[daily.index.isin(past), "forecast_peak"]).to_numpy()
        prob = exceed_probability(rec["forecast_peak"], threshold, ratios) if len(ratios) >= 60 else np.nan
        rows.append({"day": day, "base_period": start, "threshold": threshold,
                     "forecast_peak": rec["forecast_peak"], "actual_peak": rec["actual_peak"],
                     "probability": prob})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["alert"] = out["probability"] >= alert_probability
    finals = {}
    for start in out["base_period"].unique():
        end = start + pd.DateOffset(years=1)
        top5 = top_hours(demand, start, end, n=5)
        finals[start] = set(top5["timestamp"].dt.normalize())
    out["top5_day"] = [d in finals[s] for d, s in zip(out["day"], out["base_period"], strict=True)]
    return out


def alert_summary(alerts: pd.DataFrame, demand: pd.Series) -> pd.DataFrame:
    """Per complete base period: top-five days caught and how many alert days it took."""
    rows = []
    last_known = demand.dropna().index.max()
    for start, g in alerts.groupby("base_period"):
        end = start + pd.DateOffset(years=1)
        complete = last_known >= end - pd.Timedelta(hours=1)
        g = g.dropna(subset=["probability"])
        top5_days = g[g["top5_day"]]
        rows.append({
            "base_period": base_period_label(start),
            "complete": bool(complete),
            "days_scored": len(g),
            "top5_days_in_sample": int(top5_days["day"].nunique()),
            "top5_days_alerted": int(top5_days["alert"].sum()),
            "alert_days": int(g["alert"].sum()),
        })
    return pd.DataFrame(rows)
