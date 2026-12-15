"""Feature engineering with a strict information cutoff.

Every forecast belongs to an issue day C. IESO posts its daily demand file at about 07:30 EST,
and that file runs to hour ending 1 of the same day. A forecast issued at 09:00 EST on day C
can therefore use demand up to the interval that starts at 00:00 on day C and nothing later.
Each row describes one target hour T on day C + k, where k is the horizon in days (one for
the day-ahead forecast, up to seven for the outlook).

Demand features only look at hours at or before the cutoff. Weather features describe the
target hour itself, because a weather forecast for that hour exists at issue time. During
training the weather comes from the reanalysis archive. In the realistic backtest and in
production it comes from forecasts made at the matching lead time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ontario_demand.config import STATIONS
from ontario_demand.data.calendar import calendar_features

HDD_BASE = 18.0  # degrees C, the usual base for heating and cooling degree hours
CDD_BASE = 18.0

# Demand features measured in megawatts. The model sees them only as ratios to the 7-day mean.
DEMAND_LEVEL_COLUMNS = (
    "lag_prev_day_same_hour",
    "lag_prev2_day_same_hour",
    "lag_same_weekday",
    "lag_same_weekday_2",
    "last_known",
    "prev_day_mean",
    "prev_day_max",
    "prev_day_min",
    "mean_28d",
    "max_7d",
    "same_weekday_day_mean",
)


def _station_mean(weather: pd.DataFrame, variable: str) -> pd.Series:
    columns = [f"{variable}_{s.key}" for s in STATIONS if f"{variable}_{s.key}" in weather]
    return weather[columns].mean(axis=1)


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Station columns plus province-wide summaries, indexed by interval start."""
    w = weather.sort_index()
    out = w.copy()
    temp = _station_mean(w, "temperature_2m")
    out["temp_mean"] = temp
    out["apparent_mean"] = _station_mean(w, "apparent_temperature")
    out["humidity_mean"] = _station_mean(w, "relative_humidity_2m")
    out["cloud_mean"] = _station_mean(w, "cloud_cover")
    out["wind_mean"] = _station_mean(w, "wind_speed_10m")
    out["solar_mean"] = _station_mean(w, "shortwave_radiation")
    out["hdh"] = (HDD_BASE - temp).clip(lower=0)
    out["cdh"] = (temp - CDD_BASE).clip(lower=0)
    # buildings respond to heat and cold with a lag, so recent temperature history matters
    out["temp_mean_24h"] = temp.rolling(24, min_periods=12).mean()
    out["temp_mean_72h"] = temp.rolling(72, min_periods=36).mean()
    out["temp_change_24h"] = temp - temp.shift(24, freq="h").reindex(temp.index)
    day = temp.index.normalize()
    out["temp_day_max"] = temp.groupby(day).transform("max")
    out["temp_day_min"] = temp.groupby(day).transform("min")
    out["apparent_day_max"] = out["apparent_mean"].groupby(day).transform("max")
    out["humidex_proxy"] = out["apparent_mean"] - temp
    return out


def daily_demand_table(demand: pd.Series) -> pd.DataFrame:
    """Daily mean, peak and minimum demand, indexed by day."""
    daily = demand.groupby(demand.index.normalize()).agg(["mean", "max", "min", "count"])
    daily.loc[daily["count"] < 24, ["mean", "max", "min"]] = np.nan
    return daily.drop(columns="count")


def build_features(
    demand: pd.Series,
    weather: pd.DataFrame,
    targets: pd.DatetimeIndex,
    horizon: int,
    weather_feats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Feature rows for target hours forecast `horizon` days ahead.

    `demand` holds actual Ontario demand in MW indexed by interval start. Values after the
    cutoff for each row are never read, which `tests/test_features.py` checks directly.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least one day")
    demand = demand.sort_index()
    targets = pd.DatetimeIndex(targets)
    issue_day = targets.normalize() - pd.Timedelta(days=horizon)
    prev_day = issue_day - pd.Timedelta(days=1)
    cutoff = issue_day  # the 00:00 interval of the issue day is the last known hour

    def lookup(index: pd.DatetimeIndex) -> np.ndarray:
        return demand.reindex(index).to_numpy()

    out = pd.DataFrame(index=targets)
    out["horizon"] = horizon
    hour_offset = pd.to_timedelta(targets.hour, unit="h")
    out["lag_prev_day_same_hour"] = lookup(prev_day + hour_offset)
    out["lag_prev2_day_same_hour"] = lookup(prev_day - pd.Timedelta(days=1) + hour_offset)
    # most recent fully known day with the same weekday as the target
    week_back = 7 if horizon <= 6 else 14
    out["lag_same_weekday"] = lookup(targets - pd.Timedelta(days=week_back))
    out["lag_same_weekday_2"] = lookup(targets - pd.Timedelta(days=week_back + 7))
    out["last_known"] = lookup(cutoff)

    daily = daily_demand_table(demand)
    prev = daily.reindex(prev_day)
    out["prev_day_mean"] = prev["mean"].to_numpy()
    out["prev_day_max"] = prev["max"].to_numpy()
    out["prev_day_min"] = prev["min"].to_numpy()
    rolling7 = daily["mean"].rolling(7, min_periods=5).mean()
    out["mean_7d"] = rolling7.reindex(prev_day).to_numpy()
    rolling28 = daily["mean"].rolling(28, min_periods=20).mean()
    out["mean_28d"] = rolling28.reindex(prev_day).to_numpy()
    peak7 = daily["max"].rolling(7, min_periods=5).max()
    out["max_7d"] = peak7.reindex(prev_day).to_numpy()
    out["same_weekday_day_mean"] = (
        daily["mean"].reindex(targets.normalize() - pd.Timedelta(days=week_back)).to_numpy()
    )

    # the recent shape of the day: average demand at the target hour over the last 7 and 28
    # known days, divided by the average across all hours in the same window
    by_hour = demand.to_frame("v")
    by_hour["day"] = by_hour.index.normalize()
    by_hour["hour"] = by_hour.index.hour
    grid = by_hour.pivot_table(index="day", columns="hour", values="v")
    rows = np.arange(len(targets))
    for window, minimum in ((7, 5), (28, 20)):
        profile = grid.rolling(window, min_periods=minimum).mean()
        profile = profile.div(profile.mean(axis=1), axis=0).reindex(prev_day)
        out[f"hour_profile_{window}d"] = profile.to_numpy()[rows, targets.hour]

    # every demand feature again as a share of the 7-day mean, which keeps the model free of
    # any particular year's demand level
    for column in DEMAND_LEVEL_COLUMNS:
        out[f"{column}_rel"] = out[column] / out["mean_7d"]

    wf = weather_feats if weather_feats is not None else weather_features(weather)
    w = wf.reindex(targets)
    out = pd.concat([out, w.set_axis(out.index)], axis=1)

    # temperature on the last known day, so the model can relate the recent demand level to
    # the weather that produced it
    temp_daily = wf["temp_mean"].groupby(wf.index.normalize()).mean()
    out["prev_day_temp_mean"] = temp_daily.reindex(prev_day).to_numpy()
    out["temp_vs_prev_day"] = out["temp_mean"] - out["prev_day_temp_mean"]

    cal = calendar_features(targets)
    out = pd.concat([out, cal.set_axis(out.index)], axis=1)
    out["prev_day_is_day_off"] = calendar_features(prev_day)["is_day_off"].to_numpy()
    out.index.name = "timestamp"
    return out


def target_frame(demand: pd.Series, targets: pd.DatetimeIndex) -> pd.Series:
    return demand.reindex(pd.DatetimeIndex(targets)).rename("ontario_demand")
