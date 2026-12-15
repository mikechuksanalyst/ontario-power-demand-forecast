"""End-to-end jobs: refresh data, train, forecast, score and publish.

GitHub Actions runs these through the command line in `cli.py`. Every job reads and writes the
folders defined in `config.py`, so the same code runs on a laptop and in the scheduled
workflow.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ontario_demand import metrics
from ontario_demand.backtest import interval_table
from ontario_demand.config import (
    INTERVAL_LEVEL,
    MODELS_DIR,
    PROCESSED_DIR,
    PUBLISHED_DIR,
    RAW_DIR,
    START_YEAR,
    ensure_dirs,
)
from ontario_demand.data import ieso, ieso_forecast, weather
from ontario_demand.data.quality import check_demand, check_weather
from ontario_demand.features import build_features, weather_features
from ontario_demand.models import LightGBMForecaster
from ontario_demand.peaks import (
    base_period_label,
    base_period_start,
    daily_peaks,
    exceed_probability,
    risk_label,
    top_hours,
)

log = logging.getLogger(__name__)

DEMAND_FILE = RAW_DIR / "ieso_demand.parquet"
WEATHER_ARCHIVE_FILE = RAW_DIR / "weather_archive.parquet"
WEATHER_RECENT_FILE = RAW_DIR / "weather_recent.parquet"
IESO_FORECAST_FILE = RAW_DIR / "ieso_day_ahead_forecast.parquet"
FORECAST_LOG_FILE = PROCESSED_DIR / "forecast_log.parquet"
BACKTEST_FILE = PROCESSED_DIR / "backtest.parquet"
INTERVALS_FILE = MODELS_DIR / "interval_table.parquet"
PEAK_RATIOS_FILE = MODELS_DIR / "peak_ratios.parquet"
DAY_AHEAD_MODEL = MODELS_DIR / "lgbm_day_ahead.joblib"
OUTLOOK_MODEL = MODELS_DIR / "lgbm_outlook.joblib"
MODEL_INFO_FILE = MODELS_DIR / "model_info.json"

OUTLOOK_HORIZONS = tuple(range(1, 8))
# weather from the forecast API replaces archive values for the most recent days, where the
# archive itself is still filling in
RECENT_WEATHER_DAYS = 3


def now_est() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=5)


# ---------------------------------------------------------------------------------- loading


def load_demand() -> pd.Series:
    frame = pd.read_parquet(DEMAND_FILE)
    return frame.set_index("timestamp")["ontario_demand"].astype(float).sort_index()


def load_weather() -> pd.DataFrame:
    """Archive history with the recent and forecast hours laid over the last few days."""
    archive = pd.read_parquet(WEATHER_ARCHIVE_FILE)
    if not WEATHER_RECENT_FILE.exists():
        return archive
    recent = pd.read_parquet(WEATHER_RECENT_FILE)
    switch = recent.index.min().normalize() + pd.Timedelta(days=1)
    switch = min(switch, now_est().normalize() - pd.Timedelta(days=RECENT_WEATHER_DAYS))
    combined = pd.concat([archive[archive.index < switch], recent[recent.index >= switch]])
    return combined[~combined.index.duplicated(keep="last")].sort_index()


# ---------------------------------------------------------------------------------- refresh


def update_data(full: bool = False) -> dict:
    """Pull new demand, weather and IESO forecasts. Incremental unless `full` is set."""
    ensure_dirs()
    today = now_est().date()

    if full or not DEMAND_FILE.exists():
        demand = ieso.fetch_history(START_YEAR, today.year)
    else:
        old = pd.read_parquet(DEMAND_FILE)
        years = sorted({today.year, (today - timedelta(days=40)).year})
        new = [ieso.fetch_year(y) for y in years] + [ieso.fetch_current()]
        demand = ieso.combine([old, *new])
    report = check_demand(demand)
    if not report.ok:
        raise RuntimeError(f"Demand data failed quality checks: {report.problems}")
    demand.to_parquet(DEMAND_FILE, index=False)

    if full or not WEATHER_ARCHIVE_FILE.exists():
        archive = weather.fetch_archive(date(START_YEAR - 1, 12, 20), today)
    else:
        archive = pd.read_parquet(WEATHER_ARCHIVE_FILE)
        start = (archive.index.max() - pd.Timedelta(days=14)).date()
        try:
            fresh = weather.fetch_archive(start, today)
            archive = pd.concat([archive[archive.index < fresh.index.min()], fresh])
        except Exception as exc:
            # the forecast API below also returns the last two weeks, so the forecast can still
            # run; the archive catches up on the next successful day
            log.warning("Weather archive refresh failed, keeping the stored copy: %s", exc)
    last_demand = demand["timestamp"].max()
    archive = archive[archive.index <= last_demand + pd.Timedelta(days=1)]
    archive.to_parquet(WEATHER_ARCHIVE_FILE)

    recent = weather.fetch_recent_and_forecast()
    problems = check_weather(recent, list(archive.columns))
    if problems:
        raise RuntimeError(f"Weather data failed quality checks: {problems}")
    recent.to_parquet(WEATHER_RECENT_FILE)

    snapshot_ieso_forecast()
    return {"demand": report.as_dict(), "weather_until": str(recent.index.max())}


def snapshot_ieso_forecast() -> None:
    """Store IESO's current forecast for tomorrow. Run at issue time, this is its day-ahead view."""
    tomorrow = (now_est() + pd.Timedelta(days=1)).date()
    try:
        latest = ieso_forecast.fetch_latest(tomorrow)
    except Exception as exc:  # the report site sometimes lags, and the job should go on
        log.warning("Could not fetch IESO forecast for %s: %s", tomorrow, exc)
        return
    if IESO_FORECAST_FILE.exists():
        old = pd.read_parquet(IESO_FORECAST_FILE)
        latest = pd.concat([old[~old["timestamp"].isin(latest["timestamp"])], latest])
    latest.sort_values("timestamp").to_parquet(IESO_FORECAST_FILE, index=False)


# ---------------------------------------------------------------------------------- training


def train() -> dict:
    """Fit the day-ahead and outlook models on all history with observed weather."""
    ensure_dirs()
    demand = load_demand()
    archive = pd.read_parquet(WEATHER_ARCHIVE_FILE)
    wf = weather_features(archive)
    last_known = demand.dropna().index.max()
    targets = pd.date_range(f"{START_YEAR}-02-01", last_known, freq="h")

    X1 = build_features(demand, archive, targets, 1, wf)
    day_ahead = LightGBMForecaster().fit(X1, demand.reindex(X1.index))
    day_ahead.save(DAY_AHEAD_MODEL)

    X7 = pd.concat([build_features(demand, archive, targets, h, wf) for h in OUTLOOK_HORIZONS])
    outlook = LightGBMForecaster().fit(X7, demand.reindex(X7.index))
    outlook.save(OUTLOOK_MODEL)

    info = {
        "trained_at": str(now_est().round("s")),
        "trained_until": str(last_known),
        "training_rows_day_ahead": int(len(X1)),
        "training_rows_outlook": int(len(X7)),
        "features": day_ahead.features_,
        "top_features": day_ahead.importance().head(15).round(0).to_dict(),
    }
    MODEL_INFO_FILE.write_text(json.dumps(info, indent=2))
    return info


def calibrate(backtest: pd.DataFrame, column: str) -> None:
    """Interval and peak-risk tables from the most recent year of backtest errors."""
    interval_table(backtest, column, INTERVAL_LEVEL).to_parquet(INTERVALS_FILE, index=False)
    rows = []
    for h in sorted(backtest["horizon"].unique()):
        b = backtest[backtest["horizon"] == h].dropna(subset=["actual", column])
        b = b[b.index >= b.index.max() - pd.Timedelta(days=365)]
        daily = b.groupby(b.index.normalize()).agg(a=("actual", "max"), f=(column, "max"),
                                                   n=("actual", "size"))
        daily = daily[daily["n"] == 24]
        rows.append(pd.DataFrame({"horizon": h, "ratio": daily["a"] / daily["f"]}))
    pd.concat(rows).to_parquet(PEAK_RATIOS_FILE, index=False)


# ---------------------------------------------------------------------------------- forecast


def make_forecast() -> dict:
    """Forecast the next seven days from the latest data and append it to the forecast log."""
    ensure_dirs()
    demand = load_demand()
    wx = load_weather()
    wf = weather_features(wx)
    last_known = demand.dropna().index.max()
    issue_day = last_known.normalize()

    day_ahead = LightGBMForecaster.load(DAY_AHEAD_MODEL)
    outlook = LightGBMForecaster.load(OUTLOOK_MODEL)
    intervals = pd.read_parquet(INTERVALS_FILE).set_index(["horizon", "hour"])
    peak_ratios = pd.read_parquet(PEAK_RATIOS_FILE)

    frames = []
    for h in OUTLOOK_HORIZONS:
        day = issue_day + pd.Timedelta(days=h)
        targets = pd.date_range(day, day + pd.Timedelta(hours=23), freq="h")
        X = build_features(demand, None, targets, h, wf)
        model = day_ahead if h == 1 else outlook
        pred = model.predict(X)
        keys = [(h, t.hour) for t in targets]
        lo = np.array([intervals.loc[k, "ratio_lower"] if k in intervals.index else np.nan for k in keys])
        hi = np.array([intervals.loc[k, "ratio_upper"] if k in intervals.index else np.nan for k in keys])
        frames.append(pd.DataFrame({
            "timestamp": targets, "horizon": h, "forecast": pred,
            "lower": pred * lo, "upper": pred * hi,
            "temp_mean": X["temp_mean"].to_numpy(),
        }))
    hourly = pd.concat(frames, ignore_index=True)
    hourly["issue_day"] = issue_day
    hourly["issued_at"] = now_est().round("s")

    # IESO has not yet posted actual demand for the issue day itself, so the chart shows the
    # day-ahead forecast for it instead, built only from data up to the day before
    today_targets = pd.date_range(issue_day, issue_day + pd.Timedelta(hours=23), freq="h")
    X_today = build_features(demand, None, today_targets, 1, wf)
    today = pd.DataFrame({"timestamp": today_targets, "forecast": day_ahead.predict(X_today)})

    period_start = base_period_start(issue_day + pd.Timedelta(days=1))
    known = daily_peaks(demand[(demand.index >= period_start) & (demand.index <= last_known)])
    threshold = float(known.nlargest(5).min()) if len(known) >= 5 else float("nan")

    days = []
    for h, g in hourly.groupby("horizon"):
        peak_row = g.loc[g["forecast"].idxmax()]
        ratios = peak_ratios.loc[peak_ratios["horizon"] == h, "ratio"].to_numpy()
        prob = exceed_probability(peak_row["forecast"], threshold, ratios)
        days.append({
            "date": str(g["timestamp"].iloc[0].date()),
            "horizon": int(h),
            "peak_mw": round(float(peak_row["forecast"])),
            "peak_lower_mw": round(float(peak_row["lower"])) if pd.notna(peak_row["lower"]) else None,
            "peak_upper_mw": round(float(peak_row["upper"])) if pd.notna(peak_row["upper"]) else None,
            "peak_hour_start_est": int(peak_row["timestamp"].hour),
            "energy_gwh": round(float(g["forecast"].sum()) / 1000, 1),
            "temp_mean_c": round(float(g["temp_mean"].mean()), 1),
            "temp_max_c": round(float(g["temp_mean"].max()), 1),
            "peak_probability": None if np.isnan(prob) else round(prob, 3),
            "peak_risk": risk_label(prob),
        })

    _append_log(hourly)
    payload = {
        "issued_at": str(hourly["issued_at"].iloc[0]),
        "issue_day": str(issue_day.date()),
        "data_through": str(last_known),
        "interval_level": INTERVAL_LEVEL,
        "base_period": base_period_label(period_start),
        "top5_threshold_mw": None if np.isnan(threshold) else round(threshold),
        "days": days,
        "today": [{"timestamp": str(r.timestamp), "forecast": round(float(r.forecast))}
                  for r in today.itertuples()],
        "hourly": [
            {"timestamp": str(r.timestamp), "horizon": int(r.horizon),
             "forecast": round(float(r.forecast)),
             "lower": None if pd.isna(r.lower) else round(float(r.lower)),
             "upper": None if pd.isna(r.upper) else round(float(r.upper)),
             "temp_mean": round(float(r.temp_mean), 1)}
            for r in hourly.itertuples()
        ],
    }
    (PUBLISHED_DIR / "forecast_latest.json").write_text(json.dumps(payload, indent=2))
    return payload


def _append_log(hourly: pd.DataFrame) -> None:
    keep = ["issue_day", "issued_at", "timestamp", "horizon", "forecast", "lower", "upper"]
    new = hourly[keep]
    if FORECAST_LOG_FILE.exists():
        old = pd.read_parquet(FORECAST_LOG_FILE)
        old = old[~old["issue_day"].isin(new["issue_day"].unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_parquet(FORECAST_LOG_FILE, index=False)


# ---------------------------------------------------------------------------------- scoring


def scorecard() -> dict:
    """Score every logged day-ahead forecast, and IESO's, against actual demand."""
    demand = load_demand()
    frames = []
    if FORECAST_LOG_FILE.exists():
        log_df = pd.read_parquet(FORECAST_LOG_FILE)
        live = log_df[log_df["horizon"] == 1][["timestamp", "forecast", "lower", "upper"]]
        live = live.assign(source="live")
        frames.append(live)
    if BACKTEST_FILE.exists():
        bt = pd.read_parquet(BACKTEST_FILE)
        col = "lgbm" if bt["lgbm"].notna().any() else "lgbm_obs_weather"
        bt = bt[bt["horizon"] == 1].reset_index()
        bt = bt.rename(columns={col: "forecast"})[["timestamp", "forecast", "lower", "upper"]]
        frames.append(bt.assign(source="backtest"))
    if not frames:
        return {}
    ours = pd.concat(frames, ignore_index=True)
    # a live forecast replaces the backtest forecast for the same hour
    ours = ours.sort_values("source", key=lambda s: s.map({"backtest": 0, "live": 1}))
    ours = ours.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
    ours["actual"] = demand.reindex(ours.index)

    ieso_fc = pd.read_parquet(IESO_FORECAST_FILE).set_index("timestamp")["ieso_forecast"] \
        if IESO_FORECAST_FILE.exists() else pd.Series(dtype=float)
    ours["ieso_forecast"] = ieso_fc.reindex(ours.index)
    scored = ours.dropna(subset=["actual", "forecast"])
    head = scored.dropna(subset=["ieso_forecast"])

    def _day(g: pd.DataFrame) -> pd.Series:
        full_ieso = g["ieso_forecast"].notna().all()
        return pd.Series({
            "mape": metrics.mape(g["actual"], g["forecast"]),
            "ieso_mape": metrics.mape(g["actual"], g["ieso_forecast"]) if full_ieso else np.nan,
            "source": g["source"].iloc[-1],
        })

    daily = scored.groupby(scored.index.normalize()).apply(_day)
    last_90 = scored[scored.index >= scored.index.max() - pd.Timedelta(days=90)]
    result = {
        "updated_at": str(now_est().round("s")),
        "hours_scored": int(len(scored)),
        "last_90_days": metrics.summary(last_90["actual"], last_90["forecast"]),
        "head_to_head": {
            "hours": int(len(head)),
            "first_day": str(head.index.min().date()) if len(head) else None,
            "last_day": str(head.index.max().date()) if len(head) else None,
            "model": metrics.summary(head["actual"], head["forecast"]) if len(head) else None,
            "ieso": metrics.summary(head["actual"], head["ieso_forecast"]) if len(head) else None,
            "model_peaks": metrics.peak_metrics(head) if len(head) else None,
            "ieso_peaks": metrics.peak_metrics(head, predicted="ieso_forecast") if len(head) else None,
        },
        "live_days": int((daily["source"] == "live").sum()),
    }
    if len(head):
        both = daily.dropna(subset=["ieso_mape"])
        days_won = both["mape"] < both["ieso_mape"]
        result["head_to_head"]["days_model_closer"] = int(days_won.sum())
        result["head_to_head"]["days_compared"] = int(days_won.size)
    (PUBLISHED_DIR / "scorecard.json").write_text(json.dumps(result, indent=2, default=float))
    daily.reset_index(names="day").to_csv(PUBLISHED_DIR / "daily_errors.csv", index=False)
    recent = ours[ours.index >= ours.index.max() - pd.Timedelta(days=60)].reset_index()
    recent.to_csv(PUBLISHED_DIR / "recent_forecasts.csv", index=False)
    return result


# ---------------------------------------------------------------------------------- publish


def publish_actuals(days: int = 60) -> None:
    demand = load_demand()
    recent = demand[demand.index >= demand.index.max() - pd.Timedelta(days=days)]
    recent.rename("actual").reset_index().to_csv(PUBLISHED_DIR / "actuals_recent.csv", index=False)


def publish_peak_watch() -> dict:
    demand = load_demand()
    last = demand.dropna().index.max()
    start = base_period_start(last)
    top = top_hours(demand, start, start + pd.DateOffset(years=1), n=10)
    previous = top_hours(demand, start - pd.DateOffset(years=1), start, n=5)
    out = {
        "base_period": base_period_label(start),
        "data_through": str(last),
        "top10": [{"rank": int(r.rank), "timestamp": str(r.timestamp), "mw": int(r.ontario_demand)}
                  for r in top.itertuples()],
        "previous_period": base_period_label(start - pd.DateOffset(years=1)),
        "previous_top5": [{"rank": int(r.rank), "timestamp": str(r.timestamp), "mw": int(r.ontario_demand)}
                          for r in previous.itertuples()],
    }
    (PUBLISHED_DIR / "peak_watch.json").write_text(json.dumps(out, indent=2))
    return out


PREVIOUS_RUNS_FILE = RAW_DIR / "weather_previous_runs_day{lead}.parquet"
OUTLOOK_BACKTEST_FILE = PROCESSED_DIR / "backtest_outlook.parquet"
PREVIOUS_RUNS_START = date(2024, 1, 1)
DAY_AHEAD_TEST_START = "2023-05-01"
OUTLOOK_TEST_START = "2024-05-01"


def update_previous_runs(leads: tuple[int, ...] = OUTLOOK_HORIZONS) -> None:
    """Archived weather forecasts at lead times of one to seven days, for the honest backtest."""
    end = (now_est() - pd.Timedelta(days=1)).date()
    for lead in leads:
        path = Path(str(PREVIOUS_RUNS_FILE).format(lead=lead))
        start = PREVIOUS_RUNS_START
        old = None
        if path.exists():
            old = pd.read_parquet(path)
            start = (old.index.max() - pd.Timedelta(days=7)).date()
        fresh = weather.fetch_previous_runs(start, end, (lead,))[lead]
        if old is not None:
            fresh = pd.concat([old[old.index < fresh.index.min()], fresh])
        fresh.to_parquet(path)


def load_previous_runs() -> dict[int, pd.DataFrame]:
    out = {}
    for lead in OUTLOOK_HORIZONS:
        path = Path(str(PREVIOUS_RUNS_FILE).format(lead=lead))
        if path.exists():
            out[lead] = pd.read_parquet(path)
    return out


def run_backtests(outlook: bool = True) -> dict:
    """Day-ahead and outlook backtests, then the interval and peak-risk calibration."""
    from ontario_demand.backtest import add_intervals, run_backtest

    demand = load_demand()
    archive = pd.read_parquet(WEATHER_ARCHIVE_FILE)
    fc_weather = load_previous_runs()
    end = str(demand.dropna().index.max().normalize().date())

    day_ahead = run_backtest(demand, archive, DAY_AHEAD_TEST_START, end, horizons=(1,),
                             fold_freq="QS", weather_fc=fc_weather)
    column = "lgbm" if day_ahead["lgbm"].notna().any() else "lgbm_obs_weather"
    day_ahead = add_intervals(day_ahead, column, INTERVAL_LEVEL)
    day_ahead.to_parquet(BACKTEST_FILE)

    frames = [day_ahead]
    if outlook:
        out = run_backtest(demand, archive, OUTLOOK_TEST_START, end, horizons=OUTLOOK_HORIZONS,
                           fold_freq="YS-MAY", weather_fc=fc_weather)
        out.to_parquet(OUTLOOK_BACKTEST_FILE)
        frames.append(out[out["horizon"] > 1])
    elif OUTLOOK_BACKTEST_FILE.exists():
        old = pd.read_parquet(OUTLOOK_BACKTEST_FILE)
        frames.append(old[old["horizon"] > 1])
    combined = pd.concat(frames)
    col = column if combined[column].notna().any() else "lgbm_obs_weather"
    if column == "lgbm":
        # where an outlook hour has no archived weather forecast, fall back to observed weather
        combined["lgbm"] = combined["lgbm"].fillna(combined["lgbm_obs_weather"])
    calibrate(combined, col)
    return {"column": column, "day_ahead_rows": int(len(day_ahead))}


FEATURE_LABELS = {
    "hour_profile_7d": "Hourly shape over the last 7 days",
    "hour_profile_28d": "Hourly shape over the last 28 days",
    "lag_same_weekday_rel": "Same hour, same weekday last week",
    "lag_same_weekday_2_rel": "Same hour, same weekday two weeks back",
    "lag_prev_day_same_hour_rel": "Same hour on the last known day",
    "lag_prev2_day_same_hour_rel": "Same hour two known days back",
    "last_known_rel": "Last known hour",
    "prev_day_mean_rel": "Mean of the last known day",
    "prev_day_max_rel": "Peak of the last known day",
    "prev_day_min_rel": "Minimum of the last known day",
    "mean_28d_rel": "28-day mean demand",
    "max_7d_rel": "7-day peak demand",
    "same_weekday_day_mean_rel": "Mean of the same weekday last week",
    "temp_mean": "Temperature, six-city mean",
    "temp_mean_24h": "Temperature, 24-hour mean",
    "temp_mean_72h": "Temperature, 72-hour mean",
    "temp_day_max": "Daily high temperature",
    "temp_day_min": "Daily low temperature",
    "apparent_mean": "Feels-like temperature",
    "apparent_day_max": "Daily high feels-like temperature",
    "hdh": "Heating degree hours",
    "cdh": "Cooling degree hours",
    "solar_mean": "Solar radiation, six-city mean",
    "prev_day_temp_mean": "Temperature on the last known day",
    "temp_vs_prev_day": "Temperature change from the last known day",
    "is_day_off": "Weekend or holiday",
    "is_holiday": "Statutory holiday",
    "hour": "Hour of day",
    "hour_sin": "Hour of day (sine term)",
    "hour_cos": "Hour of day (cosine term)",
    "dow": "Day of week",
    "doy_sin": "Time of year (sine term)",
    "doy_cos": "Time of year (cosine term)",
    "is_optional_holiday": "Civic Holiday, Easter Monday or Remembrance Day",
    "is_holiday_season": "Christmas to New Year period",
    "days_to_holiday": "Days to the next holiday",
    "days_since_holiday": "Days since the last holiday",
    "is_weekend": "Weekend",
    "humidex_proxy": "Feels-like minus air temperature",
    "temp_change_24h": "Temperature change over 24 hours",
    "humidity_mean": "Humidity, six-city mean",
    "cloud_mean": "Cloud cover, six-city mean",
    "wind_mean": "Wind speed, six-city mean",
    "hour_profile_7d_rel": "Hourly shape over the last 7 days",
    "horizon": "Days ahead",
    "month": "Month",
    "prev_day_is_day_off": "Last known day was a weekend or holiday",
}
STATION_NAMES = {"tor": "Toronto", "ott": "Ottawa", "lon": "London", "wsr": "Windsor",
                 "sud": "Sudbury", "tby": "Thunder Bay"}
VARIABLE_NAMES = {"temperature_2m": "temperature", "apparent_temperature": "feels-like temperature",
                  "relative_humidity_2m": "humidity", "cloud_cover": "cloud cover",
                  "wind_speed_10m": "wind speed", "shortwave_radiation": "solar radiation",
                  "precipitation": "precipitation"}


def feature_label(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    for var, label in VARIABLE_NAMES.items():
        if name.startswith(var + "_"):
            station = STATION_NAMES.get(name.rsplit("_", 1)[1], name)
            return f"{station} {label}"
    return name


def publish_insights() -> dict:
    """Aggregates behind the Insights, Scorecard and Peak watch panels."""
    from ontario_demand.peaks import alert_summary, evaluate_alerts

    demand = load_demand()
    archive = pd.read_parquet(WEATHER_ARCHIVE_FILE)
    last = demand.dropna().index.max()

    # annual totals
    annual = []
    for year, g in demand.groupby(demand.index.year):
        annual.append({"year": int(year), "twh": round(float(g.sum()) / 1e6, 2),
                       "peak_mw": int(g.max()), "peak_time": str(g.idxmax()),
                       "hours": int(g.notna().sum()), "complete": bool(g.notna().sum() >= 8759)})
    a = pd.DataFrame(annual)
    full = a[a["complete"]]
    low = full.loc[full["twh"].idxmin()]
    latest = full.iloc[-1]
    first = full.iloc[0]
    record = a.loc[a["peak_mw"].idxmax()]

    # temperature response, daily
    temp = weather_features(archive)["temp_mean"]
    daily = pd.DataFrame({
        "energy_gwh": demand.groupby(demand.index.normalize()).sum() / 1000,
        "hours": demand.groupby(demand.index.normalize()).count(),
        "temp_mean": temp.groupby(temp.index.normalize()).mean(),
    }).dropna()
    daily = daily[(daily["hours"] == 24) & (daily.index >= last - pd.DateOffset(years=4))]
    coldest = daily.loc[daily["temp_mean"].idxmin()]
    bins = daily.groupby((daily["temp_mean"] // 2) * 2)["energy_gwh"].mean()
    flat = bins[bins <= bins.min() * 1.01]
    flat_low, flat_high = float(flat.index.min()), float(flat.index.max()) + 2

    # hourly profiles over the last three complete years
    years = full["year"].tail(3).tolist()
    recent = demand[demand.index.year.isin(years)]
    winter = recent[recent.index.month.isin([1, 2])]
    summer = recent[recent.index.month.isin([7, 8])]
    w_prof = winter.groupby(winter.index.hour).mean()
    s_prof = summer.groupby(summer.index.hour).mean()

    # model importance
    info = json.loads(MODEL_INFO_FILE.read_text()) if MODEL_INFO_FILE.exists() else {}
    day_ahead = LightGBMForecaster.load(DAY_AHEAD_MODEL)
    imp = day_ahead.importance()
    share = (imp / imp.sum() * 100).head(15)
    importance = [{"feature": k, "label": feature_label(k), "share": round(float(v), 2)}
                  for k, v in share.items()]
    weather_share = float((imp[[c for c in imp.index if feature_label(c) != c and (
        c.startswith(tuple(VARIABLE_NAMES)) or c in {
            "temp_mean", "temp_mean_24h", "temp_mean_72h", "temp_day_max", "temp_day_min",
            "apparent_mean", "apparent_day_max", "hdh", "cdh", "solar_mean", "humidity_mean",
            "cloud_mean", "wind_mean", "humidex_proxy", "temp_change_24h",
            "prev_day_temp_mean", "temp_vs_prev_day"})]].sum()) / imp.sum() * 100)

    # backtest
    bt_out: dict = {}
    alerts_out = None
    alert_note = ""
    if BACKTEST_FILE.exists():
        bt = pd.read_parquet(BACKTEST_FILE)
        honest = bt["lgbm"].notna().any()
        main = "lgbm" if honest else "lgbm_obs_weather"
        scored = bt.dropna(subset=["actual", main])
        if honest:
            scored = scored.dropna(subset=["lgbm"])
        labels = {
            "lgbm": "LightGBM, forecast weather",
            "lgbm_obs_weather": "LightGBM, observed weather (upper bound)",
            "ridge": "Ridge regression, forecast weather",
            "ridge_obs_weather": "Ridge regression, observed weather",
            "naive_same_weekday": "Same hour last week",
            "naive_previous_day": "Same hour on the last known day",
        }
        models = []
        for col, label in labels.items():
            if scored[col].notna().any():
                s = metrics.summary(scored["actual"], scored[col])
                models.append({"model": col, "label": label, **{k: round(v, 6) for k, v in s.items()}})
        models.sort(key=lambda m: m["mape"])
        frame = scored.rename(columns={main: "forecast"})
        bt_out = {
            "period": f"{scored.index.min():%d %b %Y} to {scored.index.max():%d %b %Y}",
            "main_model": main,
            "models": models,
            "peaks": metrics.peak_metrics(frame),
            "intervals": metrics.interval_metrics(scored["actual"], scored["lower"], scored["upper"]),
            "by_month": {str(k): round(v, 6) for k, v in scored.groupby(scored.index.month).apply(
                lambda g: metrics.mape(g["actual"], g[main])).items()},
            "note": ("Each fold trains only on data published before the fold begins. "
                     + ("Forecast-weather rows use Open-Meteo forecasts made about one day ahead."
                        if honest else
                        "Weather inputs are observed values, so these errors understate what a live "
                        "forecast would see.")),
        }
        if OUTLOOK_BACKTEST_FILE.exists():
            ob = pd.read_parquet(OUTLOOK_BACKTEST_FILE)
            col = "lgbm" if ob["lgbm"].notna().any() else "lgbm_obs_weather"
            ob = ob.dropna(subset=["actual", col])
            bt_out["by_horizon"] = [
                {"horizon": int(h), "mape": round(metrics.mape(g["actual"], g[col]), 6)}
                for h, g in ob.groupby("horizon")]
        alerts = evaluate_alerts(demand, bt, main, horizon=1)
        if len(alerts):
            alerts_out = alert_summary(alerts, demand).to_dict("records")
            alert_note = ("An alert fires when the estimated chance of beating the fifth-highest daily "
                          "peak so far reaches 15%. Days without 60 days of earlier peak errors get no "
                          "score, so the first base period is partial.")

    findings = {
        "annual_text": (
            f"Ontario used {first['twh']:.1f} TWh in {int(first['year'])}. Annual demand fell to "
            f"{low['twh']:.1f} TWh in {int(low['year'])} and then climbed back to {latest['twh']:.1f} "
            f"TWh in {int(latest['year'])}. The highest hour since {int(first['year'])} came on "
            f"{pd.Timestamp(record['peak_time']):%d %B %Y} at {int(record['peak_mw']):,} MW."),
        "temperature_text": (
            f"Demand follows temperature in a V shape. Daily energy bottoms out when the six-city "
            f"mean sits between about {flat_low:.0f} °C and {flat_high:.0f} °C and rises in both "
            f"directions as homes and businesses heat or cool. "
            f"The coldest day of the last four years, {coldest.name:%d %B %Y}, averaged "
            f"{coldest['temp_mean']:.1f} °C across the six cities and used "
            f"{coldest['energy_gwh']:,.0f} GWh."),
        "temperature_note": "Each point is one day from the last four years.",
        "profile_years": f"{years[0]} to {years[-1]}",
        "profile_text": (
            f"Winter days carry two peaks, one in the morning and a higher one at the hour starting "
            f"{int(w_prof.idxmax()):02d}:00 EST. Summer demand builds through the afternoon to a single "
            f"peak at the hour starting {int(s_prof.idxmax()):02d}:00 EST as cooling load builds."),
        "importance_text": (
            f"Weather inputs account for {weather_share:.0f}% of the model's total gain. The rest "
            f"comes from recent demand patterns and the calendar. "
            f"The top input is {importance[0]['label'].lower()}."),
    }
    # demand by day and hour over the last year, for the heatmap
    year_back = demand[demand.index > last.normalize() - pd.Timedelta(days=365)]
    grid = year_back.to_frame("mw")
    grid["day"] = grid.index.normalize()
    grid["hour"] = grid.index.hour
    grid = grid.pivot_table(index="day", columns="hour", values="mw").dropna()
    demand_heatmap = {"days": [str(d.date()) for d in grid.index],
                      "values": [[round(float(v)) for v in row] for row in grid.to_numpy()]}

    # backtest error by month and hour of day
    error_heatmap = None
    if bt_out:
        bt = pd.read_parquet(BACKTEST_FILE)
        main = bt_out["main_model"]
        e = bt.dropna(subset=["actual", main])
        ape = (e[main] - e["actual"]).abs() / e["actual"] * 100
        table = ape.groupby([e.index.month, e.index.hour]).mean().unstack()
        error_heatmap = {"months": [int(m) for m in table.index],
                         "values": [[round(float(v), 2) for v in row] for row in table.to_numpy()]}
        banded = e.dropna(subset=["lower", "upper"])
        inside = (banded["actual"] >= banded["lower"]) & (banded["actual"] <= banded["upper"])
        bt_out["coverage_by_hour"] = [round(float(v) * 100, 1)
                                      for v in inside.groupby(banded.index.hour).mean()]

    # the average day as a share of the year's mean hour, first full year against the latest
    shape = {}
    for year in (2012, int(latest["year"])):
        sy = demand[demand.index.year == year]
        prof = sy.groupby(sy.index.hour).mean()
        shape[str(year)] = [round(float(v), 4) for v in (prof / prof.mean())]

    out = {
        "updated_at": str(now_est().round("s")),
        "data_through": str(last),
        "demand_heatmap": demand_heatmap,
        "shape_profiles": shape,
        "error_heatmap": error_heatmap,
        "annual": annual,
        "temperature_points": [{"date": str(i.date()), "temp_mean": round(float(r.temp_mean), 2),
                                "energy_gwh": round(float(r.energy_gwh), 1)}
                               for i, r in daily.iterrows()],
        "profiles": {"Winter (Jan to Feb)": [round(float(v)) for v in w_prof.to_numpy()],
                     "Summer (Jul to Aug)": [round(float(v)) for v in s_prof.to_numpy()]},
        "importance": importance,
        "weather_gain_share": round(weather_share, 1),
        "model": {k: info.get(k) for k in ("trained_at", "trained_until", "training_rows_day_ahead")},
        "backtest": bt_out,
        "peak_alerts": alerts_out,
        "peak_alert_note": alert_note,
        "findings": findings,
    }
    (PUBLISHED_DIR / "insights.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def weekly_job() -> dict:
    """Retrain on the newest data, refresh the backtest and recalibrate the bands."""
    update_data()
    try:
        update_previous_runs()
    except Exception as exc:
        log.warning("Archived weather forecasts unavailable: %s", exc)
    info = train()
    run_backtests(outlook=False)
    publish_insights()
    return info


def daily_job(skip_if_done: bool = False) -> dict:
    """What the scheduled workflow runs each morning."""
    status_file = PUBLISHED_DIR / "status.json"
    if skip_if_done and status_file.exists():
        status = json.loads(status_file.read_text())
        if str(status.get("issued_at", ""))[:10] == str(now_est().date()):
            log.info("Today's forecast already exists, nothing to do")
            return status
    update_data()
    forecast = make_forecast()
    scorecard()
    publish_actuals()
    publish_peak_watch()
    status = {"ok": True, "issued_at": forecast["issued_at"], "issue_day": forecast["issue_day"]}
    (PUBLISHED_DIR / "status.json").write_text(json.dumps(status, indent=2))
    return status
