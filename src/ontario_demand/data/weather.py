"""Hourly weather for the six Ontario stations from Open-Meteo.

Three sources feed the project:

* the archive API (reanalysis) for observed history,
* the forecast API for the last few days and the next week,
* the previous-runs API for forecasts exactly as they stood one to seven days before each
  hour. The backtest uses these so that the model never sees weather it could not have known.

Open-Meteo returns timestamps in UTC when asked for GMT. They are shifted to Eastern Standard
Time to line up with IESO hours, then mapped onto IESO intervals. Instantaneous variables such
as temperature take the mean of the readings at the start and end of the interval. Radiation
and precipitation already describe the preceding hour, so the reading at the end of the
interval is used.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta

import pandas as pd

from ontario_demand.config import (
    IESO_UTC_OFFSET_HOURS,
    OPEN_METEO_ARCHIVE,
    OPEN_METEO_FORECAST,
    OPEN_METEO_PREVIOUS_RUNS,
    STATIONS,
    WEATHER_VARIABLES,
)
from ontario_demand.data.http import get

log = logging.getLogger(__name__)

FLUX_VARIABLES = {"shortwave_radiation", "precipitation"}


def _query(url: str, variables: list[str], **params) -> pd.DataFrame:
    base = {
        "latitude": ",".join(str(s.latitude) for s in STATIONS),
        "longitude": ",".join(str(s.longitude) for s in STATIONS),
        "hourly": ",".join(variables),
        "timezone": "GMT",
    }
    base.update(params)
    payload = get(url, params=base).json()
    if isinstance(payload, dict):
        payload = [payload]
    frames = []
    for station, block in zip(STATIONS, payload, strict=True):
        hourly = pd.DataFrame(block["hourly"])
        hourly["time"] = pd.to_datetime(hourly["time"]) + pd.Timedelta(hours=IESO_UTC_OFFSET_HOURS)
        hourly = hourly.set_index("time")
        hourly.columns = [f"{column}_{station.key}" for column in hourly.columns]
        frames.append(hourly)
    return pd.concat(frames, axis=1).sort_index()


def to_intervals(readings: pd.DataFrame) -> pd.DataFrame:
    """Map point readings stamped on the hour onto hourly intervals indexed by their start."""
    readings = readings.sort_index()
    readings = readings[~readings.index.duplicated(keep="last")]
    nxt = readings.shift(-1, freq="h").reindex(readings.index)
    out = pd.DataFrame(index=readings.index)
    for column in readings.columns:
        is_flux = any(column.startswith(v) for v in FLUX_VARIABLES)
        out[column] = nxt[column] if is_flux else (readings[column] + nxt[column]) / 2
    out.index.name = "timestamp"
    return out.dropna(how="all")


def fetch_archive(start: date, end: date, chunk_years: int = 2) -> pd.DataFrame:
    """Observed history from the reanalysis archive, downloaded in chunks."""
    frames = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(date(chunk_start.year + chunk_years, 1, 1) - timedelta(days=1), end)
        log.info("Weather archive %s to %s", chunk_start, chunk_end)
        frames.append(
            _query(
                OPEN_METEO_ARCHIVE,
                list(WEATHER_VARIABLES),
                start_date=chunk_start.isoformat(),
                # one extra day so the last interval of the range has an end reading
                end_date=(chunk_end + timedelta(days=1)).isoformat(),
            )
        )
        chunk_start = chunk_end + timedelta(days=1)
    return to_intervals(pd.concat(frames))


def fetch_recent_and_forecast(past_days: int = 14, forecast_days: int = 9) -> pd.DataFrame:
    """Recent observed-ish hours plus the forecast for the coming days."""
    raw = _query(
        OPEN_METEO_FORECAST,
        list(WEATHER_VARIABLES),
        past_days=past_days,
        forecast_days=forecast_days,
    )
    return to_intervals(raw)


def fetch_previous_runs(start: date, end: date, lead_days: tuple[int, ...] = (1,),
                        chunk_days: int = 90, pause: float = 5.0) -> dict[int, pd.DataFrame]:
    """Archived forecasts at fixed lead times, returned as one frame per lead day.

    Each frame uses the same column names as the archive so it can drop straight into the
    feature pipeline in place of observed weather.
    """
    results: dict[int, pd.DataFrame] = {}
    for lead in lead_days:
        variables = [f"{v}_previous_day{lead}" for v in WEATHER_VARIABLES]
        frames = []
        chunk_start = start
        while chunk_start <= end:
            chunk_end = min(chunk_start + timedelta(days=chunk_days), end)
            log.info("Previous-run weather, lead %d day(s), %s to %s", lead, chunk_start, chunk_end)
            frames.append(
                _query(
                    OPEN_METEO_PREVIOUS_RUNS,
                    variables,
                    start_date=chunk_start.isoformat(),
                    end_date=(chunk_end + timedelta(days=1)).isoformat(),
                )
            )
            chunk_start = chunk_end + timedelta(days=1)
            time.sleep(pause)
        raw = pd.concat(frames)
        raw.columns = [c.replace(f"_previous_day{lead}", "") for c in raw.columns]
        results[lead] = to_intervals(raw)
    return results


def merge_weather(history: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """Prefer archive values and fill the gap at the end with recent and forecast values."""
    combined = pd.concat([history, recent[~recent.index.isin(history.dropna().index)]])
    combined = combined[~combined.index.duplicated(keep="first")]
    return combined.sort_index()
