"""Reads the published outputs for the dashboard and API.

In production the files live on the repository's `data` branch and arrive over HTTPS, so the
app updates every morning without a redeploy. Set PUBLISHED_SOURCE to a folder path to read
local files instead, which the tests and local development use.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
import requests

from ontario_demand.config import PUBLISHED_BASE_URL, PUBLISHED_DIR

CACHE_SECONDS = int(os.environ.get("CACHE_SECONDS", "600"))
SOURCE = os.environ.get("PUBLISHED_SOURCE", "remote")

_cache: dict[str, tuple[float, object]] = {}
_lock = threading.Lock()


def _read_bytes(name: str) -> bytes:
    if SOURCE == "remote":
        response = requests.get(f"{PUBLISHED_BASE_URL}/{name}", timeout=20)
        response.raise_for_status()
        return response.content
    base = PUBLISHED_DIR if SOURCE == "local" else Path(SOURCE)
    return (base / name).read_bytes()


def _cached(name: str, parse):
    now = time.time()
    with _lock:
        hit = _cache.get(name)
        if hit and now - hit[0] < CACHE_SECONDS:
            return hit[1]
    try:
        value = parse(_read_bytes(name))
    except Exception:
        if hit:  # serve the last good copy if the source is briefly unavailable
            return hit[1]
        raise
    with _lock:
        _cache[name] = (now, value)
    return value


def json_file(name: str) -> dict:
    return _cached(name, lambda b: json.loads(b.decode()))


def csv_file(name: str, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    return _cached(name, lambda b: pd.read_csv(io.BytesIO(b), parse_dates=list(parse_dates)))


def forecast() -> dict:
    return json_file("forecast_latest.json")


def forecast_hourly() -> pd.DataFrame:
    frame = pd.DataFrame(forecast()["hourly"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def actuals() -> pd.DataFrame:
    return csv_file("actuals_recent.csv", ("timestamp",))


def recent_forecasts() -> pd.DataFrame:
    return csv_file("recent_forecasts.csv", ("timestamp",))


def daily_errors() -> pd.DataFrame:
    return csv_file("daily_errors.csv", ("day",))


def scorecard() -> dict:
    return json_file("scorecard.json")


def peak_watch() -> dict:
    return json_file("peak_watch.json")


def insights() -> dict:
    return json_file("insights.json")


def status() -> dict:
    return json_file("status.json")


def clear_cache() -> None:
    with _lock:
        _cache.clear()
