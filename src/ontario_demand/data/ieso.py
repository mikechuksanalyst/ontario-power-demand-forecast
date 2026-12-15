"""Download and parse IESO hourly demand reports.

IESO publishes one CSV per year. Each file opens with a few comment lines that start with a
backslash, then the columns Date, Hour, Market Demand and Ontario Demand. Hour runs from 1 to
24 and marks the end of the interval in Eastern Standard Time, so hour 1 on 1 January covers
00:00 to 01:00 EST. This module stores each row against the start of its interval.
"""

from __future__ import annotations

import io
import logging
from datetime import date

import pandas as pd

from ontario_demand.config import IESO_DEMAND_CURRENT_URL, IESO_DEMAND_URL, START_YEAR
from ontario_demand.data.http import get

log = logging.getLogger(__name__)


def parse_demand_csv(text: str) -> pd.DataFrame:
    """Turn the text of a PUB_Demand CSV into a tidy hourly frame."""
    lines = [line for line in text.splitlines() if line and not line.startswith("\\")]
    frame = pd.read_csv(io.StringIO("\n".join(lines)))
    frame.columns = [c.strip() for c in frame.columns]
    frame = frame.rename(
        columns={
            "Date": "date",
            "Hour": "hour",
            "Market Demand": "market_demand",
            "Ontario Demand": "ontario_demand",
        }
    )
    frame["hour"] = pd.to_numeric(frame["hour"], errors="coerce")
    frame = frame.dropna(subset=["date", "hour"])
    frame["timestamp"] = pd.to_datetime(frame["date"]) + pd.to_timedelta(frame["hour"] - 1, unit="h")
    for column in ("market_demand", "ontario_demand"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame[["timestamp", "ontario_demand", "market_demand"]]
    return frame.sort_values("timestamp").reset_index(drop=True)


def fetch_year(year: int) -> pd.DataFrame:
    log.info("Downloading IESO demand for %d", year)
    return parse_demand_csv(get(IESO_DEMAND_URL.format(year=year)).text)


def fetch_current() -> pd.DataFrame:
    """The rolling file that IESO updates every hour with the latest actuals."""
    return parse_demand_csv(get(IESO_DEMAND_CURRENT_URL).text)


def fetch_history(start_year: int = START_YEAR, end_year: int | None = None) -> pd.DataFrame:
    end_year = end_year or date.today().year
    frames = [fetch_year(year) for year in range(start_year, end_year + 1)]
    frames.append(fetch_current())
    return combine(frames)


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack frames and keep the most recent value for any repeated hour."""
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["ontario_demand"])
    combined = combined.drop_duplicates(subset="timestamp", keep="last")
    return combined.sort_values("timestamp").reset_index(drop=True)
