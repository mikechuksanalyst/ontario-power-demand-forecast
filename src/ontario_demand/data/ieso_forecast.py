"""IESO's own Ontario demand forecast, taken from the daily Adequacy reports.

IESO republishes the Adequacy report for each delivery day many times, starting about five
weeks ahead. Every version is kept as PUB_Adequacy3_YYYYMMDD_vN.xml and its header records
when it was created. For a fair comparison this module picks, for each delivery day, the
latest version created no later than the issue time of this project's day-ahead forecast
(09:00 EST the day before). Report times are read as Eastern Standard Time, the convention
IESO uses for its market reports.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, time, timedelta

import pandas as pd

from ontario_demand.config import IESO_ADEQUACY_DIR, ISSUE_HOUR
from ontario_demand.data.http import _session, get

log = logging.getLogger(__name__)
NS = {"i": "http://www.ieso.ca/schema"}
_CREATED = re.compile(rb"<CreatedAt>([^<]+)</CreatedAt>")


def list_versions() -> dict[date, list[int]]:
    listing = get(IESO_ADEQUACY_DIR).text
    versions: dict[date, list[int]] = {}
    for day, version in re.findall(r'href="PUB_Adequacy3_(\d{8})_v(\d+)\.xml"', listing):
        key = datetime.strptime(day, "%Y%m%d").date()
        versions.setdefault(key, []).append(int(version))
    return {k: sorted(v) for k, v in versions.items()}


def _url(day: date, version: int | None = None) -> str:
    suffix = f"_v{version}" if version is not None else ""
    return f"{IESO_ADEQUACY_DIR}PUB_Adequacy3_{day:%Y%m%d}{suffix}.xml"


def created_at(day: date, version: int) -> datetime:
    """Read only the first kilobyte of a version to find its creation time."""
    response = _session.get(_url(day, version), headers={"Range": "bytes=0-1023"}, timeout=60)
    response.raise_for_status()
    match = _CREATED.search(response.content)
    if not match:
        raise ValueError(f"No CreatedAt in {day} v{version}")
    return datetime.fromisoformat(match.group(1).decode())


def parse_forecast(xml_text: str) -> pd.DataFrame:
    root = ET.fromstring(xml_text)
    delivery = root.find(".//i:DeliveryDate", NS).text
    created = root.find(".//i:CreatedAt", NS).text
    rows = []
    for node in root.findall(".//i:OntarioDemand/i:ForecastOntDemand/i:Demand", NS):
        hour = int(node.find("i:DeliveryHour", NS).text)
        mw = node.find("i:EnergyMW", NS).text
        rows.append({"hour": hour, "ieso_forecast": float(mw) if mw else float("nan")})
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.Timestamp(delivery) + pd.to_timedelta(frame["hour"] - 1, unit="h")
    frame["ieso_created_at"] = pd.Timestamp(created)
    return frame[["timestamp", "ieso_forecast", "ieso_created_at"]]


def day_ahead_version(day: date, versions: list[int], issue_hour: int = ISSUE_HOUR) -> int | None:
    """Binary search for the newest version created before the day-ahead issue time."""
    deadline = datetime.combine(day - timedelta(days=1), time(issue_hour))
    lo, hi, best = 0, len(versions) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if created_at(day, versions[mid]) <= deadline:
            best, lo = versions[mid], mid + 1
        else:
            hi = mid - 1
    return best


def fetch_day_ahead(days: list[date], versions: dict[date, list[int]] | None = None) -> pd.DataFrame:
    versions = versions or list_versions()
    frames = []
    for day in days:
        available = versions.get(day)
        if not available:
            continue
        chosen = day_ahead_version(day, available)
        if chosen is None:
            continue
        frames.append(parse_forecast(get(_url(day, chosen)).text))
        log.info("IESO day-ahead forecast for %s from version %d", day, chosen)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_latest(day: date) -> pd.DataFrame:
    """The current published forecast for a delivery day, used by the daily job."""
    return parse_forecast(get(_url(day)).text)
