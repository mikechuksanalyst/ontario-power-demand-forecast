"""Project-wide settings: paths, data sources, weather stations and model choices."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _find_root() -> Path:
    """The project folder: ONTARIO_DEMAND_ROOT if set, else the nearest folder at or above the
    working directory that holds pyproject.toml, else the source checkout of this file."""
    if os.environ.get("ONTARIO_DEMAND_ROOT"):
        return Path(os.environ["ONTARIO_DEMAND_ROOT"])
    for folder in (Path.cwd(), *Path.cwd().parents):
        if (folder / "pyproject.toml").exists() and (folder / "src" / "ontario_demand").exists():
            return folder
    return Path(__file__).resolve().parents[2]


ROOT = _find_root()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PUBLISHED_DIR = DATA_DIR / "published"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

IESO_DEMAND_URL = "https://reports-public.ieso.ca/public/Demand/PUB_Demand_{year}.csv"
IESO_DEMAND_CURRENT_URL = "https://reports-public.ieso.ca/public/Demand/PUB_Demand.csv"
IESO_ADEQUACY_DIR = "https://reports-public.ieso.ca/public/Adequacy3/"

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"

# First year of demand history used for modelling. Earlier years exist but the
# grid mix and embedded solar were different enough that they add little.
START_YEAR = 2010

# IESO reports every hour in Eastern Standard Time all year, with no daylight saving shift.
IESO_UTC_OFFSET_HOURS = -5


@dataclass(frozen=True)
class Station:
    key: str
    name: str
    latitude: float
    longitude: float


# Six cities that cover the main load centres from the southwest to the northwest.
STATIONS: tuple[Station, ...] = (
    Station("tor", "Toronto", 43.6532, -79.3832),
    Station("ott", "Ottawa", 45.4215, -75.6972),
    Station("lon", "London", 42.9849, -81.2453),
    Station("wsr", "Windsor", 42.3149, -83.0364),
    Station("sud", "Sudbury", 46.4917, -80.9930),
    Station("tby", "Thunder Bay", 48.3809, -89.2477),
)

WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
    "precipitation",
)

# The day-ahead forecast is issued at 09:00 EST on the day before delivery. At that point
# IESO has published demand up to hour ending 9 (the interval that starts at 08:00).
ISSUE_HOUR = 9

# Interval coverage targeted by the forecast bands.
INTERVAL_LEVEL = 0.80

# Branch that holds the published outputs read by the live app.
GITHUB_REPO = os.environ.get("GITHUB_REPOSITORY", "mikechuksanalyst/ontario-power-demand-forecast")
DATA_BRANCH = os.environ.get("DATA_BRANCH", "data")
PUBLISHED_BASE_URL = os.environ.get(
    "PUBLISHED_BASE_URL",
    f"https://raw.githubusercontent.com/{GITHUB_REPO}/{DATA_BRANCH}/data/published",
)

HTTP_TIMEOUT = 60
USER_AGENT = "ontario-power-demand-forecast/1.0 (+https://github.com/" + GITHUB_REPO + ")"


def ensure_dirs() -> None:
    for path in (RAW_DIR, PROCESSED_DIR, PUBLISHED_DIR, MODELS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
