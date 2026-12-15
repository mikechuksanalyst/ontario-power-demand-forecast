"""Ontario statutory holidays and calendar flags that shift electricity demand."""

from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd


@lru_cache(maxsize=4)
def _ontario_holidays(first_year: int, last_year: int, optional: bool = False) -> dict:
    """Statutory holidays, or with `optional` the days many employers close without a legal
    requirement (Easter Monday, the Civic Holiday in August and Remembrance Day)."""
    years = range(first_year, last_year + 1)
    statutory = dict(holidays.Canada(subdiv="ON", years=years, observed=True))
    if not optional:
        return statutory
    both = dict(holidays.Canada(subdiv="ON", years=years, observed=True,
                                categories=("public", "optional")))
    return {d: n for d, n in both.items() if d not in statutory}


def holiday_table(first_year: int, last_year: int, optional: bool = False) -> pd.DataFrame:
    table = pd.DataFrame(
        sorted(_ontario_holidays(first_year, last_year, optional).items()),
        columns=["date", "holiday"],
    )
    table["date"] = pd.to_datetime(table["date"])
    return table


def calendar_features(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar columns for a set of interval-start timestamps in EST."""
    ts = pd.DatetimeIndex(timestamps)
    days = ts.normalize()
    table = holiday_table(ts.year.min() - 1, ts.year.max() + 1)
    holiday_days = pd.DatetimeIndex(table["date"])

    out = pd.DataFrame(index=ts)
    out["hour"] = ts.hour
    out["dow"] = ts.dayofweek
    out["month"] = ts.month
    out["doy"] = ts.dayofyear
    out["is_weekend"] = (ts.dayofweek >= 5).astype(int)
    out["is_holiday"] = days.isin(holiday_days).astype(int)
    optional_days = pd.DatetimeIndex(holiday_table(ts.year.min() - 1, ts.year.max() + 1, True)["date"])
    out["is_optional_holiday"] = days.isin(optional_days).astype(int)

    # distance to the nearest holiday, capped, captures bridge days and long weekends
    holiday_ns = np.sort(holiday_days.values.astype("datetime64[D]").astype(np.int64))
    day_ns = days.values.astype("datetime64[D]").astype(np.int64)
    idx = np.searchsorted(holiday_ns, day_ns)
    prev_gap = day_ns - holiday_ns[np.clip(idx - 1, 0, len(holiday_ns) - 1)]
    next_gap = holiday_ns[np.clip(idx, 0, len(holiday_ns) - 1)] - day_ns
    out["days_since_holiday"] = np.clip(prev_gap, 0, 7)
    out["days_to_holiday"] = np.clip(next_gap, 0, 7)

    # demand runs low between Christmas and New Year even on working days
    out["is_holiday_season"] = (
        ((ts.month == 12) & (ts.day >= 24)) | ((ts.month == 1) & (ts.day <= 2))
    ).astype(int)
    out["is_day_off"] = ((out["is_weekend"] == 1) | (out["is_holiday"] == 1)).astype(int)

    # smooth seasonal position so the model sees 31 December next to 1 January
    out["doy_sin"] = np.sin(2 * np.pi * out["doy"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["doy"] / 365.25)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["year"] = ts.year
    return out
