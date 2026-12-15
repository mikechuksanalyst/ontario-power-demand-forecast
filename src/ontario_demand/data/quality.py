"""Data quality checks run after every download. Failures stop the pipeline loudly."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# In IESO's files from 2010 onward, hourly Ontario demand ranges from about 9.8 GW to 25.6 GW.
# A value far outside these bounds points to a parsing fault.
DEMAND_MIN_MW = 5_000
DEMAND_MAX_MW = 35_000


@dataclass
class QualityReport:
    rows: int
    first: pd.Timestamp | None
    last: pd.Timestamp | None
    missing_hours: int
    duplicate_hours: int
    out_of_range: int
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {
            "rows": self.rows,
            "first": str(self.first),
            "last": str(self.last),
            "missing_hours": self.missing_hours,
            "duplicate_hours": self.duplicate_hours,
            "out_of_range": self.out_of_range,
            "problems": self.problems,
        }


def check_demand(frame: pd.DataFrame, max_missing_share: float = 0.001) -> QualityReport:
    ts = frame["timestamp"]
    full = pd.date_range(ts.min(), ts.max(), freq="h")
    missing = len(full.difference(pd.DatetimeIndex(ts)))
    duplicates = int(ts.duplicated().sum())
    demand = frame["ontario_demand"]
    out_of_range = int(((demand < DEMAND_MIN_MW) | (demand > DEMAND_MAX_MW)).sum())

    report = QualityReport(len(frame), ts.min(), ts.max(), missing, duplicates, out_of_range)
    if duplicates:
        report.problems.append(f"{duplicates} duplicated hours")
    if out_of_range:
        report.problems.append(f"{out_of_range} hours outside {DEMAND_MIN_MW}-{DEMAND_MAX_MW} MW")
    if len(full) and missing / len(full) > max_missing_share:
        report.problems.append(f"{missing} missing hours ({missing / len(full):.3%})")
    return report


def check_weather(frame: pd.DataFrame, expected_columns: list[str]) -> list[str]:
    problems = []
    absent = [c for c in expected_columns if c not in frame.columns]
    if absent:
        problems.append(f"missing weather columns: {absent[:5]}")
    temps = frame[[c for c in frame.columns if c.startswith("temperature_2m")]]
    if ((temps < -55) | (temps > 45)).any().any():
        problems.append("temperature readings outside -55 to 45 C")
    return problems
