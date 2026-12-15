from pathlib import Path

import pandas as pd

from ontario_demand.data import ieso, ieso_forecast
from ontario_demand.data.calendar import calendar_features
from ontario_demand.data.quality import check_demand
from ontario_demand.data.weather import to_intervals

FIXTURES = Path(__file__).parent / "fixtures"


def test_demand_csv_skips_comments_and_maps_hour_ending_to_interval_start():
    frame = ieso.parse_demand_csv((FIXTURES / "PUB_Demand_sample.csv").read_text())
    assert list(frame.columns) == ["timestamp", "ontario_demand", "market_demand"]
    assert len(frame) == 3
    # hour ending 24 on 13 December covers 23:00 to 24:00, hour ending 1 on 14 December 00:00 to 01:00
    assert frame["timestamp"].tolist() == [
        pd.Timestamp("2026-12-13 22:00"),
        pd.Timestamp("2026-12-13 23:00"),
        pd.Timestamp("2026-12-14 00:00"),
    ]
    assert frame["ontario_demand"].tolist() == [16028, 15619, 15114]


def test_combine_keeps_latest_value_for_repeated_hours():
    a = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"]),
                      "ontario_demand": [100.0, 200.0], "market_demand": [1.0, 2.0]})
    b = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-01 01:00"]),
                      "ontario_demand": [250.0], "market_demand": [3.0]})
    out = ieso.combine([a, b])
    assert out["ontario_demand"].tolist() == [100.0, 250.0]


def test_adequacy_parser_reads_ontario_demand_forecast():
    frame = ieso_forecast.parse_forecast((FIXTURES / "PUB_Adequacy3_sample.xml").read_text())
    assert frame["ieso_forecast"].tolist() == [15581.0, 15226.0, 14958.0]
    assert frame["timestamp"].iloc[0] == pd.Timestamp("2026-12-15 00:00")
    assert frame["ieso_created_at"].iloc[0] == pd.Timestamp("2026-12-14 22:25:16")


def test_quality_check_flags_gaps_and_bad_values():
    ts = pd.date_range("2026-01-01", periods=100, freq="h").delete(50)
    frame = pd.DataFrame({"timestamp": ts, "ontario_demand": 15000.0})
    frame.loc[3, "ontario_demand"] = 60000.0
    report = check_demand(frame)
    assert report.missing_hours == 1
    assert report.out_of_range == 1
    assert not report.ok


def test_calendar_marks_ontario_holidays_and_weekends():
    ts = pd.DatetimeIndex(["2026-07-01 12:00", "2026-07-04 12:00", "2026-07-06 12:00",
                           "2026-12-25 12:00", "2026-08-03 12:00"])
    cal = calendar_features(ts)
    # Canada Day, a Saturday, an ordinary Monday, Christmas Day, the Civic Holiday
    assert cal["is_holiday"].tolist() == [1, 0, 0, 1, 0]
    assert cal["is_optional_holiday"].tolist() == [0, 0, 0, 0, 1]
    assert cal["is_weekend"].tolist() == [0, 1, 0, 0, 0]
    assert cal.loc[pd.Timestamp("2026-12-25 12:00"), "is_holiday_season"] == 1


def test_weather_intervals_average_point_readings_and_shift_fluxes():
    idx = pd.date_range("2026-01-01 00:00", periods=3, freq="h")
    raw = pd.DataFrame({"temperature_2m_tor": [0.0, 2.0, 4.0],
                        "precipitation_tor": [0.0, 1.5, 0.5]}, index=idx)
    out = to_intervals(raw)
    assert out.loc[idx[0], "temperature_2m_tor"] == 1.0
    # precipitation stamped 01:00 describes 00:00 to 01:00
    assert out.loc[idx[0], "precipitation_tor"] == 1.5
    # the last reading has no end-of-interval partner, so its interval is dropped
    assert idx[2] not in out.index
