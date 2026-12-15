"""Collects every number quoted in the technical report into reports/report_numbers.json.

The report builder reads only this file and the figures, so each figure in the text traces back
to code that anyone can rerun.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ontario_demand import metrics
from ontario_demand.config import MODELS_DIR, PROCESSED_DIR, PUBLISHED_DIR, RAW_DIR
from ontario_demand.data.calendar import calendar_features
from ontario_demand.features import weather_features
from ontario_demand.peaks import top_hours

OUT = Path(__file__).parent / "report_numbers.json"


def main() -> dict:
    raw = pd.read_parquet(RAW_DIR / "ieso_demand.parquet")
    demand = raw.set_index("timestamp")["ontario_demand"].astype(float).sort_index()
    weather = pd.read_parquet(RAW_DIR / "weather_archive.parquet")
    n = {}

    full = pd.date_range(demand.index.min(), demand.index.max(), freq="h")
    n["data"] = {
        "first": str(demand.index.min()), "last": str(demand.index.max()), "rows": int(len(demand)),
        "missing": [str(t) for t in full.difference(demand.index)],
        "min_mw": int(demand.min()), "max_mw": int(demand.max()),
        "weather_columns": int(weather.shape[1]),
    }

    annual = demand.groupby(demand.index.year).agg(["sum", "max", "count"])
    annual = annual[annual["count"] >= 8759]
    n["annual"] = {int(y): {"twh": round(r["sum"] / 1e6, 1), "peak": int(r["max"])} for y, r in annual.iterrows()}
    n["record"] = {"mw": int(demand.max()), "time": str(demand.idxmax())}

    recent = demand[demand.index >= "2023-01-01"]
    cal = calendar_features(recent.index)
    kind = np.where(cal["is_holiday"] == 1, "holiday", np.where(cal["is_weekend"] == 1, "weekend", "weekday"))
    by = recent.groupby(kind).mean()
    n["day_type_pct"] = {"weekend": round((by["weekend"] / by["weekday"] - 1) * 100, 1),
                         "holiday": round((by["holiday"] / by["weekday"] - 1) * 100, 1)}

    three = demand[demand.index.year.isin([2023, 2024, 2025])]
    w = three[three.index.month.isin([1, 2])]
    s = three[three.index.month.isin([7, 8])]
    n["profiles"] = {"winter_peak_hour": int(w.groupby(w.index.hour).mean().idxmax()),
                     "summer_peak_hour": int(s.groupby(s.index.hour).mean().idxmax())}

    temp = weather_features(weather)["temp_mean"]
    daily = pd.DataFrame({"gwh": demand.groupby(demand.index.normalize()).sum() / 1000,
                          "hours": demand.groupby(demand.index.normalize()).count(),
                          "temp": temp.groupby(temp.index.normalize()).mean()}).dropna()
    daily = daily[(daily["hours"] == 24) & (daily.index >= "2022-12-01")]
    bands = daily.groupby((daily["temp"] // 2) * 2)["gwh"].mean()
    n["temperature"] = {
        "lowest_band_start": float(bands[bands <= bands.min() * 1.01].index.min()),
        "lowest_band_end": float(bands[bands <= bands.min() * 1.01].index.max()) + 2,
        "slope_hot_gwh_per_c": round((bands.loc[24] - bands.loc[16]) / 8, 1),
        "slope_cold_gwh_per_c": round((bands.loc[-10] - bands.loc[10]) / 20, 1),
        "days": int(len(daily)),
    }

    prof = {}
    for year in (2012, 2025):
        sy = demand[str(year)]
        p = sy.groupby(sy.index.hour).mean()
        prof[year] = (p / p.mean()).round(3)
    n["shape_shift"] = {str(y): {"h03": float(p[3]), "h12": float(p[12]), "h17": float(p[17])}
                        for y, p in prof.items()}

    ici = []
    for year in range(2022, 2027):
        start = pd.Timestamp(f"{year}-05-01")
        top = top_hours(demand, start, start + pd.DateOffset(years=1), 5)
        days = top["timestamp"].sort_values()
        ici.append({"period": f"May {year} to April {year + 1}",
                    "days": ", ".join(d.strftime("%b %d").replace(" 0", " ") for d in days),
                    "hours_ending": ", ".join(str(h + 1) for h in days.dt.hour),
                    "highest": int(top["ontario_demand"].max()), "fifth": int(top["ontario_demand"].min()),
                    "open": bool(year == 2026)})
    n["ici"] = ici

    insights = json.loads((PUBLISHED_DIR / "insights.json").read_text())
    score = json.loads((PUBLISHED_DIR / "scorecard.json").read_text())
    info = json.loads((MODELS_DIR / "model_info.json").read_text())
    n["model_info"] = {k: info[k] for k in ("trained_until", "training_rows_day_ahead", "training_rows_outlook")}
    n["n_features"] = len(info["features"])
    n["backtest"] = insights["backtest"]
    n["importance"] = insights["importance"]
    n["weather_gain_share"] = insights["weather_gain_share"]
    n["peak_alerts"] = insights["peak_alerts"]
    n["head_to_head"] = score["head_to_head"]

    bt = pd.read_parquet(PROCESSED_DIR / "backtest.parquet")
    honest = bt.dropna(subset=["actual", "lgbm"])
    n["honest_period"] = {"first": str(honest.index.min().date()), "last": str(honest.index.max().date()),
                          "hours": int(len(honest))}
    n["weather_cost"] = {"obs": metrics.mape(honest["actual"], honest["lgbm_obs_weather"]),
                         "fc": metrics.mape(honest["actual"], honest["lgbm"])}
    peak_day = honest["actual"].idxmax().normalize()
    week = honest[(honest.index >= peak_day - pd.Timedelta(days=3)) & (honest.index < peak_day + pd.Timedelta(days=4))]
    n["peak_week"] = {"peak_day": str(peak_day.date()), "mape": metrics.mape(week["actual"], week["lgbm"]),
                      "actual_peak": int(week["actual"].max()),
                      "forecast_at_peak_day": int(week.loc[week.index.normalize() == peak_day, "lgbm"].max())}
    banded = honest.dropna(subset=["lower", "upper"])
    inside = (banded["actual"] >= banded["lower"]) & (banded["actual"] <= banded["upper"])
    by_hour = inside.groupby(banded.index.hour).mean() * 100
    n["bands_by_hour"] = {"min": round(float(by_hour.min()), 1), "min_hour": int(by_hour.idxmin()),
                          "max": round(float(by_hour.max()), 1), "max_hour": int(by_hour.idxmax())}
    seasons = {"winter": [12, 1, 2], "summer": [6, 7, 8]}
    n["season_mape"] = {k: metrics.mape(honest.loc[honest.index.month.isin(v), "actual"],
                                        honest.loc[honest.index.month.isin(v), "lgbm"]) for k, v in seasons.items()}
    OUT.write_text(json.dumps(n, indent=2, default=float))
    return n


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=float)[:3000])
