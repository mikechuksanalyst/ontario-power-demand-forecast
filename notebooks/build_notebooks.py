"""Builds and executes the two project notebooks.

Run from the repository root after `ontario-demand update`, `train`, `backtest` and `publish`:

    python notebooks/build_notebooks.py

Keeping the notebooks as code makes them easy to review and regenerate after a retrain.
"""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


SETUP = """
import json
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

from ontario_demand import figures, metrics
from ontario_demand.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, PUBLISHED_DIR, RAW_DIR
from ontario_demand.data.calendar import calendar_features
from ontario_demand.data.quality import check_demand
from ontario_demand.features import weather_features
from ontario_demand.peaks import top_hours

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")


def show(fig, name):
    path = FIGURES_DIR / f"{name}.png"
    figures.save(fig, path)
    display(Image(filename=str(path)))
"""

EDA = [
    md("""
# Ontario Power Demand: Exploratory Analysis

This notebook describes the hourly Ontario demand series that the forecasting model learns from.
It covers data quality, the long-run trend, the daily and seasonal shape of demand, the response
to temperature, and the peak hours that matter for the Industrial Conservation Initiative (ICI).
All times are interval starts in Eastern Standard Time (EST), the convention the Independent
Electricity System Operator (IESO) uses in its reports.
"""),
    code(SETUP),
    md("## 1. Data and quality checks"),
    code("""
raw = pd.read_parquet(RAW_DIR / "ieso_demand.parquet")
demand = raw.set_index("timestamp")["ontario_demand"].astype(float).sort_index()
complete_days = demand.groupby(demand.index.normalize()).count()
demand = demand[demand.index.normalize().isin(complete_days[complete_days >= 23].index)]
weather = pd.read_parquet(RAW_DIR / "weather_archive.parquet")
report = check_demand(raw)
pd.Series(report.as_dict(), name="IESO hourly demand").to_frame()
"""),
    code("""
full_index = pd.date_range(raw["timestamp"].min(), raw["timestamp"].max(), freq="h")
print("Hours missing from the IESO files:", list(full_index.difference(raw["timestamp"])))
print("Weather columns:", weather.shape[1], " Weather rows:", len(weather))
print("Missing weather values:", int(weather.isna().sum().sum()))
"""),
    md("""
Table 1 above summarises the demand series. The IESO files contain one row per hour from
1 January 2010 with a single missing hour, the interval starting at 00:00 EST on 1 May 2025.
No hour falls outside the plausibility range, and the weather archive has no missing values.
"""),
    md("## 2. Long-run trend"),
    code("""
annual = demand.groupby(demand.index.year).agg(twh="sum", peak_mw="max", hours="count")
annual["twh"] = annual["twh"] / 1e6
annual["complete"] = annual["hours"] >= 8759
annual["peak_time"] = demand.groupby(demand.index.year).idxmax()
annual_table = annual.reset_index(names="year")
show(figures.annual_energy(annual_table), "eda_annual_energy")
annual_table[["year", "twh", "peak_mw", "peak_time", "hours"]]
"""),
    md("""
Figure 1 and Table 2 show annual demand. Ontario used 142.2 terawatt-hours (TWh) in 2010.
Demand drifted down to a low of 132.1 TWh in 2017 and recovered from 2021 onward. The year 2025
reached 145.6 TWh, the highest total in the period, and the highest single hour came on
14 July 2026 at 25,646 megawatts (MW). The forecasting model has to cope with a level that
rises from year to year, which is why it predicts demand relative to the recent level.
"""),
    md("## 3. Daily and seasonal shape"),
    code("""
recent = demand[demand.index.year.isin([2023, 2024, 2025])]
winter = recent[recent.index.month.isin([1, 2])]
summer = recent[recent.index.month.isin([7, 8])]
w_prof = winter.groupby(winter.index.hour).mean()
s_prof = summer.groupby(summer.index.hour).mean()
show(figures.hourly_profiles(w_prof, s_prof), "eda_hourly_profiles")
print("Winter peak hour:", w_prof.idxmax(), " Summer peak hour:", s_prof.idxmax())
monthly = demand[demand.index.year >= 2023].groupby(demand[demand.index.year >= 2023].index.month).mean()
monthly.rename("mean_mw").to_frame().T
"""),
    md("""
Figure 2 compares the average winter and summer day from 2023 to 2025. Winter days rise sharply
after 05:00, hold a plateau through the working day and reach their highest point in the hour
starting 18:00 EST. Summer demand climbs steadily through the afternoon and peaks in the hour
starting 16:00 EST. January and July carry the highest monthly averages, while April, May and
October form the low shoulder seasons.
"""),
    code("""
cal = calendar_features(demand.index)
since_2023 = demand.index >= "2023-01-01"
day_type = np.where(cal["is_holiday"] == 1, "Statutory holiday",
                    np.where(cal["is_weekend"] == 1, "Weekend", "Weekday"))
by_type = demand[since_2023].groupby(day_type[since_2023]).mean()
(by_type / by_type["Weekday"] * 100 - 100).round(1).rename("% versus weekdays").to_frame()
"""),
    md("""
The table above sets weekends and statutory holidays against weekdays for 2023 onward. Average
hourly demand on weekends runs about 6% below weekdays, and statutory holidays sit about 8%
below. The calendar features in the model capture these effects, along with the low demand
between Christmas and New Year.
"""),
    md("## 4. Temperature response"),
    code("""
temp = weather_features(weather)["temp_mean"]
daily = pd.DataFrame({
    "energy_gwh": demand.groupby(demand.index.normalize()).sum() / 1000,
    "hours": demand.groupby(demand.index.normalize()).count(),
    "temp_mean": temp.groupby(temp.index.normalize()).mean(),
}).dropna()
daily = daily[(daily["hours"] == 24) & (daily.index >= "2022-12-01")]
show(figures.temperature_response(daily), "eda_temperature_response")
bands = daily.groupby((daily["temp_mean"] // 2) * 2)["energy_gwh"].agg(["mean", "count"])
print("Lowest mean daily energy in the band starting at", bands["mean"].idxmin(), "C")
bands.T
"""),
    md("""
Figure 3 plots each day's energy against its mean temperature across the six weather cities.
The relationship forms a V. Daily energy bottoms out in the mid-teens Celsius and rises on both
sides, faster on the hot side once air conditioning load builds. Temperature therefore enters
the model in several forms: the hourly value, heating and cooling degree hours, the daily high
and low, and 24-hour and 72-hour means that reflect how buildings hold heat.
"""),
    md("## 5. How the daily shape has changed"),
    code("""
profiles = {}
for year in (2012, 2025):
    s = demand[str(year)]
    p = s.groupby(s.index.hour).mean()
    profiles[str(year)] = p / p.mean()
show(figures.profile_shift(profiles), "eda_profile_shift")
pd.DataFrame(profiles).iloc[[3, 12, 17]].rename(index=lambda h: f"hour starting {h:02d}:00")
"""),
    md("""
Figure 4 normalises each year's average day by that year's mean hour. Between 2012 and 2025 the
overnight trough rose from 81.5% to 85.2% of the mean, while midday demand fell from 107.6% to
104.4%. The evening peak kept the same relative height. The model therefore reads the hourly
shape of the last 7 and 28 days instead of assuming a fixed daily pattern.
"""),
    md("## 6. Peak hours for the Industrial Conservation Initiative"),
    code("""
rows = []
for year in range(2022, 2027):
    start = pd.Timestamp(f"{year}-05-01")
    top = top_hours(demand, start, start + pd.DateOffset(years=1), n=5)
    rows.append({
        "base_period": f"May {year} to April {year + 1}",
        "distinct_days": top["timestamp"].dt.normalize().nunique(),
        "first_day": top["timestamp"].min().strftime("%d %b %Y"),
        "highest_mw": int(top["ontario_demand"].max()),
        "fifth_mw": int(top["ontario_demand"].min()),
    })
pd.DataFrame(rows)
"""),
    md("""
The table above lists the five highest hours in each ICI base period since IESO started using
Ontario Demand values in May 2022. In each of the three periods from May 2022 to April 2025, all
five hours fell on a single summer afternoon. In the 2025 to 2026 period they spread over three
days. The period that began in May 2026 is still open, and so far its five highest hours all
sit on 14 July 2026. A Class A customer therefore gains most from spotting one or two days ahead
of time, which is the purpose of the peak-risk estimate in the dashboard.
"""),
    md("""
## 7. Summary

* Demand dipped through the 2010s and has grown again since 2021, so a model trained on raw
  megawatts would underpredict recent years.
* Winter and summer days have different shapes and peak hours.
* Temperature drives demand in a V shape around a mid-teens balance point.
* The overnight share of demand has risen and the midday share has fallen since 2012.
* ICI peak hours cluster on one or a few hot summer afternoons.
"""),
]

EVAL = [
    md("""
# Ontario Power Demand: Model Evaluation

This notebook reports how the day-ahead and seven-day models perform in a rolling-origin backtest,
how they compare with simple baselines and with the Independent Electricity System Operator's
(IESO) own forecast, and how well the prediction bands and peak alerts hold up. Every number
comes from the files that the pipeline writes, so rerunning the pipeline refreshes the notebook.
"""),
    code(SETUP),
    code("""
bt = pd.read_parquet(PROCESSED_DIR / "backtest.parquet")
insights = json.loads((PUBLISHED_DIR / "insights.json").read_text())
scorecard = json.loads((PUBLISHED_DIR / "scorecard.json").read_text())
main = insights["backtest"]["main_model"]
print("Main model column:", main)
print("Backtest period:", insights["backtest"]["period"])
print(insights["backtest"]["note"])
"""),
    md("## 1. Accuracy against baselines"),
    code("""
models = pd.DataFrame(insights["backtest"]["models"])
show(figures.model_comparison(models), "eval_model_comparison")
models[["label", "mape", "mae", "rmse", "bias"]]
"""),
    md("## 2. Error through the year"),
    code("""
by_month = pd.Series({int(k): v for k, v in insights["backtest"]["by_month"].items()}).sort_index()
show(figures.error_by_month(by_month), "eval_error_by_month")
by_month.rename("MAPE (%)").to_frame().T
"""),
    md("## 3. A demanding week"),
    code("""
scored = bt.dropna(subset=["actual", main])
peak_day = scored["actual"].idxmax().normalize()
week = scored[(scored.index >= peak_day - pd.Timedelta(days=3))
              & (scored.index < peak_day + pd.Timedelta(days=4))]
show(figures.forecast_week(week, main), "eval_peak_week")
print("Week around", peak_day.date(), "MAPE:", round(metrics.mape(week["actual"], week[main]), 2))
"""),
    md("## 4. Daily peaks and prediction bands"),
    code("""
pd.Series(insights["backtest"]["peaks"]).to_frame("value")
"""),
    code("""
banded = bt.dropna(subset=["actual", "lower", "upper"])
show(figures.coverage_by_hour(banded), "eval_band_coverage")
pd.Series(insights["backtest"]["intervals"]).to_frame("value")
"""),
    md("## 5. Seven-day outlook"),
    code("""
by_h = pd.DataFrame(insights["backtest"].get("by_horizon", []))
if len(by_h):
    show(figures.horizon_error(by_h), "eval_horizon_error")
by_h
"""),
    md("## 6. Head to head with IESO"),
    code("""
daily = pd.read_csv(PUBLISHED_DIR / "daily_errors.csv", parse_dates=["day"]).dropna(subset=["ieso_mape"])
if len(daily):
    show(figures.head_to_head(daily), "eval_head_to_head")
pd.DataFrame({k: scorecard["head_to_head"][k] for k in ("model", "ieso")})
"""),
    md("## 7. What drives the model"),
    code("""
imp = pd.DataFrame(insights["importance"])
show(figures.importance(imp), "eval_importance")
print("Weather share of total gain:", insights["weather_gain_share"], "%")
imp
"""),
    md("## 8. Peak alerts"),
    code("""
pd.DataFrame(insights["peak_alerts"] or [])
"""),
]


def build(cells, name):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
    nbf.write(nb, HERE / name)
    print("wrote", name)


if __name__ == "__main__":
    build(EDA, "01_exploratory_analysis.ipynb")
    build(EVAL, "02_model_evaluation.ipynb")
