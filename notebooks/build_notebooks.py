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


SHOW = """

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")


def show(fig, name):
    path = FIGURES_DIR / f"{name}.png"
    figures.save(fig, path)
    display(Image(filename=str(path)))
"""

SETUP_EDA = """
import numpy as np
import pandas as pd
from IPython.display import Image, display

from ontario_demand import figures
from ontario_demand.config import FIGURES_DIR, RAW_DIR
from ontario_demand.data.calendar import calendar_features
from ontario_demand.data.quality import check_demand
from ontario_demand.features import weather_features
from ontario_demand.peaks import top_hours
""" + SHOW

SETUP_EVAL = """
import json

import pandas as pd
from IPython.display import Image, display

from ontario_demand import figures, metrics
from ontario_demand.config import FIGURES_DIR, PROCESSED_DIR, PUBLISHED_DIR
""" + SHOW

EDA = [
    md("""
# Ontario Power Demand: Exploratory Analysis

This notebook describes the hourly Ontario demand series that the forecasting model learns from.
It covers data quality, the long-run trend, the daily and seasonal shape of demand, the response
to temperature, and the peak hours that matter for the Industrial Conservation Initiative (ICI).
All times are interval starts in Eastern Standard Time (EST), the convention the Independent
Electricity System Operator (IESO) uses in its reports.
"""),
    code(SETUP_EDA),
    md("## 1. Data and quality checks"),
    md("**Table 1.** Quality summary of the IESO hourly demand series"),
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
Table 1 summarises the demand series. The IESO files contain one row per hour from
1 January 2010 with a single missing hour, the interval starting at 00:00 EST on 1 May 2025.
No hour falls outside the plausibility range, and the weather archive has no missing values.
"""),
    md("## 2. Long-run trend"),
    md("**Figure 1.** Annual Ontario demand in complete years, followed by **Table 2.** Annual totals and peak hours"),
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
Annual demand fell to a low of 132.1 TWh in 2017, moved between 132 and 138 TWh from 2018 to
2023, then rose to 140.4 TWh in 2024 and 145.6 TWh in 2025, the highest total in the period.
The highest single hour came on 14 July 2026 at 25,646 megawatts (MW). The forecasting model has to cope with a level that
rises from year to year, which is why it predicts demand relative to the recent level.
"""),
    md("## 3. Daily and seasonal shape"),
    md("**Figure 2.** Average hourly demand in winter and summer, 2023 to 2025, followed by **Table 3.** Mean hourly demand by month since 2023"),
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
Figure 2 compares the average winter and summer day from 2023 to 2025, and Table 3 gives the monthly means. Winter days rise sharply
after 05:00, hold a plateau through the working day and reach their highest point in the hour
starting 18:00 EST. Summer demand climbs steadily through the afternoon and peaks in the hour
starting 17:00 EST. January and July carry the highest monthly averages, while April, May and
October form the low shoulder seasons.
"""),
    md("**Table 4.** Average hourly demand on weekends and statutory holidays against weekdays, 2023 onward"),
    code("""
cal = calendar_features(demand.index)
since_2023 = demand.index >= "2023-01-01"
day_type = np.where(cal["is_holiday"] == 1, "Statutory holiday",
                    np.where(cal["is_weekend"] == 1, "Weekend", "Weekday"))
by_type = demand[since_2023].groupby(day_type[since_2023]).mean()
(by_type / by_type["Weekday"] * 100 - 100).round(1).rename("% versus weekdays").to_frame()
"""),
    md("""
Table 4 sets weekends and statutory holidays against weekdays for 2023 onward. Average
hourly demand on weekends runs about 6% below weekdays, and statutory holidays sit about 8%
below. The calendar features in the model capture these effects, along with the low demand
between Christmas and New Year.
"""),
    md("## 4. Temperature response"),
    md("**Figure 3.** Daily demand against daily mean temperature, December 2022 onward, followed by **Table 5.** Mean daily demand by 2 °C band"),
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
Figure 3 plots each day's energy against its mean temperature across the six weather cities, and Table 5 averages it in 2 °C bands.
The relationship forms a V. Daily energy bottoms out when the six-city mean sits between about
10 °C and 14 °C and rises on both sides. The hot side is much steeper. Between the bands centred
on 17 °C and 25 °C, mean daily energy climbs by roughly 15 gigawatt-hours (GWh) per degree, while
between the bands centred on 11 °C and -9 °C it climbs by roughly 4 GWh per degree of cooling. Temperature therefore enters
the model in several forms: the hourly value, heating and cooling degree hours, the daily high
and low, and 24-hour and 72-hour means that reflect how buildings hold heat.
"""),
    md("## 5. How the daily shape has changed"),
    md("**Figure 4.** Average daily shape in 2012 and 2025 as a share of each year's mean hour, followed by **Table 6.** Selected hours"),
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
Figure 4 and Table 6 express each year's average day as a share of that year's mean hour. Between 2012 and 2025 the
overnight trough rose from 81.5% to 85.2% of the mean, while midday demand fell from 107.6% to
104.4%. The evening peak kept the same relative height. The model therefore reads the hourly
shape of the last 7 and 28 days instead of assuming a fixed daily pattern.
"""),
    md("## 6. Peak hours for the Industrial Conservation Initiative"),
    md("**Table 7.** Five highest daily peaks of Ontario Demand in each ICI base period"),
    code("""
rows = []
for year in range(2022, 2027):
    start = pd.Timestamp(f"{year}-05-01")
    top = top_hours(demand, start, start + pd.DateOffset(years=1), n=5)
    days = top["timestamp"].sort_values()
    rows.append({
        "base_period": f"May {year} to April {year + 1}",
        "peak_days": ", ".join(days.dt.strftime("%d %b")),
        "span_days": (days.max() - days.min()).days + 1,
        "hour_ending_est": ", ".join(str(h + 1) for h in top["timestamp"].dt.hour),
        "highest_mw": int(top["ontario_demand"].max()),
        "fifth_mw": int(top["ontario_demand"].min()),
    })
pd.DataFrame(rows)
"""),
    md("""
Only one hour per day can count toward the ICI peaks, so Table 7 lists the five highest daily
peaks in each base period since IESO started using Ontario Demand values in May 2022. Every peak
day fell between June and September, and 24 of the 25 peak hours ended between 14:00 and 19:00
EST. The period that began in May 2026 is still open. A Class A customer therefore needs to spot about five
hot afternoons a year, ideally a day ahead, which is the purpose of the peak-risk estimate in the
dashboard.
"""),
    md("""
## 7. Summary

* Demand dipped through the 2010s and has grown quickly since 2023, so a model trained on raw
  megawatts would underpredict recent years.
* Winter and summer days have different shapes and peak hours.
* Temperature drives demand in a V shape, with the lowest daily energy between about 10 °C and 14 °C.
* The overnight share of demand has risen and the midday share has fallen since 2012.
* ICI peak days fall on hot summer afternoons, with one counted hour per day.
"""),
]

EVAL = [
    md("""
# Ontario Power Demand: Model Evaluation

This notebook reports how the day-ahead and seven-day models perform in a rolling-origin backtest,
how they compare with simple baselines and with the Independent Electricity System Operator's
(IESO) own forecast, and how well the prediction bands and peak alerts hold up. Every number
comes from the files that the pipeline writes, and the findings cells build their sentences from
those numbers, so rerunning the pipeline and this notebook keeps the text accurate.

Abbreviations: MAPE is mean absolute percentage error, MAE is mean absolute error, RMSE is root
mean square error and MW is megawatts. Times are interval starts in Eastern Standard Time (EST).
"""),
    code(SETUP_EVAL),
    code("""
bt = pd.read_parquet(PROCESSED_DIR / "backtest.parquet")
insights = json.loads((PUBLISHED_DIR / "insights.json").read_text())
scorecard = json.loads((PUBLISHED_DIR / "scorecard.json").read_text())
main = insights["backtest"]["main_model"]
honest = bt.dropna(subset=["actual", main])
print("Main model column:", main)
print("Scored hours:", len(honest), "from", honest.index.min().date(), "to", honest.index.max().date())
print(insights["backtest"]["note"])
"""),
    md("## 1. Accuracy against baselines"),
    md("**Figure 1.** Day-ahead MAPE by model, followed by **Table 1.** Accuracy measures by model"),
    code("""
models = pd.DataFrame(insights["backtest"]["models"])
show(figures.model_comparison(models), "eval_model_comparison")
models[["label", "mape", "mae", "rmse", "bias"]]
"""),
    code("""
m = models.set_index("model")
naive = m.loc[["naive_same_weekday", "naive_previous_day"], "mape"].min()
print(f"LightGBM with forecast weather: {m.loc[main, 'mape']:.2f}% MAPE, {m.loc[main, 'mae']:,.0f} MW MAE.")
print(f"Better naive benchmark: {naive:.2f}%, so the model cuts the naive error by {(1 - m.loc[main, 'mape'] / naive) * 100:.0f}%.")
if main == "lgbm":
    gap = m.loc["lgbm", "mape"] - m.loc["lgbm_obs_weather", "mape"]
    print(f"Observed weather would lower the error to {m.loc['lgbm_obs_weather', 'mape']:.2f}%, a weather cost of {gap:.2f} points.")
"""),
    md("## 2. Error through the year"),
    md("**Figure 2.** Day-ahead MAPE by calendar month, followed by **Table 2.** The same values"),
    code("""
by_month = pd.Series({int(k): v for k, v in insights["backtest"]["by_month"].items()}).sort_index()
show(figures.error_by_month(by_month), "eval_error_by_month")
print(f"Highest in month {by_month.idxmax()} at {by_month.max():.2f}%, lowest in month {by_month.idxmin()} at {by_month.min():.2f}%.")
by_month.rename("MAPE (%)").to_frame().T
"""),
    md("## 3. The highest-demand week"),
    md("**Figure 3.** Actual demand, day-ahead forecast and 80% band around the highest-demand day in the backtest"),
    code("""
peak_day = honest["actual"].idxmax().normalize()
week = honest[(honest.index >= peak_day - pd.Timedelta(days=3))
              & (honest.index < peak_day + pd.Timedelta(days=4))]
show(figures.forecast_week(week, main), "eval_peak_week")
day = week[week.index.normalize() == peak_day]
print(f"{peak_day.date()}: actual peak {day['actual'].max():,.0f} MW, forecast peak {day[main].max():,.0f} MW.")
print(f"MAPE for the week: {metrics.mape(week['actual'], week[main]):.2f}%")
"""),
    md("## 4. Daily peaks and prediction bands"),
    md("**Table 3.** Accuracy of the forecast daily peak"),
    code("""
pd.Series(insights["backtest"]["peaks"]).to_frame("value")
"""),
    md("**Figure 4.** Share of actual hours inside the 80% band by hour of day, followed by **Table 4.** Overall coverage and width"),
    code("""
banded = honest.dropna(subset=["lower", "upper"])
show(figures.coverage_by_hour(banded), "eval_band_coverage")
pd.Series(insights["backtest"]["intervals"]).to_frame("value")
"""),
    md("## 5. Seven-day outlook"),
    md("**Figure 5.** Outlook MAPE by days ahead, followed by **Table 5.** The same values"),
    code("""
by_h = pd.DataFrame(insights["backtest"].get("by_horizon", []))
if len(by_h):
    show(figures.horizon_error(by_h), "eval_horizon_error")
by_h
"""),
    md("## 6. Head to head with IESO"),
    md("**Figure 6.** Daily MAPE of the model and of IESO's day-ahead forecast, followed by **Table 6.** Accuracy over the shared hours"),
    code("""
daily = pd.read_csv(PUBLISHED_DIR / "daily_errors.csv", parse_dates=["day"]).dropna(subset=["ieso_mape"])
if len(daily):
    show(figures.head_to_head(daily), "eval_head_to_head")
h2h = scorecard["head_to_head"]
print(f"{h2h['first_day']} to {h2h['last_day']}: model closer on {h2h['days_model_closer']} of {h2h['days_compared']} days.")
pd.DataFrame({k: h2h[k] for k in ("model", "ieso")})
"""),
    md("## 7. What drives the model"),
    md("**Figure 7.** Fifteen inputs with the largest share of total gain, followed by **Table 7.** The same values"),
    code("""
imp = pd.DataFrame(insights["importance"])
show(figures.importance(imp), "eval_importance")
print("Weather share of total gain:", insights["weather_gain_share"], "%")
imp
"""),
    md("## 8. Peak alerts for the Industrial Conservation Initiative"),
    md("**Table 8.** Replay of day-ahead peak alerts by base period"),
    code("""
pd.DataFrame(insights["peak_alerts"] or [])
"""),
    md("""
An alert fires when the estimated chance that a day beats the fifth-highest daily peak so far
in the base period reaches 15%. Only one hour per day counts toward the Industrial Conservation
Initiative (ICI) peaks, so a base period always has five peak days.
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
