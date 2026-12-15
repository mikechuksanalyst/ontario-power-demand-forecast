# Ontario Power Demand Forecast

[![CI](https://github.com/mikechuksanalyst/ontario-power-demand-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/mikechuksanalyst/ontario-power-demand-forecast/actions/workflows/ci.yml)
[![Daily forecast](https://github.com/mikechuksanalyst/ontario-power-demand-forecast/actions/workflows/daily-forecast.yml/badge.svg)](https://github.com/mikechuksanalyst/ontario-power-demand-forecast/actions/workflows/daily-forecast.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A live service that forecasts Ontario's hourly electricity demand one to seven days ahead, scores
itself every day against the grid operator's own forecast, and flags the days that could set the
province's peak hours for large industrial customers.

**[Live dashboard](https://ontario-power-demand-forecast.onrender.com)** &nbsp; **[API docs](https://ontario-power-demand-forecast.onrender.com/docs)** &nbsp; **[Technical report](reports/Ontario_Power_Demand_Forecast_Technical_Report.docx)** &nbsp; **[Exploratory analysis](notebooks/01_exploratory_analysis.ipynb)** &nbsp; **[Model evaluation](notebooks/02_model_evaluation.ipynb)**

![Dashboard](docs/dashboard.png)

> The dashboard runs on Render's free tier, which sleeps after 15 minutes without visitors.
> The first visit after a quiet spell takes about a minute to load.

## The problem

The Independent Electricity System Operator (IESO) publishes Ontario's hourly demand, and three
groups care about what comes next:

* **Planners and traders** need tomorrow's load shape.
* **Large consumers** in the Industrial Conservation Initiative (ICI) pay the Global Adjustment
  according to their share of the five highest demand hours of each May to April base period.
  Only one hour per day counts, so cutting load on about five hot afternoons a year lowers the
  next year's electricity costs.
* **Anyone checking a forecast** needs a fair comparison, against simple baselines and against
  IESO itself.

This project answers all three with free, public data and a fully automated pipeline.

## Results

Rolling-origin backtest of the day-ahead forecast, 22 January 2024 to 13 December 2026
(25,361 hours). Each quarter's model trains only on data IESO had published before that quarter,
and every forecast uses weather *forecasts* made about one day ahead, not observed weather.

| Model | MAPE | MAE (MW) |
|---|---:|---:|
| **LightGBM, forecast weather (this project)** | **2.45%** | **405** |
| LightGBM, observed weather (upper bound) | 2.20% | 363 |
| Ridge regression, forecast weather | 3.91% | 640 |
| Same hour on the last known day | 6.79% | 1,115 |
| Same hour last week | 7.07% | 1,182 |

* **64% less error** than the best naive baseline. Weather forecast error costs 0.25 percentage
  points against perfect weather.
* **Daily peaks:** 2.17% mean absolute percentage error on the peak level. The forecast puts the
  peak in the right hour on 59% of days and within one hour on 86%.
* **80% prediction bands** covered 78.6% of actual hours, with a mean width of 1,220 MW.
* **Seven-day outlook:** error grows from 2.49% one day ahead to 4.16% seven days ahead
  (yearly folds from May 2024, forecast weather at each lead time).
* **Against IESO:** over the 44 days for which IESO's archived day-ahead forecasts exist
  (31 October to 13 December 2026), the model scored 1.94% MAPE and IESO scored 1.66%. The model
  was closer on 19 of the 44 days. The live scorecard keeps adding days.
* **ICI peak screen:** in the two complete base periods of the backtest (May 2024 to April 2026),
  the day-ahead alert flagged **all 10 of the 10 peak days**, at a cost of 57 alert days per base
  period on average.

## How it works

```mermaid
flowchart LR
    A[IESO hourly demand<br>IESO Adequacy forecast<br>Open-Meteo weather<br>Ontario holidays] --> B[GitHub Actions<br>daily 09:00 EST<br>weekly retrain]
    B --> C[Python package<br>features, LightGBM,<br>bands, peak risk]
    C --> D[data branch<br>models, logs,<br>published JSON and CSV]
    D --> E[Render<br>FastAPI and Plotly Dash]
    E --> F[Dashboard and API]
```

1. **Strict information cutoff.** IESO posts each day's demand file at about 07:30 EST, ending
   with the first hour of that day. The forecast runs at 09:00 EST and never reads a later hour.
   A unit test overwrites every hour after the cutoff with an impossible value and checks that
   the model inputs stay identical.
2. **Level-free target.** The model predicts each hour as a ratio to the mean of the last seven
   known days, and every demand input enters as a ratio too. Ontario demand rose from 137.1 TWh
   in 2023 to 145.6 TWh in 2025, and trees trained on raw megawatts cannot predict above their
   training range. Together with sample weights that favour recent years, this change cut the error
of a one-year development holdout from 2.44% to 2.14%.
3. **Recent shape.** The two strongest inputs describe the shape of the last 7 and 28 days. The
   overnight share of demand has risen and the midday share has fallen since 2012, so a fixed
   daily profile drifts out of date.
4. **Weather.** Seven variables for Toronto, Ottawa, London, Windsor, Sudbury and Thunder Bay,
   plus degree hours, daily highs and lows, and 24-hour and 72-hour means. Training uses observed
   weather. The backtest and production use forecasts at the matching lead time.
5. **Honest bands.** Each month's 80% band uses only the errors of the previous 365 days,
   grouped by horizon and hour of day.
6. **Automation.** A daily workflow refreshes the data, forecasts, scores the past and publishes.
   A weekly workflow retrains and recalibrates. All state lives on the `data` branch as a single
   commit, and the web app reads it over HTTPS, so new forecasts appear without a redeploy.

## Key findings from the data

* Annual demand fell from 142.2 TWh in 2010 to 132.1 TWh in 2017, then rose to 145.6 TWh in 2025.
  The highest hour since 2010 came on 14 July 2026 at 25,646 MW.
* Demand follows temperature in a V shape with its lowest point at a six-city mean of about
  10 °C to 12 °C. The hot side is about three and a half times steeper than the cold side, which is why the
  biggest peaks land on summer afternoons.
* Weekends run about 6% below weekdays and statutory holidays about 8% below.
* Every ICI peak day since May 2022 fell between June and September.

## What a large consumer should do with this

Use the peak-risk flag as a day-ahead early warning to plan a load reduction, then confirm on the
day with IESO's own Peak Tracker. In the backtest the flag gave a day's notice of every peak day in
both complete base periods, in exchange for about 57 alert days a year.

## API

| Endpoint | Returns |
|---|---|
| `GET /api/health` | Service status and the time of the latest forecast |
| `GET /api/forecast?horizon=1` | Daily summary and hourly values with 80% bands, for one horizon or all seven |
| `GET /api/forecast.csv` | Hourly forecast for the next seven days as CSV |
| `GET /api/actuals?days=7` | Recent hourly Ontario demand |
| `GET /api/scorecard` | Live and backtest accuracy, including the head-to-head with IESO |
| `GET /api/peak-watch` | Highest daily peaks of the current and previous ICI base periods |

Interactive documentation lives at [`/docs`](https://ontario-power-demand-forecast.onrender.com/docs).

## Repository layout

```
src/ontario_demand/
  data/          IESO and Open-Meteo downloaders, holiday calendar, quality checks
  features.py    inputs with the information cutoff
  models.py      LightGBM, ridge and naive models
  backtest.py    rolling-origin backtest and prediction bands
  peaks.py       ICI peak tracking and peak-risk probabilities
  pipeline.py    jobs: update, train, backtest, forecast, score, publish
  app/           FastAPI service and Plotly Dash dashboard
notebooks/       exploratory analysis and model evaluation (executed)
reports/         technical report (Word), figures and the scripts that build them
docs/            model card and dashboard screenshot
tests/           25 tests, including the information-cutoff test
.github/         CI, daily forecast and weekly retrain workflows
```

## Running it yourself

```bash
git clone https://github.com/mikechuksanalyst/ontario-power-demand-forecast
cd ontario-power-demand-forecast
pip install -e ".[dev]"
make bootstrap      # download everything, train, backtest, forecast (about 45 minutes)
make app            # dashboard and API at http://localhost:8050
make test
```

To work from the published state instead of rebuilding it, run `bash scripts/state.sh restore`.

## Data and credits

* Demand and Adequacy reports: [IESO public reports](https://reports-public.ieso.ca/public/)
* Weather: [Open-Meteo](https://open-meteo.com/) (Zippenfenig, 2023), licensed under CC BY 4.0,
  with historical data from the ERA5 reanalysis
* Ontario holidays: the [holidays](https://pypi.org/project/holidays/) package

## Limitations

* Six cities stand in for the whole province.
* The model cannot see outages, large industrial schedules or demand response events.
* The head-to-head with IESO covers one late-autumn season so far, and summer is the hard part.
* The peak-risk estimate assumes recent forecast errors describe future ones.

See the [model card](docs/model_card.md) for details.

## Author

Michael Chukwudi, MSc Data Analytics.
[LinkedIn](https://www.linkedin.com/in/chuksmike321) &nbsp; [GitHub](https://github.com/mikechuksanalyst)
