# Model card: Ontario day-ahead and seven-day demand models

## Purpose

The models forecast hourly Ontario Demand, in megawatts (MW), for each of the next seven days. The
day-ahead model covers the next calendar day and the outlook model covers days two to seven. The
forecasts support three uses: planning around tomorrow's load shape, screening days that could set
one of the five Industrial Conservation Initiative (ICI) peak hours, and a public accuracy comparison
with the Independent Electricity System Operator (IESO).

The forecasts suit analysis and demonstration. They do not replace IESO's operational forecasts, and
the peak-hour risk is a statistical estimate that should not drive a load-reduction decision on its own.

## Target

Ontario Demand from IESO's hourly demand report, stored against the start of each interval in Eastern
Standard Time (EST). IESO reports hour ending 1 as the interval from 00:00 to 01:00 EST all year, with
no daylight saving shift.

## Information available at issue time

The forecast runs at 09:00 EST. IESO posts each day's demand file at about 07:30 EST, and that file
runs to the interval starting at 00:00 on the same day. No input reads a later hour of demand. A unit
test (`tests/test_features.py`) overwrites every hour after the cutoff with an impossible value and
checks that the features stay identical.

## Inputs

| Group | Inputs |
|---|---|
| Recent demand | Same hour on the last two known days, same hour and weekday one and two weeks back, last known hour, mean, peak and minimum of the last known day, 7-day and 28-day means, 7-day peak. All enter as ratios to the 7-day mean. |
| Recent shape | Mean demand at the target hour over the last 7 and 28 known days, divided by the mean across all hours in the same window. |
| Weather | Temperature, feels-like temperature, humidity, cloud cover, wind speed, solar radiation and precipitation for Toronto, Ottawa, London, Windsor, Sudbury and Thunder Bay, plus six-city means, heating and cooling degree hours, 24-hour and 72-hour mean temperature, daily high and low. |
| Calendar | Hour, day of week, month, cyclic time of year, weekend, statutory holiday, optional holiday (Easter Monday, the Civic Holiday, Remembrance Day), days to and from the nearest holiday, the Christmas to New Year period. |

## Algorithm

LightGBM gradient boosted trees with an L1 loss, 1,500 trees, learning rate 0.03 and 63 leaves.
The target is demand divided by the 7-day mean of known demand, which keeps the model free of any
single year's demand level. Training samples carry weights that halve every three years back from the
end of the training data. The outlook model trains on stacked rows for horizons one to seven with the
horizon as an input.

## Training data

Hourly data from February 2010 to the latest complete day. Training uses observed weather from the
Open-Meteo historical archive. Production and the honest backtest use weather forecasts.

## Evaluation

A rolling-origin backtest from May 2023 retrains the day-ahead model every quarter on data that would
have been public before each quarter began. The README and the technical report give the current
figures. The live service scores every forecast against actual demand once IESO publishes it, and
compares it with IESO's own day-ahead forecast.

## Prediction bands

The 80% bands come from the empirical 10th and 90th percentiles of the ratio of actual to forecast
demand over the most recent year of out-of-sample errors, grouped by horizon and hour of day.

## Known limitations

* Six city weather feeds stand in for the whole province, and the weather forecast is the largest
  single source of error on hot days.
* The model cannot see outages, large industrial schedules, market events or demand response.
* A sudden structural change in load, such as a large new industrial customer, shows up in the
  recent-level inputs only after it has appeared in the data.
* The peak-hour risk assumes that recent forecast errors describe future errors.
