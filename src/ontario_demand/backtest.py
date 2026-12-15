"""Rolling-origin backtest.

The test period splits into folds. For each fold the models train only on target hours whose
actual demand would have been public before the fold's first issue day, then forecast every
hour in the fold. Folds move forward through time, so every test hour gets a forecast from a
model that never saw it or anything after it.

Each test hour gets two LightGBM forecasts when archived weather forecasts exist:

* `lgbm_obs_weather` uses observed weather for the target hour. This is an upper bound that
  no real forecaster can reach, and it isolates the model's own error.
* `lgbm` uses the weather forecast made at the matching lead time. This is the honest number.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ontario_demand.features import build_features, weather_features
from ontario_demand.models import (
    LightGBMForecaster,
    RidgeForecaster,
    naive_previous_day,
    naive_same_weekday,
)

log = logging.getLogger(__name__)


def feature_matrix(
    demand: pd.Series, weather: pd.DataFrame, start: str, end: str, horizons: tuple[int, ...]
) -> pd.DataFrame:
    wf = weather_features(weather)
    targets = pd.date_range(start, end, freq="h", inclusive="left")
    frames = [build_features(demand, weather, targets, h, wf) for h in horizons]
    return pd.concat(frames).sort_index(kind="stable")


def run_backtest(
    demand: pd.Series,
    weather_obs: pd.DataFrame,
    test_start: str,
    test_end: str,
    horizons: tuple[int, ...] = (1,),
    fold_freq: str = "QS",
    train_start: str = "2010-02-01",
    weather_fc: dict[int, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Return one row per test hour and horizon with actuals and every model's forecast."""
    X_all = feature_matrix(demand, weather_obs, train_start, test_end, horizons)
    y_all = demand.reindex(X_all.index)

    fc_frames = {}
    fc_start = {}
    if weather_fc:
        for h in horizons:
            if h in weather_fc:
                # rolling weather inputs look back up to 72 hours, so a target only counts as
                # forecast-weather once three full days of forecasts sit before it
                fc_start[h] = weather_fc[h].index.min() + pd.Timedelta(days=3)
                obs = weather_obs[weather_obs.index < weather_fc[h].index.min()]
                merged = pd.concat([obs, weather_fc[h]]).sort_index()
                merged = merged[~merged.index.duplicated(keep="last")]
                fc_frames[h] = weather_features(merged)

    edges = list(pd.date_range(test_start, test_end, freq=fold_freq))
    if not edges or edges[0] > pd.Timestamp(test_start):
        edges.insert(0, pd.Timestamp(test_start))
    edges.append(pd.Timestamp(test_end))

    results = []
    for fold_start, fold_end in zip(edges[:-1], edges[1:], strict=False):
        if fold_start >= fold_end:
            continue
        max_h = max(horizons)
        train_mask = X_all.index < fold_start - pd.Timedelta(days=max_h)
        test_mask = (X_all.index >= fold_start) & (X_all.index < fold_end)
        X_tr, y_tr = X_all[train_mask], y_all[train_mask]
        X_te, y_te = X_all[test_mask], y_all[test_mask]
        log.info("Fold %s to %s: %d train rows, %d test rows",
                 fold_start.date(), fold_end.date(), len(X_tr), len(X_te))

        lgbm = LightGBMForecaster().fit(X_tr, y_tr)
        ridge = RidgeForecaster().fit(X_tr, y_tr)

        fold = pd.DataFrame(
            {
                "horizon": X_te["horizon"].to_numpy(),
                "actual": y_te.to_numpy(),
                "lgbm_obs_weather": lgbm.predict(X_te),
                "ridge_obs_weather": ridge.predict(X_te),
                "naive_same_weekday": naive_same_weekday(X_te),
                "naive_previous_day": naive_previous_day(X_te),
            },
            index=X_te.index,
        )
        fold["lgbm"] = np.nan
        fold["ridge"] = np.nan
        for h, wf in fc_frames.items():
            h_mask = (X_te["horizon"] == h).to_numpy()
            targets = X_te.index[h_mask]
            covered = targets[targets.isin(wf.dropna(subset=["temp_mean"]).index)
                              & (targets >= fc_start[h])]
            if len(covered) == 0:
                continue
            X_fc = build_features(demand, None, covered, h, wf)
            pos = np.flatnonzero(h_mask)[np.isin(targets, covered)]
            fold.iloc[pos, fold.columns.get_loc("lgbm")] = lgbm.predict(X_fc)
            fold.iloc[pos, fold.columns.get_loc("ridge")] = ridge.predict(X_fc)
        fold["fold_start"] = fold_start
        results.append(fold)

    out = pd.concat(results)
    out.index.name = "timestamp"
    return out


def add_intervals(
    bt: pd.DataFrame,
    column: str,
    level: float = 0.8,
    window_days: int = 365,
    min_days: int = 90,
) -> pd.DataFrame:
    """Split-conformal style bands from past forecast errors, computed month by month.

    For each month the band uses the ratio actual / forecast from the previous `window_days`
    days only, grouped by horizon and hour of day. Months without `min_days` of history get
    no band.
    """
    alpha = (1 - level) / 2
    bt = bt.copy()
    bt["ratio"] = bt["actual"] / bt[column]
    bt["lower"] = np.nan
    bt["upper"] = np.nan
    first = bt.index.min()
    for month_start in pd.date_range(first.normalize(), bt.index.max(), freq="MS"):
        month_end = month_start + pd.offsets.MonthBegin(1)
        hist = bt[(bt.index < month_start - pd.Timedelta(days=1))
                  & (bt.index >= month_start - pd.Timedelta(days=window_days))]
        if hist["ratio"].notna().sum() < min_days * 24:
            continue
        q = hist.groupby([hist["horizon"], hist.index.hour])["ratio"].quantile([alpha, 1 - alpha])
        q = q.unstack()
        target = (bt.index >= month_start) & (bt.index < month_end)
        keys = list(zip(bt.loc[target, "horizon"], bt.index[target].hour, strict=True))
        lo = np.array([q.loc[k, alpha] if k in q.index else np.nan for k in keys])
        hi = np.array([q.loc[k, 1 - alpha] if k in q.index else np.nan for k in keys])
        bt.loc[target, "lower"] = bt.loc[target, column].to_numpy() * lo
        bt.loc[target, "upper"] = bt.loc[target, column].to_numpy() * hi
    return bt.drop(columns="ratio")


def interval_table(bt: pd.DataFrame, column: str, level: float = 0.8, window_days: int = 365):
    """Ratio quantiles by horizon and hour from the latest `window_days` of errors."""
    alpha = (1 - level) / 2
    recent = bt[bt.index >= bt.index.max() - pd.Timedelta(days=window_days)].dropna(
        subset=["actual", column]
    )
    ratio = recent["actual"] / recent[column]
    q = ratio.groupby([recent["horizon"], recent.index.hour]).quantile([alpha, 1 - alpha])
    q = q.unstack()
    q.columns = ["ratio_lower", "ratio_upper"]
    q.index.names = ["horizon", "hour"]
    return q.reset_index()
