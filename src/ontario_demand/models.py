"""Forecasting models: two naive baselines, a linear regression benchmark and LightGBM.

LightGBM predicts demand relative to the mean of the last seven known days. Trees cannot
extrapolate, so a model trained on raw megawatts would struggle once demand climbs above
anything in its training data. The ratio target lets the recent level carry the trend while
the trees learn the shape from weather and calendar.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ontario_demand.features import DEMAND_LEVEL_COLUMNS

LEVEL_COLUMN = "mean_7d"

LGBM_PARAMS = dict(
    objective="regression_l1",
    learning_rate=0.03,
    n_estimators=1500,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    n_jobs=2,
    verbose=-1,
)

# Columns left out of the LightGBM inputs. The year columns would let trees memorise a year,
# and the megawatt demand columns would tie the model to the demand level of the training
# years. Their ratio versions (suffix _rel) carry the same information without the level.
EXCLUDE = {"year", "doy", LEVEL_COLUMN, *DEMAND_LEVEL_COLUMNS}

# Older years still teach the weather response, but recent years show today's mix of loads
# best. Sample weights halve every three years back from the end of the training data.
WEIGHT_HALF_LIFE_YEARS = 3.0


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in EXCLUDE]


def recency_weights(index: pd.DatetimeIndex, half_life_years: float = WEIGHT_HALF_LIFE_YEARS):
    age_years = (index.max() - index).days / 365.25
    return np.asarray(0.5 ** (age_years / half_life_years))


@dataclass
class LightGBMForecaster:
    target_mode: str = "ratio"  # "ratio" or "raw"
    params: dict = field(default_factory=lambda: dict(LGBM_PARAMS))
    half_life_years: float | None = WEIGHT_HALF_LIFE_YEARS
    features_: list[str] = field(default_factory=list)
    model_: lgb.LGBMRegressor | None = None
    trained_until_: pd.Timestamp | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LightGBMForecaster:
        mask = y.notna() & X[LEVEL_COLUMN].notna()
        X, y = X[mask], y[mask]
        self.features_ = feature_columns(X)
        target = y / X[LEVEL_COLUMN] if self.target_mode == "ratio" else y
        weights = recency_weights(X.index, self.half_life_years) if self.half_life_years else None
        self.model_ = lgb.LGBMRegressor(**self.params)
        self.model_.fit(X[self.features_], target, sample_weight=weights)
        self.trained_until_ = X.index.max()
        return self

    def importance(self) -> pd.Series:
        gain = self.model_.booster_.feature_importance(importance_type="gain")
        return pd.Series(gain, index=self.features_).sort_values(ascending=False)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model_.predict(X[self.features_])
        if self.target_mode == "ratio":
            return raw * X[LEVEL_COLUMN].to_numpy()
        return raw

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> LightGBMForecaster:
        return joblib.load(path)


class RidgeForecaster:
    """A classic load-forecasting regression: hour by day type, degree hours and recent level."""

    categorical = ["hour", "dow", "month", "is_day_off"]
    numeric = [
        "hdh", "cdh", "temp_mean_24h", "temp_day_max", "temp_day_min", "humidity_mean",
        "solar_mean", "mean_7d", "prev_day_mean", "lag_same_weekday", "lag_prev_day_same_hour",
        "is_holiday_season", "horizon",
    ]

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.pipeline = None

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X[self.categorical + self.numeric].copy()
        d["hour_x_dayoff"] = d["hour"].astype(str) + "_" + d["is_day_off"].astype(str)
        d["hour_x_hdh"] = d["hdh"] * np.sin(2 * np.pi * d["hour"] / 24)
        d["hour_x_cdh"] = d["cdh"] * np.sin(2 * np.pi * d["hour"] / 24)
        return d

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RidgeForecaster:
        d = self._design(X)
        mask = y.notna() & d.notna().all(axis=1)
        cats = self.categorical + ["hour_x_dayoff"]
        nums = [c for c in d.columns if c not in cats]
        transform = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                ("num", StandardScaler(), nums),
            ]
        )
        self.pipeline = make_pipeline(transform, Ridge(alpha=self.alpha))
        self.pipeline.fit(d[mask], y[mask])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        d = self._design(X).fillna(X[self.numeric].median())
        return self.pipeline.predict(d)


def naive_same_weekday(X: pd.DataFrame) -> np.ndarray:
    """Demand at the same hour on the most recent known day with the same weekday."""
    return X["lag_same_weekday"].to_numpy()


def naive_previous_day(X: pd.DataFrame) -> np.ndarray:
    """Demand at the same hour on the last fully known day."""
    return X["lag_prev_day_same_hour"].to_numpy()
