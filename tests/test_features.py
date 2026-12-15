"""The most important property of the project: no feature may read demand after the cutoff."""

import numpy as np
import pandas as pd
import pytest

from ontario_demand.config import STATIONS
from ontario_demand.features import build_features


@pytest.fixture
def synthetic():
    idx = pd.date_range("2025-01-01", "2025-03-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    demand = pd.Series(15000 + 2000 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 100, len(idx)),
                       index=idx)
    weather = pd.DataFrame(index=idx)
    for s in STATIONS:
        for var in ("temperature_2m", "apparent_temperature", "relative_humidity_2m", "cloud_cover",
                    "wind_speed_10m", "shortwave_radiation", "precipitation"):
            weather[f"{var}_{s.key}"] = rng.normal(0, 5, len(idx))
    return demand, weather


@pytest.mark.parametrize("horizon", [1, 3, 7])
def test_features_ignore_demand_after_cutoff(synthetic, horizon):
    demand, weather = synthetic
    target_day = pd.Timestamp("2025-03-10")
    targets = pd.date_range(target_day, periods=24, freq="h")
    before = build_features(demand, weather, targets, horizon)

    # anything after 00:00 on the issue day is unknown when the forecast is made
    cutoff = target_day - pd.Timedelta(days=horizon)
    tampered = demand.copy()
    tampered[tampered.index > cutoff] = 99_999.0
    after = build_features(tampered, weather, targets, horizon)

    pd.testing.assert_frame_equal(before, after)


def test_features_do_use_the_last_known_hour(synthetic):
    demand, weather = synthetic
    targets = pd.date_range("2025-03-10", periods=24, freq="h")
    cutoff = pd.Timestamp("2025-03-09 00:00")
    tampered = demand.copy()
    tampered[cutoff] = 99_999.0
    before = build_features(demand, weather, targets, 1)
    after = build_features(tampered, weather, targets, 1)
    assert (after["last_known"] == 99_999.0).all()
    assert not before.equals(after)


def test_week_lag_moves_back_for_seven_day_horizon(synthetic):
    demand, weather = synthetic
    targets = pd.date_range("2025-03-20", periods=24, freq="h")
    x6 = build_features(demand, weather, targets, 6)
    x7 = build_features(demand, weather, targets, 7)
    expected6 = demand.reindex(targets - pd.Timedelta(days=7)).to_numpy()
    expected7 = demand.reindex(targets - pd.Timedelta(days=14)).to_numpy()
    np.testing.assert_allclose(x6["lag_same_weekday"], expected6)
    np.testing.assert_allclose(x7["lag_same_weekday"], expected7)


def test_horizon_must_be_positive(synthetic):
    demand, weather = synthetic
    with pytest.raises(ValueError):
        build_features(demand, weather, demand.index[-24:], 0)
