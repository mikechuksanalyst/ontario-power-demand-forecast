import numpy as np
import pandas as pd
import pytest

from ontario_demand import metrics
from ontario_demand.peaks import base_period_start, exceed_probability, risk_label, top_hours


def test_basic_metrics():
    actual, forecast = [100, 200, 400], [110, 180, 400]
    assert metrics.mape(actual, forecast) == pytest.approx((10 + 10 + 0) / 3)
    assert metrics.mae(actual, forecast) == pytest.approx(10.0)
    assert metrics.bias(actual, forecast) == pytest.approx(-10 / 3)
    assert metrics.rmse(actual, forecast) == pytest.approx(np.sqrt(500 / 3))


def test_metrics_skip_missing_values():
    assert metrics.mae([1, np.nan, 3], [2, 5, np.nan]) == pytest.approx(1.0)


def test_interval_coverage():
    out = metrics.interval_metrics([5, 15, 25], [0, 10, 30], [10, 20, 40])
    assert out["coverage"] == pytest.approx(200 / 3)
    assert out["mean_width"] == pytest.approx(10.0)


def test_peak_metrics_find_peak_hour():
    idx = pd.date_range("2026-01-05", periods=24, freq="h")
    actual = np.arange(24, dtype=float)
    frame = pd.DataFrame({"actual": actual, "forecast": actual[::-1] * 0 + actual}, index=idx)
    out = metrics.peak_metrics(frame)
    assert out["days"] == 1 and out["peak_hour_exact"] == 100.0 and out["peak_mape"] == 0.0


def test_base_period_runs_may_to_april():
    assert base_period_start(pd.Timestamp("2026-04-30 23:00")) == pd.Timestamp("2025-05-01")
    assert base_period_start(pd.Timestamp("2026-05-01 00:00")) == pd.Timestamp("2026-05-01")


def test_exceed_probability_and_labels():
    ratios = np.array([0.95, 1.0, 1.05, 1.10])
    assert exceed_probability(20_000, 20_500, ratios) == pytest.approx(0.5)
    assert risk_label(0.5) == "high"
    assert risk_label(0.2) == "elevated"
    assert risk_label(0.01) == "low"
    assert risk_label(float("nan")) == "unknown"


def test_top_hours_take_one_hour_per_day():
    idx = pd.date_range("2026-05-01", periods=24 * 4, freq="h")
    demand = pd.Series(np.arange(24 * 4, dtype=float), index=idx)
    top = top_hours(demand, idx[0], idx[0] + pd.Timedelta(days=3), n=3)
    # the last hour of each of the three days, never two hours from the same day
    assert top["ontario_demand"].tolist() == [71.0, 47.0, 23.0]
    assert top["timestamp"].dt.normalize().nunique() == 3
    assert top["rank"].tolist() == [1, 2, 3]
