"""API and dashboard smoke tests against a frozen copy of the published files."""

import os
from pathlib import Path

os.environ["PUBLISHED_SOURCE"] = str(Path(__file__).parent / "fixtures" / "published")

from fastapi.testclient import TestClient  # noqa: E402

from ontario_demand.app import data_source  # noqa: E402
from ontario_demand.app.api import app  # noqa: E402

data_source.SOURCE = os.environ["PUBLISHED_SOURCE"]
client = TestClient(app)


def test_health():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "issued_at" in body


def test_forecast_has_seven_days_of_hours():
    body = client.get("/api/forecast").json()
    assert len(body["days"]) == 7
    assert len(body["hourly"]) == 7 * 24
    one = client.get("/api/forecast", params={"horizon": 1}).json()
    assert {h["horizon"] for h in one["hourly"]} == {1}


def test_forecast_rejects_bad_horizon():
    assert client.get("/api/forecast", params={"horizon": 9}).status_code == 422


def test_forecast_csv():
    response = client.get("/api/forecast.csv")
    assert response.status_code == 200
    assert response.text.splitlines()[0].startswith("timestamp,horizon,forecast")


def test_actuals_and_scorecard_and_peaks():
    assert len(client.get("/api/actuals", params={"days": 2}).json()) > 0
    assert "head_to_head" in client.get("/api/scorecard").json()
    assert len(client.get("/api/peak-watch").json()["top10"]) == 10


def test_dashboard_renders_every_panel():
    assert client.get("/").status_code == 200
    layout = client.get("/_dash-layout")
    assert layout.status_code == 200
    assert "could not load its data" not in layout.text
    for title in ("Figure 1.", "Figure 12.", "Table 2.", "Figure 7.", "Today, forecast", "Quality checks"):
        assert title in layout.text
