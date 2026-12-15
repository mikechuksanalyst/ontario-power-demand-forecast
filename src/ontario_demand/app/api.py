"""FastAPI service: a JSON API under /api with the Dash dashboard mounted at the root."""

from __future__ import annotations

import io

import pandas as pd
from a2wsgi import WSGIMiddleware
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse

from ontario_demand import __version__
from ontario_demand.app import data_source as ds
from ontario_demand.app.dashboard import create_dash

api = FastAPI(
    title="Ontario Power Demand Forecast API",
    version=__version__,
    description=(
        "Day-ahead and seven-day forecasts of Ontario hourly electricity demand, recent actuals, "
        "a live accuracy scorecard against IESO's own forecast, and peak-hour tracking for the "
        "Industrial Conservation Initiative. Times are interval starts in Eastern Standard Time."
    ),
)


def _load(fn):
    try:
        return fn()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Published data unavailable: {exc}") from exc


@api.get("/api/health", tags=["service"])
def health() -> dict:
    """Service status and the time of the latest forecast."""
    try:
        fc = ds.forecast()
        return {"status": "ok", "version": __version__, "issued_at": fc["issued_at"],
                "data_through": fc["data_through"]}
    except Exception as exc:
        return {"status": "degraded", "version": __version__, "detail": str(exc)}


@api.get("/api/forecast", tags=["forecast"])
def forecast(horizon: int | None = Query(None, ge=1, le=7, description="Days ahead, 1 to 7")) -> dict:
    """The latest forecast: a daily summary and hourly values with 80% bands."""
    fc = _load(ds.forecast)
    if horizon is None:
        return fc
    return {**fc,
            "days": [d for d in fc["days"] if d["horizon"] == horizon],
            "hourly": [h for h in fc["hourly"] if h["horizon"] == horizon]}


@api.get("/api/forecast.csv", tags=["forecast"])
def forecast_csv() -> StreamingResponse:
    """Hourly forecast for the next seven days as CSV."""
    frame = _load(ds.forecast_hourly)
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=forecast.csv"})


@api.get("/api/actuals", tags=["data"])
def actuals(days: int = Query(7, ge=1, le=60, description="How many recent days to return")) -> list[dict]:
    """Recent hourly Ontario demand in MW from IESO."""
    frame = _load(ds.actuals)
    cutoff = frame["timestamp"].max() - pd.Timedelta(days=days)
    out = frame[frame["timestamp"] > cutoff].copy()
    out["timestamp"] = out["timestamp"].astype(str)
    return out.to_dict("records")


@api.get("/api/scorecard", tags=["accuracy"])
def scorecard() -> dict:
    """Accuracy of the day-ahead forecast, including the head-to-head with IESO."""
    return _load(ds.scorecard)


@api.get("/api/peak-watch", tags=["peaks"])
def peak_watch() -> dict:
    """Highest hours of the current ICI base period and the five peaks of the previous one."""
    return _load(ds.peak_watch)


# Dash's scripts and layout are about 5 MB as plain text and compress to roughly a quarter of that.
api.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=6)

dash_app = create_dash()
api.mount("/", WSGIMiddleware(dash_app.server))

app = api
