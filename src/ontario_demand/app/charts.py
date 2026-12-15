"""Plotly figures for the dashboard. One colour per role, used the same way on every chart."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

INK = "#191919"
INK_2 = "#666666"
GRID = "#ececec"
SURFACE = "#ffffff"
MODEL = "#257de0"  # this project's forecast
MODEL_BAND = "rgba(37,125,224,0.16)"
IESO = "#f47230"  # IESO's forecast
ACTUAL = INK  # observed demand
FONT = "Inter, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def _layout(fig: go.Figure, height: int = 380, y_title: str = "MW") -> go.Figure:
    fig.update_layout(
        template="none",
        height=height,
        margin=dict(l=56, r=24, t=16, b=40),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=GRID, font=dict(color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(color=INK_2), traceorder="normal"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=GRID, ticks="outside",
                     tickcolor=GRID, tickfont=dict(color=INK_2), automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False, tickfont=dict(color=INK_2),
                     title=dict(text=y_title, font=dict(color=INK_2, size=12)),
                     tickformat=",", automargin=True)
    return fig


def forecast_chart(actuals: pd.DataFrame, hourly: pd.DataFrame, ieso: pd.DataFrame | None,
                   days_back: int = 3) -> go.Figure:
    """Recent actual demand, then the day-ahead forecast with its band and IESO's forecast."""
    day1 = hourly[hourly["horizon"] == 1]
    start = day1["timestamp"].min() - pd.Timedelta(days=days_back)
    act = actuals[actuals["timestamp"] >= start]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=day1["timestamp"], y=day1["upper"], line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=day1["timestamp"], y=day1["lower"], line=dict(width=0),
                             fill="tonexty", fillcolor=MODEL_BAND, name="80% band",
                             hovertemplate="%{y:,.0f} to upper<extra>80% band</extra>"))
    fig.add_trace(go.Scatter(x=act["timestamp"], y=act["actual"], name="Actual",
                             line=dict(color=ACTUAL, width=2),
                             hovertemplate="%{y:,.0f} MW<extra>Actual</extra>"))
    fig.add_trace(go.Scatter(x=day1["timestamp"], y=day1["forecast"], name="Model forecast",
                             line=dict(color=MODEL, width=2),
                             hovertemplate="%{y:,.0f} MW<extra>Model</extra>"))
    if ieso is not None and len(ieso):
        fig.add_trace(go.Scatter(x=ieso["timestamp"], y=ieso["ieso_forecast"], name="IESO forecast",
                                 line=dict(color=IESO, width=2),
                                 hovertemplate="%{y:,.0f} MW<extra>IESO</extra>"))
    last_actual = act["timestamp"].max()
    first_forecast = day1["timestamp"].min()
    if pd.notna(last_actual) and first_forecast - last_actual > pd.Timedelta(hours=1):
        # the issue day itself: IESO posts its actual demand the following morning
        fig.add_vrect(x0=last_actual, x1=first_forecast, fillcolor="#f4f4f2", line_width=0,
                      layer="below")
        fig.add_annotation(x=last_actual + (first_forecast - last_actual) / 2, y=1, yref="paper",
                           text="Today, posted by IESO<br>tomorrow morning", showarrow=False,
                           font=dict(size=11, color=INK_2), yanchor="top")
    return _layout(fig)


def outlook_chart(days: list[dict]) -> go.Figure:
    frame = pd.DataFrame(days)
    frame["date"] = pd.to_datetime(frame["date"])
    labels = frame["date"].dt.strftime("%a %d %b")
    err_up = frame["peak_upper_mw"] - frame["peak_mw"]
    err_down = frame["peak_mw"] - frame["peak_lower_mw"]
    fig = go.Figure(go.Scatter(
        x=labels, y=frame["peak_mw"], mode="markers+lines",
        marker=dict(size=10, color=MODEL, line=dict(color=SURFACE, width=2)),
        line=dict(color=MODEL, width=2),
        error_y=dict(type="data", array=err_up, arrayminus=err_down, color=MODEL, thickness=1.5,
                     width=6),
        name="Forecast daily peak",
        hovertemplate="%{x}<br>Peak %{y:,.0f} MW<extra></extra>",
    ))
    fig = _layout(fig, height=300)
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def daily_error_chart(daily: pd.DataFrame) -> go.Figure:
    d = daily.sort_values("day")
    d = d[d["day"] >= d["day"].max() - pd.Timedelta(days=90)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["day"], y=d["mape"], name="Model", mode="lines+markers",
                             line=dict(color=MODEL, width=2), marker=dict(size=6),
                             hovertemplate="%{y:.2f}%<extra>Model</extra>"))
    if d["ieso_mape"].notna().any():
        fig.add_trace(go.Scatter(x=d["day"], y=d["ieso_mape"], name="IESO", mode="lines+markers",
                                 line=dict(color=IESO, width=2), marker=dict(size=6),
                                 hovertemplate="%{y:.2f}%<extra>IESO</extra>"))
    fig = _layout(fig, height=320, y_title="Daily MAPE (%)")
    return fig


def annual_chart(annual: list[dict]) -> go.Figure:
    a = pd.DataFrame(annual)
    a = a[a["complete"]]
    fig = go.Figure(go.Bar(x=a["year"], y=a["twh"], marker=dict(color=MODEL, cornerradius=4),
                           hovertemplate="%{x}: %{y:.1f} TWh<extra></extra>"))
    fig = _layout(fig, height=300, y_title="TWh")
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0.35)
    fig.update_yaxes(range=[a["twh"].min() * 0.9, a["twh"].max() * 1.03])
    return fig


def temperature_chart(points: list[dict]) -> go.Figure:
    p = pd.DataFrame(points)
    fig = go.Figure(go.Scattergl(
        x=p["temp_mean"], y=p["energy_gwh"], mode="markers",
        marker=dict(size=5, color=MODEL, opacity=0.35),
        hovertemplate="%{x:.1f} °C, %{y:.0f} GWh<extra></extra>",
    ))
    fig = _layout(fig, height=340, y_title="Daily energy (GWh)")
    fig.update_xaxes(title=dict(text="Daily mean temperature across six cities (°C)",
                                font=dict(color=INK_2, size=12)))
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def profile_chart(profiles: dict) -> go.Figure:
    fig = go.Figure()
    colours = {"Winter (Jan to Feb)": MODEL, "Summer (Jul to Aug)": IESO}
    for name, values in profiles.items():
        fig.add_trace(go.Scatter(x=list(range(24)), y=values, name=name, mode="lines",
                                 line=dict(color=colours.get(name, INK_2), width=2),
                                 hovertemplate="%{y:,.0f} MW<extra>" + name + "</extra>"))
    fig = _layout(fig, height=320)
    fig.update_xaxes(title=dict(text="Hour starting (EST)", font=dict(color=INK_2, size=12)),
                     dtick=3)
    return fig


def importance_chart(importance: list[dict]) -> go.Figure:
    imp = pd.DataFrame(importance).sort_values("share")
    fig = go.Figure(go.Bar(x=imp["share"], y=imp["label"], orientation="h",
                           marker=dict(color=MODEL, cornerradius=4),
                           hovertemplate="%{y}: %{x:.1f}% of total gain<extra></extra>"))
    fig = _layout(fig, height=420, y_title="")
    fig.update_xaxes(title=dict(text="Share of total gain (%)", font=dict(color=INK_2, size=12)),
                     showgrid=True, gridcolor=GRID)
    fig.update_yaxes(gridcolor=SURFACE)
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=24, r=24, t=16, b=40))
    fig.update_yaxes(automargin=True, ticksuffix="  ")
    return fig
