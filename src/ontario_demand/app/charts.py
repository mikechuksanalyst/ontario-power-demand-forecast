"""Plotly figures for the dashboard.

Colour carries one meaning everywhere: blue is this project's forecast, orange is IESO's
forecast, and ink is observed demand. The hero chart sits on the dark night-grid band and uses
the dark-surface steps of the same two hues. Both pairs pass the colour-vision checks of the
dataviz validator on their own surface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# light panels
INK = "#14202e"
INK_2 = "#5b6b7f"
GRID = "#e4e9ef"
SURFACE = "#ffffff"
MODEL = "#1f6fd6"
IESO = "#d9601f"
BAND = "rgba(31,111,214,0.14)"
MUTED = "#b9cde8"

# dark hero band
NIGHT = "#0f1e33"
NIGHT_INK = "#eaf0f7"
NIGHT_INK_2 = "#93a4ba"
NIGHT_GRID = "rgba(147,164,186,0.14)"
MODEL_DARK = "#3d95f5"
IESO_DARK = "#e8772f"
BAND_DARK = "rgba(61,149,245,0.22)"

# single-hue sequential ramp for heatmaps, light to dark
BLUES = [[0.0, "#f1f6fd"], [0.2, "#cfe0f8"], [0.4, "#9cc1f1"], [0.6, "#5b97e4"],
         [0.8, "#2a6cc8"], [1.0, "#0c3576"]]

FONT = "IBM Plex Sans, Segoe UI, Helvetica, Arial, sans-serif"
DISPLAY = "Barlow Semi Condensed, IBM Plex Sans, Arial Narrow, sans-serif"
# Charts are read, never zoomed. Plotly's default drag mode is box zoom, and with the mode bar hidden a
# tap that moves a few pixels on a phone zoomed into an empty sliver with no way back. Locking the axes and
# turning off drag, double click and scroll zoom keeps every chart where it is while tap tooltips still work.
CONFIG = {"displaylogo": False, "displayModeBar": False, "responsive": True, "scrollZoom": False,
          "doubleClick": False, "showTips": False, "showAxisDragHandles": False}


def lock(fig: go.Figure) -> go.Figure:
    """Freeze every axis and disable dragging so taps and swipes cannot zoom or pan the chart."""
    fig.update_layout(dragmode=False, clickmode="none")
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    for trace in fig.data:
        if trace.type == "heatmap":
            trace.update(hoverongaps=False)
    return fig


def _base(fig: go.Figure, height: int, dark: bool = False, y_title: str = "") -> go.Figure:
    ink, ink2, grid = (NIGHT_INK, NIGHT_INK_2, NIGHT_GRID) if dark else (INK, INK_2, GRID)
    fig.update_layout(
        template="none",
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=ink2),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=NIGHT if dark else SURFACE, bordercolor=grid,
                        font=dict(family=FONT, color=ink, size=12)),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, ticks="", automargin=True,
                     tickfont=dict(color=ink2))
    fig.update_yaxes(gridcolor=grid, zeroline=False, showline=False, tickformat=",",
                     automargin=True, tickfont=dict(color=ink2),
                     title=dict(text=y_title, font=dict(color=ink2, size=11)))
    return fig


def _label(fig, x, y, text, color, xanchor="left", yshift=0, size=12, bold=False):
    fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>" if bold else text, showarrow=False,
                       xanchor=xanchor, yanchor="middle", xshift=6 if xanchor == "left" else -6,
                       yshift=yshift, font=dict(family=FONT, size=size, color=color))


# ------------------------------------------------------------------------------------- hero


def hero_chart(actuals: pd.DataFrame, today: pd.DataFrame, day1: pd.DataFrame,
               ieso: pd.DataFrame | None) -> go.Figure:
    """Two days of actual demand, the forecast for today, then tomorrow with its band."""
    start = today["timestamp"].min() - pd.Timedelta(days=2)
    act = actuals[actuals["timestamp"] >= start]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=day1["timestamp"], y=day1["upper"], line=dict(width=0),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=day1["timestamp"], y=day1["lower"], line=dict(width=0),
                             fill="tonexty", fillcolor=BAND_DARK, customdata=day1["upper"],
                             hovertemplate="80% band %{y:,.0f} to %{customdata:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=act["timestamp"], y=act["actual"],
                             line=dict(color=NIGHT_INK, width=2.2),
                             hovertemplate="Actual %{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=today["timestamp"], y=today["forecast"],
                             line=dict(color=MODEL_DARK, width=2, dash="dot"),
                             hovertemplate="Model, today %{y:,.0f} MW<extra></extra>"))
    if ieso is not None and len(ieso):
        fig.add_trace(go.Scatter(x=ieso["timestamp"], y=ieso["ieso_forecast"],
                                 line=dict(color=IESO_DARK, width=2),
                                 hovertemplate="IESO %{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=day1["timestamp"], y=day1["forecast"],
                             line=dict(color=MODEL_DARK, width=3.2),
                             hovertemplate="Model %{y:,.0f} MW<extra></extra>"))

    peak = day1.loc[day1["forecast"].idxmax()]
    fig.add_trace(go.Scatter(x=[peak["timestamp"]], y=[peak["forecast"]], mode="markers",
                             marker=dict(size=11, color=MODEL_DARK, line=dict(color=NIGHT, width=3)),
                             hoverinfo="skip"))
    top = peak["upper"] if pd.notna(peak["upper"]) else peak["forecast"]
    fig.add_annotation(x=peak["timestamp"], y=top, text=f"Peak {peak['forecast']:,.0f} MW",
                       showarrow=False, yanchor="bottom", yshift=6, xanchor="right",
                       font=dict(family=DISPLAY, size=15, color=NIGHT_INK))

    # direct labels at the right-hand end of each line, so there is no legend to decode
    last = day1.iloc[-1]
    _label(fig, last["timestamp"], last["forecast"], "Model", MODEL_DARK, yshift=-9, bold=True)
    if ieso is not None and len(ieso.dropna()):
        li = ieso.dropna().iloc[-1]
        _label(fig, li["timestamp"], li["ieso_forecast"], "IESO", IESO_DARK, yshift=9, bold=True)
    # label today's dotted line under its overnight low, where it never touches the line itself
    low = today.loc[today["forecast"].idxmin()]
    fig.add_annotation(x=low["timestamp"], y=float(low["forecast"]), text="Today, forecast",
                       showarrow=False, xanchor="left", yanchor="top", xshift=4, yshift=-6,
                       font=dict(family=FONT, size=11, color=MODEL_DARK))

    # boundary between published actuals and forecasts
    boundary = today["timestamp"].min()
    fig.add_vline(x=boundary, line=dict(color=NIGHT_INK_2, width=1, dash="dot"))
    fig.add_annotation(x=boundary, y=1.0, yref="paper", text="Actual", showarrow=False,
                       xanchor="right", xshift=-6, yanchor="bottom", font=dict(size=11, color=NIGHT_INK_2))
    fig.add_annotation(x=boundary, y=1.0, yref="paper", text="Forecast", showarrow=False,
                       xanchor="left", xshift=6, yanchor="bottom", font=dict(size=11, color=NIGHT_INK_2))
    fig = _base(fig, 360, dark=True)
    fig.update_xaxes(dtick=24 * 3600 * 1000, tickformat="%a %d", tickangle=0, ticklabelmode="period",
                     showgrid=True, gridcolor=NIGHT_GRID, hoverformat="%a %d %b, %H:00",
                     range=[start, day1["timestamp"].max() + pd.Timedelta(hours=1)])
    fig.update_layout(margin=dict(l=4, r=46, t=26, b=4))
    return fig


def sparkline(values: list[float]) -> go.Figure:
    y = np.asarray(values, float)
    fig = go.Figure(go.Scatter(y=y, mode="lines", line=dict(color=MODEL, width=1.8),
                               fill="tozeroy", fillcolor="rgba(31,111,214,0.08)", hoverinfo="skip"))
    k = int(np.nanargmax(y))
    fig.add_trace(go.Scatter(x=[k], y=[y[k]], mode="markers", marker=dict(size=6, color=MODEL),
                             hoverinfo="skip"))
    fig.update_layout(template="none", height=46, margin=dict(l=0, r=0, t=4, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, range=[np.nanmin(y) * 0.97, np.nanmax(y) * 1.03])
    return fig


# ---------------------------------------------------------------------------------- outlook


def outlook_chart(hourly: pd.DataFrame) -> go.Figure:
    h = hourly.sort_values("timestamp")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["timestamp"], y=h["upper"], line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h["timestamp"], y=h["lower"], line=dict(width=0), fill="tonexty",
                             fillcolor=BAND, customdata=h["upper"],
                             hovertemplate="80% band %{y:,.0f} to %{customdata:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=h["timestamp"], y=h["forecast"], line=dict(color=MODEL, width=2.2),
                             hovertemplate="Model %{y:,.0f} MW<extra></extra>"))
    days = h.groupby(h["timestamp"].dt.normalize())
    peaks = h.loc[days["forecast"].idxmax()]
    # alternate label heights so neighbouring peaks never collide on a narrow phone screen
    span = h["upper"].max() - h["lower"].min()
    label_y = peaks["upper"].to_numpy() + [span * 0.15 * (i % 2) for i in range(len(peaks))]
    fig.add_trace(go.Scatter(x=peaks["timestamp"], y=label_y, mode="text", cliponaxis=False,
                             text=[f"{v:,.0f}" for v in peaks["forecast"]], textposition="top center",
                             textfont=dict(family=DISPLAY, size=13, color=INK), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=peaks["timestamp"], y=peaks["forecast"], mode="markers",
                             marker=dict(size=8, color=MODEL, line=dict(color=SURFACE, width=2)),
                             hoverinfo="skip"))
    fig = _base(fig, 300, y_title="MW")
    fig.update_xaxes(dtick=24 * 3600 * 1000, tickformat="%a", tickangle=0, ticklabelmode="period",
                     showgrid=True, gridcolor=GRID, hoverformat="%a %d %b, %H:00")
    fig.update_yaxes(range=[h["lower"].min() * 0.97, h["upper"].max() + span * 0.3])
    return fig


# --------------------------------------------------------------------------------- accuracy


def rolling_error_chart(daily: pd.DataFrame) -> go.Figure:
    d = daily.sort_values("day").set_index("day")
    roll = d["mape"].rolling(30, min_periods=20).mean().dropna()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["mape"], mode="markers",
                             marker=dict(size=3, color="rgba(31,111,214,0.25)"),
                             hovertemplate="%{x|%d %b %Y}: %{y:.2f}%<extra>Model, one day</extra>"))
    fig.add_trace(go.Scatter(x=roll.index, y=roll, line=dict(color=MODEL, width=2.4),
                             hovertemplate="%{x|%d %b %Y}: %{y:.2f}%<extra>Model, 30-day mean</extra>"))
    ieso = d["ieso_mape"].dropna()
    if len(ieso):
        fig.add_trace(go.Scatter(x=ieso.index, y=ieso, mode="lines",
                                 line=dict(color=IESO, width=1.8),
                                 hovertemplate="%{x|%d %b %Y}: %{y:.2f}%<extra>IESO, one day</extra>"))
        _label(fig, ieso.index[-1], float(ieso.iloc[-1]), "IESO", IESO, yshift=12, bold=True)
    _label(fig, roll.index[-1], float(roll.iloc[-1]), "Model, 30-day mean", MODEL, yshift=-10, bold=True)
    fig = _base(fig, 300, y_title="MAPE (%)")
    fig.update_yaxes(tickformat=".0f", range=[0, min(float(d["mape"].quantile(0.99)) * 1.1, 12)])
    fig.update_layout(hovermode="closest", margin=dict(l=8, r=130, t=8, b=8))
    return fig


def error_heatmap(data: dict) -> go.Figure:
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = go.Figure(go.Heatmap(
        z=data["values"], x=list(range(24)), y=[names[m - 1] for m in data["months"]],
        colorscale=BLUES, xgap=2, ygap=2,
        colorbar=dict(title=dict(text="MAPE %", font=dict(size=11)), thickness=10, outlinewidth=0,
                      tickfont=dict(size=11)),
        hovertemplate="%{y}, hour starting %{x}:00<br>MAPE %{z:.2f}%<extra></extra>",
    ))
    fig = _base(fig, 330)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", tickformat="")
    fig.update_xaxes(dtick=3, title=dict(text="Hour starting (EST)", font=dict(size=11)))
    fig.update_layout(hovermode="closest")
    return fig


def coverage_chart(coverage: list[float]) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(range(24)), y=coverage, marker=dict(color=MODEL, cornerradius=3),
                           hovertemplate="Hour starting %{x}:00<br>%{y:.1f}% inside the band<extra></extra>"))
    fig.add_hline(y=80, line=dict(color=INK, width=1.2))
    fig.add_annotation(x=23.4, y=80, text="Target 80%", showarrow=False, xanchor="right",
                       yanchor="bottom", font=dict(size=11, color=INK))
    fig = _base(fig, 260, y_title="% of hours")
    fig.update_yaxes(range=[60, 90], tickformat=".0f")
    fig.update_xaxes(dtick=3, title=dict(text="Hour starting (EST)", font=dict(size=11)))
    fig.update_layout(bargap=0.25, hovermode="closest")
    return fig


def _names_above(fig: go.Figure, names, highlight=None, size: int = 12) -> None:
    """Write each bar's name above it, left aligned, so long names never squeeze the bars on a phone."""
    for i, name in enumerate(names):
        strong = highlight is not None and highlight[i]
        fig.add_annotation(x=0, y=i + 0.24, text=name, showarrow=False, xanchor="left", yanchor="bottom",
                           font=dict(family=FONT, size=size, color=INK if strong else INK_2))


def model_bars(models: list[dict]) -> go.Figure:
    # names sit above their bars, so long model names fit on a phone without squeezing the bars
    m = pd.DataFrame(models).sort_values("mape", ascending=False).reset_index(drop=True)
    colours = [MODEL if mod == "lgbm" else MUTED for mod in m["model"]]
    fig = go.Figure(go.Bar(x=m["mape"], y=m.index, orientation="h", width=0.42,
                           marker=dict(color=colours, cornerradius=3), customdata=m["label"],
                           text=[f"{v:.2f}%" for v in m["mape"]], textposition="outside",
                           textfont=dict(family=DISPLAY, size=14, color=INK),
                           hovertemplate="%{customdata}: %{x:.2f}%<extra></extra>", cliponaxis=False))
    _names_above(fig, m["label"], highlight=list(m["model"] == "lgbm"))
    fig = _base(fig, 330)
    fig.update_xaxes(visible=False, range=[0, m["mape"].max() * 1.2])
    fig.update_yaxes(visible=False, range=[-0.5, len(m) - 0.2])
    fig.update_layout(hovermode="closest", margin=dict(l=4, r=8, t=4, b=4))
    return fig


def horizon_chart(by_horizon: list[dict]) -> go.Figure:
    h = pd.DataFrame(by_horizon)
    fig = go.Figure(go.Scatter(x=h["horizon"], y=h["mape"], mode="lines+markers+text",
                               line=dict(color=MODEL, width=2.4),
                               marker=dict(size=9, color=MODEL, line=dict(color=SURFACE, width=2)),
                               text=[f"{v:.2f}%" for v in h["mape"]], textposition="top center",
                               textfont=dict(family=DISPLAY, size=13, color=INK),
                               hovertemplate="%{x} days ahead: %{y:.2f}%<extra></extra>"))
    fig = _base(fig, 260, y_title="MAPE (%)")
    fig.update_xaxes(dtick=1, title=dict(text="Days ahead", font=dict(size=11)))
    fig.update_yaxes(range=[0, h["mape"].max() * 1.3], tickformat=".0f")
    fig.update_layout(hovermode="closest")
    return fig


# ------------------------------------------------------------------------------- peak watch


def peak_ladder(top: pd.DataFrame, threshold: float | None, forecast_peak: float | None,
                forecast_band: tuple[float, float] | None, forecast_label: str) -> go.Figure:
    """The base period's ten highest daily peaks against the next forecast peak."""
    t = top.sort_values("mw")
    colours = [MODEL if r <= 5 else MUTED for r in t["rank"]]
    fig = go.Figure(go.Bar(
        x=t["mw"], y=t["label"], orientation="h", marker=dict(color=colours, cornerradius=3),
        text=[f"{v:,.0f}" for v in t["mw"]], textposition="inside", insidetextanchor="end",
        textfont=dict(family=DISPLAY, size=13, color=SURFACE),
        hovertemplate="%{y}: %{x:,.0f} MW<extra></extra>"))
    low_candidates = [t["mw"].min()]
    if forecast_band:
        low_candidates.append(forecast_band[0])
    elif forecast_peak:
        low_candidates.append(forecast_peak)
    lo = min(low_candidates) * 0.93
    if threshold:
        fig.add_vline(x=threshold, line=dict(color=INK, width=1.4, dash="dot"))
        fig.add_annotation(x=threshold, y=1.0, yref="paper", text=f"Fifth peak {threshold:,.0f} MW",
                           showarrow=False, xanchor="right", yanchor="bottom", xshift=-4,
                           font=dict(size=11, color=INK))
    if forecast_peak:
        band = forecast_band or (forecast_peak, forecast_peak)
        fig.add_trace(go.Scatter(
            x=[forecast_peak], y=[forecast_label], mode="markers",
            marker=dict(size=13, color=IESO, symbol="diamond", line=dict(color=SURFACE, width=2)),
            error_x=dict(type="data", symmetric=False, array=[band[1] - forecast_peak],
                         arrayminus=[forecast_peak - band[0]], color=IESO, thickness=2, width=7),
            hovertemplate="Forecast peak %{x:,.0f} MW<extra></extra>"))
    fig = _base(fig, 440)
    fig.update_xaxes(range=[lo, t["mw"].max() * 1.02], tickformat="~s", showgrid=True, gridcolor=GRID,
                     nticks=5, tickangle=0,
                     title=dict(text="Daily peak (MW)", font=dict(size=11)))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickformat="", ticksuffix="  ",
                     tickfont=dict(color=INK, size=12),
                     categoryorder="array", categoryarray=[forecast_label] + list(t["label"]))
    fig.update_layout(hovermode="closest", bargap=0.3, margin=dict(l=8, r=8, t=26, b=8))
    return fig


# --------------------------------------------------------------------------------- patterns


def demand_heatmap(data: dict) -> go.Figure:
    days = pd.to_datetime(data["days"])
    z = np.asarray(data["values"], float).T  # hours down, days across
    fig = go.Figure(go.Heatmap(
        z=z, x=days, y=list(range(24)), colorscale=BLUES,
        colorbar=dict(title=dict(text="MW", font=dict(size=11)), thickness=10, outlinewidth=0,
                      tickformat=",", tickfont=dict(size=11)),
        hovertemplate="%{x|%a %d %b %Y}, hour starting %{y}:00<br>%{z:,.0f} MW<extra></extra>",
    ))
    fig = _base(fig, 360)
    fig.update_yaxes(autorange="reversed", dtick=6, tickformat="", gridcolor="rgba(0,0,0,0)",
                     title=dict(text="Hour starting (EST)", font=dict(size=11)))
    fig.update_xaxes(tickformat="%b<br>%Y", dtick="M2", tickangle=0)
    fig.update_layout(hovermode="closest")
    return fig


def temperature_chart(points: list[dict]) -> go.Figure:
    p = pd.DataFrame(points)
    bands = p.groupby((p["temp_mean"] // 2) * 2 + 1)["energy_gwh"].mean()
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=p["temp_mean"], y=p["energy_gwh"], mode="markers",
                               marker=dict(size=5, color="rgba(31,111,214,0.28)"),
                               customdata=p["date"],
                               hovertemplate="%{customdata}<br>%{x:.1f} °C, %{y:.0f} GWh<extra></extra>"))
    fig.add_trace(go.Scatter(x=bands.index, y=bands.values, mode="lines",
                             line=dict(color=INK, width=2.2, shape="spline"),
                             hovertemplate="Mean near %{x:.0f} °C: %{y:.0f} GWh<extra></extra>"))
    floor = bands[bands <= bands.min() * 1.01]
    lo, hi = floor.index.min() - 1, floor.index.max() + 1
    fig.add_annotation(x=float(floor.index.to_series().mean()), y=bands.min(),
                       text=f"Flat bottom between {lo:.0f} and {hi:.0f} °C",
                       showarrow=True, arrowhead=0, arrowcolor=INK_2, ax=0, ay=46,
                       font=dict(size=11, color=INK))
    fig = _base(fig, 340, y_title="Daily demand (GWh)")
    fig.update_xaxes(title=dict(text="Daily mean temperature, six cities (°C)", font=dict(size=11)),
                     showgrid=True, gridcolor=GRID)
    fig.update_layout(hovermode="closest")
    return fig


def annual_chart(annual: list[dict]) -> go.Figure:
    a = pd.DataFrame(annual)
    a = a[a["complete"]]
    top = a["twh"].max()
    colours = [MODEL if v == top else MUTED for v in a["twh"]]
    fig = go.Figure(go.Bar(x=a["year"].astype(str), y=a["twh"],
                           marker=dict(color=colours, cornerradius=3),
                           hovertemplate="%{x}: %{y:.1f} TWh<extra></extra>"))
    for row in (a.loc[a["twh"].idxmax()], a.loc[a["twh"].idxmin()], a.iloc[0]):
        fig.add_annotation(x=str(int(row["year"])), y=row["twh"], text=f"{row['twh']:.1f}",
                           showarrow=False, yanchor="bottom", yshift=2,
                           font=dict(family=DISPLAY, size=13, color=INK))
    fig = _base(fig, 280, y_title="TWh")
    fig.update_yaxes(range=[a["twh"].min() * 0.92, top * 1.04], tickformat=".0f")
    fig.update_layout(bargap=0.3, hovermode="closest")
    return fig


def shape_chart(shapes: dict) -> go.Figure:
    years = sorted(shapes)
    colours = {years[0]: "#9aa8b8", years[-1]: MODEL}
    fig = go.Figure()
    for y in years:
        vals = [v * 100 for v in shapes[y]]
        fig.add_trace(go.Scatter(x=list(range(24)), y=vals, mode="lines",
                                 line=dict(color=colours[y], width=2.6 if y == years[-1] else 2),
                                 hovertemplate=f"{y}, hour starting %{{x}}:00: %{{y:.1f}}%<extra></extra>"))
    # label each line where the two are furthest apart, in the small hours
    for y in years:
        newer = y == years[-1]
        fig.add_annotation(x=2, y=shapes[y][2] * 100, text=f"<b>{y}</b>", showarrow=False,
                           yanchor="bottom" if newer else "top", yshift=6 if newer else -6,
                           font=dict(family=FONT, size=12, color=colours[y]))
    fig.add_hline(y=100, line=dict(color=GRID, width=1))
    fig = _base(fig, 280, y_title="% of the year's mean hour")
    fig.update_xaxes(dtick=3, title=dict(text="Hour starting (EST)", font=dict(size=11)))
    fig.update_yaxes(tickformat=".0f")
    return fig


def importance_chart(importance: list[dict]) -> go.Figure:
    imp = pd.DataFrame(importance).sort_values("share").reset_index(drop=True)
    fig = go.Figure(go.Bar(x=imp["share"], y=imp.index, orientation="h", width=0.4,
                           marker=dict(color=MODEL, cornerradius=3), customdata=imp["label"],
                           text=[f"{v:.1f}%" for v in imp["share"]], textposition="outside",
                           textfont=dict(size=11, color=INK_2), cliponaxis=False,
                           hovertemplate="%{customdata}: %{x:.1f}% of total gain<extra></extra>"))
    _names_above(fig, imp["label"], highlight=[True] * len(imp))
    fig = _base(fig, 34 * len(imp) + 20)
    fig.update_xaxes(visible=False, range=[0, imp["share"].max() * 1.15])
    fig.update_yaxes(visible=False, range=[-0.5, len(imp) - 0.2])
    fig.update_layout(hovermode="closest", margin=dict(l=4, r=8, t=4, b=4))
    return fig
