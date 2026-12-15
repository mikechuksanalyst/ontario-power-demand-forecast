"""The Dash dashboard. The layout rebuilds on every page load from the latest published files."""

from __future__ import annotations

import pandas as pd
from dash import Dash, dash_table, dcc, html

from ontario_demand.app import charts
from ontario_demand.app import data_source as ds

GITHUB_URL = "https://github.com/mikechuksanalyst/ontario-power-demand-forecast"
GRAPH_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

RISK_TEXT = {
    "high": ("High", "risk-high", "▲"),
    "elevated": ("Elevated", "risk-elevated", "●"),
    "low": ("Low", "risk-low", "▼"),
    "unknown": ("Not available", "risk-unknown", "○"),
}


def _mw(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:,.0f} MW"


def _hour(h: int) -> str:
    return f"{h:02d}:00"


def kpi(label: str, value: str, note: str = "", extra_class: str = "") -> html.Div:
    return html.Div(
        [html.Div(label, className="kpi-label"), html.Div(value, className="kpi-value"),
         html.Div(note, className="kpi-note")],
        className=f"kpi {extra_class}",
    )


def figure_block(number: int, caption: str, figure, note: str = "") -> html.Figure:
    return html.Figure(
        [html.Figcaption([html.Span(f"Figure {number}. ", className="fig-num"), caption]),
         dcc.Graph(figure=figure, config=GRAPH_CONFIG),
         html.P(note, className="fig-note") if note else None],
        className="figure",
    )


def table_block(number: int, caption: str, frame: pd.DataFrame, note: str = "") -> html.Div:
    return html.Div(
        [html.Div([html.Span(f"Table {number}. ", className="fig-num"), caption],
                  className="table-caption"),
         dash_table.DataTable(
             data=frame.to_dict("records"),
             columns=[{"name": c, "id": c} for c in frame.columns],
             style_as_list_view=True,
             style_header={"fontWeight": 600, "backgroundColor": "#fafafa", "border": "none",
                           "borderBottom": "1px solid #e5e5e5"},
             style_cell={"fontFamily": charts.FONT, "fontSize": 14, "padding": "8px 12px",
                         "textAlign": "left", "border": "none",
                         "borderBottom": "1px solid #f0f0f0", "color": charts.INK},
         ),
         html.P(note, className="fig-note") if note else None],
        className="table-block",
    )


# ------------------------------------------------------------------------------- tabs


def forecast_tab() -> html.Div:
    fc = ds.forecast()
    hourly = ds.forecast_hourly()
    act = ds.actuals()
    recent = ds.recent_forecasts()
    tomorrow = fc["days"][0]
    t_day = pd.Timestamp(tomorrow["date"])

    ieso = recent[recent["timestamp"].dt.normalize() == t_day][["timestamp", "ieso_forecast"]] \
        if "ieso_forecast" in recent else None
    if ieso is not None and ieso["ieso_forecast"].isna().all():
        ieso = None

    last_week = act[act["timestamp"].dt.normalize() == t_day - pd.Timedelta(days=7)]
    if len(last_week) == 24:
        change = (tomorrow["energy_gwh"] * 1000 / last_week["actual"].sum() - 1) * 100
        energy_note = f"{change:+.1f}% against the same weekday last week"
    else:
        energy_note = "Comparison with last week not available"

    label, css, icon = RISK_TEXT[tomorrow["peak_risk"]]
    prob = tomorrow["peak_probability"]
    prob_text = "Under 1%" if prob is not None and prob < 0.01 else (
        f"{prob:.0%}" if prob is not None else "")
    risk_note = (
        f"{prob_text} chance of beating {fc['top5_threshold_mw']:,} MW, the fifth-highest daily "
        f"peak of the current base period"
        if prob is not None and fc.get("top5_threshold_mw") else "Risk estimate not available"
    )

    band = ""
    if tomorrow["peak_lower_mw"] is not None:
        band = f", 80% band {tomorrow['peak_lower_mw']:,} to {tomorrow['peak_upper_mw']:,} MW"

    outlook = pd.DataFrame(fc["days"])
    outlook_table = pd.DataFrame({
        "Date": pd.to_datetime(outlook["date"]).dt.strftime("%a %d %b %Y"),
        "Peak (MW)": outlook["peak_mw"].map("{:,}".format),
        "80% band (MW)": [
            f"{int(lo):,} to {int(hi):,}" if pd.notna(lo) else "n/a"
            for lo, hi in zip(outlook["peak_lower_mw"], outlook["peak_upper_mw"], strict=True)
        ],
        "Peak hour (EST)": outlook["peak_hour_start_est"].map(_hour),
        "Energy (GWh)": outlook["energy_gwh"].map("{:,.1f}".format),
        "Mean temp. (°C)": outlook["temp_mean_c"].map("{:.1f}".format),
        "Peak risk": outlook["peak_risk"].map(lambda r: RISK_TEXT[r][0]),
    })

    return html.Div([
        html.Div([
            kpi(f"Peak for {t_day:%A %d %B}", _mw(tomorrow["peak_mw"]),
                f"Hour starting {_hour(tomorrow['peak_hour_start_est'])} EST{band}"),
            kpi("Energy for the day", f"{tomorrow['energy_gwh']:,.1f} GWh", energy_note),
            kpi("Mean temperature", f"{tomorrow['temp_mean_c']:.1f} °C",
                f"Average of six cities, daily high {tomorrow['temp_max_c']:.1f} °C"),
            kpi("Peak-hour risk", html.Span([html.Span(icon, className="risk-icon"), f" {label}"]),
                risk_note, css),
        ], className="kpi-row"),
        figure_block(
            1, f"Ontario demand over the last three days and the day-ahead forecast for "
               f"{t_day:%d %B %Y}",
            charts.forecast_chart(act, hourly, ieso),
            "Times are interval starts in Eastern Standard Time, the convention in IESO reports. "
            "The shaded area marks the 80% prediction band.",
        ),
        figure_block(2, "Seven-day outlook of daily peak demand with 80% bands",
                     charts.outlook_chart(fc["days"])),
        table_block(1, "Seven-day outlook", outlook_table,
                    "Peak risk compares each day's forecast peak with the fifth-highest daily peak "
                    "so far in the Industrial Conservation Initiative base period."),
        html.P([
            "The same numbers are available as JSON at ",
            html.A("/api/forecast", href="/api/forecast"), " and as CSV at ",
            html.A("/api/forecast.csv", href="/api/forecast.csv"), ".",
        ], className="muted"),
    ])


def scorecard_tab() -> html.Div:
    sc = ds.scorecard()
    daily = ds.daily_errors()
    ins = ds.insights()
    h2h = sc.get("head_to_head") or {}
    children = []
    if h2h.get("hours"):
        m, i = h2h["model"], h2h["ieso"]
        children.append(html.Div([
            kpi("Model MAPE", f"{m['mape']:.2f}%",
                f"Day-ahead, {pd.Timestamp(h2h['first_day']):%d %b %Y} to "
                f"{pd.Timestamp(h2h['last_day']):%d %b %Y}"),
            kpi("IESO MAPE", f"{i['mape']:.2f}%", "Same hours, IESO forecast issued before 09:00 EST"),
            kpi("Days the model was closer", f"{h2h['days_model_closer']} of {h2h['days_compared']}",
                "Judged on each day's mean absolute percentage error"),
            kpi("Model mean error", f"{m['bias']:+,.0f} MW", "Positive values mean the model ran high"),
        ], className="kpi-row"))
    children.append(figure_block(
        3, "Daily mean absolute percentage error over the last 90 days", charts.daily_error_chart(daily),
        "Days before the live service started use backtest forecasts made with weather forecasts "
        "at the matching lead time where available.",
    ))
    bt = ins.get("backtest", {})
    if bt.get("models"):
        tbl = pd.DataFrame(bt["models"])[["label", "mape", "mae", "rmse", "bias"]]
        tbl.columns = ["Model", "MAPE (%)", "MAE (MW)", "RMSE (MW)", "Mean error (MW)"]
        for c in tbl.columns[1:]:
            tbl[c] = tbl[c].map(lambda v: f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}")
        children.append(table_block(2, f"Day-ahead backtest, {bt['period']}", tbl, bt.get("note", "")))
    if bt.get("intervals"):
        iv = bt["intervals"]
        children.append(html.P(
            f"The 80% bands covered {iv['coverage']:.1f}% of actual hours in the backtest, with a "
            f"mean width of {iv['mean_width']:,.0f} MW.", className="muted"))
    return html.Div(children)


def peak_tab() -> html.Div:
    pw = ds.peak_watch()
    ins = ds.insights()
    def peaks_table(rows: list[dict]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        ts = pd.to_datetime(frame["timestamp"])
        # IESO's own tracker labels hours by hour ending, so the table does too
        return pd.DataFrame({
            "Rank": frame["rank"],
            "Date": ts.dt.strftime("%a %d %b %Y"),
            "Hour ending (EST)": ts.dt.hour + 1,
            "Ontario demand (MW)": frame["mw"].map("{:,}".format),
        })

    top = peaks_table(pw["top10"])
    prev = peaks_table(pw["previous_top5"])

    children = [
        html.P(
            "Class A customers in the Industrial Conservation Initiative (ICI) pay the Global "
            "Adjustment according to their share of the five highest hours of Ontario demand in a "
            "base period that runs from 1 May to 30 April. Only one hour per day can count, so the "
            "five peaks fall on five separate days. A business that cuts load on those days lowers "
            "its electricity costs for the following year. The tables track the daily peaks from "
            "IESO's published hourly demand.", className="lead"),
        table_block(3, f"Ten highest daily peaks so far, base period {pw['base_period']}",
                    top,
                    f"Data through {pd.Timestamp(pw['data_through']):%d %B %Y}. IESO confirms the "
                    "official ICI hours after each base period closes."),
        table_block(4, f"Five highest daily peaks, base period {pw['previous_period']}",
                    prev),
    ]
    alerts = ins.get("peak_alerts")
    if alerts:
        a = pd.DataFrame(alerts)
        a = a.rename(columns={
            "base_period": "Base period", "days_scored": "Days scored",
            "top5_days_in_sample": "Top-five days", "top5_days_alerted": "Top-five days flagged",
            "alert_days": "Alert days",
        })[["Base period", "Days scored", "Top-five days", "Top-five days flagged", "Alert days"]]
        children.append(table_block(
            5, "Replay of day-ahead peak alerts in the backtest", a,
            ins.get("peak_alert_note", "")))
    return html.Div(children)


def insights_tab() -> html.Div:
    ins = ds.insights()
    f = ins["findings"]
    return html.Div([
        html.P(f["annual_text"], className="lead"),
        figure_block(4, "Annual Ontario demand, complete years", charts.annual_chart(ins["annual"])),
        html.P(f["temperature_text"], className="lead"),
        figure_block(5, "Daily energy against daily mean temperature",
                     charts.temperature_chart(ins["temperature_points"]), f["temperature_note"]),
        html.P(f["profile_text"], className="lead"),
        figure_block(6, f"Average hourly demand profile, {f['profile_years']}",
                     charts.profile_chart(ins["profiles"])),
        html.P(f["importance_text"], className="lead"),
        figure_block(7, "Fifteen most influential inputs to the day-ahead model",
                     charts.importance_chart(ins["importance"]),
                     "Gain measures how much each input reduced training error across all trees."),
    ])


def method_tab() -> html.Div:
    return html.Div([
        html.H3("How the forecast works"),
        html.P(
            "Every morning at about 09:00 EST a scheduled GitHub Actions workflow downloads the "
            "latest hourly demand file from the Independent Electricity System Operator (IESO), "
            "observed and forecast weather for Toronto, Ottawa, London, Windsor, Sudbury and Thunder "
            "Bay from Open-Meteo, and IESO's own forecast for the next day. A LightGBM gradient "
            "boosting model then forecasts each hour of the next seven days."),
        html.P(
            "The model only uses information that exists at issue time. IESO posts each day's file "
            "at about 07:30 EST with data to the first hour of that day, so the forecast never reads "
            "a later hour. Demand inputs enter as ratios to the mean of the last seven known days, "
            "which lets the recent level carry the trend while the trees learn the daily shape from "
            "weather and the calendar."),
        html.P(
            "Prediction bands come from the model's own past errors over the most recent year, "
            "grouped by horizon and hour of day. The workflow retrains both models every week and "
            "scores each forecast once the actual demand arrives."),
        html.H3("Data and credits"),
        html.Ul([
            html.Li(["Hourly demand and Adequacy reports: ",
                     html.A("IESO public reports", href="https://reports-public.ieso.ca/public/")]),
            html.Li(["Weather: ", html.A("Open-Meteo", href="https://open-meteo.com/"),
                     ", licensed under CC BY 4.0"]),
            html.Li("Ontario statutory holidays: the holidays Python package"),
        ]),
        html.H3("Limitations"),
        html.Ul([
            html.Li("Six city weather feeds stand in for the whole province."),
            html.Li("The model does not see outages, large industrial schedules or market events."),
            html.Li("The peak-hour risk is a statistical estimate and not advice on load reduction."),
        ]),
        html.P(["Source code, notebooks and the technical report: ",
                html.A("GitHub repository", href=GITHUB_URL), ". API documentation: ",
                html.A("/docs", href="/docs"), "."]),
    ], className="prose")


def _safe(builder):
    try:
        return builder()
    except Exception as exc:  # one broken panel should not take down the page
        return html.Div(f"This panel could not load its data ({type(exc).__name__}).",
                        className="error")


def serve_layout() -> html.Div:
    try:
        fc = ds.forecast()
        issued = f"Issued {pd.Timestamp(fc['issued_at']):%d %B %Y, %H:%M} EST"
        through = f"Demand data through {pd.Timestamp(fc['data_through']):%d %B %Y, %H:00} EST"
    except Exception:
        issued, through = "Forecast not available", ""
    return html.Div([
        html.Header([
            html.Div([
                html.H1("Ontario Power Demand Forecast"),
                html.P("Hourly electricity demand for Ontario, forecast each morning from public "
                       "IESO and Open-Meteo data.", className="subtitle"),
            ]),
            html.Div([html.Div(issued), html.Div(through)], className="stamp"),
        ], className="header"),
        dcc.Tabs([
            dcc.Tab(label="Forecast", children=_safe(forecast_tab), className="tab",
                    selected_className="tab-selected"),
            dcc.Tab(label="Scorecard", children=_safe(scorecard_tab), className="tab",
                    selected_className="tab-selected"),
            dcc.Tab(label="Peak watch", children=_safe(peak_tab), className="tab",
                    selected_className="tab-selected"),
            dcc.Tab(label="Insights", children=_safe(insights_tab), className="tab",
                    selected_className="tab-selected"),
            dcc.Tab(label="Method", children=_safe(method_tab), className="tab",
                    selected_className="tab-selected"),
        ], className="tabs", mobile_breakpoint=0),
        html.Footer([
            html.Div([
                "Demand data from the ",
                html.A("IESO public reports", href="https://reports-public.ieso.ca/public/"),
                ". ",
                html.A("Weather data by Open-Meteo.com", href="https://open-meteo.com/"),
                ", licensed under CC BY 4.0.",
            ]),
            html.Div([
                "Built by Michael Chukwudi. ",
                html.A("GitHub", href=GITHUB_URL), " ",
                html.A("LinkedIn", href="https://www.linkedin.com/in/chuksmike321"),
            ]),
        ], className="footer"),
    ], className="page")


def create_dash(requests_pathname_prefix: str = "/") -> Dash:
    app = Dash(
        __name__,
        requests_pathname_prefix=requests_pathname_prefix,
        title="Ontario Power Demand Forecast",
        update_title=None,
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"},
                   {"name": "description",
                    "content": "Day-ahead and seven-day forecasts of Ontario electricity demand."}],
    )
    app.layout = serve_layout
    return app
