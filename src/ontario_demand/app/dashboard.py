"""The Dash dashboard. The layout rebuilds on every page load from the latest published files."""

from __future__ import annotations

import re
import time

import pandas as pd
from dash import Dash, dash_table, dcc, html

from ontario_demand.app import charts
from ontario_demand.app import data_source as ds

GITHUB_URL = "https://github.com/mikechuksanalyst/ontario-power-demand-forecast"
REPORT_URL = GITHUB_URL + "/blob/main/reports/Ontario_Power_Demand_Forecast_Technical_Report.pdf"
FONTS = ("https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@500;600;700"
         "&family=IBM+Plex+Sans:wght@400;500;600&display=swap")

RISK = {
    "high": ("High", "risk-high", "▲"),
    "elevated": ("Elevated", "risk-elevated", "◆"),
    "low": ("Low", "risk-low", "▼"),
    "unknown": ("Not available", "risk-unknown", "○"),
}


# ------------------------------------------------------------------------------- helpers


def _hour(h: int) -> str:
    return f"{int(h):02d}:00"


def _relative_day(day: pd.Timestamp) -> str:
    """'Tomorrow, ' or 'Today, ' when the forecast day is that close to now in EST."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=5)
    gap = (day.normalize() - now.normalize()).days
    return {0: "Today, ", 1: "Tomorrow, "}.get(gap, "")


def _temp(value: float) -> str:
    rounded = round(value) + 0  # avoids printing -0
    return f"{rounded:.0f} °C"


def _pct(p) -> str:
    if p is None:
        return "n/a"
    return "Under 1%" if p < 0.01 else f"{p:.0%}"


def graph(fig, cls: str = "") -> dcc.Graph:
    # a fixed container height keeps responsive figures from collapsing or overflowing
    height = fig.layout.height or 300
    return dcc.Graph(figure=charts.lock(fig), config=charts.CONFIG, responsive=True,
                     className=f"graph {cls}".strip(), style={"height": f"{height}px"})


def panel(title: str, figure, caption: str, note: str = "", wide: bool = False) -> html.Section:
    """A chart panel whose title states the finding and whose caption describes the chart."""
    return html.Section([
        html.H3(title, className="panel-title"),
        graph(figure),
        html.P(caption, className="caption"),
        html.P(note, className="note") if note else None,
    ], className="panel wide" if wide else "panel")


def _period(text: str) -> str:
    """'01 May 2025 to 30 Apr 2026' becomes 'May 2025 to April 2026'."""
    m = re.fullmatch(r"\d{2} (\w{3}) (\d{4}) to \d{2} (\w{3}) (\d{4})", str(text).strip())
    if not m:
        return str(text)
    full = {"May": "May", "Apr": "April"}
    return f"{full.get(m[1], m[1])} {m[2]} to {full.get(m[3], m[3])} {m[4]}"


def data_table(frame: pd.DataFrame, numeric: tuple[str, ...] = ()) -> dash_table.DataTable:
    return dash_table.DataTable(
        data=frame.to_dict("records"),
        columns=[{"name": c, "id": c} for c in frame.columns],
        style_as_list_view=True,
        cell_selectable=False,
        style_table={"overflowX": "auto"},
        style_header={"fontWeight": 600, "backgroundColor": "#f6f8fb", "border": "none",
                      "borderBottom": "1px solid #dde3ea", "color": charts.INK,
                      "fontFamily": charts.FONT, "fontSize": 13},
        style_cell={"fontFamily": charts.FONT, "fontSize": 14, "padding": "9px 12px",
                    "textAlign": "left", "border": "none", "borderBottom": "1px solid #edf1f5",
                    "color": charts.INK, "whiteSpace": "nowrap", "height": "auto"},
        style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "right"} for c in numeric],
    )


def table_panel(title: str, frame: pd.DataFrame, caption: str, numeric=(), wide=False) -> html.Section:
    return html.Section([html.H3(title, className="panel-title"), data_table(frame, numeric),
                        html.P(caption, className="caption")],
                       className="panel wide" if wide else "panel")


# ---------------------------------------------------------------------------------- hero


def hero() -> html.Header:
    fc = ds.forecast()
    hourly = ds.forecast_hourly()
    actuals = ds.actuals()
    recent = ds.recent_forecasts()
    insights = ds.insights()
    tomorrow = fc["days"][0]
    t_day = pd.Timestamp(tomorrow["date"])
    day1 = hourly[hourly["horizon"] == 1]
    today = pd.DataFrame(fc.get("today", []))
    if len(today):
        today["timestamp"] = pd.to_datetime(today["timestamp"])
    else:
        today = day1[["timestamp", "forecast"]].head(1)

    ieso = None
    if "ieso_forecast" in recent:
        ieso = recent[recent["timestamp"].dt.normalize() == t_day][["timestamp", "ieso_forecast"]]
        if ieso["ieso_forecast"].isna().all():
            ieso = None

    chips = []
    last_week = actuals[actuals["timestamp"].dt.normalize() == t_day - pd.Timedelta(days=7)]
    if len(last_week) == 24:
        change = (tomorrow["peak_mw"] / last_week["actual"].max() - 1) * 100
        chips.append(html.Span(f"{change:+.1f}% on the same day last week", className="hero-chip"))
    if ieso is not None:
        chips.append(html.Span([html.Span(className="key key-ieso"),
                                f"IESO forecasts {ieso['ieso_forecast'].max():,.0f} MW"],
                               className="hero-chip"))

    label, css, icon = RISK[tomorrow["peak_risk"]]
    bt = insights.get("backtest", {})
    lgbm = next((m for m in bt.get("models", []) if m["model"] == bt.get("main_model")), None)
    naive = min((m["mape"] for m in bt.get("models", []) if m["model"].startswith("naive")), default=None)
    issued = pd.Timestamp(fc["issued_at"])
    through = pd.Timestamp(fc["data_through"])

    def stat(name, value, unit, note, extra=""):
        return html.Div([html.Div(name, className="stat-label"),
                         html.Div([value, html.Span(unit, className="unit")],
                                  className=f"stat-value {extra}"),
                         html.Div(note, className="stat-note")], className="stat")

    stats = [
        stat("Energy for the day", f"{tomorrow['energy_gwh']:,.1f}", " GWh", "Sum of the 24 forecast hours"),
        stat("Six-city temperature", f"{tomorrow['temp_mean_c']:.1f}", " °C mean",
             f"Warmest hour {tomorrow['temp_max_c']:.1f} °C"),
        stat("Peak-day risk", html.Span([html.Span(icon, className="risk-icon"), f" {label}"]), "",
             f"{_pct(tomorrow['peak_probability'])} chance of a top-five day" if fc.get("top5_threshold_mw")
             else "No threshold yet this base period", css),
    ]
    if lgbm and naive:
        stats.append(stat("Backtest error", f"{lgbm['mape']:.2f}", "% MAPE",
                          f"{(1 - lgbm['mape'] / naive) * 100:.0f}% below the naive baseline"))

    band = ""
    if tomorrow["peak_lower_mw"] is not None:
        band = f"80% likely between {tomorrow['peak_lower_mw']:,} and {tomorrow['peak_upper_mw']:,} MW"

    return html.Header(html.Div([
        html.Div([
            html.Div([html.Span(className="brand-mark"), "Ontario Power Demand Forecast"], className="brand"),
            html.Div([
                html.Span([html.Span(className="live-dot"), f"Issued {issued:%a %d %b, %H:%M} EST"],
                          className="status"),
                html.Span(f"IESO data to {through:%d %b, %H:00} EST", className="status muted"),
            ], className="status-row"),
        ], className="topbar"),
        html.Div([
            html.Div([
                html.P(f"{_relative_day(t_day)}{t_day:%A %d %B}", className="hero-day"),
                html.H1([f"{tomorrow['peak_mw']:,}", html.Span("MW", className="hero-unit")],
                        className="hero-number"),
                html.P(f"Forecast peak for Ontario, in the hour starting "
                       f"{_hour(tomorrow['peak_hour_start_est'])} EST", className="hero-sub"),
                html.P(band, className="hero-band"),
                html.Div(chips, className="hero-chips"),
                html.Div([
                    html.Span([html.Span(className="key key-actual"), "Actual"]),
                    html.Span([html.Span(className="key key-model"), "Model"]),
                    html.Span([html.Span(className="key key-band"), "80% band"]),
                ], className="hero-key"),
            ], className="hero-copy"),
            html.Div(graph(charts.hero_chart(actuals, today, day1, ieso), "hero-graph"),
                     className="hero-chart"),
        ], className="hero-grid"),
        html.Div(stats, className="stat-strip"),
    ], className="hero-inner"), className="hero")


# ---------------------------------------------------------------------------------- tabs


def week_tab() -> html.Div:
    fc = ds.forecast()
    hourly = ds.forecast_hourly()
    insights = ds.insights()
    cards = []
    for d in fc["days"]:
        date = pd.Timestamp(d["date"])
        values = hourly.loc[hourly["horizon"] == d["horizon"], "forecast"].tolist()
        label, css, icon = RISK[d["peak_risk"]]
        cards.append(html.Div([
            html.Div([html.Span(f"{date:%A}", className="day-name"), html.Span(f"{date:%d %b}")],
                     className="day-head"),
            html.Div(f"{d['peak_mw']:,}", className="day-peak"),
            html.Div(f"MW peak at {_hour(d['peak_hour_start_est'])}", className="day-sub"),
            graph(charts.sparkline(values), "spark"),
            html.Div([html.Span(_temp(d["temp_mean_c"])),
                      html.Span([html.Span(icon, className="risk-icon"), f" {label}"], className=css)],
                     className="day-foot"),
        ], className="day-card first" if d["horizon"] == 1 else "day-card"))
    by_h = insights.get("backtest", {}).get("by_horizon", [])
    note = ""
    if by_h:
        note = (f"In the backtest the error grows from {by_h[0]['mape']:.2f}% one day ahead to "
                f"{by_h[-1]['mape']:.2f}% seven days ahead, and the bands widen to match.")
    return html.Div([
        html.Div(cards, className="day-strip"),
        html.Div([
            panel("Seven days of hourly demand, with each daily peak marked", charts.outlook_chart(hourly),
                  "Figure 1. Hourly forecast with its 80% prediction band. Days two to seven come from the "
                  "outlook model, which learns all seven horizons at once.", note, wide=True),
        ], className="grid"),
        html.P(["Download the hourly forecast as ", html.A("CSV", href="/api/forecast.csv"),
                " or read it from the ", html.A("JSON API", href="/docs"), "."], className="aside"),
    ])


def accuracy_tab() -> html.Div:
    sc = ds.scorecard()
    ins = ds.insights()
    daily = ds.daily_errors()
    bt = ins.get("backtest", {})
    h2h = sc.get("head_to_head") or {}
    models = {m["model"]: m for m in bt.get("models", [])}
    main = models.get(bt.get("main_model"))
    naive = min((m["mape"] for k, m in models.items() if k.startswith("naive")), default=None)

    facts = []
    if main and naive:
        facts.append(html.Div([html.Div(f"{main['mape']:.2f}%", className="fact-value"),
                               html.P(f"Day-ahead MAPE from {bt['period']}, against {naive:.2f}% for the "
                                      "best naive baseline", className="fact-text")], className="fact"))
    if h2h.get("hours"):
        facts.append(html.Div([
            html.Div([html.Span(f"{h2h['model']['mape']:.2f}%", className="vs-model"),
                      html.Span("vs", className="vs"),
                      html.Span(f"{h2h['ieso']['mape']:.2f}%", className="vs-ieso")], className="fact-value"),
            html.P(f"Model against IESO's own day-ahead forecast over {h2h['days_compared']} days. "
                   f"The model was closer on {h2h['days_model_closer']} of them.", className="fact-text")],
            className="fact"))
    if bt.get("intervals"):
        facts.append(html.Div([html.Div(f"{bt['intervals']['coverage']:.1f}%", className="fact-value"),
                               html.P("Share of actual hours inside the 80% band, with a mean width of "
                                      f"{bt['intervals']['mean_width']:,.0f} MW", className="fact-text")],
                              className="fact"))

    panels = [
        panel("Error sits near 2% in winter and climbs on hot summer days",
              charts.rolling_error_chart(daily),
              "Figure 2. Daily MAPE of the day-ahead forecast with its 30-day mean, and IESO's daily MAPE "
              "where IESO's archived forecast exists.",
              "Backtest days use weather forecasts made about one day ahead. Live days take their place "
              "as the service runs.", wide=True),
        panel("LightGBM beats every benchmark on the same hours", charts.model_bars(bt["models"]),
              "Figure 3. Day-ahead MAPE by model over the backtest. The blue bar is the live model.")
        if bt.get("models") else None,
        panel("The hardest hours are summer afternoons", charts.error_heatmap(ins["error_heatmap"]),
              "Figure 4. Mean absolute percentage error by month and hour of day.")
        if ins.get("error_heatmap") else None,
        panel("The bands stay close to their 80% target at every hour",
              charts.coverage_chart(bt["coverage_by_hour"]),
              "Figure 5. Share of actual hours inside the 80% band by hour of day. Each month's band "
              "uses only errors from the previous 365 days.") if bt.get("coverage_by_hour") else None,
        panel("Accuracy fades gently across the week", charts.horizon_chart(bt["by_horizon"]),
              "Figure 6. Outlook MAPE by days ahead, with weather forecasts at each lead time.")
        if bt.get("by_horizon") else None,
    ]
    return html.Div([html.Div(facts, className="facts"),
                     html.Div([p for p in panels if p is not None], className="grid")])


def peaks_tab() -> html.Div:
    pw = ds.peak_watch()
    fc = ds.forecast()
    ins = ds.insights()
    top = pd.DataFrame(pw["top10"])
    ts = pd.to_datetime(top["timestamp"])
    top["label"] = ts.dt.strftime("%d %b") + ", hour ending " + (ts.dt.hour + 1).astype(str)
    nxt = max(fc["days"][:3], key=lambda d: d["peak_mw"])
    nxt_label = f"Forecast, {pd.Timestamp(nxt['date']):%a %d %b}"
    band = (nxt["peak_lower_mw"], nxt["peak_upper_mw"]) if nxt["peak_lower_mw"] else None
    ladder = charts.peak_ladder(top, fc.get("top5_threshold_mw"), nxt["peak_mw"], band, nxt_label)

    prev = pd.DataFrame(pw["previous_top5"])
    pts = pd.to_datetime(prev["timestamp"])
    prev_table = pd.DataFrame({"Rank": prev["rank"], "Date": pts.dt.strftime("%a %d %b"),
                               "Hour ending": pts.dt.hour + 1,
                               "Demand (MW)": prev["mw"].map("{:,}".format)})
    grid = [
        panel(f"The highest daily peaks so far, {_period(pw['base_period'])}", ladder,
              "Figure 7. The ten highest daily peaks of the current base period, with the five that count "
              "in blue, against the highest forecast peak of the next three days and its 80% band.",
              "Hours follow IESO's hour-ending convention, so they match the IESO Peak Tracker. IESO "
              "confirms the official hours after each base period closes.", wide=True),
        table_panel(f"The five peak days of {_period(pw['previous_period'])}", prev_table,
                    "Table 1. Daily peaks from IESO's published hourly demand. Hours end in "
                    "Eastern Standard Time.",
                    numeric=("Hour ending", "Demand (MW)")),
    ]
    alerts = ins.get("peak_alerts")
    if alerts:
        a = pd.DataFrame(alerts).rename(columns={
            "base_period": "Base period", "days_scored": "Scored",
            "top5_days_in_sample": "Peaks", "top5_days_alerted": "Flagged",
            "alert_days": "Alerts"})
        a = a[["Base period", "Scored", "Peaks", "Flagged", "Alerts"]]
        a["Base period"] = a["Base period"].map(_period)
        grid.append(table_panel(
            "The alert caught every peak day in complete base periods", a,
            "Table 2. Replay of the day-ahead alert in the backtest. Scored counts days with a risk "
            "score, Peaks the five peak days, Flagged the peak days that drew an alert and Alerts every "
            "alert day. " + ins.get("peak_alert_note", ""),
            numeric=("Scored", "Peaks", "Flagged", "Alerts")))
    return html.Div([
        html.P("Class A customers in the Industrial Conservation Initiative (ICI) pay the Global "
               "Adjustment by their share of the five highest demand hours of each May to April base "
               "period. Only one hour per day counts, so the five peaks fall on five separate days. A "
               "business that cuts load on those days lowers its electricity costs for the following year.",
               className="lead"),
        html.Div(grid, className="grid"),
    ])


def patterns_tab() -> html.Div:
    ins = ds.insights()
    f = ins["findings"]
    panels = []
    if ins.get("demand_heatmap"):
        panels.append(panel("A year of Ontario demand, hour by hour",
                            charts.demand_heatmap(ins["demand_heatmap"]),
                            "Figure 8. Each column is one of the last 365 days and each row one hour. Summer "
                            "heat shows as dark afternoon streaks and winter as two bands a day.", wide=True))
    panels += [
        panel("Demand follows temperature in a V", charts.temperature_chart(ins["temperature_points"]),
              "Figure 9. Daily demand against the daily mean temperature of six cities over four years. "
              "The line joins the mean of each 2 °C band.", f["temperature_text"]),
        panel("Nights have grown and middays have shrunk", charts.shape_chart(ins["shape_profiles"]),
              "Figure 10. The average day as a share of the year's mean hour, in 2012 and the latest "
              "full year.") if ins.get("shape_profiles") else None,
        panel("Annual demand has passed its 2010 level", charts.annual_chart(ins["annual"]),
              "Figure 11. Annual Ontario demand in complete years.", f["annual_text"]),
        panel("Recent shape and weather drive the model", charts.importance_chart(ins["importance"]),
              "Figure 12. The 15 inputs with the largest share of total gain in the day-ahead model.",
              f["importance_text"]),
    ]
    return html.Div(html.Div([p for p in panels if p is not None], className="grid"))


def method_tab() -> html.Div:
    steps = [
        ("Collect", "At 09:00 EST a GitHub Actions workflow downloads IESO's daily demand file, IESO's "
                    "own forecast and Open-Meteo weather for six cities."),
        ("Check", "Quality checks stop the run on gaps, duplicates or impossible values."),
        ("Forecast", "LightGBM predicts each hour as a ratio to the last seven days, using only data "
                     "that existed at 09:00 the day before."),
        ("Score", "Each forecast meets the actual demand once IESO posts it, beside IESO's forecast."),
        ("Publish", "Results land on a data branch, and this site reads them without a redeploy."),
    ]
    return html.Div([
        html.Ol([html.Li([html.H3(t), html.P(d)]) for t, d in steps], className="steps"),
        html.Div([
            html.Section([
                html.H3("Why the backtest is honest", className="panel-title"),
                html.P("Each quarter's model trains only on data IESO had already published, and every "
                       "forecast uses the weather forecast that existed at the time. A unit test overwrites "
                       "every hour after the cutoff with an impossible value and checks that no input "
                       "changes."),
                html.P("The prediction bands use only errors from the year before each month, grouped by "
                       "horizon and hour of day."),
            ], className="panel prose"),
            html.Section([
                html.H3("Limits", className="panel-title"),
                html.Ul([
                    html.Li("Six city weather feeds stand in for the whole province."),
                    html.Li("The model cannot see outages, industrial schedules or demand response."),
                    html.Li("The head-to-head with IESO covers one late-autumn season so far."),
                    html.Li("The peak-day risk is a statistical estimate, not advice on cutting load."),
                ]),
            ], className="panel prose"),
            html.Section([
                html.H3("Read more", className="panel-title"),
                html.Ul([
                    html.Li(html.A("Technical report (APA, PDF)", href=REPORT_URL)),
                    html.Li(html.A("Source code and notebooks", href=GITHUB_URL)),
                    html.Li(html.A("API documentation", href="/docs")),
                ]),
                html.P(["Demand and Adequacy data from the ",
                        html.A("IESO public reports", href="https://reports-public.ieso.ca/public/"),
                        ". ", html.A("Weather data by Open-Meteo.com", href="https://open-meteo.com/"),
                        ", licensed under CC BY 4.0."], className="note"),
            ], className="panel prose"),
        ], className="grid three"),
    ])


def _safe(builder):
    try:
        return builder()
    except Exception as exc:  # one broken section should not take down the page
        return html.Div(f"This section could not load its data ({type(exc).__name__}). "
                        "The next scheduled run will refresh it.", className="error")


_LAYOUT_CACHE: dict = {"at": 0.0, "layout": None}
LAYOUT_TTL = 300  # seconds; published files change once a day, so rebuilding every visit wastes time


def serve_layout() -> html.Div:
    now = time.monotonic()
    if _LAYOUT_CACHE["layout"] is None or now - _LAYOUT_CACHE["at"] > LAYOUT_TTL:
        _LAYOUT_CACHE.update(layout=build_layout(), at=now)
    return _LAYOUT_CACHE["layout"]


def build_layout() -> html.Div:
    tab = dict(className="tab", selected_className="tab-selected")
    return html.Div([
        _safe(hero),
        html.Main([
            dcc.Tabs([
                dcc.Tab(label="Week ahead", children=_safe(week_tab), **tab),
                dcc.Tab(label="Accuracy", children=_safe(accuracy_tab), **tab),
                dcc.Tab(label="Peak watch", children=_safe(peaks_tab), **tab),
                dcc.Tab(label="Patterns", children=_safe(patterns_tab), **tab),
                dcc.Tab(label="Method", children=_safe(method_tab), **tab),
            ], className="tabs", parent_className="tabs-wrap", mobile_breakpoint=0),
        ], className="main"),
        html.Footer([
            html.Span(["Built by Michael Chukwudi with public data from IESO and ",
                       html.A("Open-Meteo.com", href="https://open-meteo.com/"), "."]),
            html.Span([html.A("GitHub", href=GITHUB_URL),
                       html.A("LinkedIn", href="https://www.linkedin.com/in/chuksmike321"),
                       html.A("API", href="/docs")], className="footer-links"),
        ], className="footer"),
    ], className="page")


def create_dash(requests_pathname_prefix: str = "/") -> Dash:
    app = Dash(
        __name__,
        requests_pathname_prefix=requests_pathname_prefix,
        title="Ontario Power Demand Forecast",
        update_title=None,
        external_stylesheets=[FONTS],
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"},
                   {"name": "description",
                    "content": "Day-ahead and seven-day forecasts of Ontario electricity demand."},
                   {"name": "theme-color", "content": charts.NIGHT}],
    )
    app.layout = serve_layout
    return app
