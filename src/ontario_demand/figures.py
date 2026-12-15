"""Static figures for the notebooks and the technical report (matplotlib, PNG).

Every function takes plain data and returns a matplotlib Figure, so the notebooks and the report
build their charts from the same code. Colours match the dashboard: blue for this project's
forecast, orange for IESO or a second series, near-black for actual demand.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
BAND = (37 / 255, 125 / 255, 224 / 255, 0.18)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")


def _fig(width: float = 7.0, height: float = 3.6):
    fig, ax = plt.subplots(figsize=(width, height))
    return fig, ax


def annual_energy(annual: pd.DataFrame):
    a = annual[annual["complete"]]
    fig, ax = _fig()
    bars = ax.bar(a["year"].astype(str), a["twh"], color=BLUE, width=0.62)
    for bar, value in zip(bars, a["twh"], strict=True):
        if value in (a["twh"].max(), a["twh"].min()) or bar is bars[0]:
            ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_ylim(a["twh"].min() * 0.9, a["twh"].max() * 1.04)
    ax.set_ylabel("Annual demand (TWh)")
    ax.tick_params(axis="x", rotation=45)
    return fig


def hourly_profiles(winter: pd.Series, summer: pd.Series):
    fig, ax = _fig()
    ax.plot(winter.index, winter.values, color=BLUE, lw=2, label="January and February")
    ax.plot(summer.index, summer.values, color=ORANGE, lw=2, label="July and August")
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour starting (EST)")
    ax.set_ylabel("Average demand (MW)")
    ax.legend(loc="upper left")
    return fig


def temperature_response(daily: pd.DataFrame):
    fig, ax = _fig(height=3.9)
    ax.scatter(daily["temp_mean"], daily["energy_gwh"], s=7, color=BLUE, alpha=0.35, linewidths=0)
    bins = daily.groupby((daily["temp_mean"] // 2) * 2 + 1)["energy_gwh"].mean()
    ax.plot(bins.index, bins.values, color=INK, lw=1.6, label="Mean for each 2 °C band")
    ax.set_xlabel("Daily mean temperature across six cities (°C)")
    ax.set_ylabel("Daily demand (GWh)")
    ax.grid(axis="x", color=GRID)
    ax.legend(loc="upper center")
    return fig


def profile_shift(profiles: dict[str, pd.Series]):
    fig, ax = _fig()
    colours = [BLUE, ORANGE]
    for (label, prof), colour in zip(profiles.items(), colours, strict=False):
        ax.plot(prof.index, prof.values, color=colour, lw=2, label=label)
    ax.axhline(1.0, color=INK_2, lw=0.8)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour starting (EST)")
    ax.set_ylabel("Share of the year's mean hourly demand")
    ax.legend(loc="upper left")
    return fig


def model_comparison(models: pd.DataFrame):
    m = models.sort_values("mape", ascending=True)
    fig, ax = _fig(height=0.42 * len(m) + 0.9)
    # the project's own forecast stands out, every benchmark shares a lighter tint
    colours = [BLUE if label == "LightGBM, forecast weather" else "#9dc8f7" for label in m["label"]]
    ax.barh(m["label"], m["mape"], color=colours, height=0.6)
    for y, v in enumerate(m["mape"]):
        ax.annotate(f"{v:.2f}%", (v, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute percentage error (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    return fig


def forecast_week(frame: pd.DataFrame, forecast_col: str, label: str = "Model forecast"):
    fig, ax = _fig(height=3.6)
    if {"lower", "upper"} <= set(frame.columns):
        ax.fill_between(frame.index, frame["lower"], frame["upper"], color=BAND, lw=0,
                        label="80% band")
    ax.plot(frame.index, frame["actual"], color=INK, lw=1.8, label="Actual")
    ax.plot(frame.index, frame[forecast_col], color=BLUE, lw=1.8, label=label)
    if "ieso_forecast" in frame and frame["ieso_forecast"].notna().any():
        ax.plot(frame.index, frame["ieso_forecast"], color=ORANGE, lw=1.6, label="IESO forecast")
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_ylabel("Ontario demand (MW)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=9)
    fig.autofmt_xdate()
    return fig


def error_by_month(by_month: pd.Series):
    fig, ax = _fig(height=3.2)
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.bar([names[m - 1] for m in by_month.index], by_month.values, color=BLUE, width=0.62)
    ax.set_ylabel("MAPE (%)")
    return fig


def importance(imp: pd.DataFrame):
    i = imp.sort_values("share")
    fig, ax = _fig(height=0.3 * len(i) + 0.8)
    ax.barh(i["label"], i["share"], color=BLUE, height=0.6)
    ax.set_xlabel("Share of total gain (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    return fig


def head_to_head(daily: pd.DataFrame):
    fig, ax = _fig(height=3.4)
    ax.plot(daily["day"], daily["mape"], color=BLUE, lw=1.8, marker="o", ms=3, label="Model")
    ax.plot(daily["day"], daily["ieso_mape"], color=ORANGE, lw=1.8, marker="o", ms=3, label="IESO")
    ax.set_ylabel("Daily MAPE (%)")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    return fig


def horizon_error(by_horizon: pd.DataFrame):
    fig, ax = _fig(height=3.2)
    ax.plot(by_horizon["horizon"], by_horizon["mape"], color=BLUE, lw=2, marker="o", ms=6)
    for h, v in zip(by_horizon["horizon"], by_horizon["mape"], strict=True):
        ax.annotate(f"{v:.2f}%", (h, v), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(by_horizon["horizon"])
    ax.set_xlabel("Days ahead")
    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(0, by_horizon["mape"].max() * 1.25)
    return fig


def save(fig, path) -> None:
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def coverage_by_hour(frame: pd.DataFrame):
    inside = (frame["actual"] >= frame["lower"]) & (frame["actual"] <= frame["upper"])
    cov = inside.groupby(frame.index.hour).mean() * 100
    fig, ax = _fig(height=3.0)
    ax.bar(cov.index, cov.values, color=BLUE, width=0.7)
    ax.axhline(80, color=INK, lw=1)
    ax.annotate("Target 80%", (23.4, 80), xytext=(0, 4), textcoords="offset points", ha="right",
                fontsize=9, color=INK)
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(0, 100)
    ax.set_xlabel("Hour starting (EST)")
    ax.set_ylabel("Share of hours inside band (%)")
    return fig

