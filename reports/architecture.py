"""Draws the system architecture figure used in the README and the technical report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, INK_2, LINE, FILL, ACCENT = "#191919", "#666666", "#bdbdbd", "#f5f8fd", "#257de0"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]


def box(ax, x, y, w, h, title, lines, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=1.4 if accent else 1, edgecolor=ACCENT if accent else LINE,
                                facecolor=FILL if accent else "white"))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=10.5, weight="bold",
            color=INK)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.46 - i * 0.24, line, ha="center", va="top", fontsize=8.6,
                color=INK_2)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=INK_2,
                                 linewidth=1.1))


def main(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    box(ax, 0.1, 2.75, 2.2, 1.7, "Public sources",
        ["IESO hourly demand", "IESO Adequacy forecast", "Open-Meteo weather", "Ontario holidays"])
    box(ax, 2.9, 2.75, 2.2, 1.7, "GitHub Actions",
        ["Daily 09:00 EST forecast", "Weekly retrain and backtest", "Quality checks", "Tests on every push"],
        accent=True)
    box(ax, 5.7, 2.75, 2.0, 1.7, "Python package",
        ["Features with a strict", "information cutoff", "LightGBM models", "Calibrated 80% bands"])
    box(ax, 2.9, 0.3, 2.2, 1.7, "Data branch on GitHub",
        ["Raw data and models", "Forecast log", "Published JSON and CSV"])
    box(ax, 5.7, 0.3, 2.0, 1.7, "Render web service",
        ["FastAPI JSON API", "Plotly Dash dashboard", "Reads published files"])
    box(ax, 8.2, 0.3, 1.7, 1.7, "Users",
        ["Dashboard", "API at /api", "Docs at /docs"])

    arrow(ax, (2.3, 3.6), (2.9, 3.6))
    arrow(ax, (5.1, 3.6), (5.7, 3.6))
    arrow(ax, (6.7, 2.75), (4.6, 2.0))
    arrow(ax, (5.1, 1.15), (5.7, 1.15))
    arrow(ax, (7.7, 1.15), (8.2, 1.15))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    target = Path(__file__).parent / "figures" / "architecture.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    main(target)
    print("wrote", target)
