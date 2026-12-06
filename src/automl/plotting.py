"""Shared matplotlib style and figure export for all notebooks."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parents[2] / "report" / "figures"

# Categorical palette in fixed order (validated for colour-vision deficiencies on adjacent pairs).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#8a8985"
INK = "#0b0b0b"
INK_2 = "#52514e"

# Fixed colour per activation, used in every figure.
ACT_COLORS = {"relu": COLORS[0], "sigmoid": COLORS[1], "tanh": COLORS[2]}



def setup_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#c9c8c3",
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.prop_cycle": mpl.cycler(color=COLORS),
            "grid.color": "#e6e5e0",
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "font.size": 10,
        }
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save into report/figures/<name>.png (the LaTeX report includes them from there)."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")
