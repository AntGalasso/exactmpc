"""Publication style shared by every figure of the project.

Usage
-----
    import paper_style
    fig, ax = paper_style.figure(figsize=(6, 4))
    ...
    paper_style.save(fig, "results/figures/h1_certificates")

``save`` writes both ``<path>.png`` (300 dpi) and ``<path>.pdf`` (vector) and closes the
figure. Colours come from the Okabe-Ito colourblind-safe palette.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colourblind-safe palette
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]
BLUE, VERMILION, GREEN, PURPLE, ORANGE, SKY, YELLOW, BLACK = PALETTE

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

DPI = 300


def apply() -> None:
    """Install the rcParams of the paper style (idempotent)."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "figure.autolayout": False,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.7,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 8,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,
        "pdf.fonttype": 42,  # embed TrueType, keeps text selectable
    })


def figure(figsize=(6.0, 3.8), nrows: int = 1, ncols: int = 1, **kwargs):
    """A styled figure with ``tight_layout`` already applied."""
    apply()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, axes


def save(fig, path_no_ext: str, *, tight: bool = True) -> list[str]:
    """Save ``fig`` as 300 dpi PNG and as vector PDF; return the two paths."""
    apply()
    if tight:
        try:
            fig.tight_layout()
        except Exception:  # pragma: no cover - e.g. colourbar layouts
            pass
    base, ext = os.path.splitext(path_no_ext)
    if ext:
        path_no_ext = base
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    out = []
    fig.savefig(path_no_ext + ".png", dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(path_no_ext + ".pdf", bbox_inches="tight", facecolor="white")
    out += [path_no_ext + ".png", path_no_ext + ".pdf"]
    plt.close(fig)
    return out
