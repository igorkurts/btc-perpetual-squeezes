# -*- coding: utf-8 -*-
"""figure_style.py — single style standard for the figures.

Extracted from the style of the Fama figures and of the economics figures (serif + seaborn-
whitegrid). Figure scripts import from here instead of setting their own rcParams.

Minimal usage:
    from figure_style import apply_style, clean_axis, PALETTE, formal_acf, save_figure
    apply_style()
    fig, ax = plt.subplots()
    ...
    clean_axis(ax)
    save_figure(fig, PNG_FOLDER, "name")     # writes PDF + PNG, same name
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf

# Fixed SEMANTIC palette (each color means one thing) ------------------------ #
# Convention:
#   BLUE  = return / LEVEL  (r_t, e_t)
#   ORANGE = volatility / SQUARE (r_t^2, e_t^2)
#   the Bartlett band takes the SAME color as the series.
PALETTE = {
    "return": "#1f77b4",        # BLUE — level: r_t, e_t (and its Bartlett band)
    "volatility": "#ff7f0e",    # ORANGE — square: r_t^2, e_t^2 (and its band)
    "squeeze_viz": "#c9a227",   # gold — squeeze neighborhood (±12h)
    "squeeze_peak": "#C62828",  # red — event peak (tail outlier)
    "neutral": "#9aa0a6",       # point cloud / noise
    "kalman_normal": "#34495e", # label of the residual type (Gaussian Kalman)
    "vb_kalman": "#2E7D32",     # label of the residual type (VB-Kalman-t)
    "ink": "#2f2f2f",
    "grid": "#d9d9d9",
    "spine": "#b8b8b8",
}

# Color spectrum of the DIAGNOSTICS:
#   volatility (Test B) = WARM spectrum (distinct tone per element);
#   return = green; direction (Test A) = blue (reserved); reference = ink.
PALETTE_VOL = {
    "gold": "#F4B942",      # volatility · real / empirical data (histogram)
    "orange": "#EF8A17",    # volatility · log chi^2 noise / Gaussian Kalman (baseline)
    "red": "#C0392B",       # volatility · VB-Kalman-t / state innovation (emphasis)
    "wine": "#7B241C",      # volatility · PF / darkest
    "return": "#2E8B57",    # return r_t (green)
    "direction": "#1f77b4", # direction / Test A (blue, reserved)
    "ink": "#2c3e50",       # reference (N(0,1) line, axes, Normal/QML)
}


def apply_style() -> None:
    """Formal rcParams (serif, seaborn-whitegrid) — identical to the economics and Fama figures."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.7,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "mathtext.fontset": "dejavuserif",
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.62,
        "grid.alpha": 0.68,
    })


def clean_axis(ax: plt.Axes, xgrid: bool = False) -> None:
    """Minimalism: removes top/right; grid only on y (x optional, faint)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["spine"])
    ax.spines["bottom"].set_color(PALETTE["spine"])
    ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.62, alpha=0.68)
    ax.grid(xgrid, axis="x", color=PALETTE["grid"], linewidth=0.5, alpha=0.45)


def formal_title(ax, title: str, subtitle: str | None = None) -> None:
    """Title on the left (bold) + gray subtitle with the READING of the figure.

    The `pad` moves the title away from the top of the axis so the subtitle fits BELOW it
    without overlapping."""
    ax.set_title(title, loc="left", fontweight="bold", pad=20 if subtitle else 8)
    if subtitle:
        ax.text(0.0, 1.016, subtitle, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.8, color=PALETTE["neutral"])


def bartlett_se(r, n: int):
    """Bartlett standard error of the sample ACF (widens with the lag).

    SE(r_k) = sqrt( (1 + 2·Σ_{j=1}^{k-1} r_j²) / n ). `r` includes lag 0."""
    r = np.asarray(r, float)
    K = len(r) - 1
    return np.array([np.sqrt((1.0 + 2.0 * np.sum(r[1:k] ** 2)) / n) for k in range(1, K + 1)])


def formal_acf(ax, series, n: int, color: str, label: str, lags: int = 48,
               band_label: str = "95% Bartlett band"):
    """Formal ACF of ONE series: BARTLETT band (cone, same color) + stems + markers.

    Takes the SERIES (not a ready-made acf), to compute the correct Bartlett band.
    Returns (acf_incl_lag0, band_per_lag)."""
    series = np.asarray(series, float)
    r = acf(series, nlags=lags, fft=True)
    x = np.arange(1, lags + 1)
    band = 1.96 * bartlett_se(r, n)
    ax.fill_between(x, -band, band, color=color, alpha=0.16, linewidth=0, zorder=0,
                    label=band_label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.6, zorder=1)
    ax.vlines(x, 0, r[1:lags + 1], color=color, linewidth=1.3, alpha=0.6, zorder=2)
    ax.scatter(x, r[1:lags + 1], s=18, color=color, alpha=0.95, linewidth=0, zorder=3, label=label)
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("autocorrelation")
    ax.set_xlim(0.5, lags + 0.5)
    return r, band


def save_figure(fig, folder: Path, name: str, *, pdf: bool = True, png: bool = True) -> None:
    """Writes PDF (300 dpi) and PNG (180 dpi) with the SAME name, bbox tight."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    if pdf:
        fig.savefig(folder / f"{name}.pdf", dpi=300, bbox_inches="tight")
    if png:
        fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
