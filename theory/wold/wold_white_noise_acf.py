from pathlib import Path
import os
import sys

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import MPL_CACHE, OUTPUTS  # noqa: E402

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(MPL_CACHE),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = OUTPUTS / "foundations" / "memory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#1f77b4"
ORANGE = "#ff8c1a"
GRAY = "#666666"
LIGHT_GRAY = "#b8b8b8"
BLACK = "#222222"


def simulate_decomposition(seed=16, n=180, phi=0.62):
    rng = np.random.default_rng(seed)
    state_innovation = rng.normal(0.0, 0.36, n)
    state = np.zeros(n)
    for t in range(n):
        state[t] = phi * (state[t - 1] if t > 0 else 0.0) + state_innovation[t]

    obs_noise = rng.normal(0.0, 0.32, n)
    observed = state + obs_noise
    return np.arange(n), observed, state, obs_noise


def manual_acf(x, max_lag=24):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = np.dot(x, x)
    vals = [1.0]
    for lag in range(1, max_lag + 1):
        vals.append(np.dot(x[lag:], x[:-lag]) / denom)
    return np.asarray(vals)


def plot_acf(ax, series, color, title, max_lag=24):
    vals = manual_acf(series, max_lag=max_lag)
    lags = np.arange(max_lag + 1)
    band = 1.96 / np.sqrt(len(series))

    ax.axhspan(-band, band, color=color, alpha=0.11, linewidth=0)
    ax.vlines(lags, 0, vals, color=color, linewidth=1.6, alpha=0.75)
    ax.scatter(lags, vals, color=color, s=24, zorder=3)
    ax.axhline(0, color=BLACK, linewidth=0.9, alpha=0.55)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("lag")
    ax.set_ylabel("ACF")
    ax.set_xlim(-0.5, max_lag + 0.5)
    ax.set_ylim(-0.34, 1.05)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8, alpha=0.82)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def style_series(ax):
    ax.axhline(0, color=BLACK, linewidth=0.9, alpha=0.55)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8, alpha=0.82)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_figure():
    time, observed, state, noise = simulate_decomposition()
    window = slice(0, 75)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 11.0,
            "axes.titlesize": 12.8,
            "axes.labelsize": 11.0,
            "figure.titlesize": 16.0,
            "figure.autolayout": False,
        }
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.2, 7.2),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    ax = axes[0, 0]
    ax.vlines(
        time[window],
        state[window],
        observed[window],
        color=LIGHT_GRAY,
        linewidth=0.9,
        alpha=0.50,
    )
    ax.plot(
        time[window],
        observed[window],
        color=BLACK,
        linewidth=2.3,
        marker="o",
        markersize=3.6,
        alpha=0.82,
        label="observed series",
    )
    ax.plot(
        time[window],
        state[window],
        color=BLUE,
        linewidth=2.1,
        marker="o",
        markersize=3.4,
        alpha=0.46,
        label="state",
    )
    ax.set_title(r"Panel A — Decomposition $y_t = \theta_t + v_t$", fontweight="bold")
    ax.set_xlabel("time")
    ax.set_ylabel("value")
    ax.legend(loc="upper right", frameon=True, fontsize=9.7)
    style_series(ax)

    ax = axes[1, 0]
    ax.plot(
        time[window],
        noise[window],
        color=ORANGE,
        linewidth=1.6,
        marker="o",
        markersize=3.5,
        alpha=0.78,
    )
    ax.fill_between(time[window], noise[window], 0, color=ORANGE, alpha=0.10)
    ax.set_title(r"Panel C — Noise $v_t = y_t - \theta_t$", fontweight="bold")
    ax.set_xlabel("time")
    ax.set_ylabel("residual")
    style_series(ax)

    plot_acf(axes[0, 1], observed, BLACK, "Panel B — ACF of the observed series")
    plot_acf(axes[1, 1], noise, ORANGE, "Panel D — ACF of the noise")

    fig.subplots_adjust(left=0.07, right=0.985, top=0.94, bottom=0.10, hspace=0.42, wspace=0.28)

    for ext, dpi in (("pdf", 300), ("png", 190)):
        fig.savefig(OUT_DIR / f"wold_white_noise_acf.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
