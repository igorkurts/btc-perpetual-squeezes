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


OUT_DIR = OUTPUTS / "foundations" / "mld"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#1f77b4"
ORANGE = "#ff8c1a"
GRAY = "#6b6b6b"
LIGHT_GRAY = "#b8b8b8"
BLACK = "#222222"


def simulate_series(psi=0.5, seed=11):
    rng = np.random.default_rng(seed)
    time = np.arange(26)

    innovation = np.zeros(len(time))
    innovation[[3, 4, 5, 12, 13, 19, 20]] = 0.55

    state = np.zeros(len(time))
    for t in range(len(time)):
        previous = state[t - 1] if t > 0 else 0.0
        state[t] = psi * previous + innovation[t]

    noise = rng.normal(0.0, 0.18, len(time))
    observed = state + noise
    return time, innovation, state, observed


def make_figure():
    time, innovation, state, observed = simulate_series()

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 11.5,
            "axes.labelsize": 11.5,
            "figure.autolayout": False,
        }
    )

    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.axhline(0, color=BLACK, linewidth=0.9, alpha=0.55, zorder=0)

    ax.vlines(
        time,
        state,
        observed,
        color=LIGHT_GRAY,
        linewidth=1.0,
        alpha=0.45,
        zorder=1,
    )

    nonzero = innovation != 0
    ax.bar(
        time[nonzero],
        innovation[nonzero],
        width=0.42,
        color=ORANGE,
        edgecolor=ORANGE,
        alpha=0.42,
        label="innovation: new shock",
        zorder=2,
    )

    ax.plot(
        time,
        state,
        color=BLUE,
        linewidth=1.8,
        marker="o",
        markersize=4.0,
        alpha=0.42,
        label="state: accumulated shocks",
        zorder=3,
    )

    ax.plot(
        time,
        observed,
        color=BLACK,
        linewidth=3.0,
        marker="o",
        markersize=5.4,
        alpha=0.90,
        label="observed series = state + noise",
        zorder=4,
    )

    ax.set_xlabel("time")
    ax.set_ylabel("value")
    ax.set_xlim(0, time[-1])
    ax.set_ylim(-0.45, 1.45)
    ax.set_xticks(np.arange(0, time[-1] + 1, 2))
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index("observed series = state + noise"),
             labels.index("state: accumulated shocks"),
             labels.index("innovation: new shock")]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper right",
        frameon=True,
        fontsize=10.3,
    )
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8, alpha=0.82)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.15)

    for ext, dpi in (("pdf", 300), ("png", 190)):
        fig.savefig(OUT_DIR / f"wold_state_forecast.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
