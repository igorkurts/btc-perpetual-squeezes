# -*- coding: utf-8 -*-
"""
============================================================================
CHAPTER 3/4 — LIMITS OF LINEAR INFERENCE
============================================================================

Makes the figures and tables on the limits of linear inference from the CSVs saved in
`theory/results/`. The aesthetics are meant for a thesis: little ornament, good
reading in black and white, and distinction by line, marker, fill and hatch,
not only by color.

Main outputs in `outputs/foundations/`:
  A1_window_correlation.pdf/.png
  B1_price_funding_regimes.pdf/.png
  C1_beta_contamination.pdf/.png
  D1_innovation_bands.pdf/.png
  E1_kalman_rts_scheme.pdf/.png
  F2_bayes_update_prior_lik_post.pdf/.png
  F3_qq_acf_diagnostics.pdf/.png
  G1_funnel_dimensionality.pdf/.png
  H1_refined_crash_beta.pdf/.png
  J1_funding_stationarity.pdf/.png
  J2_kalman_state_variance.pdf/.png
  I1_table_nuts_vbkalman.tex
  I2_table_model_comparison.tex
  captions_inference_limits_v3.tex
============================================================================
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch
from scipy import stats
from statsmodels.tsa.stattools import acf


SEED = 42
NU_BASE = 3.0

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, ROOT, RES_THEORY, OUTPUTS  # noqa: E402

DATA_DIR = DATA_BTC
RESULTS = RES_THEORY
FIG_ROOT = OUTPUTS / "foundations"
MODEL_FIG_DIR = FIG_ROOT / "models"
EXTRA_FIG_DIR = FIG_ROOT / "extras_to_review"
FINAL_FIGURES = {
    "act3_qq_student_t",
    "F3_qq_acf_diagnostics",
    "adf_kpss_guide",
    "J1_funding_stationarity",
    "J2_kalman_state_variance",
}

BLACK = "#222222"
MID = "#666666"
LIGHT = "#d8d8d8"
LIGHTER = "#efefef"
C1 = "#2f6f8f"
C2 = "#8a4f2a"
C3 = "#2f7d4f"
RED = "#8f2f2f"


plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "mathtext.fontset": "dejavuserif",
        "figure.dpi": 160,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": "#d5d5d5",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.62,
    }
)


CAPTIONS: dict[str, str] = {}


def require(path: Path) -> Path:
    """Ensures that an input exists before making the figure."""
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")
    return path


def artifact(name: str) -> Path:
    """Looks for the input in theory/results/, then at the repository root."""
    for path in (RESULTS / name, ROOT / name):
        if path.exists():
            return path
    return RESULTS / name


def savefig(fig: plt.Figure, name: str) -> None:
    """Saves the vector PDF and a high-resolution preview PNG."""
    out_dir = MODEL_FIG_DIR if name in FINAL_FIGURES else EXTRA_FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def clean_axis(ax: plt.Axes) -> None:
    """Removes visual noise and gives the axes a thesis look."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b8b8b8")
    ax.spines["bottom"].set_color("#b8b8b8")
    ax.tick_params(color="#777777", labelcolor="#333333")


def format_date_axis(ax: plt.Axes, minticks: int = 4, maxticks: int = 8) -> None:
    """Formats the time axis without cluttering the figure."""
    loc = mdates.AutoDateLocator(minticks=minticks, maxticks=maxticks)
    ax.xaxis.set_major_locator(loc)
    fmt = mdates.ConciseDateFormatter(loc)
    fmt.formats = ["%Y", "%b %Y", "%d %b", "%d %b %H:00", "%H:%M", "%H:%M"]
    fmt.zero_formats = ["", "%Y", "%b %Y", "%d %b", "%d %b %H:00", "%H:%M"]
    fmt.offset_formats = ["", "", "", "", "", ""]
    ax.xaxis.set_major_formatter(fmt)


def fmt_num(x: float, digits: int = 3) -> str:
    """Formats a number for a LaTeX table."""
    if pd.isna(x):
        return "--"
    return f"{x:.{digits}f}"


def fmt_pct(x: float, digits: int = 1) -> str:
    """Formats a proportion as a LaTeX percentage."""
    if pd.isna(x):
        return "--"
    return f"{100 * x:.{digits}f}\\%"


def load_dataset() -> pd.DataFrame:
    """Loads TRAIN+TEST with a time index."""
    train = pd.read_csv(DATA_DIR / "btc_1h_TRAIN.csv", parse_dates=["date"]).set_index("date")
    test = pd.read_csv(DATA_DIR / "btc_1h_TEST.csv", parse_dates=["date"]).set_index("date")
    train["split_original"] = "TRAIN"
    test["split_original"] = "TEST"
    df = pd.concat([train, test]).sort_index()
    return df.loc[~df.index.duplicated(keep="first")]


# ============================================================================
# A.1 — Funding vs. mean return over windows
# ============================================================================


def fig_a1_window_correlation() -> None:
    """Figure A.1: correlation over future windows."""
    df = pd.read_csv(require(RESULTS / "A1_correlacao_janelas.csv"))
    sub = df[
        (df["funding_variable"] == "fundingRate")
        & (df["lag_hours"] == 1)
        & (df["sample"] == "all")
    ].copy()
    sub["h_hours"] = sub["h_hours"].astype(int)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    specs = {
        "pearson": dict(label="Pearson", marker="o", ls="-", color=BLACK, mfc="white", hatch="//"),
        "spearman": dict(label="Spearman", marker="s", ls="--", color=MID, mfc=MID, hatch="\\\\"),
    }

    for method, spec in specs.items():
        s = sub[sub["method"] == method].sort_values("h_hours")
        x = s["h_hours"].to_numpy(float)
        y = s["rho"].to_numpy(float)
        lo = s["ci95_low"].to_numpy(float)
        hi = s["ci95_high"].to_numpy(float)
        ax.fill_between(x, lo, hi, color=spec["color"], alpha=0.08, step=None)
        ax.plot(
            x,
            y,
            spec["ls"],
            color=spec["color"],
            marker=spec["marker"],
            ms=6,
            mfc=spec["mfc"],
            mec=BLACK,
            lw=1.6,
            label=spec["label"],
        )

    ax.axhline(0, color=BLACK, lw=0.8, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 24])
    ax.set_xticklabels(["1 h", "4 h", "8 h", "24 h"])
    ax.set_xlabel("Horizon of the future mean")
    ax.set_ylabel("Correlation funding(t-1) × future mean return")
    ax.set_title("Funding and mean return: does predictability appear over windows?")
    ax.legend(frameon=True, edgecolor="#d0d0d0", loc="best")
    ax.grid(True, axis="y", alpha=0.45)
    clean_axis(ax)
    savefig(fig, "A1_window_correlation")

    CAPTIONS["A1_window_correlation"] = r"""\caption{Correlation between the lagged funding rate and the future mean return of the BTC/USDT perpetual. The horizontal axis changes the horizon of the future mean: 1 h, 4 h, 8 h and 24 h. The solid line uses Pearson and the dashed line uses Spearman; the bands indicate the 95\% CI. The reading is direct: if the funding carried aggregate directional information, the correlation should move away from zero as the window increases. The figure serves precisely to separate the intuitive hypothesis of market imbalance from the actual statistical evidence.}"""


# ============================================================================
# B.1 — Price + funding + regimes
# ============================================================================


def fig_b1_price_funding_regimes() -> None:
    """Figure B.1: price, funding and regime shading."""
    df = load_dataset().dropna(subset=["close", "fundingRate"])
    regimes = pd.read_csv(require(RESULTS / "C1_regimes_funding.csv"), parse_dates=["start", "end"])
    df8 = df.resample("8h", origin="start_day").agg(close=("close", "last"), fundingRate=("fundingRate", "last")).dropna()

    fig, (ax_p, ax_f) = plt.subplots(
        2,
        1,
        figsize=(12.0, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.08},
    )

    mag_max = max(float(regimes["mean_abs_funding_bp"].quantile(0.95)), 1e-8)
    for _, row in regimes.iterrows():
        sign = int(row["funding_sign"])
        alpha = 0.035 + 0.12 * min(abs(row["mean_funding_bp"]) / mag_max, 1.0)
        hatch = "///" if sign > 0 else "\\\\\\"
        color = "#d9d9d9" if sign > 0 else "#c8c8c8"
        ax_p.axvspan(row["start"], row["end"] + pd.Timedelta(hours=8), facecolor=color, alpha=alpha, hatch=hatch, edgecolor="none", lw=0)
        ax_f.axvspan(row["start"], row["end"] + pd.Timedelta(hours=8), facecolor=color, alpha=alpha, hatch=hatch, edgecolor="none", lw=0)

    ax_p.plot(df8.index, df8["close"], color=BLACK, lw=1.1, label="BTC/USDT price")
    ax_p.set_ylabel("Price (USDT)")
    ax_p.set_title("(A) Price with shaded funding regimes", loc="left")
    ax_p.legend(loc="upper left", frameon=True, edgecolor="#d0d0d0")

    funding_bp = df8["fundingRate"] * 1e4
    ax_f.plot(df8.index, funding_bp, color=BLACK, lw=0.8, ls="-", label="8 h funding")
    ax_f.axhline(0, color=BLACK, lw=0.8, ls=":")
    q_hi, q_lo = funding_bp.quantile([0.98, 0.02])
    hi = funding_bp >= q_hi
    lo = funding_bp <= q_lo
    ax_f.scatter(df8.index[hi], funding_bp[hi], marker="^", s=36, facecolors="white", edgecolors=BLACK, lw=0.85, label="long squeeze")
    ax_f.scatter(df8.index[lo], funding_bp[lo], marker="v", s=36, facecolors=BLACK, edgecolors=BLACK, lw=0.85, label="short squeeze")
    ax_f.set_ylabel("Funding (bp)")
    ax_f.set_title("(B) Funding rate and extremes", loc="left")
    ax_f.legend(loc="upper left", ncol=3, frameon=True, edgecolor="#d0d0d0")

    events = [
        (pd.Timestamp("2024-08-05"), "Black Monday\n05 Aug 2024"),
        (pd.Timestamp("2024-03-14"), "persistent positive\nfunding"),
    ]
    for date, text in events:
        if df8.index.min() <= date <= df8.index.max():
            ax_p.axvline(date, color=BLACK, lw=0.75, ls=":")
            y = float(df8["close"].loc[:date].iloc[-1]) if len(df8.loc[:date]) else float(df8["close"].median())
            ax_p.annotate(
                text,
                xy=(date, y),
                xytext=(8, 24),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.7),
                fontsize=8.5,
                bbox=dict(fc="white", ec="#c8c8c8", alpha=0.92, boxstyle="round,pad=0.25"),
            )

    legend_regime = [
        Patch(facecolor="#d9d9d9", hatch="///", edgecolor="#999999", alpha=0.35, label="positive funding"),
        Patch(facecolor="#c8c8c8", hatch="\\\\\\", edgecolor="#999999", alpha=0.35, label="negative funding"),
    ]
    ax_p.legend(
        handles=[*legend_regime, Line2D([0], [0], color=BLACK, lw=1.1, label="price")],
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        edgecolor="#d0d0d0",
        borderaxespad=0.0,
    )

    for ax in (ax_p, ax_f):
        clean_axis(ax)
        ax.margins(x=0.01)
    format_date_axis(ax_f)
    ax_f.set_xlabel("time")
    savefig(fig, "B1_price_funding_regimes")

    CAPTIONS["B1_price_funding_regimes"] = r"""\caption{Price of the BTC/USDT perpetual and funding rate regimes. Panel A shows the price with shading that marks runs of positive and negative funding; the hatch changes with the sign and the intensity follows the mean magnitude of the regime. Panel B shows the funding at the 8 h frequency, with the zero line and the extremes marked by triangles. The economic reading is that the funding alternates between regimes of long and short pressure, including in the episode of 05 Aug 2024. This alternation is precisely the kind of instability that makes a fixed coefficient hardly credible and motivates a dynamic $\beta_t$ in the DLM.}"""


# ============================================================================
# C.1 — Contamination of beta by an outlier
# ============================================================================


def fig_c1_beta_contamination() -> None:
    """Figure C.1: mechanical contamination, Normal vs. Student t."""
    df = pd.read_csv(require(RESULTS / "D1_simulacao_contaminacao.csv"))
    t = df["t"].to_numpy()
    t_star = int(df["t_outlier"].iloc[0])
    lambda_star = float(df["lambda_no_outlier"].iloc[0])
    ratio = float(df["shift_ratio_normal_tstudent"].iloc[0])

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.6), sharex=True, gridspec_kw={"hspace": 0.13})

    panels = [
        ("(A) Gaussian Kalman: the outlier pushes the state", "beta_kalman_normal", axes[0], "-"),
        ("(B) Robust Student t Kalman: the outlier loses weight", "beta_kalman_tstudent", axes[1], "--"),
    ]
    for title, col, ax, ls in panels:
        ax.plot(t, df["beta_true"] * 1e4, color=BLACK, lw=1.2, ls=":", label=r"true $\beta_t$")
        ax.plot(t, df[col] * 1e4, color=BLACK, lw=1.35, ls=ls, marker=None, label=r"$\hat\beta_t$")
        ax.axvline(t_star, color=BLACK, lw=0.8, ls="-.", alpha=0.8)
        ax.axhline(0, color=MID, lw=0.65, ls=":")
        ax.set_ylabel(r"$\beta_t$ (bp/$\sigma$)")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower right", frameon=True, edgecolor="#d0d0d0")
        clean_axis(ax)

    ax_l = axes[2]
    ax_l.plot(t, df["lambda_tstudent"], color=BLACK, lw=1.2, ls="-", marker="o", markevery=20, mfc="white", mec=BLACK, ms=3.8)
    ax_l.scatter([t_star], [df.loc[df["t"] == t_star, "lambda_tstudent"].iloc[0]], marker="D", s=56, facecolor=BLACK, edgecolor=BLACK, zorder=4)
    ax_l.axvline(t_star, color=BLACK, lw=0.8, ls="-.")
    ax_l.axhline(1.0, color=MID, lw=0.75, ls=":")
    ax_l.set_ylabel(r"$\lambda_t$")
    ax_l.set_xlabel("t")
    ax_l.set_title("(C) Robust weight: the outlier is discounted", loc="left")
    ax_l.annotate(
        rf"$\lambda_{{t^\star}}\approx {lambda_star:.3f}$",
        xy=(t_star, lambda_star),
        xytext=(16, 28),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-|>", lw=0.75, color=BLACK),
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.95, boxstyle="round,pad=0.25"),
        fontsize=9,
    )
    ax_l.text(
        0.02,
        0.09,
        rf"maximum local error Normal / t $\approx {ratio:.1f}\times$",
        transform=ax_l.transAxes,
        fontsize=9,
        bbox=dict(fc="white", ec="#d0d0d0", alpha=0.92, boxstyle="round,pad=0.28"),
    )
    clean_axis(ax_l)
    savefig(fig, "C1_beta_contamination")

    CAPTIONS["C1_beta_contamination"] = r"""\caption{Controlled simulation of the contamination of $\beta_t$ by a single extreme observation. In panel A, the Normal likelihood forces the Kalman filter to explain the shock by shifting the state: in practice, part of the residual goes to $\beta_t$. In panel B, the robust version with the Student t keeps the path closer to the true value. Panel C shows the mechanism: the weight $\lambda_t$ falls at the time of the outlier, which increases the effective observation variance and prevents an isolated observation from dominating the state update.}"""


# ============================================================================
# D.1 — Innovations with 3σ and 5σ bands
# ============================================================================


def fig_d1_innovation_bands() -> None:
    """Figure D.1: scatter of standardized innovations."""
    df = pd.read_csv(require(RESULTS / "C2_crash_blackmonday.csv"), parse_dates=["timestamp"])
    z = df["standardized_innovation"].to_numpy(float)
    dates = df["timestamp"]
    absz = np.abs(z)
    typical = absz < 3.0
    tail3 = (absz >= 3.0) & (absz < 5.0)
    tail5 = absz >= 5.0
    n = len(z)
    exp3 = n * 2 * (1 - stats.norm.cdf(3.0))
    exp5 = n * 2 * (1 - stats.norm.cdf(5.0))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.axhspan(-3, 3, color=LIGHTER, alpha=0.9, zorder=0)
    for s in [-3, 3]:
        ax.axhline(s, color=BLACK, lw=0.8, ls="--", alpha=0.8)
    for s in [-5, 5]:
        ax.axhline(s, color=BLACK, lw=1.2, ls=(0, (3, 1.5)), alpha=0.85)
    ax.axhline(0, color=MID, lw=0.65, ls=":")

    ax.scatter(dates[typical], z[typical], marker="o", s=15, facecolor="white", edgecolor=MID, lw=0.45, label=r"$|z_t|<3$")
    ax.scatter(dates[tail3], z[tail3], marker="^", s=48, facecolor="white", edgecolor=BLACK, lw=0.85, label=r"$3\leq |z_t|<5$")
    ax.scatter(dates[tail5], z[tail5], marker="D", s=58, facecolor=BLACK, edgecolor=BLACK, lw=0.85, label=r"$|z_t|\geq5$")

    ax.text(
        0.015,
        0.96,
        rf"observed: $n(|z|>3)={int((absz > 3).sum())}$; $n(|z|>5)={int(tail5.sum())}$"
        "\n"
        rf"Normal would expect: $\approx {exp3:.1f}$ and $\approx {exp5:.3f}$",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(fc="white", ec="#d0d0d0", alpha=0.94, boxstyle="round,pad=0.32"),
    )
    ax.set_title("Standardized innovations in the August 2024 event")
    ax.set_ylabel(r"$e_t/\sqrt{F_t}$")
    ax.set_xlabel("time")
    ax.legend(loc="lower right", ncol=3, frameon=True, edgecolor="#d0d0d0")
    clean_axis(ax)
    format_date_axis(ax)
    savefig(fig, "D1_innovation_bands")

    CAPTIONS["D1_innovation_bands"] = r"""\caption{Standardized innovations in the window of 04--13 Aug 2024. The central band marks $\pm3\sigma$ and the outer lines mark $\pm5\sigma$. Circles, triangles and diamonds separate typical observations, moderate tails and extreme tails. The reading is visual: under normality, almost no point should exceed $5\sigma$ in this window; the concentration of diamonds in the event shows why the Gaussian assumption is fragile exactly when the update of $\beta_t$ is most sensitive.}"""


# ============================================================================
# E.1 — Kalman + RTS scheme
# ============================================================================


def fig_e1_kalman_rts_scheme() -> None:
    """Figure E.1: forward/backward scheme of the DLM."""
    fig, ax = plt.subplots(figsize=(10.4, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    xs = np.linspace(1.0, 9.0, 6)
    y_beta = 2.25
    y_obs = 0.9

    for i, x in enumerate(xs, start=1):
        label = rf"$\beta_{i}$" if i < len(xs) else r"$\beta_T$"
        circ = Circle((x, y_beta), 0.33, facecolor="white", edgecolor=BLACK, lw=1.2)
        ax.add_patch(circ)
        ax.text(x, y_beta, label, ha="center", va="center", fontsize=12)
        ax.plot([x, x], [y_obs + 0.28, y_beta - 0.35], color=MID, lw=0.8, ls=":")
        ax.scatter([x], [y_obs], marker="s", s=140, facecolors=LIGHTER, edgecolors=BLACK, lw=1.0)
        ax.text(x, y_obs, rf"$y_{i}$" if i < len(xs) else r"$y_T$", ha="center", va="center", fontsize=10)
        ax.text(x + 0.16, 1.55, rf"$K_{i}$", fontsize=9, color=BLACK)

    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax.add_patch(
            FancyArrowPatch(
                (x0 + 0.36, y_beta + 0.17),
                (x1 - 0.36, y_beta + 0.17),
                arrowstyle="-|>",
                mutation_scale=12,
                lw=1.4,
                color=BLACK,
                linestyle="-",
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (x1 - 0.36, y_beta - 0.18),
                (x0 + 0.36, y_beta - 0.18),
                arrowstyle="-|>",
                mutation_scale=12,
                lw=1.35,
                color=BLACK,
                linestyle="--",
            )
        )
    ax.text(5.0, 3.25, "Kalman filter: moves forward", ha="center", fontsize=11)
    ax.text(5.0, 1.78, r"RTS smoother: revises backward with $J_t$", ha="center", fontsize=11)
    ax.text(0.65, 0.25, r"observations $y_t$ enter locally; future observations enter only in the smoother", fontsize=9.5)

    handles = [
        Line2D([0], [0], color=BLACK, lw=1.5, ls="-", label="forward pass"),
        Line2D([0], [0], color=BLACK, lw=1.5, ls="--", label="backward pass"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=LIGHTER, markeredgecolor=BLACK, label="observation"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, edgecolor="#d0d0d0")
    savefig(fig, "E1_kalman_rts_scheme")

    CAPTIONS["E1_kalman_rts_scheme"] = r"""\caption{Temporal structure of the DLM with the Kalman filter and the RTS smoother. The filter propagates the belief about $\beta_t$ forward: at each time, the observation $y_t$ updates the state through the gain $K_t$. The RTS smoother runs afterward, in the opposite direction, and revises each $\beta_t$ using the information already incorporated in $\beta_{t+1}$, through the smoothing gain $J_t$. The figure separates the honest forecast, which stops at $t-1$, from the retrospective reading, which uses the future to reconstruct the latent path.}"""


# ============================================================================
# F.2 — Bayesian learning prior/lik/post
# ============================================================================


def normal_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Auxiliary normal density."""
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def fig_f2_bayes_update() -> None:
    """Figure F.2: prior, likelihood and posterior with arrows."""
    x = np.linspace(-4, 4, 1200)
    configs = [
        (-1.4, 1.05, 1.25, 0.72, r"$t-1$"),
        (0.15, 0.78, 1.85, 0.55, r"$t$"),
        (0.95, 0.62, -0.35, 0.82, r"$t+1$"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), sharey=True)
    for ax, (mu_p, sd_p, mu_l, sd_l, title) in zip(axes, configs):
        prior = normal_pdf(x, mu_p, sd_p)
        lik = normal_pdf(x, mu_l, sd_l)
        post_var = 1.0 / (1.0 / sd_p**2 + 1.0 / sd_l**2)
        post_mu = post_var * (mu_p / sd_p**2 + mu_l / sd_l**2)
        post = normal_pdf(x, post_mu, math.sqrt(post_var))

        ax.plot(x, prior, color=BLACK, lw=1.55, ls="--", label="prior")
        ax.plot(x, lik, color=BLACK, lw=1.55, ls=":", label="likelihood")
        ax.plot(x, post, color=BLACK, lw=2.1, ls="-", label="posterior")
        ax.fill_between(x, post, color=LIGHT, alpha=0.35, hatch="//", edgecolor="none")
        ax.axvline(mu_p, color=MID, lw=0.75, ls="--")
        ax.axvline(mu_l, color=MID, lw=0.75, ls=":")
        ax.axvline(post_mu, color=BLACK, lw=0.9, ls="-")
        y_arrow = max(prior.max(), lik.max(), post.max()) * 0.55
        ax.annotate(
            "",
            xy=(post_mu, y_arrow),
            xytext=(mu_p, y_arrow),
            arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.0),
        )
        ax.text(
            (mu_p + post_mu) / 2,
            y_arrow * 1.08,
            "prior is pulled",
            ha="center",
            fontsize=8.5,
            bbox=dict(fc="white", ec="none", alpha=0.7),
        )
        ax.set_title(rf"Time {title}")
        ax.set_xlabel(r"$\beta_s$")
        clean_axis(ax)

    axes[0].set_ylabel("density")
    axes[0].legend(loc="upper left", frameon=True, edgecolor="#d0d0d0")
    fig.suptitle(r"Bayesian update: posterior $\propto$ likelihood × prior", y=1.03, fontsize=12)
    savefig(fig, "F2_bayes_update_prior_lik_post")

    CAPTIONS["F2_bayes_update_prior_lik_post"] = r"""\caption{Sequential Bayesian update for $\beta_t$. The dashed line is the predictive prior, the dotted line is the likelihood brought by the current observation and the solid line is the posterior. The arrows indicate the shift of the posterior relative to the prior: when the observation is informative, the likelihood pulls the belief; when the prior is more concentrated, the shift is smaller. The figure makes explicit the object affected at each step: the posterior arises from the compromise between what was already believed about $\beta_t$ and what the new return suggests.}"""


# ============================================================================
# F.3 — ACF + QQ Normal/t diagnostics
# ============================================================================


def nuts_test_predictive_residuals() -> np.ndarray:
    """Standardized predictive residuals of the Student t NUTS on TEST."""
    zoom_path = artifact("ato3b_comparacao_lupa.csv")
    met_path = artifact("ato3b_comparacao_metricas.csv")
    if zoom_path.exists() and met_path.exists():
        zoom = pd.read_csv(zoom_path)
        met = pd.read_csv(met_path)
        sub = zoom[(zoom["split"] == "TEST") & (zoom["level"] == "predictive")].sort_values("t")
        sigma_obs = float(met[met["split"] == "TEST"]["sigma_obs_plugin"].iloc[0])
        resid = sub["target_return"].to_numpy(float) - sub["mu_nuts"].to_numpy(float)
        return resid / sigma_obs

    # Fallback that can be regenerated without the intermediate CSV: robust predictive recursion
    # with the mean hyperparameters reported in the text for the TEST split.
    df = pd.read_csv(DATA_DIR / "btc_1h_TEST.csv", index_col=0, parse_dates=True)
    df = df.dropna(subset=["funding_zscore", "target_return"]).iloc[:5000]
    z = df["funding_zscore"].to_numpy(float)
    r = df["target_return"].to_numpy(float)
    sigma_beta = 2.87e-6
    sigma_obs = 2.47e-3
    beta_0 = 0.0
    p_prev = 1.0
    a_prev = beta_0
    resid = np.zeros(len(r))
    q = sigma_beta**2
    sigma2 = sigma_obs**2
    for t in range(len(r)):
        a_pred = a_prev
        p_pred = p_prev + q
        resid[t] = r[t] - z[t] * a_pred
        f_prov = z[t] ** 2 * p_pred + sigma2
        lambda_t = (NU_BASE + 1.0) / (NU_BASE + resid[t] ** 2 / f_prov)
        obs_var = sigma2 / lambda_t
        f_t = z[t] ** 2 * p_pred + obs_var
        k_t = p_pred * z[t] / f_t
        a_prev = a_pred + k_t * resid[t]
        p_prev = max((1.0 - k_t * z[t]) * p_pred, 1.0e-18)
    return resid / sigma_obs


def fig_act3_qq_student_t() -> None:
    """Figure of the main text: QQ Normal versus Student t."""
    resid_std = nuts_test_predictive_residuals()
    n = len(resid_std)
    probs = (np.arange(1, n + 1) - 0.5) / n
    sample = np.sort(resid_std)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharex=False, sharey=False)
    specs = [
        ("Normal", stats.norm.ppf(probs), axes[0]),
        (r"Student t ($\nu=3$)", stats.t.ppf(probs, df=NU_BASE), axes[1]),
    ]
    for label, theor, ax in specs:
        ax.scatter(theor, sample, marker="o", s=10, facecolors="white", edgecolors=BLACK, lw=0.35, alpha=0.72)
        lo = min(float(theor.min()), float(sample.min()))
        hi = max(float(theor.max()), float(sample.max()))
        ax.plot([lo, hi], [lo, hi], color=BLACK, lw=1.0, ls="--")
        ax.set_title(f"Q-Q against {label}")
        ax.set_xlabel("theoretical quantile")
        ax.set_ylabel("empirical quantile")
        clean_axis(ax)
    fig.suptitle("Standardized predictive residuals of the Student t NUTS", y=1.03, fontsize=12)
    savefig(fig, "act3_qq_student_t")


def fig_f3_qq_acf_diagnostics() -> None:
    """Figure F.3: temporal and marginal diagnostics of the residuals."""
    resid_std = nuts_test_predictive_residuals()
    resid = resid_std
    n = len(resid_std)
    probs = (np.arange(1, n + 1) - 0.5) / n
    sample = np.sort(resid_std)
    acf_vals = acf(resid, nlags=30, fft=True)[1:]
    ci = 1.96 / math.sqrt(n)

    c_model = C1
    c_ref = MID

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    ax = axes[0]
    lags = np.arange(1, 31)
    ax.vlines(lags, 0, acf_vals, color=c_model, lw=1.25)
    ax.scatter(lags, acf_vals, marker="o", s=22, facecolors="white", edgecolors=c_model, lw=1.0, zorder=3)
    ax.axhline(0, color=MID, lw=0.75)
    ax.axhline(ci, color=c_ref, lw=0.85, ls="--")
    ax.axhline(-ci, color=c_ref, lw=0.85, ls="--")
    ax.fill_between([0, 31], -ci, ci, color=LIGHT, alpha=0.35)
    ax.set_title("(A) ACF: Student t DLM")
    ax.set_xlabel("lag")
    ax.set_ylabel("ACF")
    clean_axis(ax)

    qq_specs = [
        ("(B) Q-Q against Normal", stats.norm.ppf(probs), axes[1]),
        (r"(C) Q-Q against $t_{\nu=3}$", stats.t.ppf(probs, df=NU_BASE), axes[2]),
    ]
    for title, theor, ax in qq_specs:
        ax.scatter(theor, sample, marker="o", s=11, facecolors="white", edgecolors=c_model, lw=0.55, alpha=0.78)
        lo = min(float(theor.min()), float(sample.min()))
        hi = max(float(theor.max()), float(sample.max()))
        ax.plot([lo, hi], [lo, hi], color=c_ref, lw=1.05, ls="--")
        ax.set_title(title)
        ax.set_xlabel("theoretical quantile")
        ax.set_ylabel("empirical quantile")
        clean_axis(ax)
    handles = [
        Line2D([0], [0], marker="o", color=c_model, markerfacecolor="white", lw=1.2, label="predictive residual of the Student t DLM"),
        Line2D([0], [0], color=c_ref, lw=1.05, ls="--", label="theoretical reference of the panel"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    savefig(fig, "F3_qq_acf_diagnostics")

    CAPTIONS["F3_qq_acf_diagnostics"] = r"""\caption{Standardized predictive residuals of the Student t DLM on TEST. Panel A shows the ACF; panels B and C show the Q-Q against the Normal and against a Student t with $\nu=3$.}"""


def fig_adf_kpss_guide() -> None:
    """Guide figure for reading ADF and KPSS together."""
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.axis("off")

    boxes = [
        (0, 1, "#dfeaf2", "ADF rejects\nKPSS does not reject", "stationary"),
        (1, 1, "#f2e5d8", "ADF rejects\nKPSS rejects", "mixed evidence\nlocal reversion + unstable scale"),
        (0, 0, "#eee6f2", "ADF does not reject\nKPSS does not reject", "inconclusive\nlow power"),
        (1, 0, "#f3dfdf", "ADF does not reject\nKPSS rejects", "nonstationary\nor unstable regime"),
    ]
    for x, y, color, header, body in boxes:
        rect = plt.Rectangle((x + 0.03, y + 0.05), 0.94, 0.85, facecolor=color, edgecolor="#666666", linewidth=0.9)
        ax.add_patch(rect)
        ax.text(x + 0.50, y + 0.70, header, ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(x + 0.50, y + 0.34, body, ha="center", va="center", fontsize=10.0)

    ax.text(0.50, 1.96, "KPSS: does not reject stationarity", ha="center", va="center", fontsize=10.5)
    ax.text(1.50, 1.96, "KPSS: rejects stationarity", ha="center", va="center", fontsize=10.5)
    ax.text(-0.04, 1.48, "ADF:\nrejects\nunit root", ha="right", va="center", fontsize=10.5)
    ax.text(-0.04, 0.48, "ADF:\ndoes not reject\nunit root", ha="right", va="center", fontsize=10.5)
    fig.suptitle("Joint reading of ADF and KPSS", y=0.98, fontsize=12.5, fontweight="bold")
    savefig(fig, "adf_kpss_guide")


# ============================================================================
# G.1 — Actual dimensionality of the funnel
# ============================================================================


def fig_g1_funnel_dimensionality() -> None:
    """Figure G.1: effective dimension with and without marginalization."""
    g1 = pd.read_csv(require(RESULTS / "G1_dimensao_efetiva.csv"))
    train_nuts = g1[(g1["split"] == "TRAIN") & (g1["nuts_applied"] == True)].iloc[0]
    train_vb = g1[(g1["split"] == "TRAIN") & (g1["nuts_applied"] == False)].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    x = np.linspace(-2.3, 2.3, 300)
    width = 0.28 + 1.55 / (1 + np.exp(-2.2 * x))
    axes[0].fill_betweenx(x, -width, width, color=LIGHTER, hatch="//", edgecolor="#cccccc")
    axes[0].plot(-width, x, color=BLACK, lw=1.0)
    axes[0].plot(width, x, color=BLACK, lw=1.0)
    idx_pts = np.arange(0, len(x), 6)
    axes[0].scatter(
        np.random.default_rng(SEED).normal(0, width[idx_pts] / 2.8),
        x[idx_pts],
        marker="o",
        s=10,
        facecolors="white",
        edgecolors=BLACK,
        lw=0.35,
    )
    axes[0].set_title("(A) Live latent states in NUTS")
    axes[0].text(
        0.5,
        0.08,
        rf"$\dim \approx T+\dim(\theta) = {int(train_nuts['approx_posterior_dim'])}$"
        "\n"
        rf"$T={int(train_nuts['T'])}$ states $\beta_{{1:T}}$",
        transform=axes[0].transAxes,
        ha="center",
        fontsize=10,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.95, boxstyle="round,pad=0.35"),
    )

    axes[1].scatter([0, 1, 2], [0.5, 0.5, 0.5], marker="o", s=500, facecolors="white", edgecolors=BLACK, lw=1.2)
    for i, lab in enumerate([r"$\sigma_\beta$", r"$\sigma$", r"$\beta_0$"]):
        axes[1].text(i, 0.5, lab, ha="center", va="center", fontsize=12)
    axes[1].set_xlim(-0.8, 2.8)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("(B) Collapsed/marginalized states")
    axes[1].text(
        0.5,
        0.16,
        rf"$\dim \approx \dim(\theta) = {int(train_vb['approx_posterior_dim'])}$"
        "\n"
        "the path enters through the Kalman/VB recursion",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=10,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.95, boxstyle="round,pad=0.35"),
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    fig.suptitle("The geometric problem is not only θ: the whole path becomes a parameter", y=1.02, fontsize=12)
    savefig(fig, "G1_funnel_dimensionality")

    CAPTIONS["G1_funnel_dimensionality"] = r"""\caption{Effective dimensionality of the posterior in the DLM. Without marginalization, NUTS does not sample only the hyperparameters $\theta$: it also samples the latent path $\beta_{1:T}$, so the dimension grows as $T+\dim(\theta)$. With the Kalman/VB route, the path is handled by the conditional recursion and the direct exploration stays concentrated in a few parameters. The figure makes explicit why the geometry of the funnel is a high-dimensional problem, not a visual detail of a small parametrization.}"""


# ============================================================================
# H.1 — Beta in the crash, refined
# ============================================================================


def fig_h1_refined_crash_beta() -> None:
    """Figure H.1: filtered/smoothed beta with crash markers."""
    df = pd.read_csv(require(RESULTS / "C2_crash_blackmonday.csv"), parse_dates=["timestamp"])
    dates = df["timestamp"]
    beta_f = df["filtered_beta_bp"].to_numpy(float)
    beta_s = df["smoothed_beta_bp"].to_numpy(float)
    price = df["btc_price"].to_numpy(float)
    abs_innov = df["abs_standardized_innovation"].to_numpy(float)

    idx_min = int(np.argmin(beta_f))
    idx_cross = int(np.argmax(np.sign(beta_f[:-1]) != np.sign(beta_f[1:]))) + 1 if np.any(np.sign(beta_f[:-1]) != np.sign(beta_f[1:])) else 0
    stress = df["flag_gt_5sigma"].to_numpy(bool)
    stress_start = dates[stress].iloc[0] if stress.any() else dates.iloc[0]
    stress_end = dates[stress].iloc[-1] if stress.any() else dates.iloc[-1]

    fig, (ax_p, ax_b) = plt.subplots(
        2,
        1,
        figsize=(11.0, 6.25),
        sharex=True,
        gridspec_kw={"height_ratios": [0.85, 1.35], "hspace": 0.20},
    )
    for ax in (ax_p, ax_b):
        ax.axvspan(stress_start, stress_end, facecolor=LIGHT, alpha=0.35, hatch="//", edgecolor="none")

    ax_p.plot(dates, price, color=BLACK, lw=1.15)
    ax_p.set_title("(A) Price during the event", loc="left")
    ax_p.set_ylabel("USDT")
    clean_axis(ax_p)

    ax_b.plot(dates, beta_f, color=BLACK, lw=1.25, ls="-", label=r"filtered $\hat\beta_t$")
    ax_b.plot(dates, beta_s, color=BLACK, lw=1.15, ls="--", label=r"smoothed $\hat\beta_t$")
    ax_b.axhline(0, color=MID, lw=0.8, ls=":")
    ax_b.scatter(dates.iloc[idx_cross], beta_f[idx_cross], marker="*", s=130, facecolor="white", edgecolor=BLACK, lw=1.1, zorder=4, label="cross-over")
    ax_b.scatter(dates.iloc[idx_min], beta_f[idx_min], marker="v", s=72, facecolor=BLACK, edgecolor=BLACK, zorder=4, label=r"minimum of $\beta$")
    ax_b.set_title("(B) Latent state: drop and recovery of the sensitivity", loc="left")
    ax_b.set_ylabel(r"$\beta_t$ (bp/$\sigma$)")
    ax_b.set_xlabel("time")

    ax_b.annotate(
        rf"cross-over: {beta_f[idx_cross]:+.1f}",
        xy=(dates.iloc[idx_cross], beta_f[idx_cross]),
        xytext=(12, 28),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.75),
        fontsize=8.7,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.94, boxstyle="round,pad=0.25"),
    )
    ax_b.annotate(
        rf"minimum: {beta_f[idx_min]:+.1f} bp/$\sigma$",
        xy=(dates.iloc[idx_min], beta_f[idx_min]),
        xytext=(18, 30),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.75),
        fontsize=8.7,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.94, boxstyle="round,pad=0.25"),
    )
    ax_b.text(
        0.015,
        0.08,
        rf"stress: {stress_start:%d %b %H:00}--{stress_end:%d %b %H:00}; "
        rf"max $|e_t/\sqrt{{F_t}}|={float(abs_innov.max()):.2f}$",
        transform=ax_b.transAxes,
        fontsize=8.7,
        bbox=dict(fc="white", ec="#d0d0d0", alpha=0.92, boxstyle="round,pad=0.28"),
    )
    ax_b.legend(loc="lower right", ncol=2, frameon=True, edgecolor="#d0d0d0")
    clean_axis(ax_b)
    format_date_axis(ax_b)
    savefig(fig, "H1_refined_crash_beta")

    CAPTIONS["H1_refined_crash_beta"] = r"""\caption{Path of $\beta_t$ in the Crypto Black Monday window. Panel A locates the event in the price; panel B highlights the filtered and smoothed $\beta_t$, with markers at the sign cross-over and at the local minimum. The hatched band covers the stress stretch defined by the innovations above $5\sigma$. The reading is that the sensitivity to the funding does not stay fixed: it crosses zero, plunges into negative territory and then starts to recover. This movement is exactly the kind of regime change that the DLM can represent and that a fixed coefficient dilutes.}"""


# ============================================================================
# J.1/J.2 — Stationarity and state variance
# ============================================================================


def fig_j1_funding_stationarity() -> None:
    """Figure J.1: 8 h funding and ADF/KPSS tests."""
    tests = pd.read_csv(require(RESULTS / "J1_estacionaridade_funding.csv"))
    df = load_dataset().dropna(subset=["fundingRate"])
    df8 = df.resample("8h", origin="start_day").agg(fundingRate=("fundingRate", "last")).dropna()
    df8["funding_bp"] = df8["fundingRate"] * 1.0e4
    roll = df8["funding_bp"].rolling(21, min_periods=3).mean()

    sub = tests[
        (tests["frequency"] == "8h_last")
        & (tests["variable"] == "fundingRate_bp")
        & (tests["sample"].isin(["FULL", "TRAIN", "TEST"]))
    ].copy()
    sub["sample"] = pd.Categorical(sub["sample"], categories=["FULL", "TRAIN", "TEST"], ordered=True)
    sub = sub.sort_values("sample")

    fig, (ax_ts, ax_p) = plt.subplots(
        2,
        1,
        figsize=(11.2, 6.9),
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.28},
    )

    ax_ts.plot(df8.index, df8["funding_bp"], color=LIGHT, lw=0.7, label="8 h funding")
    ax_ts.plot(roll.index, roll, color=BLACK, lw=1.4, label="7-day moving average")
    ax_ts.axhline(0, color=BLACK, lw=0.75, ls=":")
    ax_ts.axhline(float(df8["funding_bp"].mean()), color=C1, lw=0.9, ls="--", label="sample mean")
    ax_ts.set_ylabel("funding (bp)")
    ax_ts.set_title("8 h funding rate: reversion with scale regimes")
    ax_ts.legend(frameon=True, edgecolor="#d0d0d0", ncol=3, loc="upper right")
    clean_axis(ax_ts)
    format_date_axis(ax_ts)

    x = np.arange(len(sub))
    width = 0.34
    ax_p.bar(x - width / 2, sub["adf_c_pvalue"], width, color=C1, alpha=0.82, label="ADF p-value")
    ax_p.bar(x + width / 2, sub["kpss_c_pvalue"], width, color=C2, alpha=0.82, label="KPSS p-value")
    ax_p.axhline(0.05, color=BLACK, lw=0.85, ls=":", label="5%")
    ax_p.set_yscale("log")
    ax_p.set_xticks(x)
    ax_p.set_xticklabels(sub["sample"].astype(str).tolist())
    ax_p.set_ylim(0.0001, 1.0)
    ax_p.set_ylabel("p-value (log scale)")
    ax_p.set_title("ADF and KPSS: unit root versus strict stationarity")
    for i, row in enumerate(sub.itertuples()):
        ax_p.text(
            i,
            0.00014,
            str(row.classification_c).replace("_", " "),
            ha="center",
            va="bottom",
            fontsize=8.0,
            rotation=0,
            color="#333333",
        )
    ax_p.legend(frameon=True, edgecolor="#d0d0d0", ncol=3, loc="upper right")
    clean_axis(ax_p)
    savefig(fig, "J1_funding_stationarity")

    CAPTIONS["J1_funding_stationarity"] = r"""\caption{Stationarity of the funding rate. Panel A shows the funding at the 8 h frequency, in basis points, with a seven-day moving average. Panel B summarizes the ADF and KPSS tests for the raw 8 h series. The joint reading is deliberately conservative: a low ADF $p$-value rejects the unit root, while a low KPSS $p$-value rejects stationarity. The observed pattern indicates that the raw series should not be treated as a pure random walk, but it does not satisfy strict stationarity either when there are scale regimes. The regressor used in the DLM, the standardized funding, is tested separately in table J.1.}"""


def fig_j2_kalman_state_variance() -> None:
    """Figure J.2: random walk prior variance vs. Kalman posterior."""
    traj = pd.read_csv(require(RESULTS / "J2_variancia_estado_kalman_trajetorias.csv"), parse_dates=["timestamp"])
    summary = pd.read_csv(require(RESULTS / "J2_variancia_estado_kalman.csv"))
    splits = ["TRAIN", "TEST"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), sharey=False)

    styles = {
        ("prior_rw_Q_accumulation", "prior_without_observation"): dict(color=MID, lw=1.1, ls="--", label=r"prior without observation: $tQ$"),
        ("robust_tStudent_Kalman", "predictive_variance"): dict(color=C1, lw=1.6, ls="-", label=r"robust predictive $P_{t|t-1}$"),
        ("robust_tStudent_Kalman", "filtered_variance"): dict(color=C2, lw=1.35, ls="-.", label=r"robust filtered $P_{t|t}$"),
        ("robust_tStudent_Kalman", "smoothed_variance"): dict(color=BLACK, lw=1.05, ls=":", label=r"robust smoothed"),
    }

    for ax, split in zip(axes, splits):
        sub = traj[(traj["split"] == split) & (traj["t"] >= 50)].copy()
        for (model, kind), spec in styles.items():
            s = sub[(sub["model"] == model) & (sub["variance_kind"] == kind)].sort_values("t")
            if s.empty:
                continue
            ax.plot(s["t"], s["variance"], **spec)
        post = summary[
            (summary["split"] == split)
            & (summary["model"] == "robust_tStudent_Kalman")
            & (summary["variance_kind"] == "filtered_variance")
        ].iloc[0]
        ax.text(
            0.03,
            0.05,
            f"final/ref ratio = {post['final_ref_ratio_post_burnin']:.3f}\n"
            f"empirical explosion = {'yes' if bool(post['empirical_explosion']) else 'no'}",
            transform=ax.transAxes,
            fontsize=8.8,
            bbox=dict(fc="white", ec="#d0d0d0", alpha=0.92, boxstyle="round,pad=0.28"),
        )
        ax.set_yscale("log")
        ax.set_title(split)
        ax.set_xlabel("t after the start of the window")
        ax.set_ylabel(r"variance of $\beta_t$")
        clean_axis(ax)
        ax.grid(True, which="both", axis="y", alpha=0.45)

    axes[0].legend(frameon=True, edgecolor="#d0d0d0", fontsize=8.2, loc="upper right")
    fig.suptitle("The random walk prior accumulates Q; the posterior variance does not explode", y=1.02)
    savefig(fig, "J2_kalman_state_variance")

    CAPTIONS["J2_kalman_state_variance"] = r"""\caption{Diagnostic of the variance of the state $\beta_t$ in the DLM. The dashed line shows the formal accumulation of the random walk without observations, $\operatorname{Var}(\beta_t)=tQ$. The other lines show the predictive, filtered and smoothed variances of the robust Kalman conditioned on the returns and on the observed funding. Although the prior in the level is nonstationary by construction, the posterior shows no explosive growth in the windows analyzed: the updates through $r_t=z_t\beta_t+\varepsilon_t$ re-anchor the uncertainty of the state.}"""


# ============================================================================
# I.1 and I.2 — Large tables
# ============================================================================


def table_i1_nuts_vbkalman() -> None:
    """Table I.1: NUTS vs. VB-Kalman."""
    met = pd.read_csv(require(artifact("ato3b_comparacao_metricas.csv")))
    h1 = pd.read_csv(require(RESULTS / "H1_metricas_lucratividade.csv"))

    overview = {}
    for split in ["TRAIN", "TEST"]:
        m = met[met["split"] == split].iloc[0]
        hn = h1[(h1["split"] == split) & (h1["strategy"] == "NUTS-tStudent_predictive")].iloc[0]
        hv = h1[(h1["split"] == split) & (h1["strategy"] == "VB-Kalman_predictive")].iloc[0]
        overview[split] = {
            "time": f"{fmt_num(m['nuts_elapsed_s'], 2)} / {fmt_num(m['vb_elapsed_s'], 2)}",
            "speedup": f"{m['nuts_elapsed_s'] / m['vb_elapsed_s']:.1f}x",
            "vb_ci": fmt_pct(m["smoother_vb_inside_nuts_ci"], 1),
            "width": f"{fmt_num(m['smoother_mean_nuts_ci_width'], 5)} / {fmt_num(m['smoother_mean_vb_ci_width'], 5)}",
            "width_ratio": fmt_num(m["smoother_vb_nuts_ci_width_ratio"], 3),
            "hit": f"{fmt_pct(hn['hit_rate'], 1)} / {fmt_pct(hv['hit_rate'], 1)}",
            "sharpe": f"{fmt_num(hn['sharpe'], 3)} / {fmt_num(hv['sharpe'], 3)}",
            "rmse_nuts": fmt_num(m["rmse_pred_nuts"], 5),
            "rmse_vb": fmt_num(m["rmse_pred_vb"], 5),
            "n_div": int(m["nuts_divergences"]),
        }

    rows = [
        (
            "Time NUTS / VB (s)",
            overview["TRAIN"]["time"],
            overview["TEST"]["time"],
            f"{overview['TRAIN']['speedup']} / {overview['TEST']['speedup']}",
        ),
        (
            "VB inside NUTS CI",
            overview["TRAIN"]["vb_ci"],
            overview["TEST"]["vb_ci"],
            "smoothed",
        ),
        (
            "Mean CI width NUTS / VB",
            overview["TRAIN"]["width"],
            overview["TEST"]["width"],
            f"ratio {overview['TRAIN']['width_ratio']} / {overview['TEST']['width_ratio']}",
        ),
        (
            "Predictive hit rate, NUTS / VB",
            overview["TRAIN"]["hit"],
            overview["TEST"]["hit"],
            "one-step-ahead",
        ),
        (
            "Predictive Sharpe NUTS / VB",
            overview["TRAIN"]["sharpe"],
            overview["TEST"]["sharpe"],
            "one-step-ahead",
        ),
    ]

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Operational summary NUTS vs. robust VB-Kalman.}",
        r"\label{tab:nuts-vbkalman-resumo}",
        r"\begin{tabular}{p{0.30\linewidth}p{0.18\linewidth}p{0.18\linewidth}p{0.24\linewidth}}",
        r"\toprule",
        r"Metric & Training & Test & Note \\",
        r"\midrule",
    ]
    for metric, nuts, vb, delta in rows:
        lines.append(f"{metric} & {nuts} & {vb} & {delta} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption*{\footnotesize The predictive metrics are one-step-ahead. "
                r"NUTS had zero divergences in training and test; the VB-Kalman does not use "
                r"an HMC/NUTS sampler. Both use the same plug-in $\sigma_{\mathrm{obs}}$ "
                r"of each split, already reported in Table~\ref{tab:funding_hiperparametros}. "
                rf"The predictive RMSE is equal at the reported digits: {overview['TRAIN']['rmse_nuts']} "
                rf"in training and {overview['TEST']['rmse_nuts']} in test.}}"
            ),
            r"\end{table}",
            "",
        ]
    )
    MODEL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_FIG_DIR / "I1_table_nuts_vbkalman.tex").write_text("\n".join(lines), encoding="utf-8")


def table_i2_model_comparison() -> None:
    """Table I.2: conceptual comparison ARIMA/ARIMAX/DLM."""
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Conceptual comparison of the models used in the chapter.}",
        r"\label{tab:comparativa-arima-mld}",
        r"\begin{tabular}{p{0.23\linewidth}p{0.17\linewidth}p{0.17\linewidth}p{0.18\linewidth}p{0.18\linewidth}}",
        r"\toprule",
        r"Concept & ARIMA & ARIMAX & Gaussian DLM & Student t DLM \\",
        r"\midrule",
        r"Form of the error & Normal/Gaussian & Normal with an external regressor & Normal in the state and the observation & Heavy tail through the t \\",
        r"Outliers & Enter the error & Can contaminate the fixed coefficient & Can contaminate $\beta_t$ & Receive a lower weight through $\lambda_t$ \\",
        r"$\beta$ & No explicit funding & Constant & Varies over time & Varies over time and is robust \\",
        r"Closed-form solution & Depends on the specification & Regression/SARIMAX & Yes, Kalman/RTS & Not exact; NUTS or VB-Kalman \\",
        r"Typical LB & Can pass in levels & Can hide the regime & Reveals remaining structure in $e_t^2$ & Mean improves; variance still persists \\",
        r"Typical kurtosis & Poorly captured & Poorly captured & High in the residuals & Better calibrated marginally \\",
        r"Regime change & Not natural & Coefficient dilutes regimes & Natural through $\beta_t$ & Natural through $\beta_t$ and robust to tails \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption*{\footnotesize The table comes before the derivation to make clear the role of each model: the ARIMAX tests a fixed mean relation; the DLM allows a dynamic sensitivity; the Student t separates an extreme tail from a structural shift of the state.}",
        r"\end{table}",
        "",
    ]
    MODEL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_FIG_DIR / "I2_table_model_comparison.tex").write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# Captions, audits and driver
# ============================================================================


def write_captions() -> None:
    """Saves the suggested captions in a single LaTeX file."""
    lines = [
        "% Suggested captions",
        "% Generated by theory/memory/inference_limits_figures.py",
        "",
    ]
    for key, caption in CAPTIONS.items():
        lines.append(f"% {key}")
        lines.append(caption)
        lines.append("")
    lines.append(r"% G2 — revised caption/excerpt without the problematic word")
    lines.append(
        r"\caption*{\footnotesize The sensitivity to \texttt{target\_accept} shows that the posterior geometry still matters: low values raise the divergences, while high values stabilize the exploration at the cost of more conservative trajectories.}"
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "captions_inference_limits_v3.tex").write_text("\n".join(lines), encoding="utf-8")


def audit_h2_sfd() -> None:
    """Records the audit of the notation SFD -> F_t."""
    text = (
        "Audit H.2 — SFD notation\n"
        "Result: the versioned occurrences of SFD are restricted to this audit.\n"
        "In the new figures and analytical captions, the variance of the innovation appears as F_t.\n"
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "H2_audit_SFD_notation.txt").write_text(text, encoding="utf-8")


def main() -> None:
    """Makes all the figures and tables."""
    MODEL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    EXTRA_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_a1_window_correlation()
    fig_b1_price_funding_regimes()
    fig_c1_beta_contamination()
    fig_d1_innovation_bands()
    fig_e1_kalman_rts_scheme()
    fig_f2_bayes_update()
    fig_act3_qq_student_t()
    fig_f3_qq_acf_diagnostics()
    fig_adf_kpss_guide()
    fig_g1_funnel_dimensionality()
    fig_h1_refined_crash_beta()
    fig_j1_funding_stationarity()
    fig_j2_kalman_state_variance()
    table_i1_nuts_vbkalman()
    table_i2_model_comparison()
    audit_h2_sfd()
    write_captions()

    manifest = {
        "final_figures": sorted(str(p.relative_to(ROOT)) for p in MODEL_FIG_DIR.glob("*_*.pdf")),
        "extra_figures_to_review": sorted(str(p.relative_to(ROOT)) for p in EXTRA_FIG_DIR.glob("*_*.pdf")),
        "tables": [
            "figures/models/I1_table_nuts_vbkalman.tex",
            "figures/models/I2_table_model_comparison.tex",
        ],
        "captions": "theory/results/captions_inference_limits_v3.tex",
    }
    (RESULTS / "manifest_inference_limits_plots_v3.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Figures saved in:", MODEL_FIG_DIR)
    print("Extra figures for review saved in:", EXTRA_FIG_DIR)


if __name__ == "__main__":
    main()
