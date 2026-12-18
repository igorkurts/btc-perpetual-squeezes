# Variant of funding_figures.py for the cascade catalog: the event windows and the output folder come from
# EVENTS_DIR and OUTPUT_DIR, the legends show the number of events and the window table is printed and saved.
# -*- coding: utf-8 -*-
"""Figures of the funding section — UNIFIED STYLE of chapter 3.

4 figures (beats of the section):
  Beat 1  funding_standardization  — the variable (30 d rolling z, lagged/causal)
  Beat 4  funding_white_noise      — no contemporaneous relation (β≈0, flat cross-correlation)
  Beat 5  funding_window           — TRAIN/TEST reversal by accumulation window
  Beat 5  funding_rolling_corr     — the reversal vanishes in the continuous series (inside the noise)

Variable of the reversal = funding ACCUMULATED over 24 h (the _zscore stays out of the section).
Semantic palette:
  light gray = raw/noise | black = trend | red = exhaustion of longs |
  green = exhaustion of shorts | steel blue = standardized/reference.

Default: PNG (preview) in figures-png/descriptive/. With --pdf: also PDF in figures/descriptive/.
"""
from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-fund")
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.tsa.stattools import acf, ccf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import COMMON  # noqa: E402
sys.path.insert(0, str(COMMON))
import canonical                                          # single source of the definitions

from paths import DATA_SQUEEZES, OUTPUTS            # noqa: E402
DATA_SQUEEZES = Path(os.environ["EVENTS_DIR"])   # event windows
OUTPUTS = Path(os.environ["OUTPUT_DIR"])              # output folder
# figure of the catalog (funding_window), from the root of the repository:
#   EVENTS_DIR=data/funding_inputs/catalog OUTPUT_DIR=outputs/funding_catalog python experiments/descriptive/funding_figures_catalog.py --pdf

FOLDER = OUTPUTS  # outputs/
FIG_PDF = FOLDER / "figures" / "descriptive"
FIG_PNG = FOLDER / "figures-png" / "descriptive"
FIG_PNG.mkdir(parents=True, exist_ok=True)

# semantic palette (chapter 3)
BLACK = "#222222"; MID = "#666666"; LIGHT = "#d8d8d8"
STEEL = "#2f6f8f"; BROWN = "#8a4f2a"; GREEN = "#2f7d4f"; RED = "#8f2f2f"
WINS = [8, 16, 24, 48, 72, 96, 168]; ZWIN = 720; ROLL_DAYS = [30, 60, 90]
DASH = (0, (5, 3)); DOT = (0, (1, 2.5))

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "mathtext.fontset": "dejavuserif", "figure.dpi": 150, "savefig.dpi": 260,
    "savefig.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#d5d5d5", "grid.linewidth": 0.55, "grid.alpha": 0.62,
})


def clean(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b8b8b8"); ax.spines["bottom"].set_color("#b8b8b8")
    ax.tick_params(color="#777777", labelcolor="#333333", length=0)


def fisher_ci(r, n):
    if not np.isfinite(r) or n < 4:
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999, 0.999)); se = 1 / np.sqrt(n - 3)
    return (np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se))


def noise_band(x, y, W):
    a = acf(pd.Series(x).dropna().values, nlags=72, fft=True)
    b = acf(pd.Series(y).dropna().values, nlags=72, fft=True)
    infl = 1 + 2 * np.sum(a[1:73] * b[1:73]); Neff = W / max(infl, 0.2)
    return 1.96 / np.sqrt(max(Neff - 3, 1))


# ---------------- data (canonical) ----------------
df = canonical.load_data_1h().set_index("date")
fund = pd.to_numeric(df["fundingRate"], errors="coerce")
ret = pd.to_numeric(df["target_return"], errors="coerce"); df["ret"] = ret
fz30 = pd.to_numeric(df["funding_zscore"], errors="coerce"); df["fz30"] = fz30
fa24 = fund.rolling(24, min_periods=24).sum(); df["fa24"] = fa24
f_prev = pd.to_numeric(df["funding_prev"], errors="coerce")
f_mean = pd.to_numeric(df["funding_mean"], errors="coerce")
f_std = pd.to_numeric(df["funding_std"], errors="coerce")
tr = (df["split"] == "TRAIN").values


def fz30_acc(w):
    fa = fund.rolling(w, min_periods=w).sum()
    return (fa - fa.rolling(ZWIN, min_periods=ZWIN // 3).mean()) / fa.rolling(ZWIN, min_periods=ZWIN // 3).std()


ev = pd.read_csv(DATA_SQUEEZES / "metadata" / "squeeze_events.csv", parse_dates=["event"]).sort_values("event")
ev["dir"] = np.where(ev.type == "short", 1, -1)
rows = []
for w in WINS:
    z = fz30_acc(w); e = ev.copy(); e["z"] = [z.get(t, np.nan) for t in e.event]; e = e.dropna(subset=["z"])
    rec = {"w": w}
    for grp, key in [("TRAIN", "tr"), ("TEST", "te")]:
        s = e[e.split == grp]; r = np.corrcoef(s.dir, s.z)[0, 1] if len(s) > 2 else np.nan
        lo, hi = fisher_ci(r, len(s)); rec[key] = r; rec[key + "_lo"] = lo; rec[key + "_hi"] = hi
    rows.append(rec)
sw = pd.DataFrame(rows).set_index("w")
mm = np.isfinite(fz30.values) & np.isfinite(ret.values)
ma = np.isfinite(fa24.values) & np.isfinite(ret.values)
rho_a = float(np.corrcoef(fa24.values[ma], ret.values[ma])[0, 1])
rho_z = float(np.corrcoef(fz30.values[mm], ret.values[mm])[0, 1])
# by event (24 h window, standardized accumulation) for the figure of the reversal
_z24 = fz30_acc(24); ev["z24"] = [_z24.get(t, np.nan) for t in ev.event]
_evi = ev.dropna(subset=["z24"])
EV_TR = _evi[_evi.split == "TRAIN"]; EV_TE = _evi[_evi.split == "TEST"]

SAVE_PDF = False


def save(fig, name):
    fig.savefig(FIG_PNG / f"{name}.png", bbox_inches="tight")
    if SAVE_PDF:
        FIG_PDF.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_PDF / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ===== Beat 1 — funding_standardization =====
def fig_standardization():
    z = fz30
    zv = z.values
    hi = np.isfinite(zv) & (zv >= 2)        # exhaustion of longs
    lo = np.isfinite(zv) & (zv <= -2)       # exhaustion of shorts
    pct = 100 * fund.values  # fr_t: the same rate that z standardizes
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 6.4), sharex=True, constrained_layout=True)

    # --- top: the SAME exhaustion in % (levels vary with the regime) ---
    a = ax[0]
    a.fill_between(df.index, 100 * (f_mean - 2 * f_std).values, 100 * (f_mean + 2 * f_std).values,
                   color=STEEL, alpha=0.14, lw=0, zorder=0, label="±2 rolling SD band (30 d)")
    a.plot(df.index, pct, color=LIGHT, lw=0.6, alpha=0.95, zorder=1)
    a.plot(df.index, 100 * f_mean.values, color=BLACK, lw=1.4, zorder=2, label="30 d rolling mean")
    a.scatter(df.index[hi], pct[hi], s=14, marker="^", color=RED, alpha=0.88, linewidths=0, zorder=3, label="exhaustion of longs (z ≥ 2)")
    a.scatter(df.index[lo], pct[lo], s=14, marker="v", color=GREEN, alpha=0.88, linewidths=0, zorder=3, label="exhaustion of shorts (z ≤ −2)")
    a.set_ylabel("Funding rate (% per 8 h)"); a.set_ylim(-0.10, 0.16)
    clean(a)                                          # no legend on top (more breathing room)

    # --- bottom: the SAME exhaustion in z (fixed ±2 threshold) ---
    b = ax[1]
    b.plot(z.index, zv, color=LIGHT, lw=0.7, zorder=1)
    b.scatter(z.index[hi], zv[hi], s=14, marker="^", color=RED, alpha=0.88, linewidths=0, zorder=3, label="exhaustion of longs (z ≥ 2)")
    b.scatter(z.index[lo], zv[lo], s=14, marker="v", color=GREEN, alpha=0.88, linewidths=0, zorder=3, label="exhaustion of shorts (z ≤ −2)")
    b.axhline(0, color="#888", lw=0.8)
    b.axhline(2, color=MID, lw=0.9, ls=DOT); b.axhline(-2, color=MID, lw=0.9, ls=DOT)
    b.set_ylabel("Standardized funding $z_t$ (SD)"); b.set_xlabel("Date")
    b.xaxis.set_major_locator(mdates.MonthLocator(interval=4)); b.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    b.legend(frameon=False, loc="upper right", ncol=2, fontsize=8); clean(b)
    # No overall title or panel sentences (ABNT): the title goes in the LaTeX \caption.
    save(fig, "funding_standardization")


# ===== Beat 4 — funding_white_noise (single panel: forest plot of ρ) =====
def fig_white_noise():
    fig, ax = plt.subplots(figsize=(8.8, 4.4), constrained_layout=True)

    def cor_band(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[m], y[m])[0, 1]), 1.96 / np.sqrt(m.sum())
    z24 = fz30_acc(24)                                # standardized 24 h accumulation (variable of the reversal)
    specs = [
        ("contemporaneous $z$", *cor_band(fz30.values, ret.values)),
        ("24 h accumulation ($z$)", *cor_band(z24.values, ret.values)),
        ("$z$ lagged 24 h", *cor_band(fz30.shift(24).values, ret.values)),
        ("$z^2$ (magnitude)", *cor_band((fz30 ** 2).values, ret.values)),
        ("raw rate (%)", *cor_band(fund.values, ret.values)),  # fr_t: the same rate that z standardizes
    ]
    ys = np.arange(len(specs))[::-1]
    bmax = max(bd for _, _, bd in specs)
    ax.axvspan(-bmax, bmax, color=LIGHT, alpha=0.75, zorder=0, label="95% noise band")
    ax.axvline(0, color=BLACK, lw=1.0, zorder=1)
    for y, (nm, r, bd) in zip(ys, specs):
        ax.errorbar(r, y, xerr=bd, fmt="o", color=STEEL, ecolor=MID, elinewidth=1.3, capsize=3.5, ms=7, zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in specs]); ax.set_ylim(-0.6, len(specs) - 0.4)
    ax.set_xlim(-0.06, 0.06); ax.set_xlabel("Correlation with the 1 h return")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5); clean(ax)
    # No title (ABNT): the title/legend of the figure goes in the LaTeX \caption.
    save(fig, "funding_white_noise")


# ===== Beat 5 — funding_window =====
def fig_window():
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    wx = np.array(WINS, float)
    ax.axhspan(0, 1.0, color=GREEN, alpha=0.025, lw=0, zorder=0)         # positive field (very subtle)
    ax.axhspan(-1.0, 0, color=RED, alpha=0.025, lw=0, zorder=0)          # negative field (very subtle)
    ax.axvline(24, color=MID, lw=1.0, ls=DOT, alpha=0.85, zorder=1)
    ax.text(24, 0.92, "24 h window\n(chosen)", ha="center", va="top", fontsize=8, color=MID)
    ax.plot(wx, sw.tr.values, marker="o", ls="-", color=STEEL, lw=2.0, ms=7, zorder=3, label=f"TRAINING (n = {len(EV_TR)})")
    ax.plot(wx, sw.te.values, marker="s", ls="--", color=RED, lw=2.0, ms=7, zorder=3, label=f"TEST (n = {len(EV_TE)})")
    ax.axhline(0, color="#555", lw=1.0)
    ax.set_xscale("log"); ax.set_xticks(WINS); ax.set_xticklabels(WINS); ax.set_xlim(7, 190)
    ax.set_ylim(-1.0, 1.0)
    yt = np.arange(-1.0, 1.01, 0.25)
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:.2f}" for v in yt])
    ax.set_xlabel("Funding accumulation window (h)"); ax.set_ylabel("Correlation between funding and squeeze direction")
    ax.legend(frameon=False, loc="lower left")
    # No title (ABNT): the title/legend of the figure goes in the LaTeX \caption.
    clean(ax)
    save(fig, "funding_window")


# ===== Beat 5 — funding_rolling_corr (funding ACCUMULATED over 24 h × return) =====
def fig_rolling_corr():
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.9), constrained_layout=True, sharey=True)
    panels = ["A", "B", "C"]
    for k, D in enumerate(ROLL_DAYS):
        W = 24 * D; a = ax[k]
        rc = fa24.rolling(W, min_periods=W).corr(ret); bnd = noise_band(fa24.values, ret.values, W)
        inside = np.abs(rc.values) <= bnd
        a.axhspan(-bnd, bnd, color=LIGHT, alpha=0.8)
        a.plot(rc.index, rc.values, color=MID, lw=0.9)
        a.plot(rc.index, np.where(inside, np.nan, rc.values), color=RED, lw=1.8)
        a.axhline(0, color="#999", lw=0.7)
        a.set_ylim(-0.22, 0.22)
        a.set_title(f"Panel {panels[k]} — {D}-day window", loc="left")
        a.xaxis.set_major_locator(mdates.MonthLocator(interval=6)); a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        clean(a)
    ax[0].set_ylabel("Rolling correlation\n(24 h cum. funding × return)")
    ax[2].legend(handles=[Line2D([0], [0], color=MID, lw=1.2, label="rolling correlation"),
                          Line2D([0], [0], color=RED, lw=1.8, label="outside the band"),
                          Patch(facecolor=LIGHT, alpha=0.8, label="95% noise band")],
                 frameon=False, fontsize=8.5, loc="upper right")
    # No overall title (ABNT): the title goes in the LaTeX \caption.
    save(fig, "funding_rolling_corr")


if __name__ == "__main__":
    SAVE_PDF = "--pdf" in sys.argv
    fig_standardization(); fig_white_noise(); fig_window(); fig_rolling_corr()
    print("OK — 4 funding figures (unified style). PDF:", SAVE_PDF)
    print(f"24 h window: TRAIN r={sw.loc[24,'tr']:+.2f} | TEST r={sw.loc[24,'te']:+.2f} | rho_a(cum)={rho_a:+.4f}")
    pd.set_option("display.width", 200); print(sw.round(3).to_string()); sw.to_csv(Path(os.environ["OUTPUT_DIR"])/"funding_window_correlations.csv")
