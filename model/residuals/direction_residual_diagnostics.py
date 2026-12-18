# -*- coding: utf-8 -*-
"""Diagnostics on the RESIDUAL of the direction model (the funding part).

Model: r_t = β_t · funding_t + ε_t, with β_t as a RANDOM WALK (RW). The object
of ALL the diagnostics is the standardized residual ε_t (1-step innovation of the filter),
NOT the raw return. (β≈0 -> ε_t≈return, but conceptually it is the model error.)

  1. ACF of ε_t (48 lags), ONE band ±1.96/√n   -> white residual = fair game.
  2. PIT of ε_t, Normal vs t side by side      -> Normal departs / t tracks the uniform.
  3. QQ of ε_t, Normal vs t, squeezes in tail  -> extremes leave the Normal, straight under t.

NOT included: raw return; double band of the ACF (Normal=t in the level); z² (that is Test B).
Reuses _shared (causal 30 d funding = fz24). Style of ch. 3, assertive titles.
"""
from __future__ import annotations
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-res")
import numpy as np, pandas as pd
from scipy.stats import norm, t as student, kstest, probplot
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import OUTPUTS
from _shared import load_real, load_events, fit_rw_hyper, SPLIT
from figure_style import apply_style, clean_axis, formal_title, save_figure, formal_acf, PALETTE

# ---- data: r_t and funding_t (fz24, causal 30 d) ----
df = load_real()
m = np.isfinite(df["ret"].values) & np.isfinite(df["fz24"].values)
y = df["ret"].values[m]; x = df["fz24"].values[m]
tr = df["tr"].values[m]; dts = pd.DatetimeIndex(df.index[m])
n = len(y)

# ---- standardized residual ε_t of the RW-β filter (1-step innovation, causal) ----
se, sn, _ = fit_rw_hyper(y[tr], x[tr])               # RW hyperparameters on TRAIN
def kalman_rw_z(y, x, se, sn, b0=0.0):
    b = b0; P = sn ** 2; z = np.empty(len(y))
    for t in range(len(y)):
        bp = b; Pp = P + sn ** 2; F = x[t] ** 2 * Pp + se ** 2
        e = y[t] - bp * x[t]; z[t] = e / np.sqrt(F)
        K = Pp * x[t] / F; b = bp + K * e; P = Pp * (1 - K * x[t])
    return z
z = kalman_rw_z(y, x, se, sn)
fin = np.isfinite(z); z, tr, dts = z[fin], tr[fin], dts[fin]; nz = len(z)

# ---- numbers: ν and KS (Normal vs t), by split ----
nu, _, sc = student.fit(z[tr], floc=0.0)
print("[SOURCE] residual = standardized 1-step innovation of the GAUSSIAN RW-β filter of the "
      "directional model r_t=β_t·funding_t+ε_t (NOT the raw return, NOT Test B). Same source as P4/P5/P7.")
print(f"n={nz} | se={se:.4f} sn={sn:.2e} | ν(residual, TRAIN)={nu:.2f}")
for name, msk in [("TRAIN", tr), ("TEST", ~tr)]:
    ks_n = kstest(norm.cdf(z[msk]), "uniform"); ks_t = kstest(student.cdf(z[msk] / sc, nu), "uniform")
    print(f"   KS PIT {name}: Normal p={ks_n.pvalue:.1e} | Student t p={ks_t.pvalue:.3f}")

# ---- squeeze peaks in the residual (±12 h of the 15 events), to mark the tail ----
ev = load_events(); W = np.timedelta64(12, "h"); dnp = dts.to_numpy(); peak = np.zeros(nz, bool)
for e in pd.to_datetime(ev["event"]).to_numpy():
    w = np.where((dnp >= e - W) & (dnp <= e + W))[0]
    if len(w): peak[w[int(np.argmax(np.abs(z[w])))]] = True

# ================= figures (style of ch. 3, assertive titles) ================= #
apply_style()
PNG = OUTPUTS / "figures-png/model"; PNG.mkdir(parents=True, exist_ok=True)
BLUE = PALETTE["return"]; GRY = PALETTE["neutral"]; INK = PALETTE["ink"]; GREEN = PALETTE["vb_kalman"]
LEG = dict(framealpha=1.0, facecolor="white", edgecolor="#cccccc")

# 1) ACF of the residual — one band (TRAIN)
LAGS = 48; ztr = z[tr]; ntr = len(ztr); ar = acf(ztr, nlags=LAGS, fft=True)
xb = np.arange(1, LAGS + 1); ci = 1.96 / np.sqrt(ntr)
inside = int(np.sum(np.abs(ar[1:]) <= ci))
marg = int(np.argmax(np.abs(ar[1:]))) + 1; marg_v = float(ar[marg])   # marginal lag (largest |ACF|)
print(f"   ACF ε_t (TRAIN): {inside}/{LAGS} inside the band; marginal lag k={marg} ({marg_v:+.3f})")
fig, ax = plt.subplots(figsize=(7.3, 4.6))
ax.axhspan(-ci, ci, color=BLUE, alpha=0.16, lw=0, zorder=0, label="95% band (white noise)")
ax.axhline(0, color="black", lw=0.9, alpha=0.6, zorder=1)
ax.vlines(xb, 0, ar[1:], color=BLUE, lw=1.3, alpha=0.6, zorder=2)
ax.scatter(xb, ar[1:], s=18, color=BLUE, zorder=3, label=r"ACF of the residual $\varepsilon_t$")
ax.scatter([marg], [marg_v], s=48, facecolors="none", edgecolors=INK, linewidths=1.1, zorder=4,
           label=f"marginal lag (k={marg})")
# No title (ABNT): the title goes in the LaTeX \caption.
clean_axis(ax); ax.set_xlabel("lag (hours)"); ax.set_ylabel("autocorrelation")
ax.set_xlim(0.5, LAGS + 0.5); ax.set_ylim(-0.06, 0.06); ax.legend(loc="upper right", **LEG)
save_figure(fig, PNG, "direction_residual_acf")   # the marginal lag is shown by the circled marker + legend

# 2) PIT of the residual — Normal vs t side by side
fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
for a, u, ttl in [(ax[0], norm.cdf(z), "Normal: the PIT departs from the uniform"),
                  (ax[1], student.cdf(z / sc, nu), "Student t: the PIT tracks the uniform")]:
    a.hist(u, bins=20, range=(0, 1), density=True, color=BLUE, alpha=0.55, edgecolor="white", lw=0.4, label="PIT (empirical)")
    a.axhline(1, color="black", lw=1.2, ls="--", zorder=3, label="uniform (ideal)")
    formal_title(a, ttl); clean_axis(a); a.set_xlabel(r"PIT = assumed CDF($\varepsilon_t$)")
    a.set_ylim(0, 3.2); a.legend(loc="upper center", **LEG)
ax[0].set_ylabel("density")
save_figure(fig, PNG, "residual_pit_normal_vs_t")

# 3) QQ of the residual — Normal vs t, squeezes in the tail
fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.0))
def qq_panel(a, dist, sparams, title, xlab):
    (th, da), _ = probplot(z if dist == "norm" else z / sc, dist=dist, sparams=sparams)
    pk = peak[np.argsort(z)]
    lim = [min(th.min(), da.min()), max(th.max(), da.max())]
    a.plot(lim, lim, "--", color="black", lw=1.0, alpha=0.7, zorder=1, label="reference (diagonal)")
    a.scatter(th[~pk], da[~pk], s=8, color=BLUE, alpha=0.45, lw=0, zorder=2, label=r"residual $\varepsilon_t$")
    a.scatter(th[pk], da[pk], s=46, facecolors="none", edgecolors=INK, linewidths=1.1, zorder=5,
              label="squeeze event (tail)")
    formal_title(a, title); clean_axis(a); a.set_xlabel(xlab); a.set_ylabel("residual quantiles")
    a.legend(loc="upper left", fontsize=8.0, **LEG)
qq_panel(ax[0], "norm", (), r"Panel A — Normal fit", "theoretical quantiles  N(0,1)")
qq_panel(ax[1], "t", (nu,), r"Panel B — Student t fit  ($\nu\approx$" + f"{nu:.1f})", r"theoretical quantiles  $t_\nu$")
# No overall title (ABNT): the title goes in the LaTeX \caption.
fig.subplots_adjust(top=0.88)
save_figure(fig, PNG, "residual_qq_normal_vs_t")

# 4) double panel ACF(ε_t) | ACF(ε_t²): "clean mean, dirty variance" (TRAIN)
z2tr = ztr ** 2
lb = acorr_ljungbox(z2tr, lags=[10], return_df=True)
Q_lb = float(lb["lb_stat"].iloc[0]); p_lb = float(lb["lb_pvalue"].iloc[0])
p_txt = r"p < 10$^{-300}$" if p_lb < 1e-300 else f"p = {p_lb:.1e}"
print(f"   Ljung-Box ε² (TRAIN, lag10): Q={Q_lb:.1f} | {p_txt}")
ORANGE = PALETTE["volatility"]
fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.7))
formal_acf(ax[0], ztr, ntr, BLUE, r"ACF of $\varepsilon_t$", lags=LAGS)
formal_acf(ax[1], z2tr, ntr, ORANGE, r"ACF of $\varepsilon_t^2$", lags=LAGS)
formal_title(ax[0], r"Panel A — ACF of $\varepsilon_t$")
formal_title(ax[1], r"Panel B — ACF of $\varepsilon_t^2$")
clean_axis(ax[0]); ax[0].legend(loc="lower right", fontsize=8.0, **LEG)   # empty corner (lag>40, y<0)
clean_axis(ax[1])   # Ljung-Box p-value in the legend title
legb = ax[1].legend(loc="upper right", fontsize=8.0, title=f"Ljung-Box (lag 10): Q={Q_lb:.0f}, {p_txt}", **LEG)
legb.get_title().set_fontsize(7.6)
# No overall title (ABNT): the title goes in the LaTeX \caption.
fig.subplots_adjust(top=0.86, wspace=0.18)
save_figure(fig, PNG, "squared_residual_acf")

print(f"OK | ACF inside the band {inside}/{LAGS} | figures: direction_residual_acf, residual_pit_normal_vs_t, residual_qq_normal_vs_t, squared_residual_acf")
