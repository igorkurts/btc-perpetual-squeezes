# -*- coding: utf-8 -*-
"""Linearization noise (log chi^2): shape and scale, as DISTRIBUTIONS.

Minimalist (no text over the data). Answers the question 'why is the
real one different from the theoretical one': the real noise (innovation of log r^2 in BTC) follows the
log chi^2 shape (skewed to the left), only a little wider (convolution with the state).
  (a) SHAPE: density of the real noise (hist) vs log chi^2 (theoretical) vs Normal/QML.
  (b) SCALE: density of the observation noise (wide) vs state innovation sigma_v (needle).
The numbers (Var 4.93; sigma_v^2 0.028; SNR 174x) go in the LaTeX caption. KSC in the footer.
"""
from __future__ import annotations
import os, math
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-b2")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import norm

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, OUTPUTS
OUT = OUTPUTS / "figures-png" / "model"
OUT_PDF = OUTPUTS / "figures" / "model"               # PDF
OUT.mkdir(parents=True, exist_ok=True); OUT_PDF.mkdir(parents=True, exist_ok=True)
H = math.pi ** 2 / 2.0; C = -1.2704; QRW = 0.02843; svRW = math.sqrt(QRW)

# ---- REAL observation noise: innovation log r^2 - h_pred (Kalman RW) ----
fr = []
for s in ["TRAIN", "TEST"]:
    a = pd.read_csv(DATA_BTC / f"btc_1h_{s}.csv", parse_dates=["date"]); a["split"] = s; fr.append(a)
df = pd.concat(fr, ignore_index=True).sort_values("date").reset_index(drop=True)
tr = (df["split"] == "TRAIN").values; close = df["close"].to_numpy(float)
y = np.concatenate([[np.nan], np.diff(np.log(close))]); y = y - np.nanmean(y[tr]); fin = np.isfinite(y)
x = np.log(np.clip(y ** 2, 1e-10, None)) - C; xrun = np.where(fin, x, np.nanmean(x[tr & fin]))
mu = float(np.mean(x[tr & fin])); ap = np.empty(len(x)); P = 1e4; a = mu
for t in range(len(x)):
    ap[t] = a; S = P + H; v = xrun[t] - a; K = P / S; a = a + K * v; P = (1 - K) * P + QRW
vreal = (xrun - ap)[fin]; vreal = vreal - vreal.mean()        # realized noise, centered

# ---- theoretical ----
e = np.random.default_rng(0).standard_normal(2_000_000); lc = np.log(e ** 2); lc = lc - lc.mean()
u = np.linspace(-11, 6, 900)
f_lc = np.exp(0.5 * (u - 1.2704) - 0.5 * np.exp(u - 1.2704)) / np.sqrt(2 * np.pi)   # centered log chi^2
f_no = norm.pdf(u, 0.0, math.sqrt(H))

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "mathtext.fontset": "dejavuserif", "figure.dpi": 150,
    "savefig.dpi": 200, "savefig.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#d9d9d9", "grid.linewidth": 0.62, "grid.alpha": 0.62,
    "axes.spines.top": False, "axes.spines.right": False})
# volatility spectrum: gold=real, orange=logchi2 noise, red=state; ink=reference (Normal)
INK, VOL_GOLD, VOL, VOL_RED = "#2c3e50", "#F4B942", "#EF8A17", "#C0392B"

fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6))

# (a) SHAPE: real (hist) vs log chi^2 vs Normal
ax[0].hist(vreal, bins=np.linspace(-11, 6, 46), density=True, color=VOL_GOLD, alpha=0.45,
           zorder=1, label="real noise (BTC)")
ax[0].plot(u, f_lc, color=VOL, lw=2.3, zorder=3, label="$\\log\\chi^2_1$ (theoretical)")
ax[0].plot(u, f_no, color=INK, lw=1.8, ls=(0, (6, 3)), zorder=3, label="Normal / QML")
ax[0].set_xlim(-11, 6); ax[0].set_ylim(0, 0.255)
ax[0].set_xlabel("observation noise (log-variance, centered)"); ax[0].set_ylabel("density")
ax[0].set_title("Panel A — Shape of the noise", loc="left")
ax[0].legend(loc="upper left", frameon=True, fontsize=8.6, framealpha=1.0)

# (b) SCALE: noise (wide) vs state innovation (needle)
ax[1].fill_between(u, 0, f_lc, color=VOL, alpha=0.45, zorder=1, label="observation noise ($\\log\\chi^2$)")
us = np.linspace(-1.2, 1.2, 400)
ax[1].plot(us, norm.pdf(us, 0, svRW), color=VOL_RED, lw=2.4, zorder=3,
           label="state innovation $\\sigma_\\eta$ (RW)")
ax[1].fill_between(us, 0, norm.pdf(us, 0, svRW), color=VOL_RED, alpha=0.20, zorder=2)
ax[1].set_xlim(-11, 6); ax[1].set_ylim(0, 2.45)
ax[1].set_xlabel("log-variance (centered)"); ax[1].set_ylabel("density")
ax[1].set_title("Panel B — Observation noise vs state innovation", loc="left")
ax[1].legend(loc="upper left", frameon=True, fontsize=8.6, framealpha=1.0)

# No overall title (ABNT): the title goes in the LaTeX \caption.
fig.text(0.012, -0.03, "Panel A adapted from Kim, Shephard and Chib (1998).",
         ha="left", va="top", fontsize=8, color="#9aa0a6", style="italic")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "linearization_noise.png", bbox_inches="tight")
fig.savefig(OUT_PDF / "linearization_noise.pdf", bbox_inches="tight")
plt.close(fig)
print("saved:", OUT / "linearization_noise.png", "+ PDF")
print(f"   Var(real)={np.var(vreal):.2f} skew={float(pd.Series(vreal).skew()):+.2f} | svRW={svRW:.3f}")
