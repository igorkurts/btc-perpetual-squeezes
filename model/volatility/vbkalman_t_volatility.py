# -*- coding: utf-8 -*-
"""Observation residual of log r^2: Gaussian Kalman vs VB-Kalman-t, side by side.

Minimalist (no text over the data). Two almost identical figures
side by side: the Gaussian one departs in the left tail; the VB-Kalman-t straightens it. The numbers
(nu_obs=5.42; kurtosis +1.8 -> -0.05; LB z^2=0.003) go in the LaTeX caption.
"""
from __future__ import annotations
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-b5")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import probplot

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import RES_MODEL, OUTPUTS
RES = RES_MODEL
OUT = OUTPUTS / "figures-png" / "model"
OUT_PDF = OUTPUTS / "figures" / "model"               # PDF
OUT.mkdir(parents=True, exist_ok=True); OUT_PDF.mkdir(parents=True, exist_ok=True)
d = np.load(RES / "step2C_vbkalman.npz"); zg = d["zobs_g"]; zc = d["zc"]

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "mathtext.fontset": "dejavuserif", "figure.dpi": 150,
    "savefig.dpi": 200, "savefig.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#d9d9d9", "grid.linewidth": 0.62, "grid.alpha": 0.62,
    "axes.spines.top": False, "axes.spines.right": False})
INK = "#2c3e50"; VOL_G = "#EF8A17"; VOL_T = "#C0392B"   # orange = Gaussian Kalman; red = VB-Kalman-t

fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.7), sharex=True, sharey=True)
for a, zz, col, mk, ttl in [(ax[0], zg, VOL_G, "o", "Panel A — Gaussian Kalman"),
                            (ax[1], zc, VOL_T, "^", "Panel B — VB-Kalman-$t$")]:
    (osm, osr), _ = probplot(zz, dist="norm")
    a.plot([-4.4, 4.4], [-4.4, 4.4], color=INK, ls="--", lw=1.1, zorder=2)
    a.scatter(osm, osr, s=12, alpha=0.32, color=col, marker=mk, edgecolors="none", zorder=3)
    a.set_xlim(-4.4, 4.4); a.set_ylim(-8.5, 6.0)
    a.set_xlabel("theoretical quantiles  N(0,1)")
    a.set_title(ttl, loc="left")
ax[0].set_ylabel("quantiles of the observation residual $\\log r_t^2$")

# No overall title (ABNT): the title goes in the LaTeX \caption.
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "vbkalman_t_volatility.png", bbox_inches="tight")
fig.savefig(OUT_PDF / "vbkalman_t_volatility.pdf", bbox_inches="tight")
plt.close(fig)
print("saved:", OUT / "vbkalman_t_volatility.png", "+ PDF")
