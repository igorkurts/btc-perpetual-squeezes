# -*- coding: utf-8 -*-
"""B2 — the bridge: ACF of the return (fair game) vs ACF of the squared return
(volatility clustering). PNG preview + PDF.

Source/number: the TRAIN return comes STRAIGHT from `canonical` (load_data_1h, split
2025-07-01), with no AR(1) filtering. The ACF and the 95% BARTLETT band are the
canonical ones (formal_acf). No lag 0. Same numbers as in Test A. Contemporaneous
alignment (t): r_t at t.

The layout mirrors the visual grammar of `squared_residual_acf.pdf` (two panels side
by side), but in the VOLATILITY PALETTE (gold -> red); blue is reserved for
Test A. Numbers (lag 1 of r^2) go in the LaTeX caption, never inside the figure.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-acfr2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import OUTPUTS
VF = OUTPUTS  # outputs/
from figure_style import apply_style, clean_axis, formal_acf, PALETTE_VOL

OUT = VF / "figures-png" / "model"                 # PNG preview
OUT_PDF = VF / "figures" / "model"                 # PDF
OUT.mkdir(parents=True, exist_ok=True); OUT_PDF.mkdir(parents=True, exist_ok=True)

# ---- canonical series: TRAIN return — straight from canonical (no AR(1) filtering) ----
import canonical as C
_df = C.load_data_1h()
rtr = pd.to_numeric(_df.loc[_df["split"] == "TRAIN", "target_return"], errors="coerce").dropna().to_numpy()
n_tr = len(rtr)

apply_style()
# volatility spectrum (NOT blue = Test A):
#   return r_t = gold (calm, fair game) ; return^2 = red (emphasis, the memory)
COL_R, COL_R2 = PALETTE_VOL["gold"], PALETTE_VOL["red"]

fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.6), sharex=True)

# (a) ACF of the return r_t — fair game (inside the Bartlett band)
ar, _ = formal_acf(ax[0], rtr, n_tr, COL_R, r"ACF of the return $r_t$")
ax[0].set_ylim(-0.05, 0.05)
ax[0].set_ylabel("autocorrelation")
ax[0].set_title("Panel A — ACF of the return  $r_t$", loc="left")
ax[0].legend(loc="upper right", frameon=True, framealpha=1.0)

# (b) ACF of the squared return r_t^2 — volatility clustering
ar2, _ = formal_acf(ax[1], rtr ** 2, n_tr, COL_R2, r"ACF of the squared return $r_t^2$")
ax[1].set_ylim(-0.03, 0.26)
ax[1].set_ylabel("")
ax[1].set_title("Panel B — ACF of the squared return  $r_t^2$", loc="left")
ax[1].legend(loc="upper right", frameon=True, framealpha=1.0)

for a in ax:
    clean_axis(a)

# No overall title (ABNT): the title goes in the LaTeX \caption.
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "squared_return_acf.png", bbox_inches="tight")        # PNG preview
fig.savefig(OUT_PDF / "squared_return_acf.pdf", bbox_inches="tight")    # PDF
plt.close(fig)
print("saved:", OUT / "squared_return_acf.png", "+ PDF")
band = 1.96 / np.sqrt(n_tr)
print(f"   n_TRAIN={n_tr} | lag1 r_t^2 = {ar2[1]:.4f} (ref. ~0.23) | "
      f"max|ACF r|={np.abs(ar[1:]).max():.4f} | "
      f"r_t inside the flat band = {int((np.abs(ar[1:])<=band).sum())}/48")
