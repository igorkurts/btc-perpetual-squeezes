# -*- coding: utf-8 -*-
"""Final figure of the experiment (main text): 3 focused panels — raw funding with a free y-axis (a),
standardized z (b) and partial sum / CUSUM of the funding (c). Turning point marked, before/after
shaded in (a)/(b); in panel (c) the partial sum Sₜ=Σ(f−f̄) has its vertex at the step,
with a null band (AR(1) control, 8 h blocks) — chosen over the rolling p-value because
the control showed that the p-value alone does not separate signal from noise. Shared x-axis,
single legend in the footer. 4-panel version and diagnostics in the appendix. canonical.py."""
from __future__ import annotations
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-focus")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import OUTPUTS
import canonical
from figure_style import apply_style, clean_axis, save_figure, PALETTE

SPLIT = pd.Timestamp("2025-07-10"); START = pd.Timestamp("2025-03-01")
df = canonical.load_data_1h(); df["date"] = pd.to_datetime(df["date"]); df = df.set_index("date")
fr = pd.to_numeric(df["fundingRate"], errors="coerce"); idx = fr.index
fp = fr.shift(1); mu = fp.rolling(720).mean(); sd = fp.rolling(720).std(); z = (fr - mu) / sd  # z_t with fr_t; mu, sd over the 720 h up to t-1
m = idx >= START; END = idx[-1]
# 8 h blocks (00/08/16 UTC) for the null-band control
blk = (idx.as_unit('ns').view('int64') // (8*3600*1_000_000_000)); blk = pd.Series(blk, index=idx)  # as_unit('ns'): in pandas 3 the dates come in µs; without this each "8 h block" becomes 8000 h
ublk = blk.unique(); nb = len(ublk); posb = {b: i for i, b in enumerate(ublk)}; bid = blk.map(posb).values

apply_style(); PNG = OUTPUTS / "figures-png/descriptive"; PNG.mkdir(parents=True, exist_ok=True)
BLUE = PALETTE["return"]; PEAK = PALETTE["squeeze_peak"]; GOLD = PALETTE["squeeze_viz"]
GRY = PALETTE["neutral"]; INK = PALETTE["ink"]
LEG = dict(framealpha=1.0, facecolor="white", edgecolor="#cccccc", fontsize=8)

fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(8.6, 8.4), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.25, 1.0, 1.0]))
def regimes(ax):
    ax.axvspan(START, SPLIT, color=GRY, alpha=0.06, lw=0)
    ax.axvspan(SPLIT, END, color=GOLD, alpha=0.20, lw=0)
    ax.axvline(SPLIT, color=PEAK, lw=1.8, ls="--", zorder=4)

# ---- (a) raw funding with a free y-axis + interest-rate baseline ----
yv = fr.values[m]; fmin, fmax = float(np.nanmin(yv)), float(np.nanmax(yv)); pad = 0.12*(fmax-fmin)
regimes(a0)
a0.axhline(1e-4, color=GRY, lw=1.2, ls=":", zorder=3); a0.axhline(0, color="0.75", lw=0.6, zorder=1)
a0.plot(idx[m], yv, color=BLUE, lw=1.0, solid_capstyle="round", zorder=2)
a0.set_ylim(fmin-pad, fmax+pad*1.6); a0.set_ylabel(r"$\mathrm{fr}_t$  (raw funding, fraction/8 h)", fontsize=9)
clean_axis(a0)
a0.set_title("Funding around the phase turning point (10 Jul 2025)",
             loc="left", fontweight="bold", fontsize=11)

# ---- (b) standardized z ----
regimes(a1); a1.axhline(0, color="0.75", lw=0.6, zorder=1)
a1.plot(z.index[m], z.values[m], color=BLUE, lw=1.0, solid_capstyle="round", zorder=2)
a1.set_ylabel(r"$z_t$  (standardized funding)", fontsize=9); clean_axis(a1)

# ---- (c) partial sum / CUSUM of the funding with null band (AR(1) control, 8 h blocks) ----
sel = m; frec = fr.values[sel]; mk = np.isfinite(frec); dts = idx[sel][mk]
Sf = np.cumsum(frec[mk] - frec[mk].mean())
s8 = fr[np.isin(idx.hour, [0, 8, 16])].dropna()
var_pre = float(s8[(s8.index >= START) & (s8.index < SPLIT)].var())   # variance before the turning point
def null_band(phi, N, seed):
    rng = np.random.default_rng(seed); sig = np.sqrt(var_pre*(1-phi**2)); out = []
    for _ in range(N):
        e = rng.normal(0, sig, nb); x = np.empty(nb); x[0] = rng.normal(0, np.sqrt(var_pre))
        for k in range(1, nb): x[k] = phi*x[k-1] + e[k]
        hv = x[bid][sel][mk]; out.append(np.cumsum(hv - hv.mean()))
    A = np.array(out); return np.percentile(A, 5, 0), np.percentile(A, 95, 0)
lo_e, hi_e = null_band(0.832, 400, 3); lo_i, hi_i = null_band(0.95, 400, 5)
a2.fill_between(dts, lo_i, hi_i, color=GRY, alpha=0.16, lw=0, zorder=1)
a2.fill_between(dts, lo_e, hi_e, color=GRY, alpha=0.30, lw=0, zorder=2)
a2.axhline(0, color="0.75", lw=0.6, zorder=1)
a2.axvline(SPLIT, color=PEAK, lw=1.8, ls="--", zorder=4)
a2.plot(dts, Sf, color=BLUE, lw=1.7, zorder=5)
kv = int(np.argmin(Sf))
a2.set_ylabel(r"$S_t=\sum(\mathrm{fr}_t-\overline{\mathrm{fr}})$", fontsize=9); clean_axis(a2)

# ---- single legend in the footer ----
handles = [Line2D([0],[0], color=PEAK, lw=1.8, ls="--"),
           Line2D([0],[0], color=GRY, lw=1.2, ls=":"),
           Patch(facecolor=GRY, alpha=0.06), Patch(facecolor=GOLD, alpha=0.20),
           Line2D([0],[0], color=BLUE, lw=1.7),
           Patch(facecolor=GRY, alpha=0.30)]
labs = ["phase turning point (10 Jul 2025)", "interest-rate baseline 0.01%/8 h", "before the turning point", "after the turning point",
        r"$S_t$ partial sum of the funding", "null band 5–95% (control)"]
fig.legend(handles, labs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), **LEG)
fig.subplots_adjust(bottom=0.12, hspace=0.12)
# x-axis dates as Mon YYYY (shared axis -> formats the bottom one)
import matplotlib.dates as mdates
a2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
for lbl in a2.get_xticklabels():
    lbl.set_rotation(30); lbl.set_ha("right")
# ---- check: axis labels and checksums of the plotted series ----
print("[LABELS after] (a)", repr(a0.get_ylabel()), "| (b)", repr(a1.get_ylabel()), "| (c)", repr(a2.get_ylabel()))
print(f"[SERIES] a:nansum(fr)={np.nansum(yv):.6e} | b:nansum(z)={np.nansum(z.values[m]):.6e} | "
      f"c:sum(Sf)={np.sum(Sf):.6e} vertex={dts[kv].date()}")
save_figure(fig, PNG, "funding_stationarity_focus")
Image.open(PNG/"funding_stationarity_focus.png").convert("L").save(Path("/tmp")/"_bw_funding_stationarity_focus.png")
print(f"OK -> figures-png/descriptive/funding_stationarity_focus (panel c = CUSUM, vertex on {dts[kv].date()})")
