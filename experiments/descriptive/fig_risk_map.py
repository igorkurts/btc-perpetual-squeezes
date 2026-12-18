# -*- coding: utf-8 -*-
"""Risk map for non-specialists: the 3×3 table of the descriptive analysis, drawn.
Question: looking at the last hour of the market, what is the chance that a cascade starts in the next hour?
Measures (causal 1 h window = 12 bars of 5 min ending at t; windows inside an ongoing cascade are left out):
  deleveraging = mean of ι_t over the bars with an OI drop; price agitation = SD of r_t (bp). Terciles with TRAINING cutoffs.
  Target: a cascade of the catalog starts in t+1..t+12.
Panel A — two real examples from the training sample (a calm hour and a turbulent one, neither close to a cascade): price and contracts that exited.
Panel B — the map: in each cell, "1 in N hours" and what share of the hours falls there. Training in the figure; test in risk_map.json.
Outputs, in outputs/regime_bridge/:
  risk_map.{pdf,png}                main figure: bivariate map (dispersion -> blue, intensity -> red, both -> purple), no title or
                                    legend, schematic icons on the axes (blue = price, red = intensity);
  P1b_risk_map_with_examples.*      the map with the two example hours;
  P1b_risk_map_v4_icons.*           map only, colored schematic icons on the axes (intensity in red, price in purple);
  P1b_risk_map_v3_two_panels.*      glyphs of real hours (Panel A) and a map with a diagonal arrow and glyphs on the axes (Panel B);
  P1b_risk_map_v2_text.*            the map with the reading written above it;
  risk_map.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

import sys; sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from paths import ROOT, RES_EXPERIMENTS, output_dir; MF = ROOT
OUT = output_dir("regime_bridge"); OUT.mkdir(parents=True, exist_ok=True)
GRID, SPINE, TXT, TXT2 = "#d9d9d9", "#b8b8b8", "#2f2f2f", "#6b6b6b"; RED = "#C62828"
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "xtick.labelsize": 8.8,
                     "ytick.labelsize": 8.8, "mathtext.fontset": "dejavuserif", "figure.dpi": 150, "savefig.dpi": 240, "savefig.facecolor": "white",
                     "axes.facecolor": "white", "grid.color": GRID, "grid.linewidth": 0.62, "grid.alpha": 0.68})
def econ(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_color(SPINE); ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(length=0); ax.grid(True, axis="y", color=GRID, lw=0.62, alpha=0.68); ax.grid(False, axis="x")
def dec(x, nd=1): return f"{x:.{nd}f}"

# ------------------------------------------------------------------ data (same construction as the three-state chain)
d = pd.concat([pd.read_csv(MF/f"data/btc/btc_5m_{s}.csv", parse_dates=["date"]).assign(split=s) for s in ("TRAIN", "TEST")])
d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min")); d["split"] = d["split"].ffill(); H = d.index
d["oid"] = d["sum_open_interest_value"].where(d["sum_open_interest_value"] > 0)/d["close"]; d["dlo"] = np.log(d["oid"]).diff(); d["r"] = np.log(d["close"]).diff()
x = np.clip(-d["dlo"], 0, None)*d["volume"]; d["iota"] = np.log(x.where(x > 0))
C = pd.read_csv(RES_EXPERIMENTS/"cascade_catalog.csv", parse_dates=["start", "end"])
starts = pd.Series(0, index=H); starts[C.start[C.start.isin(H)]] = 1
Y = (starts[::-1].rolling(12, min_periods=1).max()[::-1].shift(-1)).fillna(0).values.astype(bool)
inside = np.zeros(len(d), bool); near = np.zeros(len(d), bool)
for _, c in C.iterrows():
    inside[(H >= c.start) & (H < c.end)] = True; near[(H >= c.start - pd.Timedelta(hours=6)) & (H < c.end + pd.Timedelta(hours=6))] = True
xi = pd.Series(d["iota"].values, index=H).rolling(12, min_periods=3).mean().values
sr = pd.Series(d["r"].values, index=H).rolling(12, min_periods=8).std().values*1e4
tr = (d["split"] == "TRAIN").values
qx = np.nanquantile(xi[tr & np.isfinite(xi)], [1/3, 2/3]); qy = np.nanquantile(sr[tr & np.isfinite(sr)], [1/3, 2/3])
bx = np.digitize(xi, qx); by = np.digitize(sr, qy); ok = np.isfinite(xi) & np.isfinite(sr) & ~inside
res = dict(iota_cuts_train=[round(float(v), 3) for v in qx], sd_r_bp_cuts_train=[round(float(v), 2) for v in qy])
for sp in ("TRAIN", "TEST"):
    m = ok & (d["split"].values == sp)
    p = np.array([[Y[m & (bx == i) & (by == j)].mean() for j in range(3)] for i in range(3)]); f = np.array([[(m & (bx == i) & (by == j)).sum()/m.sum() for j in range(3)] for i in range(3)])
    n = np.array([[int((m & (bx == i) & (by == j)).sum()) for j in range(3)] for i in range(3)])
    res[sp] = dict(base=round(float(Y[m].mean()), 5), prob=np.round(p, 5).tolist(), window_fraction=np.round(f, 4).tolist(), n_windows=n.tolist(), corner_ratio=round(float(p[2, 2]/p[0, 0]), 1))
PT, FT, base = np.array(res["TRAIN"]["prob"]), np.array(res["TRAIN"]["window_fraction"]), res["TRAIN"]["base"]

# ------------------------------------------------------------------ two real hours of the training sample: the "center" of the corner cells, far from cascades, full hour (ends at :55)
cand = tr & ok & ~near & (H.minute == 55)
def example(i, j):
    m = cand & (bx == i) & (by == j); ix = np.where(m)[0]; mx, my = np.median(xi[ix]), np.median(np.log(sr[ix]))
    z = ((xi[ix] - mx)/np.std(xi[ix]))**2 + ((np.log(sr[ix]) - my)/np.std(np.log(sr[ix])))**2; return int(ix[np.argmin(z)])
EX = {"calm": example(0, 0), "turbulent": example(2, 2)}
res["examples"] = {k: dict(end=str(H[t]), mean_iota=round(float(xi[t]), 2), sd_r_bp=round(float(sr[t]), 1)) for k, t in EX.items()}

# ------------------------------------------------------------------ the map (function shared by the variants)
cmap = LinearSegmentedColormap.from_list("risk", ["#fdf5f4", "#f7d3cf", "#e58a82", "#b52222", "#7a1414"]); norm = LogNorm(vmin=0.0018, vmax=0.075)
def lum(p): return float(np.array(cmap(norm(p))[:3]) @ [0.2126, 0.7152, 0.0722])
def draw_map(ax, title, examples=False, notes=True):
    ax.imshow(PT, origin="lower", cmap=cmap, norm=norm, extent=(-0.5, 2.5, -0.5, 2.5))
    for i in range(3):
        for j in range(3):
            p = PT[i, j]; is_dark = lum(p) < 0.45; c1 = "white" if is_dark else TXT; c3 = "#f3d6d3" if is_dark else ("#3d3d3d" if lum(p) < 0.7 else TXT2)
            n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
            ax.text(j, i + 0.10, f"1 in {n_}", ha="center", va="center", fontsize=16, fontweight="bold", color=c1, zorder=4)
            ax.text(j, i - 0.13, f"{dec(100*p, 1)}%", ha="center", va="center", fontsize=10.5, color=c1, zorder=4)
            ax.text(j, i - 0.32, f"{dec(100*FT[i, j], 0)}% of the hours", ha="center", va="center", fontsize=8.0, color=c3, zorder=4)
    for v in (0.5, 1.5): ax.axhline(v, color="white", lw=2.5); ax.axvline(v, color="white", lw=2.5)
    if examples:
        for (i, j), ex in (((0, 0), "Ex. 1"), ((2, 2), "Ex. 2")):
            ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=TXT, lw=2.0, ls=(0, (4, 2)), zorder=5))
            ax.text(j - 0.40, i + 0.38, ex, ha="left", va="center", fontsize=9, fontweight="bold", color="white" if lum(PT[i, j]) < 0.45 else TXT, zorder=6)
    ax.set_xticks(range(3)); ax.set_xticklabels(["low", "medium", "high"], fontsize=10)
    ax.set_yticks(range(3)); ax.set_yticklabels(["low", "medium", "high"], fontsize=10)
    ax.tick_params(length=0); ax.grid(False); [sp_.set_visible(False) for sp_ in ax.spines.values()]
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5)
    # axes: direction arrow + intuitive name + smaller technical definition
    arrow_kw = dict(arrowstyle="-|>", color=TXT2, lw=1.4, mutation_scale=14)
    ax.annotate("", xy=(1.0, -0.085), xytext=(0.0, -0.085), xycoords="axes fraction", arrowprops=arrow_kw, annotation_clip=False)
    ax.text(1.0, -0.115, "more dispersed price", transform=ax.transAxes, ha="right", va="top", fontsize=8.6, color=TXT2, style="italic")
    ax.text(0.5, -0.16, "price dispersion in the last hour", transform=ax.transAxes, ha="center", va="top", fontsize=11, color=TXT)
    ax.text(0.5, -0.205, r"SD of $r_t$ over the 12 bars of 5 min (bp)", transform=ax.transAxes, ha="center", va="top", fontsize=8.8, color=TXT2)
    ax.annotate("", xy=(-0.105, 1.0), xytext=(-0.105, 0.0), xycoords="axes fraction", arrowprops=arrow_kw, annotation_clip=False)
    ax.text(-0.105, 1.012, "more intense\ndeleveraging", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.6, color=TXT2, style="italic")
    ax.text(-0.19, 0.5, "deleveraging intensity in the last hour", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=11, color=TXT)
    ax.text(-0.155, 0.5, r"mean of $\iota_t$ over the bars with an OI drop", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=8.8, color=TXT2)
    if notes:
        # corners and diagonal: the main message
        ax.text(0, 0.38, "low risk", ha="center", va="center", fontsize=9, style="italic", color=TXT, zorder=4)
        ax.text(2, 0.38 + 2, "high risk", ha="center", va="center", fontsize=9, style="italic", color="white", zorder=4)
        for a0 in (0, 1):
            ax.annotate("", xy=(a0 + 0.64, a0 + 0.64), xytext=(a0 + 0.30, a0 + 0.30), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=2.2, mutation_scale=16), zorder=6)
        ax.annotate(f"{dec(PT[2, 2]/PT[0, 0], 0)}× more risk\nfrom the low-low\nto the high-high corner", xy=(2.5, 2.42), xytext=(2.62, 2.42), xycoords="data", ha="left", va="top", fontsize=10, fontweight="bold", color=TXT,
                    annotation_clip=False)
    ax.set_title(title, loc="left", color=TXT, pad=62, fontsize=11.5)
    ax.text(0, 1.105, "When the last hour has more deleveraging and more price turbulence,\nthe next hour is more prone to a cascade.", transform=ax.transAxes, ha="left", va="center", fontsize=9.6, style="italic", color=TXT)
    ax.text(0, 1.035, r"cell: $P(\mathrm{cascade\ starts\ in\ the\ next\ hour}\;\mid\;\mathrm{intensity\ and\ dispersion\ in\ the\ previous\ hour})$" + f"   ·   in any given hour: 1 in {int(round(1/base))}",
            transform=ax.transAxes, ha="left", va="center", fontsize=8.8, color=TXT2)

# ------------------------------------------------------------------ variant v2: the map with the reading written above it
fig, ax = plt.subplots(figsize=(9.4, 7.4), layout="constrained")
draw_map(ax, "Chance that a cascade starts in the next hour")
fig.savefig(OUT/"P1b_risk_map_v2_text.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_risk_map_v2_text.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ variant v3: glyphs of real hours + clean map
import matplotlib.patheffects as pe
DARK = "#2f2f2f"
def hour_glyph(var, k):
    """real hour of the training sample, far from cascades, ending at :55, at the center of tercile k of the variable var ('sr' or 'xi')."""
    if var == "sr":
        target = np.median(sr[cand & (by == k)]); ix = np.where(cand & (by == k) & (bx == 1))[0]
        path = np.array([np.cumsum(d["r"].values[t - 11:t + 1]) for t in ix])*1e4
        net = np.abs(path[:, -1])/(sr[ix]*np.sqrt(12)); amp = np.abs(path).max(1)/(sr[ix]*np.sqrt(12))   # relative net drift and departure: prefers to oscillate around zero
        z = (np.log(sr[ix]) - np.log(target))**2 + 0.5*net**2 + 0.3*amp**2
    else:
        tot = lambda t: float(np.nansum(np.clip(-d["dlo"].values[t - 11:t + 1], 0, None)))                  # total exit in the hour
        base_k = np.where(cand & (bx == k))[0]; target = np.median(xi[base_k]); target_t = np.median([tot(t) for t in base_k[::7]])
        ix = np.where(cand & (bx == k) & (by == 1))[0]; tt = np.array([tot(t) for t in ix])
        z = (xi[ix] - target)**2 + (np.log(tt + 1e-9) - np.log(target_t))**2
    return int(ix[np.argmin(z)])
complete = (pd.Series(np.isfinite(d["r"].values) & np.isfinite(d["dlo"].values)).rolling(12).sum().values == 12)   # hour without gaps
cand = cand & complete
GP = [hour_glyph("sr", k) for k in range(3)]; GO = [hour_glyph("xi", k) for k in range(3)]
price_paths = [1e4*np.r_[0, np.cumsum(d["r"].values[t - 11:t + 1])] for t in GP]; drops = [100*np.clip(-d["dlo"].values[t - 11:t + 1], 0, None) for t in GO]
LP = 1.08*max(np.abs(c).max() for c in price_paths); LQ = 1.08*max(q.max() for q in drops)
res["glyphs"] = dict(price=[dict(end=str(H[t]), sd_r_bp=round(float(sr[t]), 1)) for t in GP], oi=[dict(end=str(H[t]), mean_iota=round(float(xi[t]), 2), bars_with_drop=int(np.sum(d["dlo"].values[t - 11:t + 1] < 0))) for t in GO])
def spark(a, k, lw=1.5):
    a.plot(range(13), price_paths[k], color=DARK, lw=lw, solid_joinstyle="round"); a.axhline(0, color=SPINE, lw=0.6, zorder=0); a.set_ylim(-LP, LP); a.set_xlim(-0.3, 12.3); a.axis("off")
def blocks(a, k):
    a.bar(np.arange(12), -drops[k], width=0.72, color=DARK); a.axhline(0, color=SPINE, lw=0.6, zorder=0); a.set_ylim(-LQ, LQ*0.08); a.set_xlim(-0.8, 11.8); a.axis("off")
LEVELS = ["low", "medium", "high"]

fig = plt.figure(figsize=(13.4, 6.6), layout="constrained")
fig.suptitle("More contracts exiting + more turbulent price = higher cascade risk in the next hour", x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TXT)
sfA, sfB = fig.subfigures(1, 2, width_ratios=[0.78, 1.0], wspace=0.06)
gAll = sfA.subplots(4, 3, gridspec_kw=dict(wspace=0.15, hspace=0.1, height_ratios=[0.16, 1, 0.16, 1])); gA = gAll[[1, 3]]
for a_ in gAll[[0, 2]].ravel(): a_.axis("off")
sfA.suptitle("Panel A — What we summarize from the last hour", x=0.02, ha="left", fontsize=11, fontweight="bold", color=TXT)
for k in range(3):
    spark(gA[0, k], k, lw=1.7); gA[0, k].set_title(LEVELS[k], fontsize=10, color=TXT2, pad=2, fontweight="normal")
    blocks(gA[1, k], k); gA[1, k].set_title(LEVELS[k], fontsize=10, color=TXT2, pad=2, fontweight="normal")
gAll[0, 0].text(0, 0.5, "price dispersion  →", transform=gAll[0, 0].transAxes, fontsize=10.5, color=TXT, ha="left", va="center").set_in_layout(False)
gAll[2, 0].text(0, 0.5, "deleveraging intensity  →", transform=gAll[2, 0].transAxes, fontsize=10.5, color=TXT, ha="left", va="center").set_in_layout(False)

ax = sfB.subplots(); ax.imshow(PT, origin="lower", cmap=cmap, norm=norm, extent=(-0.5, 2.5, -0.5, 2.5))
for v in (0.5, 1.5): ax.axhline(v, color="white", lw=2.5); ax.axvline(v, color="white", lw=2.5)
for i in range(3):
    for j in range(3):
        p = PT[i, j]; c1 = "white" if lum(p) < 0.45 else TXT; n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
        ax.text(j - 0.43, i + 0.27, f"1 in {n_}", ha="left", va="center", fontsize=15, fontweight="bold", color=c1, zorder=4)
        ax.text(j - 0.43, i + 0.06, f"{dec(100*p, 1)}%", ha="left", va="center", fontsize=10, color=c1, zorder=4)
ax.annotate("", xy=(2.44, 2.29), xytext=(-0.29, -0.44), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=3.2, mutation_scale=26, shrinkA=0, shrinkB=0,
            path_effects=[pe.Stroke(linewidth=6, foreground="white", alpha=0.55), pe.Normal()]), zorder=6)
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); [sp_.set_visible(False) for sp_ in ax.spines.values()]
for k in range(3):   # axes defined by drawings: the same glyphs as Panel A
    spark(ax.inset_axes([k/3 + 0.06, -0.135, 1/3 - 0.12, 0.085]), k, lw=1.2); ax.text((k + 0.5)/3, -0.165, LEVELS[k], transform=ax.transAxes, ha="center", va="top", fontsize=9, color=TXT2)
    blocks(ax.inset_axes([-0.175, k/3 + 0.09, 0.13, 1/3 - 0.18]), k); ax.text(-0.11, k/3 + 0.075, LEVELS[k], transform=ax.transAxes, ha="center", va="top", fontsize=9, color=TXT2)
ax.text(0.5, -0.225, "price dispersion  →", transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=TXT)
ax.text(-0.215, 0.5, "deleveraging intensity  →", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=10.5, color=TXT)
ax.set_title("Panel B — Chance of a cascade in the next hour", loc="left", fontsize=11, fontweight="bold", color=TXT, pad=20)
ax.text(1.0, 1.015, f"base: 1 in {int(round(1/base))}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=TXT2)
fig.savefig(OUT/"P1b_risk_map_v3_two_panels.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_risk_map_v3_two_panels.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ variant v4: map only, colored schematic icons on the axes, without arrow
# The icons are NOT data: they are exaggerated drawings that say "further right = more nervous price; further up = more deleveraging".
PURPLE = ["#cbb8e8", "#8f6ac8", "#4a2585"]; REDS = ["#f4bcb8", "#d9534f", "#8b1414"]
ZIG = np.array([0, .55, -.45, .9, -.75, .35, -1.0, .8, -.25, .65, -.9, .45, 0])
AMP = [0.07, 0.38, 1.0]
DROP = [np.array([0, .10, 0, 0, .14, 0, 0, 0, .08, 0, 0, 0]),
         np.array([.22, 0, .38, .26, 0, .42, 0, .3, 0, .2, 0, .28]),
         np.array([.55, .85, .62, 1.0, .72, .92, .6, 1.0, .8, .5, .74, .95])]
def price_icon(a, k):
    a.plot(range(13), AMP[k]*ZIG, color=PURPLE[k], lw=2.4, solid_joinstyle="round", solid_capstyle="round"); a.set_ylim(-1.1, 1.1); a.set_xlim(-0.4, 12.4); a.axis("off")
def oi_icon(a, k):
    a.bar(np.arange(12), -DROP[k], width=0.68, color=REDS[k]); a.axhline(0, color=SPINE, lw=0.8, zorder=0); a.set_ylim(-1.08, 0.06); a.set_xlim(-0.8, 11.8); a.axis("off")
fig, ax = plt.subplots(figsize=(9.2, 8.0), layout="constrained")
ax.imshow(PT, origin="lower", cmap=cmap, norm=norm, extent=(-0.5, 2.5, -0.5, 2.5))
for v in (0.5, 1.5): ax.axhline(v, color="white", lw=3); ax.axvline(v, color="white", lw=3)
for i in range(3):
    for j in range(3):
        p = PT[i, j]; c1 = "white" if lum(p) < 0.45 else TXT; n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
        ax.text(j, i + 0.08, f"1 in {n_}", ha="center", va="center", fontsize=18, fontweight="bold", color=c1)
        ax.text(j, i - 0.18, f"{dec(100*p, 1)}%", ha="center", va="center", fontsize=11, color=c1)
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); [sp_.set_visible(False) for sp_ in ax.spines.values()]
for k in range(3):
    price_icon(ax.inset_axes([k/3 + 0.045, -0.15, 1/3 - 0.09, 0.115]), k)
    ax.text((k + 0.5)/3, -0.165, LEVELS[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=PURPLE[2])
    oi_icon(ax.inset_axes([-0.205, k/3 + 0.09, 0.17, 1/3 - 0.17]), k)
    ax.text(-0.12, k/3 + 0.075, LEVELS[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=REDS[2])
ax.text(0.5, -0.215, "price dispersion  →", transform=ax.transAxes, ha="center", va="top", fontsize=12, color=PURPLE[2], fontweight="bold")
ax.text(-0.235, 0.5, "deleveraging intensity  →", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=12, color=REDS[2], fontweight="bold")
ax.set_title("Chance that a cascade starts in the next hour", loc="left", fontsize=13, fontweight="bold", color=TXT, pad=50)
ax.text(0, 1.052, "More contracts exiting + more turbulent price = higher cascade risk in the next hour", transform=ax.transAxes, ha="left", va="bottom", fontsize=10, style="italic", color=TXT)
ax.text(0, 1.012, f"in any given hour: 1 in {int(round(1/base))}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=TXT2)
fig.savefig(OUT/"P1b_risk_map_v4_icons.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_risk_map_v4_icons.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ variant with the two example hours
fig = plt.figure(figsize=(14.2, 6.9), layout="constrained"); sf = fig.subfigures(1, 2, width_ratios=[1.0, 1.1], wspace=0.05)
axA = sf[0].subplots(2, 2, sharex=True, sharey="col")
sf[0].suptitle("Panel A — What we summarize from the last hour of the market", x=0.02, ha="left", fontsize=11, fontweight="bold", color=TXT)
for row, (k, label) in enumerate((("calm", "Ex. 1, calm hour"), ("turbulent", "Ex. 2, turbulent hour"))):
    t = EX[k]; window = slice(t - 11, t + 1); mins = np.arange(5, 61, 5); px = d["close"].values[t - 12:t + 1]
    price = 100*(px[1:]/px[0] - 1); contracts_out = 100*np.clip(-d["dlo"].values[window], 0, None)
    a = axA[row, 0]; a.plot(np.r_[0, mins], np.r_[0, price], color=TXT, lw=2.0, marker="o", ms=3.5); a.axhline(0, color=SPINE, lw=0.8)
    a.set_ylabel("price since the start\nof the hour (%)"); a.set_title(f"{label}: price", loc="left", fontsize=9.6, color=TXT); econ(a)
    a = axA[row, 1]; a.bar(mins - 2.5, contracts_out, width=4.0, color=RED if k == "turbulent" else "#9aa0a6")
    a.set_ylabel("drop in deflated OI\nin the bar (%)"); a.set_title(f"{label}: OI drop", loc="left", fontsize=9.6, color=TXT); econ(a)
for a in axA[1]: a.set_xlabel("minutes of the hour"); a.set_xticks([0, 15, 30, 45, 60])
axA[0, 0].set_xlim(-2, 62)
draw_map(sf[1].subplots(), "Panel B — Chance that a cascade starts in the next hour", examples=True, notes=False)
fig.savefig(OUT/"P1b_risk_map_with_examples.pdf", bbox_inches="tight"); fig.savefig(OUT/"P1b_risk_map_with_examples.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ main figure (risk_map): bivariate map, minimalist
# The color of the cell encodes BOTH dimensions (dispersion -> blue; intensity -> red; both -> purple; low-low -> almost white).
# The risk is in the numbers. No title, no legend, no icons: the caption goes to the .tex.
BLUE, RED_B = np.array([0.22, 0.42, 0.86]), np.array([0.86, 0.22, 0.22]); LEVELS_B = [0.0, 0.45, 0.9]
PAL_BI = [["#f2f0f0", "#b7c6ea", "#4f78d8"],     # low intensity: almost white -> blue (more dispersion)
          ["#eab1ae", "#bba3cf", "#6a6acb"],     # medium intensity
          ["#d9524e", "#a9529f", "#6a2f9e"]]     # high intensity: red -> purple (both high)
def bi_color(i, j):   # i = tercile of the intensity (row), j = tercile of the dispersion (column); 3x3 bivariate palette defined by hand
    h = PAL_BI[i][j].lstrip("#"); return np.array([int(h[k:k + 2], 16)/255 for k in (0, 2, 4)])
def lum_rgb(c): return float(c @ [0.2126, 0.7152, 0.0722])
fig, ax = plt.subplots(figsize=(7.4, 6.6), layout="constrained")
img = np.array([[bi_color(i, j) for j in range(3)] for i in range(3)]); ax.imshow(img, origin="lower", extent=(-0.5, 2.5, -0.5, 2.5))
for v in (0.5, 1.5): ax.axhline(v, color="white", lw=3); ax.axvline(v, color="white", lw=3)
for i in range(3):
    for j in range(3):
        p = PT[i, j]; c1 = "white" if lum_rgb(img[i, j]) < 0.5 else TXT; n_ = int(round(1/p/5)*5) if 1/p > 100 else int(round(1/p))
        ax.text(j, i + 0.07, f"1 in {n_}", ha="center", va="center", fontsize=17, fontweight="bold", color=c1)
        ax.text(j, i - 0.2, f"{dec(100*p, 1)}%", ha="center", va="center", fontsize=10.5, color=c1)
# axes defined by the schematic icons of variant v4, in the colors of the dimensions (blue = price; red = intensity)
BLUE_IC = ["#9fb2e2", "#5f84d9", "#2c55c2"]; RED_IC = ["#eaa9a6", "#d9524e", "#a3201c"]
def price_icon_c(a, k):
    a.plot(range(13), AMP[k]*ZIG, color=BLUE_IC[k], lw=2.4, solid_joinstyle="round", solid_capstyle="round"); a.set_ylim(-1.1, 1.1); a.set_xlim(-0.4, 12.4); a.axis("off")
def oi_icon_c(a, k):
    a.bar(np.arange(12), -DROP[k], width=0.68, color=RED_IC[k]); a.axhline(0, color=SPINE, lw=0.8, zorder=0); a.set_ylim(-1.08, 0.06); a.set_xlim(-0.8, 11.8); a.axis("off")
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); [sp_.set_visible(False) for sp_ in ax.spines.values()]
for k in range(3):
    price_icon_c(ax.inset_axes([k/3 + 0.045, -0.14, 1/3 - 0.09, 0.11]), k)
    ax.text((k + 0.5)/3, -0.155, LEVELS[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=TXT)
    oi_icon_c(ax.inset_axes([-0.2, k/3 + 0.09, 0.165, 1/3 - 0.17]), k)
    ax.text(-0.118, k/3 + 0.075, LEVELS[k], transform=ax.transAxes, ha="center", va="top", fontsize=10, color=TXT)
ax.text(0.5, -0.205, "price dispersion in the last hour", transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=TXT)
ax.text(-0.225, 0.5, "deleveraging intensity in the last hour", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=10.5, color=TXT)
fig.savefig(OUT/"risk_map.pdf", bbox_inches="tight"); fig.savefig(OUT/"risk_map.png", bbox_inches="tight"); plt.close(fig)
res["v5_cell_colors"] = [[("#%02x%02x%02x" % tuple(int(round(255*x)) for x in bi_color(i, j))) for j in range(3)] for i in range(3)]

(OUT/"risk_map.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res, indent=1, ensure_ascii=False))
