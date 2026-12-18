# -*- coding: utf-8 -*-
"""Intensity at 5 min with all the cascades of the training sample.
Each bar of the histogram of ι is painted by the number of cascades of the catalog (training) whose largest ι falls in it, with a color strip
below the axis to read the tail.
Anchor: candles, mean and SD of ι equal to `intensity_5min.json`; the counts add up to 318. Output: `outputs/intensity/intensity_5min_catalog.*`."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, RES_EXPERIMENTS, output_dir  # noqa: E402
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors, cm
from scipy import stats

OUT = output_dir("intensity")
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 8.7, "xtick.labelsize": 8.8,
                     "ytick.labelsize": 8.8, "mathtext.fontset": "dejavuserif", "savefig.dpi": 300, "savefig.facecolor": "white", "grid.color": "#d9d9d9", "grid.linewidth": 0.62, "grid.alpha": 0.68})
P = {"neutral": "#c4c7cc", "zero": "#4d4d4d", "ink": "#2f2f2f", "spine": "#b8b8b8"}
def clean(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(P["spine"])
    ax.grid(axis="x", alpha=0)
def fmt(x, nd=2): return f"{x:.{nd}f}".replace("-", "−")

if __name__ == "__main__":
    d = pd.concat([pd.read_csv(f"{DATA_BTC}/btc_5m_{s}.csv", usecols=["date", "close", "volume", "sum_open_interest_value"], parse_dates=["date"]).assign(split=s) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min")); d["split"] = d.split.ffill()
    oid = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close; q = np.clip(-np.log(oid).diff(), 0, None); x = q*d.volume
    D = (x > 0).astype(float).where(x.notna()); iota = np.log(x.where(x > 0)); tr = (d.split == "TRAIN").values
    Dtr = D[tr].dropna(); z = iota[tr].dropna().values
    ref = json.load(open(RES_EXPERIMENTS/"intensity_5min.json"))
    anchor = (len(Dtr) == ref["train_bars"], abs(z.mean() - ref["iota_mean"]) < 1e-9, abs(z.std() - ref["iota_sd"]) < 1e-9)
    print("ANCHOR candles/mean/SD:", len(Dtr), z.mean(), z.std(), anchor)
    if not all(anchor): raise SystemExit("ANCHOR DOES NOT MATCH — STOP")
    C = pd.read_csv(RES_EXPERIMENTS/"cascade_catalog.csv", parse_dates=["start", "end"]); C = C[C.split == "TRAIN"]
    mx = np.array([float(iota.loc[r.start: r.end - pd.Timedelta(minutes=5)].max()) for r in C.itertuples()])
    if np.isnan(mx).any() or len(mx) != 318: raise SystemExit(f"CASCADES: {len(mx)}, NaN {np.isnan(mx).sum()} — STOP")
    pct = np.array([(z <= v).mean() for v in mx])

    fig = plt.figure(figsize=(12.4, 5.0)); G = fig.add_gridspec(3, 2, width_ratios=[0.8, 1.6], height_ratios=[1, 0.075, 0.035], hspace=0.06, wspace=0.18)
    ax = [fig.add_subplot(G[:2, 0]), fig.add_subplot(G[0, 1])]; s = fig.add_subplot(G[1, 1], sharex=ax[1]); cax = fig.add_subplot(G[2, 1])
    a = ax[0]; n0, n1 = int((Dtr == 0).sum()), int((Dtr == 1).sum())
    a.bar([0, 1], [n0, n1], color=[P["zero"], "#9aa0a6"], width=0.62)
    for xx, nn in ((0, n0), (1, n1)): a.text(xx, nn*1.03, f"{100*nn/(n0 + n1):.0f}%", ha="center", va="bottom", fontsize=10.5, color=P["ink"])
    a.set_xticks([0, 1]); a.set_xticklabels(["$D_t = 0$\nOI did not fall", "$D_t = 1$\nOI fell"]); a.set_ylabel("5 min candles (training)")
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v/1e3:.0f}k")); a.set_ylim(0, max(n0, n1)*1.15)
    a.set_title("(a) occurrence: did the OI fall in the candle?", loc="left"); clean(a)

    a = ax[1]; edges = np.linspace(z.min(), z.max(), 71); h_, _ = np.histogram(z, bins=edges, density=True)
    k_, _ = np.histogram(mx, bins=edges); assert k_.sum() == 318
    cmap = plt.get_cmap("YlOrRd"); norm = mcolors.Normalize(vmin=0.5, vmax=k_.max())
    color = [P["neutral"] if k == 0 else cmap(0.2 + 0.8*norm(k)) for k in k_]
    a.bar(edges[:-1], h_, width=np.diff(edges), align="edge", color=color, edgecolor="white", linewidth=0.3)
    xx = np.linspace(edges[0], edges[-1], 400); a.plot(xx, stats.norm.pdf(xx, z.mean(), z.std()), color=P["ink"], lw=1.6, label="fitted normal")
    a.text(0.03, 0.80, f"skewness {fmt(stats.skew(z))}\nexcess kurtosis {fmt(stats.kurtosis(z))}", transform=a.transAxes, fontsize=9.5, color=P["ink"])
    a.set_ylabel("density"); a.set_xlim(-11, 8.5); a.tick_params(axis="x", labelbottom=False)
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:.3f}"))
    a.set_title(f"(b) intensity, when there was a drop; color: training cascades ({len(mx)})", loc="left"); clean(a)
    # strip below the axis: the same count, at a readable height
    s.bar(edges[:-1], np.ones_like(k_), width=np.diff(edges), align="edge", color=color, edgecolor="white", linewidth=0.3)
    for e0, e1, k in zip(edges[:-1], edges[1:], k_):
        if k >= 10: s.text((e0 + e1)/2, 0.5, str(k), ha="center", va="center", fontsize=6.3, color="white" if norm(k) > 0.5 else P["ink"], rotation=90)
    s.set_yticks([]); s.set_ylim(0, 1); s.grid(False)
    for sp in ("top", "right", "left"): s.spines[sp].set_visible(False)
    s.spines["bottom"].set_color(P["spine"]); s.set_ylabel("cascades", rotation=0, ha="right", va="center", fontsize=8.8)
    s.set_xlabel("intensity $\\iota_t = \\log(\\mathrm{drop} \\times V_t)$, candles with $D_t = 1$")
    s.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:g}".replace("-", "−")))
    sm = cm.ScalarMappable(cmap=mcolors.LinearSegmentedColormap.from_list("c", [cmap(0.2), cmap(1.0)]), norm=mcolors.Normalize(1, k_.max()))
    pc_ = cax.get_position(); cax.set_position([pc_.x0 + 0.2*pc_.width, pc_.y0 - 0.085, 0.6*pc_.width, pc_.height])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("number of training cascades whose largest $\\iota$ falls in the histogram bar (gray: none)", fontsize=8.7); cb.outline.set_visible(False)
    a.legend(frameon=False, loc="upper right")
    fig.savefig(OUT/"intensity_5min_catalog.pdf", bbox_inches="tight"); fig.savefig(OUT/"intensity_5min_catalog.png", bbox_inches="tight", dpi=180); plt.close(fig)

    res = dict(n_cascades=int(len(mx)), counts_sum=int(k_.sum()), percentile_min=float(pct.min()), percentile_p10=float(np.quantile(pct, 0.10)),
               percentile_median=float(np.median(pct)), frac_above_p90=float((pct > 0.90).mean()), frac_above_p98=float((pct > 0.98).mean()),
               iota_max_median=float(np.median(mx)), bins=[float(e) for e in edges], count_per_bar=[int(k) for k in k_])
    json.dump(res, open(OUT/"intensity_5min_catalog.json", "w"), indent=1, ensure_ascii=False)
    print({k: v for k, v in res.items() if k not in ("bins", "count_per_bar")})
