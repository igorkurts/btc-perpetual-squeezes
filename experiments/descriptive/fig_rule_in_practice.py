# -*- coding: utf-8 -*-
"""The identification rule in practice (chapter 4).
Message: locally, the two runs look alike; only the accumulation reveals which one becomes a cascade.
Two cases side by side (training sample, chosen by criterion):
  A. 16 Apr 2025 17:20, longs closing: becomes a cascade (Q 2.70%, M 2.43%; passes both thresholds at the 5th bar);
  B. 17 Feb 2025 15:00, longs closing: stops at Q 0.92% and M 0.94%.
Each case: (1) 5 min candles; (2) contracts exiting in each bar, −Δlog OI^d (%); (3) cumulative Q and M since the close before the
run, with the 1% threshold, the decision line (end of the run, b) and the final verdict. Pause: gray column in rows 1 and 2. Two bars before and
four after the run, with lower opacity."""
from pathlib import Path
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, output_dir  # noqa: E402
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter

OUT = output_dir("rule"); OUT.mkdir(parents=True, exist_ok=True)
COLORS = {"up": "#2e7d32", "down": "#c62828", "oi": "#34495e", "Q": "#34495e", "M": "#c62828", "ok": "#2e7d32", "no": "#b71c1c", "pause": "#9e9e9e"}
from thesis_style import apply_thesis_style, PALETTE; apply_thesis_style()          # thesis style (common/figure_style.py)
CASES = [("2025-04-16 17:20", "long", "A. Becomes a cascade"), ("2025-02-17 15:00", "long", "B. Looks the same, but does not become one")]
BEFORE, AFTER, FADED = 2, 4, 0.30

def base():
    d = pd.concat([pd.read_csv(f"{DATA_BTC}/btc_5m_{s}.csv", usecols=["date", "open", "high", "low", "close", "sum_open_interest_value"], parse_dates=["date"]) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))
    d["oid"] = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close; d["r"] = np.log(d.close).diff(); d["dlo"] = np.log(d.oid).diff(); return d

def run(d, start, kind):
    s = -1 if kind == "long" else 1; casc = ((d.dlo < 0) & (s*d.r > 0)).values; a = d.index.get_loc(pd.Timestamp(start)); assert casc[a]; b = a
    while True:
        if b + 1 < len(casc) and casc[b + 1]: b += 1
        elif b + 2 < len(casc) and casc[b + 2]: b += 2
        else: break
    return s, a, b, casc

def candles(ax, x, o, h, l, c, alphas, w=0.62):
    for xi, oi, hi, li, ci, al in zip(x, o, h, l, c, alphas):
        color = COLORS["up"] if ci >= oi else COLORS["down"]
        ax.plot([xi, xi], [li, hi], color=color, lw=1.0, alpha=al, zorder=3)
        ax.add_patch(Rectangle((xi - w/2, min(oi, ci)), w, max(abs(ci - oi), 1e-6*ci), facecolor="white" if ci >= oi else color, edgecolor=color, lw=0.9, alpha=al, zorder=4))          # hollow up candle (B&W)
    ax.set_ylim(min(l)*0.9995, max(h)*1.0005)

if __name__ == "__main__":
    d = base()
    fig, axs = plt.subplots(3, 2, figsize=(12.5, 7.6), sharex="col", gridspec_kw={"height_ratios": [1.15, 0.75, 1.1], "hspace": 0.10, "wspace": 0.16})
    for j, (start, kind, title) in enumerate(CASES):
        s, a, b, casc = run(d, start, kind); n = b - a + 1
        idx = np.arange(a - BEFORE, b + AFTER + 1); x = idx - a + 1                                      # bar 1 = a
        inside = (idx >= a) & (idx <= b); al = np.where(inside, 1.0, FADED)
        pauses = [xi for xi, ii, m in zip(x, idx, inside) if m and not casc[ii]]
        ax = axs[0, j]
        candles(ax, x, d.open.iloc[idx].values, d.high.iloc[idx].values, d.low.iloc[idx].values, d.close.iloc[idx].values, al)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v/1e3:.1f}k"))
        ax.set_title(f"{title}\n{pd.Timestamp(start):%d %b %Y %H:%M}, longs closing", loc="left", fontsize=10.5, pad=14)
        if j == 0: ax.set_ylabel("price (US$)")
        ax = axs[1, j]; exits = 100*(-d.dlo.iloc[idx].values)
        for xi, yi, ai in zip(x, exits, al): ax.bar(xi, yi, width=0.62, color=COLORS["pause"] if xi in pauses else COLORS["oi"], alpha=ai, zorder=3)
        ax.axhline(0, color="#555", lw=0.7)
        if j == 0: ax.set_ylabel("contracts exiting\nin the candle (%)")
        for r_ in pauses:
            for ax_ in axs[:2, j]: ax_.axvspan(r_ - 0.5, r_ + 0.5, color=COLORS["pause"], alpha=0.16, lw=0, zorder=1)
            axs[0, j].text(r_, 1.0, "pause", transform=axs[0, j].get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=COLORS["pause"])
        ax = axs[2, j]; kk = np.arange(0, n + AFTER + 1); ii = a - 1 + kk; P0, O0 = d.close.iloc[a - 1], d.oid.iloc[a - 1]
        Qk = 100*(1 - d.oid.iloc[ii].values/O0); Mk = 100*s*(d.close.iloc[ii].values/P0 - 1); inside_k = kk <= n
        for series, color, label in ((Qk, COLORS["Q"], "Q: contracts that exited"), (Mk, COLORS["M"], "M: price drop")):
            ax.plot(kk[inside_k], series[inside_k], "-o" if label.startswith("Q") else "-s", color=color, lw=2.6, ms=4.5, label=label, zorder=3)
            ax.plot(kk[n:], series[n:], "--o" if label.startswith("Q") else "--s", color=color, lw=1.6, ms=3.5, alpha=FADED + 0.15, zorder=2)
        ax.axhline(1.0, color="#777", ls="--", lw=1.1); ax.axhline(0, color="#555", lw=0.7)
        ax.axvline(n, color="#222", lw=1.3); ax.text(n, 1.0, "decision", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="#222")
        ok = Qk[n] >= 1 and Mk[n] >= 1
        # verdict: the symbol in DejaVu Sans (the serif font has no ✓/✗), the word in the thesis font
        verdict_color = COLORS["ok"] if ok else COLORS["no"]
        ax.text(0.03, 0.93, "\u2713" if ok else "\u2717", transform=ax.transAxes, va="top", fontsize=14, fontweight="bold", color=verdict_color, fontfamily="DejaVu Sans")
        ax.text(0.03, 0.93, "cascade" if ok else "not a cascade", transform=mtransforms.offset_copy(ax.transAxes, fig=fig, x=17, y=0, units="points"),
                va="top", fontsize=14, fontweight="bold", color=verdict_color)
        ax.set_xlabel("5 min candles (1 = start of the run)"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if j == 0: ax.set_ylabel("cumulative since\nthe start (%)")
    lim = (min(axs[2, 0].get_ylim()[0], axs[2, 1].get_ylim()[0]), max(axs[2, 0].get_ylim()[1], axs[2, 1].get_ylim()[1]))
    for ax in axs[2]: ax.set_ylim(lim)
    from matplotlib.lines import Line2D                                                                                   # legend outside the panels
    h = [Line2D([0], [0], color=COLORS["Q"], lw=2.6, marker="o", ms=4.5), Line2D([0], [0], color=COLORS["M"], lw=2.6, marker="s", ms=4.5),
         Line2D([0], [0], color="#777", lw=1.1, ls="--"), Line2D([0], [0], color="#222", lw=1.3)]
    fig.legend(h, ["Q: contracts that have exited since the start", "M: price drop since the start", "1% threshold", "decision (end of the run)"],
               loc="upper center", bbox_to_anchor=(0.5, 0.035), ncol=4, frameon=False, fontsize=9)
    fig.savefig(OUT/"rule_in_practice.pdf", bbox_inches="tight"); fig.savefig(OUT/"rule_in_practice.png", bbox_inches="tight", dpi=180); plt.close(fig)
    print("ok")
