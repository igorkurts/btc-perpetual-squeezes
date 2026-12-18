# -*- coding: utf-8 -*-
"""Anatomy of a squeeze and counterexamples (chapter 4).
(a) the complete squeeze: 05 Aug 2024, 00:55 (cascade of the catalog; 6 bars).
(b)–(e) counterexamples from the training sample, each with one ingredient missing (candidates found by criterion):
  (b) contracts exit and there is no price slippage: 14 Oct 2024, 12:25, run of 4 bars (the price varies 0.43% within ±40 min);
  (c) contracts and price move, without volume: 07 Apr 2025, 23:30, run of 6 candles (contracts −1.67%, price −0.85%, volume 0.75 × normal;
      the rule does not accept it either, because the price stays below 1%);
  (d) price slippage without an exit of contracts: the 30 min up to 20 Jan 2025, 06:50;
  (e) contracts exit with slippage, without a chain reaction: 05 Dec 2024, 22:25, one bar.
Rows: 5 min candles; contracts exiting in each bar, −Δlog deflated OI (%); volume of the bar relative to the median of the previous 24 h.
The three rows have the same scale in all columns (the price, the same relative scale: 11% of height). Band: the highlighted interval. Numbers in `outputs/anatomy/anatomy.json`."""
from pathlib import Path
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, output_dir  # noqa: E402
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

OUT = output_dir("anatomy"); OUT.mkdir(parents=True, exist_ok=True)
COLORS = {"up": "#2e7d32", "down": "#c62828", "oi": "#34495e", "vol": "#7f8c8d", "band": "#f2c94c", "band_gray": "#9e9e9e"}
from thesis_style import apply_thesis_style, PALETTE; apply_thesis_style()          # thesis style (common/figure_style.py)
# (title, start of the interval, end of the interval [exclusive], before, after, is it a squeeze?)
CASES = [("(a) Squeeze: 05 Aug 2024, 00:55", "2024-08-05 00:55", "2024-08-05 01:25", 8, 12, True),
         ("(b) Contracts exit without\nprice slippage (14 Oct 2024)", "2024-10-14 12:25", "2024-10-14 12:45", 8, 10, False),
         ("(c) Contracts and price move,\nwithout volume (07 Apr 2025)", "2025-04-07 23:30", "2025-04-08 00:00", 8, 10, False),
         ("(d) Price slippage without an\nexit of contracts (20 Jan 2025)", "2025-01-20 06:25", "2025-01-20 06:55", 8, 10, False),
         ("(e) Contracts exit with slippage,\nno chain reaction (05 Dec 2024)", "2024-12-05 22:25", "2024-12-05 22:30", 8, 12, False)]

def base():
    d = pd.concat([pd.read_csv(f"{DATA_BTC}/btc_5m_{s}.csv", usecols=["date", "open", "high", "low", "close", "volume", "sum_open_interest_value"], parse_dates=["date"]) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))
    d["oid"] = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close; d["exits"] = -100*np.log(d.oid).diff()
    d["vrel"] = d.volume/d.volume.rolling(288, min_periods=100).median().shift(1); return d

def candles(ax, x, o, h, l, c, w=0.62):
    for xi, oi, hi, li, ci in zip(x, o, h, l, c):
        color = COLORS["up"] if ci >= oi else COLORS["down"]
        ax.plot([xi, xi], [li, hi], color=color, lw=0.9, zorder=3)
        ax.add_patch(Rectangle((xi - w/2, min(oi, ci)), w, max(abs(ci - oi), 1e-6*ci), facecolor="white" if ci >= oi else color, edgecolor=color, lw=0.9, zorder=4))          # hollow up candle (B&W)
    middle = (min(l) + max(h))/2; ax.set_ylim(middle*(1 - 0.056), middle*(1 + 0.056))          # same relative scale in all columns (11% of height)

if __name__ == "__main__":
    d = base(); res = {}
    fig, axs = plt.subplots(3, 5, figsize=(19, 7.6), gridspec_kw={"width_ratios": [1.35, 1, 1, 1, 1], "height_ratios": [1.3, 0.9, 0.9], "hspace": 0.12, "wspace": 0.22})
    for j, (title, start, end, before, after, squeeze) in enumerate(CASES):
        i0, i1 = d.index.get_loc(pd.Timestamp(start)), d.index.get_loc(pd.Timestamp(end)) - 1; idx = np.arange(i0 - before, i1 + after + 1); x = idx - i0
        w = d.iloc[idx]; band = COLORS["band"] if squeeze else COLORS["band_gray"]
        candles(axs[0, j], x, w.open.values, w.high.values, w.low.values, w.close.values)
        axs[1, j].bar(x, w.exits.values, width=0.62, color=COLORS["oi"], zorder=3); axs[1, j].axhline(0, color="#555", lw=0.7)
        axs[2, j].bar(x, w.vrel.values, width=0.62, color=COLORS["vol"], zorder=3); axs[2, j].axhline(1, color="#333", ls="--", lw=0.9)
        for ax in axs[:, j]: ax.axvspan(-0.5, i1 - i0 + 0.5, color=band, alpha=0.28, lw=0, zorder=0)
        axs[0, j].set_title(title, loc="left", fontsize=9.5)
        axs[0, j].yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v/1e3:.1f}k"))
        axs[2, j].set_xlabel("5-minute candles (0 = start)")
        for ax in axs[:, j]: ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
        for ax in axs[:2, j]: ax.tick_params(labelbottom=False)
        P0, O0 = d.close.iloc[i0 - 1], d.oid.iloc[i0 - 1]
        res[title.split(")")[0] + ")"] = dict(start=start, bars=int(i1 - i0 + 1), contracts_pct=float(100*(d.oid.iloc[i1]/O0 - 1)), price_pct=float(100*(d.close.iloc[i1]/P0 - 1)),
                                                mean_relative_volume=float(d.vrel.iloc[i0:i1 + 1].mean()), price_next_hour_pct=float(100*(d.close.iloc[min(i1 + 12, len(d) - 1)]/d.close.iloc[i1] - 1)))
    ymax_exits = max(a.get_ylim()[1] for a in axs[1]); ymin_exits = min(a.get_ylim()[0] for a in axs[1]); ymax_v = max(a.get_ylim()[1] for a in axs[2])
    for j in range(5):
        axs[1, j].set_ylim(ymin_exits, ymax_exits); axs[2, j].set_ylim(0, ymax_v)
        if j: axs[1, j].tick_params(labelleft=False); axs[2, j].tick_params(labelleft=False)
    axs[0, 0].set_ylabel("Price (US$)"); axs[1, 0].set_ylabel("Contracts exiting\nin the candle (%)"); axs[2, 0].set_ylabel("Relative volume\n(previous 24 h = 1)")
    for ax in axs[1:, 0]: ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace("-", "−")))
    H = [Patch(facecolor="white", edgecolor=COLORS["up"]), Patch(facecolor=COLORS["down"]), Patch(facecolor=COLORS["oi"]), Patch(facecolor=COLORS["vol"]), Line2D([0], [0], color="#333", ls="--", lw=0.9),
         Patch(facecolor=COLORS["band"], alpha=0.5), Patch(facecolor=COLORS["band_gray"], alpha=0.5)]
    L = ["Up candle", "Down candle", "Contracts exiting", "Relative volume", "Normal volume", "Cascade (squeeze)", "Counterexample interval"]
    fig.legend(H, L, loc="lower center", ncol=7, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT/"squeeze_anatomy.pdf", bbox_inches="tight"); fig.savefig(OUT/"squeeze_anatomy.png", bbox_inches="tight", dpi=180); plt.close(fig)
    json.dump(res, open(OUT/"anatomy.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(res, indent=1, ensure_ascii=False))
