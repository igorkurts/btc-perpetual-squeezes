# -*- coding: utf-8 -*-
"""Figure of the OI deflation (chapter 4, "From value to quantity"): the dot plot `oi_decomposition`
with the 12 corrected squeezes.
Same drawing as `q4_spurious_regression_delta_oi.py` (functions `_plot_event_bars` and `_plot_scatter`, same table of
events, same axes), with titles, labels and legend in a formal register and the legend outside the panels.
(a) decomposition by squeeze; (b) price component of the change in the dollar OI × 3 h return, with the 1:1 line; (c) change in contracts × return."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import RES_EXPERIMENTS, output_dir  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4_spurious_regression_delta_oi as Q4
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = output_dir("deflation"); OUT.mkdir(parents=True, exist_ok=True)
EVENTS = RES_EXPERIMENTS / "q4_spurious_regression_delta_oi_events.csv"
pct = FuncFormatter(lambda v, _p: f"{v:.0f}%".replace("-", "−"))

if __name__ == "__main__":
    ev = pd.read_csv(EVENTS)
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.4), gridspec_kw={"width_ratios": [1.35, 1.05, 1.05]}, constrained_layout=True)
    Q4._plot_event_bars(axes[0], ev); axes[0].get_legend().remove()
    y = ev["event_return_pct"].to_numpy(); pad = 0.08*(np.nanmax(y) - np.nanmin(y)); ylim = (float(np.nanmin(y) - pad), float(np.nanmax(y) + pad))
    Q4._plot_scatter(axes[1], ev, x_col="contrib_price_pct", title="x", xlabel="x", diagonal=True, show_legend=False, show_ylabel=True, ylim=ylim)
    Q4._plot_scatter(axes[2], ev, x_col="contrib_contracts_pct", title="x", xlabel="x", diagonal=False, show_legend=False, show_ylabel=False, ylim=ylim)
    r_b, r_c = ev.contrib_price_pct.corr(ev.event_return_pct), ev.contrib_contracts_pct.corr(ev.event_return_pct)
    axes[0].set_title("(a) Change in the dollar OI by squeeze: decomposition", loc="left", fontsize=10); axes[0].set_xlabel("Components of the change during the squeeze hour (%)")
    axes[1].set_title(f"(b) Price component of the dollar OI (r = {r_b:.2f})", loc="left", fontsize=10); axes[1].set_xlabel("Price component of the change in the dollar OI (%)")
    axes[2].set_title(f"(c) Contracts (r = {r_c:.2f})", loc="left", fontsize=10); axes[2].set_xlabel("Change in contracts (deflated OI) (%)")
    axes[1].set_ylabel("3-hour return (%)")
    for ax in axes: ax.xaxis.set_major_formatter(pct)
    for ax in axes[1:]: ax.yaxis.set_major_formatter(pct)
    n = ev.type.value_counts()
    H = [Patch(facecolor=Q4.COLOR_LONG), Patch(facecolor=Q4.COLOR_SHORT, hatch="////", edgecolor="white"), Patch(facecolor=Q4.COLOR_PRICE),
         Line2D([0], [0], marker="o", color="w", markerfacecolor=Q4.COLOR_TOTAL, markersize=6),
         Line2D([0], [0], marker="o", color="w", markerfacecolor=Q4.COLOR_LONG, markersize=8), Line2D([0], [0], marker="s", color="w", markerfacecolor=Q4.COLOR_SHORT, markersize=8),
         Line2D([0], [0], color=Q4.COLOR_REF, lw=1.1, ls=(0, (4, 3)))]
    L = ["Contracts (long squeeze)", "Contracts (short squeeze)", "Price", "Change in the dollar OI",
         f"Long squeeze (n = {n.get('long', 0)})", f"Short squeeze (n = {n.get('short', 0)})", "1:1 line"]
    fig.legend(H, L, loc="outside lower center", ncol=7, frameon=False, fontsize=9)
    fig.savefig(OUT/"oi_decomposition.pdf", bbox_inches="tight"); fig.savefig(OUT/"oi_decomposition.png", bbox_inches="tight", dpi=150); plt.close(fig)
    json.dump({"n": int(len(ev)), "r_price_part_ret3h": float(r_b), "r_contracts_ret3h": float(r_c), "r_dollar_oi_whole_ret3h": float(ev.delta_oi_value_pct.corr(ev.event_return_pct))},
              open(OUT/"deflation.json", "w"), indent=1)
    print("ok", round(r_b, 3), round(r_c, 3))
