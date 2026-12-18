# -*- coding: utf-8 -*-
"""Figure of the real events of ch. 2 (`squeeze_events_2x2`), with the corrected squeezes.

Reuses the functions of `squeezes_visual_audit.py` (in this folder: candles, volume, funding, style, axes).
Differences from that script:
  1. the orange band is the cascade found by the rule (5 min start and end, `corrected_squeeze_events.csv`), not the hourly search of the script;
  2. the window is the cascade ± 24 h (the `focus` mode of the original, with FOCUS_PAD_HOURS = 24);
  3. the OI panel shows the OI in dollars (as before) AND the contracts (deflated OI), both as an index equal to 100 at the start of the window.
The 5 news items without a cascade enter without a band, with the window centered on the time of the news.
Outputs (in `outputs/events/`): `panels/*.png|pdf`, gallery and the proposed 2×2 composition."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import ROOT, COMMON, DATA_BTC, DATA_SQUEEZES, DATA, RES_EXPERIMENTS, output_dir  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(COMMON))
import squeezes_visual_audit as O          # functions only; its main does not run
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image

OUT = output_dir("events"); PANELS = OUT/"panels"; PANELS.mkdir(parents=True, exist_ok=True)
PAD = pd.Timedelta(hours=24)

EV = pd.read_csv(DATA/"corrected_squeezes/corrected_squeeze_events.csv", parse_dates=["cascade_start", "cascade_end", "news_hour"])
EXC = pd.read_csv(DATA/"corrected_squeezes/excluded_events.csv")
OLD_LIST = pd.read_csv(DATA_SQUEEZES/"metadata/squeeze_events.csv", parse_dates=["event"])
TITLES = {e.slug: e.title for e in O.EVENTS}
CAT = pd.read_csv(RES_EXPERIMENTS/'cascade_catalog.csv', parse_dates=['start', 'end'])
DISPLAY_TITLES = {"ATH rejected and long liquidation": "ATH rejected and long liquidation", "Rebound after long liquidation": "Rebound after long liquidation",   # titles as displayed
                  "BTC below 100k and longs liquidated": "BTC below US$100k and longs liquidated", "10/10: historic long cascade": "10 Oct: historic long cascade",
                  "Post-Fed drop and longs liquidated": "Post-Fed drop and longs liquidated", "Shorts rush for the exit": "Shorts rush for the exit"}
def time_axis(ax, view):                                                                                          # fixed date format (squeezes_visual_audit uses the matplotlib formatter in short windows)
    import matplotlib.dates as mdates
    t0, t1 = view.index.min(), view.index.max(); ticks = [t for t in pd.date_range(t0.ceil("12h"), t1.floor("12h"), freq="12h")]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t.day:02d} {O.MONTHS[t.month]}\n{t.hour:02d}:00" for t in ticks])

def _base5():
    d = pd.concat([pd.read_csv(f"{DATA_BTC}/btc_5m_{s}.csv", usecols=["date", "close", "sum_open_interest_value"], parse_dates=["date"]) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))
    d["oid"] = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close; return d
def largest_run(d5, kind, lo, hi):
    """Largest run under the rule (same definition as the catalog, without the 1% thresholds) in the direction of the news, on the days of the news."""
    s = -1 if kind == "long" else 1; r = np.log(d5.close).diff().values; dlo = np.log(d5.oid).diff().values; Hh = d5.index; OID, PX = d5.oid.values, d5.close.values
    casc = np.where((dlo < 0) & (s*r > 0))[0]; casc = casc[(Hh[casc] >= lo) & (Hh[casc] <= hi)]; best = None
    for g in np.split(casc, np.where(np.diff(casc) > 2)[0] + 1):
        if len(g) == 0: continue
        a, b = int(g[0]), int(g[-1]); Q = 100*(1 - OID[b]/OID[a-1]); M = 100*s*(PX[b]/PX[a-1] - 1)
        if best is None or Q > best["Q"]: best = dict(start=Hh[a], end=Hh[b] + pd.Timedelta(minutes=5), Q=Q, M=M)
    return best

def cases():
    out = []
    for _, e in EV.iterrows():
        out.append(dict(key=f"{e.cascade_start:%Y-%m-%d_%H%M}_{e.type}", type=e.type, title=DISPLAY_TITLES.get(e.title, e.title), split=e.split, news=e.news_hour, start=e.cascade_start, end=e.cascade_end, Q=e.Q_pct, M=e.M_pct, excluded=False))
    d5 = _base5()
    for _, x in EXC.iterrows():
        row = OLD_LIST[OLD_LIST.slug.str.startswith(x.news) & (OLD_LIST.type == x.type)].iloc[0]
        lr = largest_run(d5, x.type, row.start, row.end)
        out.append(dict(mini_start=lr['start'], mini_end=lr['end'], mini_Q=lr['Q'], mini_M=lr['M'], key=f"{x.news}_excluded_{x.type}", type=x.type, title=DISPLAY_TITLES.get(TITLES.get(row.slug, row.slug), TITLES.get(row.slug, row.slug)), split=x.split, news=row.event, start=None, end=None, Q=np.nan, M=np.nan, excluded=True, reason=x.reason))
    return out

def panel(df, c, path):
    center = c["start"] if c["start"] is not None else c["mini_start"]                                           # without a cascade: window around the largest run in the direction of the news
    end_c = c["end"] if c["end"] is not None else c["mini_end"]
    view = df.loc[(df.index >= center.floor("h") - PAD) & (df.index <= end_c.ceil("h") + PAD)].copy()       # window = cascade ± 24 h
    width = O.candle_width_days(view)
    fig, axes = plt.subplots(3, 1, figsize=(11.6, 7.0), sharex=True, constrained_layout=True, gridspec_kw={"height_ratios": [2.25, 1.05, 0.90]})
    ax_p, ax_oi, ax_f = axes
    O.add_volume_overlay(ax_p, view, width)
    O.plot_candles(ax_p, view.index, view["open"].values, view["high"].values, view["low"].values, view["close"].values, width=width, alpha=0.90, linewidth=0.70)
    label = "Long squeeze" if c["type"] == "long" else "Short squeeze"
    ax_p.set_title(f"{label}: {c['title']}" + (f"  [no cascade under the rule; gray band: largest exit by shorts, {c['mini_Q']:.2f}% of contracts]" if c["excluded"] else ""))
    ax_p.set_ylabel("Price (US$)"); ax_p.yaxis.set_major_formatter(FuncFormatter(O.usd_k)); O.clean_axis(ax_p)
    oi_ = view["sum_open_interest_value"]                                                                        # OI in dollars only, as in squeezes_visual_audit
    ax_oi.fill_between(view.index, oi_, oi_.min()*0.995, color=O.COLORS["blue"], alpha=0.14); ax_oi.plot(view.index, oi_, color=O.COLORS["blue"], linewidth=1.9)
    ax_oi.set_ylim(oi_.min()*0.995, oi_.max()*1.005); ax_oi.set_ylabel("Notional OI"); ax_oi.yaxis.set_major_formatter(FuncFormatter(O.usd_bn)); O.clean_axis(ax_oi)
    colors = np.where(view["fundingRate"] >= 0, O.COLORS["green"], O.COLORS["red"])
    ax_f.bar(view.index, view["fundingRate"], color=colors, width=width, alpha=0.86); ax_f.axhline(0, color=O.COLORS["black"], linewidth=0.85)
    ax_f.axhline(0.0001, color=O.COLORS["gray"], linestyle="--", linewidth=0.8)                                 # reference: 0.01% per 8 h, the Binance default
    ax_f.set_ylabel("Funding"); ax_f.set_xlabel("Time (UTC)"); ax_f.yaxis.set_major_formatter(FuncFormatter(O.funding_fmt)); time_axis(ax_f, view); O.clean_axis(ax_f)
    # band = squeeze intervals under the rule in the period shown: all the cascades of the catalog in the
    # direction of the news inside the window, plus the listed cascade (on 10 Oct the rule labels the side the other way around; see the documented exception)
    s_ = -1 if c["type"] == "long" else 1
    cats = CAT[(CAT.s == s_) & (CAT.end >= view.index.min()) & (CAT.start <= view.index.max())]
    bands = [(r.start, r.end) for r in cats.itertuples()] + ([(c["start"], c["end"])] if c["start"] is not None else [])
    for ax in axes:
        for a_, b_ in bands:
            ax.axvspan(a_, b_, color=O.COLORS["orange"], alpha=0.30, zorder=1); ax.axvline(a_, color=O.COLORS["orange"], linestyle="--", linewidth=0.8, zorder=4); ax.axvline(b_, color=O.COLORS["orange"], linestyle="--", linewidth=0.8, zorder=4)
        if c["excluded"]: ax.axvspan(c["mini_start"], c["mini_end"], color=O.COLORS["gray"], alpha=0.30, zorder=1)
    O.save(fig, path); plt.close(fig)

def compose(files_titles, output_dir, ncol=2, fig_width=15.36, row_height=4.88):
    nrow = int(np.ceil(len(files_titles)/ncol)); fig, axs = plt.subplots(nrow, ncol, figsize=(fig_width, row_height*nrow))
    for ax in np.atleast_1d(axs).ravel(): ax.axis("off")
    for ax, (f, t) in zip(np.atleast_1d(axs).ravel(), files_titles): ax.imshow(Image.open(f)); ax.set_title(t, fontsize=10, fontweight="bold", pad=2)
    fig.subplots_adjust(left=.01, right=.99, top=.965 if nrow <= 2 else .985, bottom=.01, wspace=.03, hspace=.07 if nrow <= 2 else .12)
    fig.savefig(output_dir.with_suffix(".pdf")); fig.savefig(output_dir.with_suffix(".png"), dpi=110); plt.close(fig)

if __name__ == "__main__":
    O.configure_style(); df = O.load_hourly_data(); C = cases()
    for c in C: panel(df, c, PANELS/c["key"])
    pd.DataFrame(C).to_csv(OUT/"cases.csv", index=False)
    gal = [(PANELS/f"{c['key']}.png", f"{c['start']:%d %b %Y %H:%M} · {c['type']} · {c['split'].lower()} · Q {c['Q']:.1f}%" if c["start"] is not None else f"news {c['news']:%d %b %Y} · {c['type']} · excluded") for c in C]
    compose(gal, OUT/"gallery_17", ncol=3, fig_width=21, row_height=4.6)
    print("ok:", len(C), "panels")

# ---- 2×2 compositions (proposal and training-only alternative); run after the panels ----
def compose_2x2():
    P_ = lambda k: PANELS/f"{k}.png"
    proposal = [(P_("2024-03-05_1555_long"), "A. ATH rejected (05 Mar 2024): high funding, longs liquidated"),
                (P_("2025-04-22_2135_short"), "B. BTC rally (22 Apr 2025): negative funding, shorts liquidated"),
                (P_("2025-10-10_2120_long"), "C. 10 Oct 2025: the largest cascade, with funding silent"),
                (P_("2025-10-26_excluded_short"), "D. 26 Oct 2025: reported as a short squeeze, but OI rises")]
    train_only = [(P_("2024-03-05_1555_long"), "A. ATH rejected (05 Mar 2024)"), (P_("2024-08-05_0055_long"), "B. Crypto Black Monday (05 Aug 2024)"),
                  (P_("2024-12-19_1440_long"), "C. BTC below US$100k (19 Dec 2024)"), (P_("2025-04-22_2135_short"), "D. BTC rally and shorts liquidated (22 Apr 2025)")]
    compose(proposal, OUT/"squeeze_events_2x2"); compose(train_only, OUT/"squeezes_2x2_train_only")

if __name__ == "__main__":
    compose_2x2(); print("2x2 ok")
