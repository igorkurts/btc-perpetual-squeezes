# -*- coding: utf-8 -*-
"""How the alarm of the three-state chain works. Descriptive; uses the saved alarm series.
Pointwise (anchor) and cumulative lead time, chance level of the cumulative one, fate of the alarm episodes (before, during, false), lead in minutes."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import matplotlib.dates as mdates
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from thesis_style import apply_thesis_style, PALETTE
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from paths import RES_EXPERIMENTS, RES_MODEL, OUTPUTS_JSON, output_dir
fmt = lambda v, nd=0: f"{v:.{nd}f}".replace("-", "−")
W = [1, 2, 3, 6, 12]; VOL = "#c9574c"

Pr = pd.read_csv(RES_MODEL/"probabilities_hmm3_volatile_5m.csv.gz", parse_dates=["date"]).set_index("date")
al = Pr.alarm_q95.values.astype(bool); idx = Pr.index; sp = Pr.split.values
C = pd.read_csv(RES_EXPERIMENTS/"cascade_catalog.csv", parse_dates=["start", "end"])
pos = idx.get_indexer(C.start); assert (pos >= 0).all()
Hj = json.load(open(RES_MODEL/"hmm3_volatile.json"))["Q2"]["before"]["h_q95"]
R = {}
# anchors
rate = {s: float(al[sp == s].mean()) for s in ("TRAIN", "TEST")}
point = {s: {k: float(np.mean(al[pos[(C.split == s).values] - k])) for k in (1, 6)} for s in ("TRAIN", "TEST")}
print("ANCHOR rate", rate, "| pointwise", point)
ok = abs(rate["TRAIN"] - 0.05) < 0.001 and abs(rate["TEST"] - 0.020) < 0.001 and all(abs(point[s][k] - Hj[f"k={k}"][s]["frac"]) < 0.002 for s in point for k in (1, 6))
if not ok: raise SystemExit("ANCHOR DOES NOT MATCH — STOP")
# cumulative and chance
cum, chance = {}, {}
for s in ("TRAIN", "TEST"):
    ps = pos[(C.split == s).values]; m = sp == s
    cum[s] = {w: float(np.mean([al[p - w:p].any() for p in ps])) for w in W}
    window = {w: pd.Series(al.astype(float)).rolling(w).max().shift(1).fillna(0).values.astype(bool) for w in W}   # on in t−w..t−1
    chance[s] = {w: float(window[w][m].mean()) for w in W}
if any(abs(cum[s][1] - point[s][1]) > 1e-9 for s in cum): raise SystemExit("cumulative w=1 ≠ pointwise k=1 — STOP")
# alarm episodes
d = np.diff(np.r_[0, al.astype(int), 0]); first = np.where(d == 1)[0]; last = np.where(d == -1)[0] - 1
inside = np.zeros(len(idx), bool)
for p, f_ in zip(pos, idx.get_indexer(C.end - pd.Timedelta(minutes=5))): inside[p:f_ + 1] = True
starts = np.zeros(len(idx), bool); starts[pos] = True; cs = np.r_[0, np.cumsum(starts)]
cls = []
for a, b in zip(first, last):
    if inside[a]: c = "during"
    elif cs[min(b + 12, len(idx) - 1) + 1] - cs[a] > 0: c = "before"
    else: c = "false"
    cls.append((sp[a], c, b - a + 1))
E = pd.DataFrame(cls, columns=["split", "outcome", "candles"])
days = {s: (sp == s).sum()/288 for s in ("TRAIN", "TEST")}
episodes = {s: dict(n=int((E.split == s).sum()), per_day=float((E.split == s).sum()/days[s]), mean_duration_min=float(5*E[E.split == s].candles.mean()),
               **{c: float((E[E.split == s].outcome == c).mean()) for c in ("before", "during", "false")}) for s in ("TRAIN", "TEST")}
# lead in minutes
lead = {}
for s in ("TRAIN", "TEST"):
    v = []
    for p in pos[(C.split == s).values]:
        w_ = al[p - 12:p]
        if w_.any(): v.append(5*(12 - int(np.argmax(w_))))
    lead[s] = dict(n=len(v), median_min=float(np.median(v)) if v else None, quartiles=[float(np.percentile(v, 25)), float(np.percentile(v, 75))] if v else None)
# precision per candle: alarm followed by a start within the next 12 candles
ahead = np.array([cs[min(t + 13, len(idx))] - cs[t + 1] > 0 for t in range(len(idx))])
prec = {s: float(ahead[al & (sp == s)].mean()) for s in ("TRAIN", "TEST")}
R = dict(alarm_rate=rate, pointwise=point, cumulative=cum, cumulative_chance=chance, episodes=episodes, lead_time=lead, precision_per_candle_12=prec)
OUTPUTS_JSON.mkdir(parents=True, exist_ok=True); json.dump(R, open(OUTPUTS_JSON/"alarm_example.json", "w"), indent=1, ensure_ascii=False, default=float); print(json.dumps(R, indent=1, ensure_ascii=False, default=float))

# figure
apply_thesis_style(); fig = plt.figure(figsize=(12.6, 8.2)); G = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.22)
a = fig.add_subplot(G[0, :]); t0, t1 = pd.Timestamp("2025-10-10 13:30"), pd.Timestamp("2025-10-10 16:30"); w = Pr.loc[t0:t1]
cw = C[(C.start >= t0) & (C.start <= t1)]
for _, c in cw.iterrows(): a.axvspan(c.start, c.end, color=PALETTE["squeeze_viz"], alpha=0.35, lw=0)
a.plot(w.index + pd.Timedelta(minutes=5), w.h_pred, color=VOL, lw=1.8, marker="o", ms=2.5); a.axhline(0.555, color="#333", ls="--", lw=1.0)
c1 = cw.iloc[0]; p1 = idx.get_loc(c1.start); w12 = al[p1 - 12:p1]
if w12.any():
    tf = idx[p1 - 12 + int(np.argmax(w12))]; mins = int((c1.start - tf).total_seconds()/60)
    a.annotate(f"the alarm switches on at {tf + pd.Timedelta(minutes=5):%H:%M},\n{mins - 5} minutes before the cascade", xy=(tf + pd.Timedelta(minutes=5), 0.6), xytext=(tf - pd.Timedelta(minutes=70), 0.82),
               arrowprops=dict(arrowstyle="->", color="#333"), fontsize=9.5)
a.set_ylim(0, 1); a.set_ylabel("Volatile-state forecast\nfor the next candle ($\\kappa_t$)"); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v, 1)))
a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); a.set_xlabel("10 Oct 2025, time (UTC)"); a.set_title("(a) An example: the alarm before the 15:15 cascade", loc="left")
a.legend([Line2D([], [], color=VOL, lw=1.8), Line2D([], [], color="#333", ls="--"), Patch(color=PALETTE["squeeze_viz"], alpha=0.5)],
         ["Forecast $\\kappa_t$ (past only)", "Alarm threshold (0.555): above it, the alarm switches on", "Cascade"], loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, frameon=False, fontsize=9)
b = fig.add_subplot(G[1, 0]); mins = [5*w for w in W]
for s, col, mk, lab in (("TRAIN", "#555", "o", "Training"), ("TEST", VOL, "s", "Test")):
    b.plot(mins, [100*cum[s][w] for w in W], color=col, marker=mk, lw=2.0, label=lab)
b.set_xticks(mins); b.set_xlabel("Window before the start of the cascade (minutes)"); b.set_ylabel("Cascades with the alarm on\nat some point in the window (%)")
b.set_title("(b) Cumulative lead time", loc="left"); b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8.6); b.set_ylim(0, 60)
c_ = fig.add_subplot(G[1, 1]); cols = {"before": VOL, "during": PALETTE["squeeze_viz"], "false": "#c4c7cc"}; hatch = {"before": "", "during": "///", "false": ""}
for j, s in enumerate(("TRAIN", "TEST")):
    acc = 0
    for cl in ("before", "during", "false"):
        v = 100*episodes[s][cl]; c_.barh(j, v, left=acc, color=cols[cl], hatch=hatch[cl], edgecolor="white", lw=0.8)
        if v > 3.5: c_.text(acc + v/2, j, f"{fmt(v)}%", ha="center", va="center", fontsize=9, color="white" if cl == "before" else "#111")
        acc += v
c_.set_yticks([0, 1]); c_.set_yticklabels([f"Training\n({episodes['TRAIN']['n']} alarms)", f"Test\n({episodes['TEST']['n']} alarms)"]); c_.set_xlim(0, 100); c_.invert_yaxis()
c_.set_xlabel("Alarm episodes (%)"); c_.set_title("(c) What happens after each alarm", loc="left"); c_.grid(axis="y", alpha=0)
c_.legend([Patch(color=cols["before"]), Patch(fc=cols["during"], hatch="///", ec="white"), Patch(color=cols["false"])],
          ["A cascade starts within 1 hour", "Switches on during a cascade", "No cascade (false alarm)"], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=8.6)
out = output_dir("hmm"); fig.savefig(out/"alarm.pdf", bbox_inches="tight"); fig.savefig(out/"alarm.png", bbox_inches="tight", dpi=180); plt.close(fig); print("ok")
