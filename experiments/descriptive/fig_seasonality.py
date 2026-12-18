# -*- coding: utf-8 -*-
"""Seasonality and memory (chapter 4): volume, intensity and occurrence by hour and weekday, and their ACFs.
Check: ACF (lags 1, 24, 168), peak hours and amplitude must equal `experiments/results/seasonality_v4.json`; otherwise the script stops.
Output: `outputs/memory/volume_seasonality.{pdf,png,json}`."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import sys; sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import ROOT, RES_EXPERIMENTS, output_dir  # noqa: E402
MF = ROOT; OUT = output_dir("memory")
COLOR_VOL, COLOR_INT, COLOR_OCC, COLOR_RES = "#1F77B4", "#F28E2B", "#7f7f7f", "#2f2f2f"
COLOR_5M, COLOR_SIG, COLOR_T0 = "#9aa0a6", "#1F77B4", "#2f2f2f"
GRID, SPINE = "#d9d9d9", "#b8b8b8"; DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; NL = 168
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "xtick.labelsize": 8.8,
                     "ytick.labelsize": 8.8, "mathtext.fontset": "dejavuserif", "figure.dpi": 150, "savefig.dpi": 240, "savefig.facecolor": "white",
                     "axes.facecolor": "white", "grid.color": GRID, "grid.linewidth": 0.62, "grid.alpha": 0.68})
def econ(ax, xgrid=True):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_color(SPINE); ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(length=0); ax.grid(True, axis="y", color=GRID, lw=0.62, alpha=0.68)
    if xgrid: ax.grid(True, axis="x", color=GRID, lw=0.5, alpha=0.40)
    else: ax.grid(False, axis="x")
def save(fig, name): fig.savefig(OUT/f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT/f"{name}.png", bbox_inches="tight", dpi=180); plt.close(fig)

def load(suf):
    d = pd.concat([pd.read_csv(MF/f"data/btc/btc{suf or '_1h'}_{s}.csv", parse_dates=["date"]) for s in ("TRAIN", "TEST")]).sort_values("date").drop_duplicates("date").set_index("date")
    oi = d["sum_open_interest_value"].where(d["sum_open_interest_value"] > 0)/d["close"]; d["oi_defl"] = oi
    q = np.clip(-np.log(oi).diff(), 0, None); x = q*d["volume"]
    d["D"] = (x > 0).astype(float).where(x.notna()); d["iota"] = np.log(x.where(x > 0)); d["logV"] = np.log(d["volume"])
    return d

# ======================================================================= 1) seasonality
d = load("")
d = d[d["D"].notna()].copy(); h, w = d.index.hour, d.index.dayofweek
def norm_med(s):  med = s.median(); iqr = s.quantile(.75) - s.quantile(.25); return (s - med)/iqr
d["V_z"] = norm_med(d["logV"]); d["I_z"] = norm_med(d["iota"])                 # intensity only in the hours with a drop (NaN in the others)
rate = d["D"].mean()
def profile(key):
    g = d.groupby(key)
    return pd.DataFrame({"vol": g["V_z"].median(), "int": g["I_z"].median(), "occ_pp": 100*(g["D"].mean() - rate),
                         "occ": (g["D"].mean() - rate)/d["D"].std()})   # occurrence: deviation from the mean proportion, in standard deviations of D
ph, pw = profile(h), profile(w)
def no_cal(s, how="median"): return s - s.groupby([s.index.dayofweek, s.index.hour]).transform(how)
lm = d["iota"].notna(); b = np.polyfit(d.loc[lm, "logV"], d.loc[lm, "iota"], 1); d["resid"] = (d["iota"] - (b[0]*d["logV"] + b[1]))
def acf(s):
    out = []
    for k in range(1, NL + 1):
        a_, c_ = s, s.shift(k); m = a_.notna() & c_.notna(); out.append(float(np.corrcoef(a_[m], c_[m])[0, 1]))
    return np.array(out)
F = {"raw": {"volume": acf(d["logV"]), "occurrence": acf(d["D"]), "intensity": acf(d["iota"])},
     "no_cal": {"volume": acf(no_cal(d["logV"])), "occurrence": acf(no_cal(d["D"], "mean")), "intensity": acf(no_cal(d["iota"]))}}
F_resid = acf(no_cal(d["resid"]))                                     # intensity net of volume: not drawn, goes to the text
fig, ax = plt.subplots(2, 2, figsize=(12.6, 7.4), layout="constrained")
# A intraday and B weekly: volume, intensity and occurrence, on the same normalized axis
for a, pf, xl in ((ax[0, 0], ph, "Hour (UTC)"), (ax[0, 1], pw, None)):
    a.plot(pf.index, pf["vol"], color=COLOR_VOL, lw=2.0); a.plot(pf.index, pf["int"], color=COLOR_INT, lw=2.0, ls="--"); a.plot(pf.index, pf["occ"], color=COLOR_OCC, lw=1.9, ls=":")
    a.axhline(0, color="#555555", lw=0.8, ls=(0, (3, 3)), alpha=0.65); a.set_ylabel("Normalized deviation"); econ(a)
ax[0, 0].set_xlim(0, 23); ax[0, 0].set_xticks([0, 4, 8, 12, 16, 20, 23]); ax[0, 0].set_xlabel("Hour (UTC)")
ax[0, 0].set_title("(a) Intraday pattern", loc="left", color="#2f2f2f", pad=10)
ax[0, 1].axvspan(4.5, 6.5, color="#000000", alpha=0.045, lw=0); ax[0, 1].set_xlim(0, 6); ax[0, 1].set_xticks(range(7)); ax[0, 1].set_xticklabels(DAYS)
ax[0, 1].set_title("(b) Weekly pattern", loc="left", color="#2f2f2f", pad=10)
# C and D
line_style = {"volume": (COLOR_VOL, "-", 1.6), "occurrence": (COLOR_OCC, ":", 1.9), "intensity": (COLOR_INT, "--", 1.6)}
for a, key, title in ((ax[1, 0], "raw", "(c) Autocorrelation"), (ax[1, 1], "no_cal", "(d) Autocorrelation without the hour and day pattern")):
    for name, v in F[key].items():
        color, ls, lw = line_style[name]; a.plot(range(1, NL + 1), v, color=color, ls=ls, lw=lw, zorder=3)
    a.set_xlim(1, NL); a.set_ylim(-0.1, 0.8); a.set_xticks([1, 24, 48, 72, 96, 120, 144, 168]); econ(a, xgrid=False)
    for k, lag in enumerate(range(24, NL + 1, 24), start=1):
        a.axvline(lag, color=SPINE, lw=0.8, ls=(0, (2, 3)), alpha=0.9, zorder=1); a.text(lag + 1.5, 0.76, f"{k}d", ha="left", va="top", color="#888888", fontsize=7)
    a.axhline(0, color=SPINE, lw=0.8, ls=(0, (2, 3)), alpha=0.8, zorder=1); a.set_xlabel("Lag (hours)"); a.set_title(title, loc="left", color="#2f2f2f", pad=10)
ax[1, 0].set_ylabel("Autocorrelation")
from matplotlib.lines import Line2D
H = [Line2D([], [], color=c, ls=l, lw=w) for c, l, w in line_style.values()]
fig.legend(H, ["log volume", r"occurrence $D_t$", r"intensity $\iota_t$ (hours with a drop)"],
           loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
for a in ax.flat: a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}".replace("-", "−")))
save(fig, "volume_seasonality")
res = dict(acf_intensity_net_of_volume_no_cal=dict(lag1=float(F_resid[0]), lag24=float(F_resid[23])), peak_hour=dict(volume=int(ph["vol"].idxmax()), intensity=int(ph["int"].idxmax()), occurrence=int(ph["occ_pp"].idxmax())),
           occurrence_amplitude_pp=float(ph["occ_pp"].max() - ph["occ_pp"].min()), weekend=dict(vol=float(pw.loc[[5, 6], "vol"].mean()), int=float(pw.loc[[5, 6], "int"].mean()), occ_pp=float(pw.loc[[5, 6], "occ_pp"].mean())),
           acf={c: {n: dict(lag1=float(v[0]), lag24=float(v[23]), lag168=float(v[167])) for n, v in F[c].items()} for c in F}, regression_iota_logV=dict(slope=float(b[0]), intercept=float(b[1])))


ref = json.load(open(RES_EXPERIMENTS/"seasonality_v4.json"))
diff = max(abs(res["acf"][c][n][k] - ref["acf"][c][n][k]) for c in res["acf"] for n in res["acf"][c] for k in ("lag1", "lag24", "lag168"))
ok = diff < 1e-10 and res["peak_hour"] == ref["peak_hour"] and abs(res["occurrence_amplitude_pp"] - ref["occurrence_amplitude_pp"]) < 1e-10
print("ANCHOR against seasonality_v4.json: largest difference in the ACF", diff, "| peaks", res["peak_hour"], "| ok", ok)
if not ok: raise SystemExit("ANCHOR DOES NOT MATCH — STOP")
json.dump(res, open(OUT/"volume_seasonality.json", "w"), indent=1, ensure_ascii=False); print("ok")
