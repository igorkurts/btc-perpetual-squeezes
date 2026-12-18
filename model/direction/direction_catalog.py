# -*- coding: utf-8 -*-
"""Direction by event (Test A of the thesis), on the three event lists: the 15 news-reported squeezes, the 12 corrected ones
and the cascade catalog of the frozen rule.

y = direction (+1 short, -1 long); x = fz24, the funding accumulated over 24 h and standardized (common/_shared.fz_window);
β as a random walk along the event sequence: causal Gaussian filter, RTS smoother, Student t filter and LMS.

Output: outputs/direction/direction_catalog.json (copy to model/results/ when updating)
and the diagnostic plots beta_<list>.{png,pdf}.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA, DATA_SQUEEZES, OUTPUTS
from _shared import load_real, fz_window, kalman_rw, rts_smoother, fit_rw_hyper
OUT = OUTPUTS / "direction"; OUT.mkdir(parents=True, exist_ok=True)
GAMMAS = [float(g) for g in os.environ.get("GAMMAS", "0,0.05,0.1,0.2,0.3,0.5,0.8,1.0,1.5,2.0").split(",")]
NU, SN = 2.45, 0.10

def kalman_rw_t(y, x, se, sn, nu=NU, b0=0.0, vb=4):
    n = len(y); b = b0; P = sn ** 2; bp_ = np.empty(n)
    for t in range(n):
        bp = b; Pp = P + sn ** 2; bp_[t] = bp; e = y[t] - bp * x[t]; w = 1.0
        for _ in range(vb):
            S = x[t] ** 2 * Pp + se ** 2 / w; w = (nu + 1.0) / (nu + e * e / S)
        S = x[t] ** 2 * Pp + se ** 2 / w; K = Pp * x[t] / S; b = bp + K * e; P = Pp * (1 - K * x[t])
    return bp_
def lms(y, x, g, b0):
    m = b0; mp = np.empty(len(y))
    for t in range(len(y)): mp[t] = m; m = m + g * x[t] * (y[t] - x[t] * m)
    return mp
def ci_binom(k, n):
    p = k/n; se = np.sqrt(p*(1-p)/n); return (round(100*(p - 1.96*se)), round(100*(p + 1.96*se)))

df = load_real()
LISTS = {"news_15": DATA_SQUEEZES/"metadata/squeeze_events.csv", "corrected_12": DATA/"funding_inputs/corrected/metadata/squeeze_events.csv",
          "catalog_357": DATA/"funding_inputs/catalog/metadata/squeeze_events.csv"}
RES = {}
for name, csv_path in LISTS.items():
    ev = pd.read_csv(csv_path, parse_dates=["event"]).sort_values("event").reset_index(drop=True)
    ev["dir"] = np.where(ev.type == "short", 1, -1); ev["fz24"] = [df["fz24"].get(t, np.nan) for t in ev.event]; ev = ev.dropna(subset=["fz24"]).reset_index(drop=True)
    x = ev.fz24.values; y = ev.dir.values.astype(float); tr = (ev.split == "TRAIN").values; te = ~tr; turn = int(te.argmax()); nT = int(te.sum())
    # (a) static rule of the training sample
    sign_tr = np.sign(ev[tr].query("dir==1").fz24.mean() - ev[tr].query("dir==-1").fz24.mean()); hit_a = (np.where(sign_tr*x > 0, 1, -1) == y)
    # β by split (LS without intercept) and standard error
    def ols(m): b = float((x[m]*y[m]).sum()/(x[m]**2).sum()); r = y[m] - b*x[m]; se_b = float(np.sqrt((r**2).sum()/(m.sum()-1)/(x[m]**2).sum())); return b, se_b
    b_tr, se_tr = ols(tr); b_te, se_te = ols(te); seR = float(np.sqrt(np.mean((y[tr] - b_tr*x[tr])**2)))
    # (b) Gaussian filter, (c) smoother, (d) Student t, (b') hyperparameters by ML on the training sample
    bN = kalman_rw(y, x, seR, SN, b0=b_tr)["bp"]; S = rts_smoother(y, x, seR, SN, b0=b_tr); bs = S["bs"]; bT = kalman_rw_t(y, x, seR, SN, b0=b_tr)
    se_ml, sn_ml, _ = fit_rw_hyper(y[tr], x[tr]); bML = kalman_rw(y, x, se_ml, sn_ml, b0=b_tr)["bp"]
    hit = {"static": hit_a, "kalman": np.sign(bN*x) == y, "smoother": np.sign(bs*x) == y, "tstudent": np.sign(bT*x) == y, "kalman_ML": np.sign(bML*x) == y}
    def acc(h, m): k = int(h[m].sum()); n = int(m.sum()); return dict(acc=round(100*k/n), k=k, n=n, ci=ci_binom(k, n))
    def turns(b):   # test events until the predicted β crosses b_tr − 2·se_tr (leaves the training level in the negative direction) or changes sign
        lim = b_tr - 2*se_tr; p = [k for k in range(turn, len(b)) if (b[k] < lim) or (np.sign(b[k]) != np.sign(b_tr) and b_tr != 0)]; return (p[0] - turn + 1) if p else None
    sweep = {}
    for g in GAMMAS:
        mp = lms(y, x, g, b_tr); h = np.sign(mp*x) == y; sweep[str(g)] = [round(100*float(h[tr].mean())), round(100*float(h[te].mean()))]
    RES[name] = dict(n_train=int(tr.sum()), n_test=nT, turning_point_date=str(ev.event[turn].date()), beta_train=round(b_tr, 3), se_train=round(se_tr, 3), beta_test=round(b_te, 3), se_test=round(se_te, 3),
                     beta_smoother_train_median=round(float(np.median(bs[tr])), 3), beta_smoother_test_median=round(float(np.median(bs[te])), 3),
                     hyper_ML=dict(se=round(float(se_ml), 3), sn=round(float(sn_ml), 4)), se_R=round(seR, 3), sn=SN,
                     acc_test={k: acc(h, te) for k, h in hit.items()}, acc_train={k: acc(h, tr) for k, h in hit.items()},
                     turns_test={"kalman": turns(bN), "tstudent": turns(bT), "kalman_ML": turns(bML), "smoother": turns(bs)}, sweep_gamma=sweep,
                     traj=dict(dates=[str(d.date()) for d in ev.event], y=y.tolist(), x=np.round(x, 3).tolist(), kalman=np.round(bN, 4).tolist(), smoother=np.round(bs, 4).tolist(), tstudent=np.round(bT, 4).tolist(), kalman_ML=np.round(bML, 4).tolist()))
    # figure: path of β (filter, t, smoother) with hit/miss, turning point marked
    plt.style.use("seaborn-v0_8-whitegrid"); plt.rcParams.update({"font.family": "serif", "font.size": 10, "savefig.dpi": 220, "savefig.facecolor": "white"})
    fig, ax = plt.subplots(2, 1, figsize=(12.4, 7.2), layout="constrained", sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
    xe = np.arange(len(y)); a = ax[0]; a.axvspan(turn - 0.5, len(y) - 0.5, color="#f3e6c8", alpha=0.5, lw=0); a.axhline(0, color="k", lw=0.6)
    a.plot(xe, bN, color="#2f2f2f", lw=1.6); a.plot(xe, bT, color="#F28E2B", lw=1.2); a.plot(xe, bs, color="#1F77B4", lw=1.6, ls=(0, (4, 2)))
    a.plot(xe, bML, color="#9aa0a6", lw=1.0)
    a.set_ylabel(r"predicted $\beta_t$"); a.set_title(f"Panel A — {name}: β along the event sequence (turning point = {ev.event[turn].date():%d %b %Y})", loc="left", fontweight="bold")
    b = ax[1]; hk = hit["kalman"]; b.scatter(xe[hk], np.ones(hk.sum()), s=14, color="#2E7D32", marker="o"); b.scatter(xe[~hk], np.zeros((~hk).sum()), s=18, color="#C62828", marker="v")
    b.axvspan(turn - 0.5, len(y) - 0.5, color="#f3e6c8", alpha=0.5, lw=0); b.set_yticks([0, 1]); b.set_yticklabels(["miss", "hit"]); b.set_xlabel("event (chronological order)"); b.set_title("Panel B — directional hits of the causal Gaussian filter", loc="left", fontweight="bold")
    for a_ in ax: a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)
    fig.legend([Line2D([], [], color="#2f2f2f", lw=1.6), Line2D([], [], color="#F28E2B", lw=1.2), Line2D([], [], color="#1F77B4", lw=1.6, ls=(0, (4, 2))), Line2D([], [], color="#9aa0a6", lw=1.0), plt.Rectangle((0, 0), 1, 1, color="#f3e6c8")],
               ["Gaussian filter (s_n = 0.10)", "Student t filter (ν = 2.45)", "RTS smoother (uses the future)", "Gaussian filter, (s_e, s_n) by ML on training", "test"], loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    fig.savefig(OUT/f"beta_{name}.png", bbox_inches="tight"); fig.savefig(OUT/f"beta_{name}.pdf", bbox_inches="tight"); plt.close(fig)
    r = RES[name]; print(f"\n=== {name}: training {r['n_train']} | test {r['n_test']} | turning point {r['turning_point_date']}")
    print(f"  β training {r['beta_train']:+.3f} ± {r['se_train']:.3f} | β test {r['beta_test']:+.3f} ± {r['se_test']:.3f} | smoother: training median {r['beta_smoother_train_median']:+.3f}, test {r['beta_smoother_test_median']:+.3f} | ML: se {r['hyper_ML']['se']}, sn {r['hyper_ML']['sn']}")
    print("  hit rate on the TEST:", {k: f"{v['acc']}% [{v['ci'][0]}–{v['ci'][1]}] ({v['k']}/{v['n']})" for k, v in r["acc_test"].items()})
    print("  hit rate on the TRAINING:", {k: f"{v['acc']}%" for k, v in r["acc_train"].items()}); print("  turns (test events until it leaves the training level):", r["turns_test"])
    print("  LMS γ → [training, test]:", r["sweep_gamma"])
(OUT/"direction_catalog.json").write_text(json.dumps(RES, indent=1, ensure_ascii=False, default=float))
