# -*- coding: utf-8 -*-
"""Episodes of the volatile state × the rule's cascades. Descriptive; training sample only."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
sys.path.insert(0, str(Path(__file__).resolve().parent)); from rbpf_shared_hmm3 import load
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from thesis_style import apply_thesis_style, PALETTE
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from paths import RES_EXPERIMENTS, RES_MODEL, OUTPUTS_JSON, output_dir; OUTF = output_dir("hmm")
fmt = lambda v, nd=1: f"{v:.{nd}f}".replace("-", "−")
GREEN, RED, INK, VOL, CASC, NEUT = "#2E7D32", "#C62828", PALETTE["ink"], "#c9574c", "#1f4e79", "#9aa0a6"

d = load("_5m"); H = d.index; n = len(H); tr = (d["split"] == "TRAIN").values
OID, PX, V = d["oid"].values, d["close"].values, d["volume"].values
vrel = (d["volume"]/d["volume"].rolling(288, min_periods=144).median().shift(1)).values
Pr = pd.read_csv(RES_MODEL/"probabilities_hmm3_volatile_5m.csv.gz", parse_dates=["date"]).set_index("date").reindex(H); S = Pr.P_volatile.values
C = pd.read_csv(RES_EXPERIMENTS/"cascade_catalog.csv", parse_dates=["start", "end"]); Ct = C[C.split == "TRAIN"].reset_index(drop=True)
ci, cf = H.get_indexer(Ct.start), H.get_indexer(Ct.end - pd.Timedelta(minutes=5)); assert (ci >= 0).all() and (cf >= 0).all()
def measures(a, b):
    Q = 100*(1 - OID[b]/OID[a - 1]); M = 100*abs(PX[b]/PX[a - 1] - 1); Qmax = float(np.nanmax(100*(1 - OID[a:b + 1]/OID[a - 1])))
    return dict(Q=float(Q), M=float(M), dur=5*(b - a + 1), vrel=float(np.nanmean(vrel[a:b + 1])), Qmax=Qmax)
# anchor: recomputed cascades against the catalog
mc = pd.DataFrame([measures(a, b) for a, b in zip(ci, cf)])
dQ, dM = np.nanmax(np.abs(mc.Q - Ct.Q)), np.nanmax(np.abs(mc.M - Ct.M.abs()))
print("ANCHOR training cascades:", len(Ct), "| max |ΔQ|", round(dQ, 4), "| max |ΔM|", round(dM, 4))
if len(Ct) != 318 or dQ > 0.01 or dM > 0.01: raise SystemExit("ANCHOR DOES NOT MATCH — STOP")
# volatile episodes
on = (np.nan_to_num(S) > 0.5) & tr
dd = np.diff(np.r_[0, on.astype(int), 0]); first = np.where(dd == 1)[0]; last = np.where(dd == -1)[0] - 1
in_casc = np.zeros(n, bool)
for a, b in zip(ci, cf): in_casc[a:b + 1] = True
starts = np.zeros(n, bool); starts[ci] = True; cs = np.r_[0, np.cumsum(starts)]
E = []
for a, b in zip(first, last):
    if a == 0: continue
    with_casc = bool(in_casc[a:b + 1].any() or cs[b + 1] - cs[a] > 0)
    E.append(dict(a=int(a), b=int(b), with_casc=with_casc, **measures(a, b)))
E = pd.DataFrame(E); E2 = E[E.dur >= 10]; no_casc = E2[~E2.with_casc].reset_index(drop=True); with_casc = E2[E2.with_casc]
# chance: same duration, start outside volatile episodes and cascades
rng = np.random.default_rng(20261027); free = np.where(tr & ~on & ~in_casc)[0]; free = free[(free > 300) & (free < n - 300)]; Ac = []
for _, e in no_casc.iterrows():
    L = (e.b - e.a)
    for _ in range(50):
        a = int(rng.choice(free)); b = a + L
        if b < n and tr[b] and not on[a:b + 1].any() and not in_casc[a:b + 1].any(): Ac.append(measures(a, b)); break
Ac = pd.DataFrame(Ac)
def summary(df):
    return {k: dict(median=float(df[k].median()), q25=float(df[k].quantile(.25)), q75=float(df[k].quantile(.75))) for k in ("Q", "M", "dur", "vrel")} | dict(n=int(len(df)))
R = dict(cascades=summary(mc), episodes_with_cascade=summary(with_casc), episodes_without_cascade=summary(no_casc), chance=summary(Ac),
         near_05=float(((no_casc.Q >= 0.5) & (no_casc.M >= 0.5)).mean()), net_1=float(((no_casc.Q >= 1) & (no_casc.M >= 1)).mean()),
         chance_near_05=float(((Ac.Q >= 0.5) & (Ac.M >= 0.5)).mean()),
         sensitivity_all_sequences=dict(n=int(len(E)), without=int((~E.with_casc).sum()), near_05=float(((E[~E.with_casc].Q >= 0.5) & (E[~E.with_casc].M >= 0.5)).mean()),
                                               median_Q=float(E[~E.with_casc].Q.median()), median_M=float(E[~E.with_casc].M.median())),
         contracts_fall_without_cascade=float((no_casc.Q > 0).mean()), contracts_fall_chance=float((Ac.Q > 0).mean()),
         started=dict(cascades=float((mc.Qmax >= 0.5).mean()), without=float((no_casc.Qmax >= 0.5).mean()), without_returned=float(((no_casc.Qmax >= 0.5) & (no_casc.Q < 0.5)).mean()),
                      chance=float((Ac.Qmax >= 0.5).mean()), chance_returned=float(((Ac.Qmax >= 0.5) & (Ac.Q < 0.5)).mean()),
                      counts=dict(cascades=[int((mc.Qmax >= 0.5).sum()), int(len(mc))], without=[int((no_casc.Qmax >= 0.5).sum()), int(len(no_casc))],
                                     without_returned=int(((no_casc.Qmax >= 0.5) & (no_casc.Q < 0.5)).sum()), chance=[int((Ac.Qmax >= 0.5).sum()), int(len(Ac))]),
                      # post-hoc descriptive (the hatched part of the figure): what happens to the ones that start
                      among_those_that_started=dict(Qmax_median=float(no_casc[no_casc.Qmax >= 0.5].Qmax.median()), reach_1=float((no_casc[no_casc.Qmax >= 0.5].Qmax >= 1).mean()),
                                                  M_end_ge_1=float((no_casc[no_casc.Qmax >= 0.5].M >= 1).mean())),
                      Qmax_median_cascades=float(mc.Qmax.median())))
AQ = json.load(open(RES_MODEL/"volatile_vs_cascade.json")).get("addendum_near", {})
if AQ:
    print("ANCHOR addendum:", round(R["started"]["without"], 4), AQ["without_started"], "|", round(R["started"]["without_returned"], 4), AQ["without_started_and_returned"], "|", round(R["started"]["chance"], 4), AQ["chance_started"])
    if abs(R["started"]["without"] - AQ["without_started"]) > 1e-9 or abs(R["started"]["chance"] - AQ["chance_started"]) > 1e-9: raise SystemExit("ANCHOR of the addendum DOES NOT MATCH — STOP")
    R["addendum_near"] = AQ
# typical examples
def typical(df):
    lq, lm = np.log(df.Q.clip(lower=1e-3)), np.log(df.M.clip(lower=1e-3)); z = (lq - lq.median())**2 + (lm - lm.median())**2; return int(z.idxmin())
ke, kc = typical(no_casc[no_casc.Q > 0]), typical(mc)
ex_e, ex_c = no_casc.loc[ke], (int(ci[kc]), int(cf[kc]))
R["volatile_example"] = dict(start=str(H[int(ex_e.a)]), end=str(H[int(ex_e.b)]), Q=float(ex_e.Q), M=float(ex_e.M), dur=int(ex_e.dur))
R["cascade_example"] = dict(start=str(H[ex_c[0]]), end=str(H[ex_c[1]]), Q=float(mc.Q[kc]), M=float(mc.M[kc]), dur=int(mc.dur[kc]))
OUTPUTS_JSON.mkdir(parents=True, exist_ok=True); json.dump(R, open(OUTPUTS_JSON/"volatile_vs_cascade.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))

# figure
apply_thesis_style(); fig = plt.figure(figsize=(13.0, 5.6)); G = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[1.5, 1], wspace=0.42, hspace=0.12)
sub = G[:, 0].subgridspec(3, 1, hspace=0.75); groups = ["Cascades (rule)", "Volatile without a cascade", "At random"]; cols = [CASC, VOL, NEUT]; yy = np.arange(3)[::-1]
cm_ = R["started"]; ax = fig.add_subplot(sub[0])
ax.barh(yy[0], 100*cm_["cascades"], color=CASC, height=0.6)
ax.barh(yy[1], 100*cm_["without"], color=VOL, height=0.6)
ax.barh(yy[2], 100*cm_["chance"], color=NEUT, height=0.6)
for y_, v in zip(yy, (cm_["cascades"], cm_["without"], cm_["chance"])): ax.text(100*v + 2, y_, f"{fmt(100*v, 0)}%", va="center", fontsize=9)
ax.set_xlim(0, 125); ax.set_title("(a) Contracts start to exit\n(≥ 0.5% at some point in the episode)", loc="left", fontsize=9.6)
for k, (med, ttl, fm) in enumerate((("M", "Price move (median, %)", lambda v: f"{fmt(v, 2)}%"), ("vrel", "Volume (median, × normal)", lambda v: f"{fmt(v, 1)}×"))):
    ax_ = fig.add_subplot(sub[k + 1]); vals = [R["cascades"][med]["median"], R["episodes_without_cascade"][med]["median"], R["chance"][med]["median"]]
    ax_.barh(yy, vals, color=cols, height=0.6); mx = max(vals)
    for y_, v in zip(yy, vals): ax_.text(v + 0.02*mx, y_, fm(v), va="center", fontsize=9)
    ax_.set_xlim(0, 1.3*mx); ax_.set_title(ttl, loc="left", fontsize=9.6); ax = [ax, ax_][0]
for a_ in fig.axes:
    a_.set_yticks(yy); a_.set_yticklabels(groups, fontsize=8.8); a_.tick_params(axis="x", labelbottom=False, length=0); a_.grid(False)
    for sp_ in ("top", "right", "bottom"): a_.spines[sp_].set_visible(False)
def panel(col, a0, b0, title, clr):
    w = slice(a0 - 7, b0 + 7); p0 = PX[a0 - 1]; o0 = OID[a0 - 1]; idx = np.arange(a0 - 7, b0 + 7)
    ax1 = fig.add_subplot(G[0, col]); ax2 = fig.add_subplot(G[1, col], sharex=ax1)
    ax1.axvspan(a0 - 0.5, b0 + 0.5, color=clr, alpha=0.12, lw=0); ax2.axvspan(a0 - 0.5, b0 + 0.5, color=clr, alpha=0.12, lw=0)
    o_, h_, l_, c_ = (100*(d[k].values[w]/p0 - 1) for k in ("open", "high", "low", "close"))
    for k, (oo, hh, ll, cc) in zip(idx, zip(o_, h_, l_, c_)):
        cc_ = GREEN if cc >= oo else RED; ax1.vlines(k, ll, hh, color=cc_, lw=1.0)
        ax1.add_patch(Rectangle((k - 0.32, min(oo, cc)), 0.64, max(abs(cc - oo), 0.004), fc="white" if cc >= oo else cc_, ec=cc_, lw=1.0))
    ax2.plot(idx, 100*(OID[w]/o0 - 1), color=INK, marker="s", ms=2.5, lw=1.4); ax2.axhline(0, color="#bbb", lw=0.7); ax1.axhline(0, color="#bbb", lw=0.7)
    ax1.set_title(title, loc="left", fontsize=10); ax1.tick_params(axis="x", labelbottom=False)
    ax2.set_xticks([a0 - 1, b0]); ax2.set_xticklabels([f"{H[a0 - 1]:%H:%M}", f"{H[b0]:%H:%M}"])
    for ax in (ax1, ax2): ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v, 1)))
    return ax1, ax2
e1 = panel(1, int(ex_e.a), int(ex_e.b), f"(b) Volatile state without a cascade\n{H[int(ex_e.a)]:%d %b %Y}: contracts −{fmt(ex_e.Q)}%, price {fmt(ex_e.M)}%", VOL)
e2 = panel(2, ex_c[0], ex_c[1], f"(c) Cascade found by the rule\n{H[ex_c[0]]:%d %b %Y}: contracts −{fmt(mc.Q[kc])}%, price {fmt(mc.M[kc])}%", CASC)
e1[0].set_ylabel("Price (%)"); e1[1].set_ylabel("Contracts (%)")
lo = min(e1[0].get_ylim()[0], e2[0].get_ylim()[0]); hi = max(e1[0].get_ylim()[1], e2[0].get_ylim()[1]); [x.set_ylim(lo, hi) for x in (e1[0], e2[0])]
lo = min(e1[1].get_ylim()[0], e2[1].get_ylim()[0]); hi = max(e1[1].get_ylim()[1], e2[1].get_ylim()[1]); [x.set_ylim(lo, hi) for x in (e1[1], e2[1])]
fig.savefig(OUTF/"volatile_vs_cascade.pdf", bbox_inches="tight"); fig.savefig(OUTF/"volatile_vs_cascade.png", bbox_inches="tight", dpi=180); plt.close(fig); print("ok")
