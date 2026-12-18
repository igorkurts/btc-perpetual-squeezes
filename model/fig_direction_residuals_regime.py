# -*- coding: utf-8 -*-
"""Figures of part 2. Descriptive; nothing is estimated.
F1 direction: the turning point up close and the hit rate compared with the mean. F2 residuals: QQ with a heat map of the cascade hours. F3 chain in circles.
F4 the three states in candles. Usage: python fig_direction_residuals_regime.py [f1 f2 f3 f4] (no argument: all)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle, FancyArrowPatch, Rectangle
from matplotlib import colors as mcolors
from matplotlib.ticker import FuncFormatter
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from thesis_style import apply_thesis_style, PALETTE
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from paths import COMMON, DATA_BTC, DATA, RES_EXPERIMENTS, RES_MODEL, OUTPUTS_JSON, output_dir
fmt = lambda v, nd=1: f"{v:.{nd}f}".replace("-", "−")
GREEN, RED, INK = "#2E7D32", "#C62828", PALETTE["ink"]
OUTJ = OUTPUTS_JSON/"figures_part2.json"; RES = json.load(open(OUTJ)) if OUTJ.exists() else {}

def f1():
    J = json.load(open(RES_MODEL/"direction_catalog.json"))["catalog_357"]; T = J["traj"]; ntr = J["n_train"]
    y = np.array(T["y"]); B = {k: np.array(T[k]) for k in ("kalman", "tstudent", "smoother")}; n = len(y)
    # unrounded x (the JSON keeps 3 decimals; one training cascade becomes 0.000): recomputed as in direction_catalog.py
    sys.path.insert(0, str(COMMON)); from _shared import load_real
    df = load_real(); ev = pd.read_csv(DATA/"funding_inputs/catalog/metadata/squeeze_events.csv", parse_dates=["event"]).sort_values("event").reset_index(drop=True)
    ev["fz24"] = [df["fz24"].get(t, np.nan) for t in ev.event]; ev = ev.dropna(subset=["fz24"]).reset_index(drop=True); x = ev.fz24.values
    if len(x) != n or np.abs(np.round(x, 3) - np.array(T["x"])).max() > 1e-9: raise SystemExit("F1: recomputed x does not match the JSON — STOP")
    maj = -1.0 if (y[:ntr] == -1).mean() > 0.5 else 1.0
    hit = {"mean (always longs)": y == maj, **{k: np.sign(B[k]*x) == y for k in B}}
    k_ = {name: (int(h[:ntr].sum()), int(h[ntr:].sum())) for name, h in hit.items()}
    expected = {"kalman": (J["acc_train"]["kalman"]["k"], J["acc_test"]["kalman"]["k"]), "tstudent": (J["acc_train"]["tstudent"]["k"], J["acc_test"]["tstudent"]["k"]),
           "smoother": (J["acc_train"]["smoother"]["k"], J["acc_test"]["smoother"]["k"])}
    print("F1 ANCHOR (training, test):", k_, "| JSON:", expected)
    if any(k_[k] != expected[k] for k in expected) or k_["mean (always longs)"] != (187, 24): raise SystemExit("F1: ANCHOR DOES NOT MATCH — STOP")
    apply_thesis_style(); fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.75, 1]}, layout="constrained")
    a = ax[0]; i0 = ntr - 40; e = np.arange(i0, n); xe = e - ntr + 0.5
    a.axvspan(0, n - ntr, color=PALETTE["squeeze_viz"], alpha=0.13, lw=0); a.axhline(0, color="#777", lw=0.8); a.axvline(0, color=RED, ls="--", lw=1.2)
    a.plot(xe, B["smoother"][e], color=PALETTE["return"], lw=2.0, ls="--"); a.plot(xe, B["kalman"][e], color=PALETTE["kalman_normal"], lw=1.6)
    h = hit["kalman"][e]
    a.scatter(xe[h], B["kalman"][e][h], s=26, color=GREEN, zorder=4, lw=0); a.scatter(xe[~h], B["kalman"][e][~h], s=30, marker="v", color=RED, zorder=4, lw=0)
    a.set_xlim(xe.min() - 1, xe.max() + 1); a.set_xlabel("Cascades before (−) and after (+) the start of the test period (04 Jul 2025)"); a.set_ylabel("Coefficient β")
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v, 1))); a.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v, 0)))
    a.set_title("(a) The last 40 training cascades and the 39 test cascades", loc="left")
    H = [Line2D([], [], color=PALETTE["kalman_normal"], lw=1.6), Line2D([], [], color=PALETTE["return"], lw=2.0, ls="--"), Line2D([], [], color=GREEN, marker="o", ls="none", ms=5),
         Line2D([], [], color=RED, marker="v", ls="none", ms=5), Patch(color=PALETTE["squeeze_viz"], alpha=0.3)]
    a.legend(H, ["Filter (past only)", "Smoother (uses the future)", "Filter hit", "Filter miss", "Test"], loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, frameon=False, fontsize=9)
    a = ax[1]; names = ["mean (always longs)", "kalman", "tstudent", "smoother"]; tick_lab = ["Mean", "Gaussian\nfilter", "Student t\nfilter", "Smoother"]
    xx = np.arange(4); w = 0.38
    for j, (sp, nn, hatch, col) in enumerate((("training", ntr, "", "#c4c7cc"), ("test", n - ntr, "///", PALETTE["return"]))):
        v = [100*k_[nm][j]/nn for nm in names]
        bars = a.bar(xx + (j - 0.5)*w, v, w, color=col, edgecolor="white" if not hatch else INK, hatch=hatch, lw=0.6, label=f"{sp.capitalize()} ({nn} cascades)")
        for b_, vv, nm in zip(bars, v, names): a.text(b_.get_x() + b_.get_width()/2, vv + 1, f"{vv:.0f}", ha="center", va="bottom", fontsize=8.5)
    a.axhline(50, color=INK, ls="--", lw=1.1, label="Chance (50%)")
    a.set_xticks(xx); a.set_xticklabels(tick_lab, fontsize=9); a.set_ylim(0, 85); a.set_ylabel("Directional hit rate (%)"); a.set_title("(b) Hit rate compared with the mean", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, frameon=False, fontsize=9)
    out = output_dir("direction"); fig.savefig(out/"direction_turning_point.pdf", bbox_inches="tight"); fig.savefig(out/"direction_turning_point.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F1"] = dict(hits_train_test=k_, n=[ntr, n - ntr], most_common_side_train="longs" if maj == -1 else "shorts",
                     frac_longs=[float((y[:ntr] == -1).mean()), float((y[ntr:] == -1).mean())])

def f2():
    sys.path.insert(0, str(COMMON))
    from _shared import load_real, fit_rw_hyper
    from scipy.stats import t as student, norm, probplot
    from statsmodels.stats.diagnostic import acorr_ljungbox
    df = load_real(); m = np.isfinite(df["ret"].values) & np.isfinite(df["fz24"].values)
    y = df["ret"].values[m]; x = df["fz24"].values[m]; tr = df["tr"].values[m]; dts = pd.DatetimeIndex(df.index[m])
    se, sn, _ = fit_rw_hyper(y[tr], x[tr])
    b = 0.0; P = sn**2; z = np.empty(len(y))                       # same kalman_rw_z as in direction_residual_diagnostics.py
    for t in range(len(y)):
        bp = b; Pp = P + sn**2; F = x[t]**2*Pp + se**2; e_ = y[t] - bp*x[t]; z[t] = e_/np.sqrt(F); K = Pp*x[t]/F; b = bp + K*e_; P = Pp*(1 - K*x[t])
    fin = np.isfinite(z); z, tr, dts = z[fin], tr[fin], dts[fin]
    Q = float(acorr_ljungbox(z[tr]**2, lags=[10], return_df=True)["lb_stat"].iloc[0]); print("F2 ANCHOR: n", len(z), "Q", round(Q, 1))
    if len(z) != 17331 or abs(Q - 1473.6) > 0.1: raise SystemExit("F2: ANCHOR DOES NOT MATCH — STOP")
    nu, _, sc = student.fit(z[tr], floc=0.0)
    C = pd.read_csv(RES_EXPERIMENTS/"cascade_catalog.csv", parse_dates=["start", "end"])
    hours = set()
    for r in C.itertuples(): hours.update(pd.date_range(r.start.floor("h"), (r.end - pd.Timedelta(minutes=5)).floor("h"), freq="h"))
    in_casc = np.array([d in hours for d in dts]); base = in_casc.mean()
    order = np.argsort(z); band = np.empty(len(z), int); band[order] = (np.arange(len(z))*50)//len(z)
    frac = np.array([in_casc[band == k].mean() for k in range(50)])
    apply_thesis_style(); fig = plt.figure(figsize=(12.4, 6.2)); G = fig.add_gridspec(2, 2, height_ratios=[1, 0.07], hspace=0.42, wspace=0.18)
    dec = (np.argsort(np.argsort(z))*10)//len(z)                                   # decile of each hour (0 = the 10% smallest residuals)
    dist = np.array([in_casc[dec == k].sum() for k in range(10)])/in_casc.sum()*100         # % of all cascade hours in each decile (sums to 100)
    cmap = plt.get_cmap("Reds"); nrm = mcolors.Normalize(vmin=0, vmax=50); dec_col = [cmap(0.08 + 0.92*nrm(v)) for v in dist]
    for j, (dist_, sp, ttl, xl) in enumerate((("norm", (), "(a) Against the Normal", "Theoretical quantiles of the Normal"), ("t", (nu,), f"(b) Against the Student t (ν ≈ {fmt(nu, 1)})", "Theoretical quantiles of the Student t"))):
        a = fig.add_subplot(G[0, j]); (th, da), _ = probplot(z if dist_ == "norm" else z/sc, dist=dist_, sparams=sp)
        fa = np.sort(dec[np.argsort(z)])                                             # probplot sorts: the i-th is the i-th smallest
        a.scatter(th, da, s=7, c=[dec_col[k] for k in fa], lw=0, zorder=2)
        lim = [min(th.min(), da.min()), max(th.max(), da.max())]; a.plot(lim, lim, "--", color=INK, lw=1.0, zorder=1)
        a.set_title(ttl, loc="left"); a.set_ylabel("Residual quantiles" if j == 0 else ""); a.set_xlabel(xl)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace("-", "−")))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace("-", "−")))
        s_ = fig.add_subplot(G[1, j]); s_.bar(np.arange(10), np.ones(10), width=1.0, color=dec_col, edgecolor="white", lw=1.0); s_.set_xlim(-0.5, 9.5); s_.set_ylim(0, 1)
        for k in range(10): s_.text(k, 0.5, f"{fmt(dist[k], 0)}%", ha="center", va="center", fontsize=9, fontweight="bold", color="white" if nrm(dist[k]) > 0.45 else INK)
        s_.set_yticks([]); s_.set_xticks(range(10)); s_.set_xticklabels([f"{10*k}–{10*k+10}" for k in range(10)], fontsize=7.8); s_.grid(False)
        for sp_ in ("top", "right", "left"): s_.spines[sp_].set_visible(False)
        s_.set_xlabel("Residual deciles, from smallest to largest (%)", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=mcolors.LinearSegmentedColormap.from_list("c", [cmap(0.08), cmap(1.0)]), norm=mcolors.Normalize(0, 50))
    cb = fig.colorbar(sm, ax=fig.axes, orientation="horizontal", fraction=0.035, pad=0.13, aspect=45)
    cb.set_label("Share of the cascade hours that falls in each residual decile (if they were spread evenly: 10% in each)", fontsize=9); cb.outline.set_visible(False)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v, 0) + "%"))
    out = output_dir("residuals"); out.mkdir(exist_ok=True); fig.savefig(out/"qq_heatmap.pdf", bbox_inches="tight"); fig.savefig(out/"qq_heatmap.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F2"] = dict(pct_per_decile=dist.round(2).tolist(), pct_middle_80=float(dist[1:9].sum()), n_hours=int(len(z)), ljung_box=Q, nu=float(nu), cascade_hours=int(in_casc.sum()), frac_mean=float(base), frac_per_band=frac.round(4).tolist(),
                     frac_bottom_2pct=float(frac[0]), frac_top_2pct=float(frac[-1]), frac_middle_40_60=float(in_casc[(band >= 20) & (band < 30)].mean()))
    print("F2: cascade hours", int(in_casc.sum()), "mean", round(100*base, 2), "% | tails", round(100*frac[0], 1), round(100*frac[-1], 1), "| middle", round(100*RES["F2"]["frac_middle_40_60"], 2))

def f3():
    H = json.load(open(RES_MODEL/"hmm3_volatile.json")); print("F3: keys", list(H.keys())[:12])
    frac = [0.553, 0.371, 0.075]                                      # stationary distribution
    apply_thesis_style(); fig, a = plt.subplots(figsize=(10.4, 3.9)); a.set_xlim(0, 10); a.set_ylim(0, 4); a.set_aspect("equal"); a.axis("off")
    cx = [1.7, 5.0, 8.3]; cy = 1.9; r = [1.25*np.sqrt(f/frac[0]) for f in frac]; r[2] = max(r[2], 0.78)
    cols = ["#8ab8d8", "#f0b887", "#c9574c"]; names = ["Calm", "Intense", "Volatile"]
    for c, rr, col, nm, j in zip(cx, r, cols, names, range(3)):
        a.add_patch(Circle((c, cy), rr, fc=col, ec="#444", lw=1.3, hatch=["", "", "////"][j]))
        a.text(c, cy, nm, ha="center", va="center", fontsize=13 if j < 2 else 11.5, fontweight="bold", color="#111" if j < 2 else "white",
               bbox=dict(fc=col, ec="none", pad=0.6) if j == 2 else None)
        a.add_patch(FancyArrowPatch((c - 0.35, cy + rr - 0.02), (c + 0.35, cy + rr - 0.02), connectionstyle="arc3,rad=-1.6", arrowstyle="-|>", mutation_scale=13, color="#333", lw=1.3))
    for i in (0, 1):
        x0, x1 = cx[i] + r[i], cx[i + 1] - r[i + 1]
        a.add_patch(FancyArrowPatch((x0 + 0.08, cy + 0.18), (x1 - 0.08, cy + 0.18), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.4))
        a.add_patch(FancyArrowPatch((x1 - 0.08, cy - 0.18), (x0 + 0.08, cy - 0.18), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.4))
    out = output_dir("hmm"); fig.savefig(out/"three_state_chain.pdf", bbox_inches="tight"); fig.savefig(out/"three_state_chain.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F3"] = dict(time_fraction=frac, proportional_area=True, note="radius of the volatile state floored at 0.78 so that the name fits inside (area not proportional only there)")

def f4():
    E = json.load(open(RES_MODEL/"H0_simple_states.json"))["windows"]
    d = pd.read_csv(DATA_BTC/"btc_5m_TRAIN.csv", usecols=["date", "open", "high", "low", "close", "sum_open_interest_value"], parse_dates=["date"]).drop_duplicates("date").set_index("date")
    oid = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close
    apply_thesis_style(); fig, ax = plt.subplots(2, 3, figsize=(12.6, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.10, "wspace": 0.16})
    cols = {"Calm": "#8ab8d8", "Intense": "#f0b887", "Volatile": "#c9574c"}; lims = []
    for j, (name, e) in enumerate(E.items()):
        w = d.loc[pd.Timestamp(e["start"]): pd.Timestamp(e["end"])]; p0 = float(d.close.loc[:pd.Timestamp(e["start"])].iloc[-2]); k = np.arange(len(w))
        a = ax[0, j]
        for kk, (o, h_, l_, c_) in enumerate(zip(*(100*(w[c]/p0 - 1) for c in ("open", "high", "low", "close")))):
            col = GREEN if c_ >= o else RED; a.vlines(kk, l_, h_, color=col, lw=1.0)
            a.add_patch(Rectangle((kk - 0.32, min(o, c_)), 0.64, max(abs(c_ - o), 0.004), fc="white" if c_ >= o else col, ec=col, lw=1.1))
        a.axhline(0, color="#999", lw=0.7); a.set_title(f"{name}: {pd.Timestamp(e['start']):%d %b %Y, %H:%M}", loc="left", fontsize=10.5, pad=8)
        lims.append((100*(w.low/p0 - 1)).min()); lims.append((100*(w.high/p0 - 1)).max())
        b = ax[1, j]; o0 = float(oid.loc[:pd.Timestamp(e["start"])].iloc[-2]); ct = 100*(oid.loc[w.index]/o0 - 1)
        b.axhline(0, color="#999", lw=0.7); b.plot(k, ct.values, color=INK, lw=1.6, marker="s", ms=3)
        b.set_xticks([0, 6, 11]); b.set_xticklabels(["0", "30", "55"]); b.set_xlabel("Minutes since the start")
    lo, hi = min(lims) - 0.1, max(lims) + 0.1
    for a in ax[0]: a.set_ylim(lo, hi); a.set_xlim(-0.8, 11.8); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v, 1)))
    blo = min(a.get_ylim()[0] for a in ax[1]); bhi = max(a.get_ylim()[1] for a in ax[1])
    for b in ax[1]: b.set_ylim(blo, bhi); b.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v, 1)))
    ax[0, 0].set_ylabel("Price (%)"); ax[1, 0].set_ylabel("Open\ninterest (%)")
    H = [Rectangle((0, 0), 1, 1, fc="white", ec=GREEN), Rectangle((0, 0), 1, 1, fc=RED, ec=RED), Line2D([], [], color=INK, marker="s", ms=4)]
    fig.legend(H, ["Up candle", "Down candle", "Deflated open interest, since the start"], loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=3, frameon=False, fontsize=9.2)
    out = output_dir("hmm"); fig.savefig(out/"states_in_candles.pdf", bbox_inches="tight"); fig.savefig(out/"states_in_candles.png", bbox_inches="tight", dpi=180); plt.close(fig)
    RES["F4"] = dict(windows=E)

if __name__ == "__main__":
    which = sys.argv[1:] or ["f1", "f2", "f3", "f4"]
    for q in which: globals()[q]()
    OUTJ.parent.mkdir(parents=True, exist_ok=True)
    json.dump(RES, open(OUTJ, "w"), indent=1, ensure_ascii=False); print("ok", which)
