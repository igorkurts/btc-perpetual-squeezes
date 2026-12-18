# -*- coding: utf-8 -*-
"""fig_three_phases.py — the three-strip figure (Part 2).

Three stacked layers, aligned by the same squeeze-hours on the x axis, with the
two phase boundaries (+3.5 → −3.5 → 0) as vertical lines crossing everything:

  (top)     uniform intensity (teal) — the regime stays observable (99.97%) in the 3 phases.
  (middle)  true β in steps (dashed) + POSTERIOR β of the online filter (trajectory);
            each point marks the one-step-ahead prediction (from the PRIOR): green square = hit
            the sign of the return, red circle = missed.
  (bottom)  bars of the directional hit rate by method × phase — fixed, online, informed —
            Monte Carlo means (three_phases_mc.csv), chance (50%) dotted.

Series = the deterministic transformation of Part 1 (no new draws).
Annotated scores = numbers of the MONTE CARLO of Part 1 (stable), not of the single realization.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import ListedColormap
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))                  # canonical_synthetic.py
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import RES_EXPERIMENTS, OUTPUTS  # noqa: E402
import canonical_synthetic as cs  # noqa: E402

OUT_PDF = OUTPUTS / "figures" / "synthetic"
OUT_PNG = OUTPUTS / "figures-png" / "synthetic"
RES = RES_EXPERIMENTS / "synthetic"
OUT_PDF.mkdir(parents=True, exist_ok=True); OUT_PNG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({"figure.dpi": 130, "savefig.dpi": 240, "font.size": 10.5,
                     "axes.spines.top": False, "axes.spines.right": False})
TEAL, INK, BLUE, LAT, REF = "#16a085", "#2c3e50", "#1f4e79", "#9aa0a6", "#555555"
GREEN, RED = "#27ae60", "#c0392b"

# MC scores (Part 1): (phase1, phase2, phase3) by method
# names: fixed (= frozen/blind in other scripts) · online · informed (= oracle)
MC = {"fixed":     (79.8, 19.0, 50.8),
      "online":    (74.0, 73.6, 48.8),
      "informed":  (79.8, 81.0, 50.0)}


def episodes(s):
    e = np.diff(np.concatenate(([0], s, [0]))); return np.where(e == 1)[0], np.where(e == -1)[0]


def partition3(s):
    st, en = episodes(s); dur = en - st; cum = np.cumsum(dur); tot = dur.sum(); best = None
    for i in range(len(st) - 2):
        for j in range(i + 1, len(st) - 1):
            g = [cum[i], cum[j] - cum[i], tot - cum[j]]; sc = max(abs(x - tot / 3) for x in g)
            if best is None or sc < best[0]: best = (sc, i, j)
    _, i, j = best
    return int(st[i + 1]), int(st[j + 1])


def build():
    s = cs.generate_regime(); funding = cs.generate_funding(); intens = cs.generate_intensity(s)
    noise = np.random.default_rng(cs.SEED_RETURN).standard_normal(len(s))   # SAME canonical noise
    b1, b2 = partition3(s)                                                    # phase boundaries
    h = np.arange(len(s)); phase = np.ones(len(s), int); phase[h >= b1] = 2; phase[h >= b2] = 3
    beta_sq = np.where(phase == 1, 3.5, np.where(phase == 2, -3.5, 0.0))
    beta_t = np.where(s == 1, beta_sq, 0.0); sig = np.where(s == 1, cs.SIG_SQUEEZE, cs.SIG_CALM)
    r3 = beta_t * funding + sig * noise
    hs = np.where(s == 1)[0]                                                 # 77 squeeze-hours
    return dict(phase_sq=phase[hs], intens_sq=intens[hs], fund=funding[hs], r=r3[hs],
                bt=np.where(phase[hs] == 1, 3.5, np.where(phase[hs] == 2, -3.5, 0.0)))


def predictions(d):
    fund, r, bt, phase_sq = d["fund"], d["r"], d["bt"], d["phase_sq"]
    truth = np.sign(r)
    # fixed (= frozen): β of phase 1 (sign +) -> predicts sign(funding)
    m1 = phase_sq == 1; bfroz = (fund[m1] @ r[m1]) / (fund[m1] @ fund[m1])
    hit_c = (np.sign(bfroz * fund) == truth).astype(int)
    # online: one-step-ahead PRIOR (prediction) + POSTERIOR (trajectory), continuous filter
    beta = 0.0; P = 10.0; Q = 0.5; R = 1.0
    pred = np.empty(len(fund)); post = np.empty(len(fund))
    for k in range(len(fund)):
        bp = beta; Pp = P + Q; pred[k] = np.sign(bp * fund[k])               # <- prior, without r_k
        S = fund[k] ** 2 * Pp + R; K = Pp * fund[k] / S
        beta = bp + K * (r[k] - bp * fund[k]); P = (1 - K * fund[k]) * Pp; post[k] = beta
    hit_o = (pred == truth).astype(int)
    # informed (= oracle): sign(β_phase·funding); phase 3 (β=0) degenerates to the raw bet (sign funding) = chance
    pred_or = np.where(bt != 0, np.sign(bt * fund), np.sign(fund))
    hit_or = (pred_or == truth).astype(int)
    return dict(bfroz=bfroz, post=post, hit_c=hit_c, hit_o=hit_o, hit_or=hit_or)


def main():
    d = build(); p = predictions(d)
    phase_sq = d["phase_sq"]; nsq = len(phase_sq)
    n1 = int((phase_sq == 1).sum()); n2 = int((phase_sq == 2).sum()); n3 = int((phase_sq == 3).sum())
    x = np.arange(nsq); cut1, cut2 = n1 - 0.5, n1 + n2 - 0.5
    centers = [n1 / 2, n1 + n2 / 2, n1 + n2 + n3 / 2]
    flab = ["Phase 1", "Phase 2", "Phase 3"]
    # Monte Carlo means (268 worlds) for panel (c)
    mc = np.loadtxt(RES / "three_phases_mc.csv", delimiter=",", skiprows=1)
    fixed_m, onl_m, informed_m = mc[:, 0:3].mean(0), mc[:, 3:6].mean(0), mc[:, 6:9].mean(0)

    # STRONG colors + redundancy of shape/dash/tone (readable in color and in B&W)
    G, R = "#2e9e3f", "#d62828"          # hit (green square) / miss (red circle)
    TRUE_C, ONL = "#8a8a8a", "#1f4e79"     # true β (dashed) / online β (solid blue)

    fig = plt.figure(figsize=(12.6, 9.3))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.52, 1.3, 1.0], hspace=0.45)
    axA = fig.add_subplot(gs[0]); axB = fig.add_subplot(gs[1], sharex=axA)
    axC = fig.add_subplot(gs[2])
    axA.set_xlim(-0.5, nsq - 0.5)

    def background(ax):                       # separates the phases (B&W-safe): alternating gray + lines
        ax.axvspan(-0.5, cut1, color="#f3f3f3", lw=0, zorder=0)
        ax.axvspan(cut2, nsq - 0.5, color="#f3f3f3", lw=0, zorder=0)
        for cc in (cut1, cut2):
            ax.axvline(cc, color="#555555", lw=1.2, zorder=1)

    # ---------- (a) intensity ----------
    background(axA)
    axA.vlines(x, 0, d["intens_sq"], color="#16a18a", lw=1.3, alpha=0.85, zorder=2)
    axA.plot(x, d["intens_sq"], "o", color="#0e6e5c", ms=3.0, zorder=3)
    axA.set_ylim(0, d["intens_sq"].max() * 1.32); axA.set_ylabel("intensity", fontsize=9.5)
    axA.set_title("(a) TEST B — regime detection: 99.97% (works)", loc="left", fontsize=10.5)
    for c, lb in zip(centers, flab):
        axA.text(c, d["intens_sq"].max() * 1.10, lb, ha="center", va="bottom",
                 fontsize=10.5, color=INK, fontweight="bold")
    plt.setp(axA.get_xticklabels(), visible=False)

    # ---------- (b) β + recoverable sign (marker = one-step-ahead prediction) ----------
    background(axB); axB.axhline(0, color="#cccccc", lw=0.8, zorder=1)
    axB.step(x, d["bt"], where="mid", color=TRUE_C, ls="--", lw=1.8, zorder=2, label="true β")
    axB.plot(x, p["post"], color=ONL, lw=1.2, zorder=2, label="online β")
    hit = p["hit_o"].astype(bool)
    axB.scatter(x[hit], p["post"][hit], marker="s", s=46, facecolor=G, edgecolor="black",
                linewidths=0.6, zorder=4, label="hit")
    axB.scatter(x[~hit], p["post"][~hit], marker="o", s=42, facecolor=R, edgecolor="black",
                linewidths=0.6, zorder=4, label="miss")
    axB.set_ylim(-6.6, 5.6); axB.set_ylabel("direction β", fontsize=9.5)
    axB.set_xlabel("squeeze-hour (in time order)")
    axB.set_title("(b) TEST A — direction: β and the recoverable sign (fair game)", loc="left", fontsize=10.5)
    # legend in the upper-right corner (phase 3 stays low there → no overlap with data), opaque
    leg = axB.legend(frameon=True, fontsize=8.2, loc="upper right", ncol=2, framealpha=1.0)
    leg.get_frame().set_edgecolor("#cccccc")

    # ---------- (c) histogram: hit rate by method × phase (Monte Carlo mean) ----------
    xc = np.arange(3); w = 0.26
    # strong colors WITH distinct luminance (light→dark) so that it also works in B&W
    groups = [("fixed", fixed_m, "#f0b429"), ("online", onl_m, "#2980b9"),
              ("informed", informed_m, "#16505a")]
    for i, (nm, vals, col) in enumerate(groups):
        axC.bar(xc + (i - 1) * w, vals, w, label=nm, color=col, edgecolor="black", linewidth=0.6)
    axC.axhline(50, color="#555555", ls=":", lw=1.5, label="chance (50%)")
    axC.set_xticks(xc)
    axC.set_xticklabels(["Phase 1 (β=+3.5)", "Phase 2 (β=−3.5)", "Phase 3 (β=0)"])
    axC.set_ylim(0, 100); axC.set_ylabel("directional hit rate (%)")
    axC.set_title("(c) TEST A — directional hit rate by method (MC, 268 worlds)",
                  loc="left", fontsize=10.5)
    axC.legend(frameon=False, fontsize=8.6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))

    fig.suptitle("Reversal in three phases — Test A isolates the direction with the regime known",
                 fontsize=12.5, y=0.985)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.93, bottom=0.11, hspace=0.45)
    fig.savefig(OUT_PDF / "direction_reversal.pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / "direction_reversal.png", bbox_inches="tight"); plt.close(fig)
    print("saved: direction_reversal.pdf / .png")
    print(f"  n by phase: {n1}/{n2}/{n3} | MC fixed {fixed_m.round(1)} "
          f"online {onl_m.round(1)} informed {informed_m.round(1)}")


if __name__ == "__main__":
    main()
