# -*- coding: utf-8 -*-
"""regime_figures.py — particle filter without × with a regime (boat on the river).

Writes to ``OUTPUTS/theory/particle_filter``:

    pf_regime_switching.pdf/.png   update at t = 8, one step after the storm begins
    pf_regime.gif           without a regime × with a regime side by side, t = 0 … 9

Scenario: an S-shaped river with an island; storm at t = 7; two filters (the one
without a regime only knows the calm current; the one with a regime carries the calm/storm state
with switching probability 0.06).
  * the storm current is stronger than the calm one (2.51 against 2.0 per step) and pushes the
    boat back upriver, to the west-northwest;
  * the calm current is 2.0 per step, so the calm particles do not reach the end of the river
    (x = 20) and the GPS, not the map, is what reveals the storm;
  * the two filters use the same noise (common random numbers, seed 11): the same propagation
    noise, the same draws for the switches and for the resampling, the same jitter.
The ``check`` mode compares the numbers with stored anchor values and prints, at each t, the
filtered P(storm), the same probability computed from the GPS alone (without the map), and
how many calm and storm particles are alive or past the end of the river.

Visual encoding (the same in the static figure and in the GIF):
  * color/shape = regime of the particle (calm: ● blue; storm: ▲ red);
  * opacity = relative weight of the particle (opacity bars with label);
  * gray × = particle on land (zero weight); trace in the color of the regime = propagation;
  * arrows over the water = river current (blue to the east in the calm; red, longer, in the
    storm: the length is proportional to the strength of the current); darker water = storm.

The figure is drawn at print width (7 in. → \\textwidth = 152 mm) and saved with a fixed size;
PDF and PNG at 300 dpi. The GIF is 1800 px wide.

Usage:
    python regime_figures.py            -> check + figure + GIF
    python regime_figures.py figure     -> only pf_regime_switching
    python regime_figures.py gif        -> only pf_regime.gif
    python regime_figures.py check      -> anchor numbers
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))  # noqa: E501
from paths import MPL_CACHE, OUTPUTS  # noqa: E402

import os  # noqa: E402
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.legend_handler import HandlerPatch, HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator  # noqa: E402

from figure_style import apply_style, clean_axis, PALETTE  # noqa: E402

OUT = OUTPUTS / "theory" / "particle_filter"

# =============================================================================
# 1. WORLD AND SCENARIO
# =============================================================================
WORLD_LIMITS = {"x_min": 0, "x_max": 20, "y_min": 0, "y_max": 15}
N_PARTICLES = 800
SIGMA_SENSOR = 0.9

SEED_WORLD, SEED_INIT, SEED_FILTERS = 158, 5, 11
T, T_STORM = 10, 7
CALM = np.array([2.0, 0.0])          # calm current: east, downriver
STORM = np.array([-2.2, 1.2])        # storm: stronger, back upriver (west-northwest)
SIG_PROC = 0.10
SIG_PROP = 0.30
JITTER = 0.12
P_SWITCH = 0.06
FRAC_STORM0 = 0.10
ESS_THRESH = 0.5
PRIOR_RADIUS = 2.2
T_FIG = T_STORM + 1                  # instant of the static figure


def winding_river_map(x, y):
    """S-shaped river (half-width 4) with an island; outside the world [0,20]×[0,15] is land."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    channel = np.abs(y - (7.5 + 3.0 * np.sin(x / 3.0))) < 4.0
    island = ((x - 12.0) ** 2 + (y - 5.5) ** 2) < 1.5 ** 2
    outside = (x < WORLD_LIMITS["x_min"]) | (x > WORLD_LIMITS["x_max"]) | \
              (y < WORLD_LIMITS["y_min"]) | (y > WORLD_LIMITS["y_max"])
    return channel & ~island & ~outside


rng_world = np.random.default_rng(SEED_WORLD)
truth = np.zeros((T, 2))
truth[0] = [2.0, 8.0]
true_regime = np.zeros(T, int)
for _t in range(1, T):
    true_regime[_t] = 0 if _t < T_STORM else 1
    _drift = CALM if true_regime[_t] == 0 else STORM
    truth[_t] = truth[_t - 1] + _drift + rng_world.normal(0, SIG_PROC, 2)
obs = truth + rng_world.normal(0, SIGMA_SENSOR, size=(T, 2))
assert winding_river_map(truth[:, 0], truth[:, 1]).all(), "the truth left the water"

# Noise shared by the two filters (common random numbers): the same propagation noise, the same
# draws for the regime switches and for the resampling, the same jitter. The filter without a
# regime does not use the switches.
_rng_filters = np.random.default_rng(SEED_FILTERS)
SWITCH_U = _rng_filters.random((T, N_PARTICLES))
PROP_NOISE = _rng_filters.normal(0, SIG_PROP, (T, N_PARTICLES, 2))
RESAMPLE_U = _rng_filters.random((T, N_PARTICLES))
JITTER_NOISE = _rng_filters.normal(0, JITTER, (T, N_PARTICLES, 2))


def _weights(parts, z):
    """Gaussian likelihood of the GPS × map mask (zero weight on land)."""
    d2 = np.sum((parts - z) ** 2, axis=1)
    w = np.exp(-0.5 * d2 / SIGMA_SENSOR ** 2)
    alive = winding_river_map(parts[:, 0], parts[:, 1])
    w = w * alive
    s = w.sum()
    w = np.ones(len(parts)) / len(parts) if s <= 0 else w / s
    return w, alive


def _prior_cloud(rng):
    """Uniform disk of radius 2.2 around the FIRST GPS reading."""
    r = np.sqrt(rng.uniform(0, 1, N_PARTICLES)) * PRIOR_RADIUS
    a = rng.uniform(0, 2 * np.pi, N_PARTICLES)
    return np.column_stack([obs[0, 0] + r * np.cos(a), obs[0, 1] + r * np.sin(a)])


def run_pf(regime=False):
    """Bootstrap PF with the map; regime=True adds the discrete calm/storm state with
    switching P_SWITCH. Both filters use the same noise (above); the resampling indices are
    stored as well (``idx``), for the animation."""
    init = _prior_cloud(np.random.default_rng(SEED_INIT))
    parts = init.copy()
    s = np.zeros(N_PARTICLES, int)
    if regime:
        s[np.random.default_rng(SEED_INIT).random(N_PARTICLES) < FRAC_STORM0] = 1
    H = {k: [] for k in ("prev", "prop", "w", "alive", "post", "s_prop", "s_post", "est",
                         "pstorm", "resampled", "idx")}
    w_uni = np.ones(N_PARTICLES) / N_PARTICLES
    H["prev"].append(init.copy()); H["prop"].append(init.copy()); H["w"].append(w_uni.copy())
    H["alive"].append(winding_river_map(init[:, 0], init[:, 1]))
    H["post"].append(init.copy()); H["s_prop"].append(s.copy()); H["s_post"].append(s.copy())
    H["est"].append(init.mean(axis=0)); H["pstorm"].append(float(np.mean(s == 1)))
    H["resampled"].append(False); H["idx"].append(None)
    est_prev = H["est"][0]
    for t in range(1, T):
        prev = parts.copy()
        if regime:
            flip = SWITCH_U[t] < P_SWITCH
            s = np.where(flip, 1 - s, s)
            drift = np.where(s[:, None] == 1, STORM, CALM)
        else:
            drift = CALM
        parts = parts + drift + PROP_NOISE[t]
        w, alive = _weights(parts, obs[t])
        est = est_prev.copy() if alive.sum() == 0 else np.sum(parts * w[:, None], axis=0)
        est_prev = est
        ess = 1.0 / np.sum(w ** 2) / N_PARTICLES
        H["prev"].append(prev); H["prop"].append(parts.copy())
        H["w"].append(w.copy()); H["alive"].append(alive.copy())
        H["s_prop"].append(s.copy()); H["est"].append(est)
        H["pstorm"].append(float(np.sum(w[s == 1])) if regime else 0.0)
        if ess < ESS_THRESH:
            cdf = np.cumsum(w)
            idx = np.searchsorted(cdf / cdf[-1], RESAMPLE_U[t], side="right")  # multinomial
            parts = parts[idx] + JITTER_NOISE[t]
            s = s[idx]
            H["resampled"].append(True); H["idx"].append(idx)
        else:
            H["resampled"].append(False); H["idx"].append(None)
        H["post"].append(parts.copy()); H["s_post"].append(s.copy())
    H["est"] = np.array(H["est"])
    H["pstorm"] = np.array(H["pstorm"])
    return H


NOREG = run_pf(regime=False)  # without a regime
REG = run_pf(regime=True)     # with a regime
errN = np.linalg.norm(NOREG["est"] - truth, axis=1)
errR = np.linalg.norm(REG["est"] - truth, axis=1)

YB = np.linspace(0, 15, 40)              # bins of the marginal of y


def _dmax():
    """Common ceiling of the marginal axis: includes the weighted clouds and the
    resampled ones (which appear in the GIF)."""
    m = 0.0
    for t in range(T):
        for F in (NOREG, REG):
            h, _ = np.histogram(F["prop"][t][:, 1], YB, weights=F["w"][t], density=True)
            g, _ = np.histogram(F["post"][t][:, 1], YB, density=True)
            m = max(m, h.max(), g.max())
    return m * 1.08


DMAX = _dmax()

# =============================================================================
# 2. PALETTE AND SYMBOLS
# =============================================================================
LAND = "#efede8"                     # warm light gray
WATER, WATER_STORM = "#d5e8f5", "#c4ccd6"   # calm water; storm water, darker and grayer
COAST = "#7f9fb6"
INK = "#1d2b3a"                      # navy: true trajectory and sailboat
AXIS = "#9aa3ab"
BLUE = "#2f6db5"                     # calm / filter without a regime
RED = "#d62728"                      # storm / filter with a regime; GPS
CURRENT_CALM = "#6f9cc0"             # arrows of the calm current (lighter than the particles)
EST = "#22b8d8"                      # estimate (cyan family, a little deeper than pure cyan)
GRAY = "#9a9a9a"                     # particle on land
STAGE_GRAY = "#b5b5b5"
ALPHA_UNI = 0.6                      # opacity of unweighted particles (prior, post-resampling)
XVIEW = 22.0                         # the frame shows the end of the river (x > 20 is land)
TITLE_SIZE = 10.5                    # panel titles "(a) ..."

SIZES = dict(part=6.0, part_weight=10.0, dead=6.0, lw_dead=0.5, boat=12.0, gps_plus=9.5,
             mew_plus=1.7, gps_x=4.2, mew_x=1.0, lw_gps=0.9, lw_true=1.5, lw_filter=1.6,
             est=6.5, lw_coast=0.9, lw_circ=1.0, lw_trail=0.4)
TRAIL_ALPHA = {0: 0.16, 1: 0.30}     # propagation trace, in the color of the regime
MARKERS = {0: "o", 1: "^"}           # calm ●, storm ▲ (readable in B&W)
REGIME_COLORS = {0: BLUE, 1: RED}


def _sailboat_paths():
    """Side view of a small sailboat: hull and mast in one path, the two sails in the other.
    Both paths share the same bounding box (the two corners drawn first), so the two markers
    drawn one on top of the other keep their proportions."""
    hull = [(-0.95, 0.0), (1.05, 0.0), (0.66, -0.40), (-0.70, -0.40)]
    mast = [(-0.04, 0.0), (0.04, 0.0), (0.04, 1.34), (-0.04, 1.34)]
    main = [(0.10, 0.12), (0.10, 1.28), (0.88, 0.12)]
    jib = [(-0.10, 0.12), (-0.10, 1.02), (-0.66, 0.12)]
    dx, dy = -0.05, -0.47                  # center of the bounding box at the boat position

    def build(polygons):
        verts, codes = [(-1.0, -1.0), (1.0, 1.0)], [MPath.MOVETO, MPath.MOVETO]
        for poly in polygons:
            p = [(x + dx, y + dy) for x, y in poly]
            verts += p + [p[0]]
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY]
        return MPath(verts, codes)

    return build([main, jib]), build([hull, mast])


SAILS, HULL = _sailboat_paths()


class Overlay(tuple):
    """Legend handle whose parts are drawn one on top of the other (the sailboat)."""


def decimal_label(x, _pos=None):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s.replace("-", "−")


def lerp(a, b, f):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * f


def smooth(n):
    u = np.linspace(0, 1, n + 1)[1:]
    return 0.5 - 0.5 * np.cos(np.pi * u)


def weight_opacity(w):
    """Opacity by weight (fog): 0.15 + 0.85·(w/w_max)^0.4."""
    return np.clip(0.15 + 0.85 * np.power(w / (w.max() + 1e-12), 0.4), 0, 1)


def opacity_cmap(color):
    """The color of the regime with opacity 0.15→1, composited over white (for the bar)."""
    u = np.linspace(0, 1, 256)
    a = 0.15 + 0.85 * u
    rgb = np.array(mcolors.to_rgb(color))
    return mcolors.ListedColormap((1 - a)[:, None] * 1.0 + a[:, None] * rgb[None, :])


# =============================================================================
# 3. DRAWING
# =============================================================================
def draw_map(ax, storm, k=1.0, y_axis=True):
    xs = np.linspace(0, 20, 801)
    yc = 7.5 + 3.0 * np.sin(xs / 3.0)
    ax.set_facecolor(LAND)
    ax.fill_between(xs, yc - 4.0, yc + 4.0, color=WATER_STORM if storm else WATER, lw=0,
                    zorder=0.5)
    for bank in (yc - 4.0, yc + 4.0):
        ax.plot(xs, bank, color=COAST, lw=SIZES["lw_coast"] * k, zorder=1,
                solid_capstyle="round")
    ax.plot([20, 20], [yc[-1] - 4.0, yc[-1] + 4.0], color=COAST, lw=SIZES["lw_coast"] * k,
            zorder=1)                                    # end of the world: coast at x = 20
    ax.add_patch(mpatches.Circle((12.0, 5.5), 1.5, facecolor=LAND, edgecolor=COAST,
                                 lw=SIZES["lw_coast"] * k, zorder=1))
    ax.set_xlim(0, XVIEW)
    ax.set_ylim(0, 15)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    ax.yaxis.set_major_locator(FixedLocator([0, 5, 10, 15]))
    ax.tick_params(length=2.5 * k, width=0.6 * k, color=AXIS, labelcolor="#555555",
                   labelsize=8.0 * k, pad=2 * k)
    ax.set_xlabel(r"$x$ coordinate", fontsize=9.0 * k, color="#333333", labelpad=2 * k)
    if y_axis:
        ax.set_ylabel(r"$y$ coordinate", fontsize=9.0 * k, color="#333333", labelpad=2 * k)
    else:
        ax.tick_params(labelleft=False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(AXIS)
        sp.set_linewidth(0.7 * k)


def current_field(ax, storm, k=1.0):
    """The river current as a field of arrows over the water (the drift of the model is the same
    everywhere): east and blue in the calm, west-northwest and red in the storm. The length is
    proportional to the strength of the current (0.6 × the drift per step)."""
    d = STORM if storm else CALM
    size = 0.6 * np.linalg.norm(d)
    u = d / np.linalg.norm(d)
    X, Y = np.meshgrid(np.arange(1.6, 20.0, 2.45), np.arange(1.2, 14.6, 1.9))
    X = X + (np.arange(X.shape[0])[:, None] % 2) * 1.2
    pts = np.column_stack([X.ravel(), Y.ravel()])
    a, b = pts - u * size / 2, pts + u * size / 2
    ok = (winding_river_map(a[:, 0], a[:, 1]) & winding_river_map(b[:, 0], b[:, 1])
          & winding_river_map(pts[:, 0], pts[:, 1]))
    color = RED if storm else CURRENT_CALM
    for p0 in a[ok]:
        ax.add_patch(mpatches.FancyArrowPatch(p0, p0 + u * size, arrowstyle="-|>",
                                              mutation_scale=8.0 * k, lw=0.95 * k, color=color,
                                              alpha=0.75 if storm else 0.55, zorder=1.5))


def _white_under(k):
    return [pe.Stroke(linewidth=(SIZES["lw_filter"] + 1.3) * k, foreground="white"), pe.Normal()]


def sailboat(ax, pos, k=1.0):
    s = (SIZES["boat"] * k) ** 2
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(SAILS), facecolors="white",
               edgecolors=INK, linewidths=0.55, zorder=12)
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(HULL), facecolors=INK,
               edgecolors=INK, linewidths=0.3, zorder=12.1)


def draw_panel(ax, st, p, k=1.0):
    """st: common state (truth, GPS, time); p: state of the filter of the panel."""
    ax.clear()
    draw_map(ax, st["storm"], k, y_axis=p["y_axis"])
    current_field(ax, st["storm"], k)
    # propagation: each trace in the color of the current the particle used
    if p.get("trail") is not None and p.get("trail_a", 0) > 0:
        A, B = p["trail"]
        s_ = p["layers"][0][1]
        for val in (0, 1):
            m = s_ == val
            if m.any():
                ax.add_collection(LineCollection(np.stack([A[m], B[m]], axis=1),
                                                 colors=REGIME_COLORS[val],
                                                 linewidths=SIZES["lw_trail"] * k,
                                                 alpha=TRAIL_ALPHA[val] * p["trail_a"], zorder=2))
    # true trajectory, GPS
    R = np.asarray(st["true"])
    if len(R) >= 2:
        ax.plot(R[:, 0], R[:, 1], color=INK, lw=SIZES["lw_true"] * k, zorder=6,
                solid_capstyle="round")
    G = list(st["gps"]) + ([st["current_gps"]] if st["current_gps"] is not None else [])
    if len(G) >= 2:
        G = np.asarray(G)
        ax.plot(G[:, 0], G[:, 1], color=RED, ls=(0, (1.2, 1.6)), lw=SIZES["lw_gps"] * k,
                zorder=5)
    if len(st["gps"]):
        P_ = np.asarray(st["gps"])
        ax.plot(P_[:, 0], P_[:, 1], ls="none", marker="x", color=RED,
                ms=SIZES["gps_x"] * k, mew=SIZES["mew_x"] * k, zorder=5)
    if st["current_gps"] is not None and st["gps_a"] > 0:
        z = st["current_gps"]
        if st["circ"]:
            ax.add_patch(mpatches.Circle(z, SIGMA_SENSOR, fill=False, edgecolor=RED,
                                         ls=(0, (3.0, 1.6)), lw=SIZES["lw_circ"] * k, zorder=8,
                                         alpha=st["gps_a"]))
        ax.plot(z[0], z[1], ls="none", marker="+", color=RED, ms=SIZES["gps_plus"] * k,
                mew=SIZES["mew_plus"] * k, zorder=9, alpha=st["gps_a"])
    # estimated trajectory
    E = np.asarray(p["est_traj"])
    if len(E) >= 2:
        ax.plot(E[:, 0], E[:, 1], color=EST, ls=(0, (3.0, 1.5)), lw=SIZES["lw_filter"] * k,
                zorder=7, path_effects=_white_under(k))
    # particles on land
    if p.get("X") is not None and len(p["X"]) and p["XA"] > 0:
        ax.scatter(p["X"][:, 0], p["X"][:, 1], s=SIZES["dead"] * k ** 2, marker="x",
                   color=GRAY, linewidths=SIZES["lw_dead"] * k, alpha=p["XA"], zorder=3)
    # live particles: one layer per regime (color + shape)
    for P, s_, a, size in p["layers"]:
        for val in (0, 1):
            m = (s_ == val) & (np.asarray(a) > 0.003)
            if m.any():
                C = np.tile(mcolors.to_rgba(REGIME_COLORS[val]), (m.sum(), 1))
                C[:, 3] = np.asarray(a)[m]
                ax.scatter(P[m, 0], P[m, 1], s=size * k ** 2, c=C, marker=MARKERS[val],
                           edgecolors="none", zorder=4)
    # boat and estimate (the estimate stays above the sailboat)
    sailboat(ax, st["boat"], k)
    if p.get("est") is not None:
        e = p["est"]
        ax.plot(e[0], e[1], ls="none", marker="o", color=EST, mec=INK, mew=0.8 * k,
                ms=SIZES["est"] * k, zorder=13)


def storm_cells(ax, t_now):
    """Cells of the true storm regime (t ≥ T_STORM), shaded up to the current instant."""
    if t_now >= T_STORM:
        ax.axvspan(T_STORM - 0.5, min(t_now, T - 1) + 0.5, color=WATER_STORM, alpha=0.65, lw=0,
                   zorder=0)


def draw_bottom_panels(axE, axM, axP, st, k=1.0):
    """(c) error, (d) marginal of y, (e) filtered P(storm) up to the instant st['t_series']."""
    t = st["t_series"]
    tt = np.arange(t + 1)
    for ax in (axE, axM, axP):
        ax.clear()
    # (c)
    storm_cells(axE, t)
    axE.plot(tt, errN[:t + 1], color=BLUE, lw=1.4 * k, marker="o", ms=3.4 * k, zorder=3)
    axE.plot(tt, errR[:t + 1], color=RED, lw=1.4 * k, marker="s", ms=3.2 * k, zorder=4)
    axE.set_xlim(-0.5, T - 0.5)
    axE.set_ylim(0, max(errN.max(), errR.max()) * 1.08)
    axE.set_title("(c) Position error", fontsize=TITLE_SIZE * k)
    axE.set_xlabel(r"Time $t$", fontsize=9.5 * k)
    axE.set_ylabel("Distance to the boat", fontsize=9.5 * k)
    # (d)
    tn, wn, tr, wr = st["marg"]
    axM.hist(tr, bins=YB, weights=wr, density=True, color=RED, alpha=0.55, zorder=3,
             histtype="stepfilled", lw=0)
    axM.hist(tn, bins=YB, weights=wn, density=True, facecolor=mcolors.to_rgba(BLUE, 0.30),
             edgecolor=BLUE, hatch="//////", histtype="stepfilled", lw=0.6 * k, zorder=2)
    axM.axvline(st["true_y"], color=INK, ls=":", lw=1.3 * k, zorder=4)
    axM.set_xlim(0, 15)
    axM.set_ylim(0, DMAX)
    axM.set_title(r"(d) Marginal of $y$", fontsize=TITLE_SIZE * k)
    axM.set_xlabel(r"$y$ coordinate", fontsize=9.5 * k)
    axM.set_ylabel("Density", fontsize=9.5 * k)
    # (e) filtered: at each t, only the GPS readings up to t
    storm_cells(axP, t)
    axP.plot(tt, REG["pstorm"][:t + 1], color=RED, lw=1.4 * k, marker="s", ms=3.2 * k,
             zorder=3)
    axP.fill_between(tt, REG["pstorm"][:t + 1], color=RED, alpha=0.12, lw=0, zorder=2)
    axP.set_xlim(-0.5, T - 0.5)
    axP.set_ylim(0, 1.04)
    axP.set_title(r"(e) Filtered $P$(storm)", fontsize=TITLE_SIZE * k)
    axP.set_xlabel(r"Time $t$", fontsize=9.5 * k)
    axP.set_ylabel(r"$P$(storm $\mid$ GPS up to $t$)", fontsize=9.5 * k)
    for ax in (axE, axP):
        ax.xaxis.set_major_locator(FixedLocator(range(T)))
    for ax in (axE, axM, axP):
        clean_axis(ax)
        ax.grid(False, axis="x")     # clean_axis(xgrid=False) turns on the x grid in mpl 3.10
        ax.yaxis.set_major_formatter(FuncFormatter(decimal_label))
        ax.tick_params(labelsize=8.5 * k)
    axE.yaxis.set_major_locator(MaxNLocator(4))
    axM.yaxis.set_major_locator(MaxNLocator(4))
    axP.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))


# ------------------------------------------------------------- legends ----- #
def _legend_circle(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return mpatches.Circle((width / 2 - xdescent, height / 2 - ydescent), 0.42 * height)


def _legend_arrow(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """Arrow in the direction of the current it stands for (kept inside the legend box)."""
    ang = getattr(orig_handle, "_angle", 0.0)
    L = 0.8 * width
    dxy = np.array([np.cos(ang), np.sin(ang)])
    cx, cy = width / 2 - xdescent, height / 2 - ydescent
    if abs(dxy[1]) > 0.1:
        L = min(L, 1.35 * height / abs(dxy[1]))
    start = np.array([cx, cy]) - dxy * L / 2
    return mpatches.FancyArrow(start[0], start[1], *(dxy * L), width=0.10 * height,
                               head_width=0.50 * height, head_length=0.30 * L,
                               length_includes_head=True)


def arrow_handle(color, drift):
    a = mpatches.FancyArrow(0, 0, 1, 0, color=color)
    a._angle = np.arctan2(drift[1], drift[0])
    return a


HANDLERS = {mpatches.Circle: HandlerPatch(patch_func=_legend_circle),
            mpatches.FancyArrow: HandlerPatch(patch_func=_legend_arrow),
            tuple: HandlerTuple(ndivide=None, pad=0.4),
            Overlay: HandlerTuple(ndivide=1, pad=0.0)}


def map_elements(t_label):
    return {
        "true": (Line2D([], [], color=INK, lw=SIZES["lw_true"]), "True trajectory"),
        "boat": (Overlay((Line2D([], [], ls="none", marker=MarkerStyle(SAILS), mfc="white",
                                 mec=INK, mew=0.55, ms=10.0),
                          Line2D([], [], ls="none", marker=MarkerStyle(HULL), mfc=INK, mec=INK,
                                 mew=0.3, ms=10.0))), "Boat position"),
        "gps": (Line2D([], [], color=RED, ls=(0, (1.2, 1.6)), lw=SIZES["lw_gps"], marker="x",
                       ms=4.0, mew=0.9), "GPS observations"),
        "gpst": (Line2D([], [], ls="none", marker="+", color=RED, ms=8.5, mew=1.5),
                 rf"GPS observation ($t={t_label}$)" if t_label is not None
                 else "Current GPS observation"),
        "circ": (mpatches.Circle((0, 0), 1, fill=False, edgecolor=RED, ls=(0, (3.0, 1.6)),
                                 lw=0.9), "GPS standard deviation"),
        "filter": (Line2D([], [], color=EST, ls=(0, (3.0, 1.5)), lw=1.5,
                          path_effects=_white_under(1.0)), "Estimated trajectory"),
        "est": (Line2D([], [], ls="none", marker="o", color=EST, mec=INK, mew=0.8, ms=6.0),
                "Estimated position"),
        "calm_part": (Line2D([], [], ls="none", marker="o", color=BLUE, mec="none", ms=3.6),
                      "Particles (calm)"),
        "storm_part": (Line2D([], [], ls="none", marker="^", color=RED, mec="none", ms=4.0),
                       "Particles (storm)"),
        "dead": (Line2D([], [], ls="none", marker="x", color=GRAY, ms=3.6, mew=0.7),
                 "Particles on land"),
        "trail": ((Line2D([], [], color=BLUE, lw=1.0, alpha=0.6),
                   Line2D([], [], color=RED, lw=1.0, alpha=0.8)), "Propagation (calm, storm)"),
        "current": ((arrow_handle(CURRENT_CALM, CALM), arrow_handle(RED, STORM)),
                    "River current (calm, storm)"),
    }


def map_legend(fig, keys, x, y, t_label, fontsize=7.6, **kw):
    el = map_elements(t_label)
    return fig.legend([el[c][0] for c in keys], [el[c][1] for c in keys],
                      loc="upper left", bbox_to_anchor=(x, y), ncol=3, frameon=False,
                      fontsize=fontsize, handlelength=2.0, columnspacing=0.7,
                      handletextpad=0.4, borderaxespad=0.0, labelspacing=0.42,
                      handler_map=HANDLERS, **kw)


def bottom_legend(fig, x, y, fontsize=7.9):
    hN = (Line2D([], [], color=BLUE, lw=1.4, marker="o", ms=3.4),
          mpatches.Patch(facecolor=mcolors.to_rgba(BLUE, 0.30), edgecolor=BLUE, hatch="//////",
                         lw=0.6))
    hR = (Line2D([], [], color=RED, lw=1.4, marker="s", ms=3.2),
          mpatches.Patch(facecolor=RED, alpha=0.55, lw=0))
    hV = Line2D([], [], color=INK, ls=":", lw=1.3)
    hS = mpatches.Patch(facecolor=WATER_STORM, alpha=0.65, lw=0)
    return fig.legend([hN, hR, hV, hS],
                      ["Filter without a regime", "Filter with a regime", r"True position ($y$)",
                       rf"Storm (true regime, $t \geq {T_STORM}$)"],
                      loc="upper center", bbox_to_anchor=(x, y), ncol=4, frameon=False,
                      fontsize=fontsize, handlelength=2.6, columnspacing=1.3,
                      handletextpad=0.5, borderaxespad=0.0, handler_map=HANDLERS)


def opacity_bars(fig, leg, y_top_in, regimes, label, fontsize=7.6):
    """One bar per regime (color of the regime with the opacity of the relative weight),
    placed to the right of the map legend after measuring it."""
    W, H = fig.get_size_inches()
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    x0 = bb.x1 / fig.dpi + 0.16
    bar_w = W - RIGHT - 0.05 - x0
    bar_h = 0.07
    boxes = [fig.add_axes([x0 / W, (y_top_in - 0.12 - i * (bar_h + 0.05)) / H, bar_w / W,
                           bar_h / H]) for i in range(len(regimes))]
    norm = mcolors.PowerNorm(gamma=0.4, vmin=0.0, vmax=1.0)
    for i, (cax, val) in enumerate(zip(boxes, regimes)):
        sm = plt.cm.ScalarMappable(cmap=opacity_cmap(REGIME_COLORS[val]), norm=norm)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.outline.set_edgecolor(AXIS)
        cb.outline.set_linewidth(0.6)
        cb.set_ticks([0, 0.1, 0.5, 1.0])
        cb.ax.tick_params(length=2.0, width=0.6, color=AXIS, labelsize=fontsize,
                          labelcolor="#555555")
        cb.ax.xaxis.set_major_formatter(FuncFormatter(decimal_label))
        if i < len(boxes) - 1:
            cb.ax.tick_params(labelbottom=False)
        else:
            cb.set_label(label, fontsize=7.9)
    return boxes


# =============================================================================
# 4. STATES (what each frame shows) — the static figure is one of them
# =============================================================================
def _common(t, boat_pos, true, gps, current_gps=None, circ=False, gps_a=1.0, t_series=None,
            marg=None, true_y=None, stage="", storm=None):
    return dict(t=t, boat=boat_pos, true=true, gps=gps, current_gps=current_gps, circ=circ,
                gps_a=gps_a, t_series=t if t_series is None else t_series, marg=marg,
                true_y=truth[t, 1] if true_y is None else true_y, stage=stage,
                storm=(t >= T_STORM) if storm is None else storm)


def _marg_post(t):
    u = np.ones(N_PARTICLES) / N_PARTICLES
    return (NOREG["post"][t][:, 1], u, REG["post"][t][:, 1], u)


def _marg_weight(t):
    return (NOREG["prop"][t][:, 1], NOREG["w"][t], REG["prop"][t][:, 1], REG["w"][t])


def _post_panel(F, t, y_axis, est_traj, est):
    """Cloud after resampling (or the prior): uniform opacity; on land = ×."""
    P = F["post"][t]
    s = F["s_post"][t]
    water = winding_river_map(P[:, 0], P[:, 1]) if t > 0 else np.ones(N_PARTICLES, bool)
    return dict(y_axis=y_axis, layers=[(P, s, np.where(water, ALPHA_UNI, 0.0), SIZES["part"])],
                X=P[~water], XA=0.35, est_traj=est_traj, est=est)


def _weight_panel(F, t, y_axis, f=1.0, trail_a=1.0):
    """Update at t: f = fraction of the transition (0 = without weight, 1 = with weight)."""
    P = F["prop"][t]
    s = F["s_prop"][t]
    alive = F["alive"][t]
    a_weight = np.where(alive, weight_opacity(np.where(alive, F["w"][t], 0.0)), 0.0)
    a_uni = np.full(N_PARTICLES, ALPHA_UNI)
    layers = [(P, s, a_uni * (1 - f), SIZES["part"]),
              (P, s, a_weight * f, SIZES["part_weight"])]
    return dict(y_axis=y_axis, layers=layers, X=P[~alive], XA=0.35 * f,
                trail=(F["prev"][t], P), trail_a=trail_a,
                est_traj=F["est"][:t + 1], est=F["est"][t])


def update_state(t, f=1.0):
    st = _common(t, truth[t], truth[:t + 1], obs[:t], current_gps=obs[t], circ=True,
                 marg=_marg_weight(t), stage="update")
    return st, _weight_panel(NOREG, t, True, f), _weight_panel(REG, t, False, f)


# =============================================================================
# 5. STATIC FIGURE pf_regime_switching (t = 8)
# =============================================================================
FIG_W = 7.0
LEFT, MAP_W, MAP_GAP, RIGHT = 0.52, 3.12, 0.16, 0.08
MAP_H = MAP_W * 15 / XVIEW
BOTTOM_W, BOTTOM_GAP, BOTTOM_H = (FIG_W - LEFT - RIGHT - 2 * 0.66) / 3, 0.66, 1.42
MAP_KEYS = ["true", "boat", "gps", "gpst", "circ", "filter", "est", "calm_part", "storm_part",
            "dead", "trail", "current"]


def build_layout(extra_top=0.0):
    """Figure of fixed size (inches); returns fig and axes. extra_top = band for the stage line
    of the GIF. Above the maps, once, the fair comparison."""
    bands = [extra_top + 0.30, 0.42, MAP_H, 0.42, 0.92, 0.30, BOTTOM_H, 0.44, 0.26]
    H = sum(bands)
    fig = plt.figure(figsize=(FIG_W, H))
    y = H - bands[0] - bands[1] - MAP_H
    axL = fig.add_axes([LEFT / FIG_W, y / H, MAP_W / FIG_W, MAP_H / H])
    axR = fig.add_axes([(LEFT + MAP_W + MAP_GAP) / FIG_W, y / H, MAP_W / FIG_W, MAP_H / H])
    y_leg = y - bands[3]
    y_bottom = y_leg - bands[4] - bands[5] - BOTTOM_H
    bottom_axes = [fig.add_axes([(LEFT + i * (BOTTOM_W + BOTTOM_GAP)) / FIG_W, y_bottom / H,
                                 BOTTOM_W / FIG_W, BOTTOM_H / H]) for i in range(3)]
    fig.text(0.5, (H - extra_top - 0.15) / H,
             "Both filters receive the same GPS readings, start from the same particles and "
             "use the same random noise", ha="center", va="center", fontsize=8.6,
             style="italic", color="#555555")
    return dict(fig=fig, H=H, axL=axL, axR=axR, bottom=bottom_axes, y_leg_in=y_leg,
                y_leg=y_leg / H, y_leg_bottom=(y_bottom - bands[7] + 0.03) / H,
                y_titles=(y + MAP_H) / H)


def map_titles(L):
    """Title of each map and, below it, the model of the filter."""
    fig, H = L["fig"], L["H"]
    for ax, title, model in ((L["axL"], "(a) Filter without a regime",
                              "model: calm current only"),
                             (L["axR"], "(b) Filter with a regime",
                              "model: calm or storm current")):
        bb = ax.get_position()
        xc = (bb.x0 + bb.x1) / 2
        fig.text(xc, L["y_titles"] + 0.25 / H, title, ha="center", va="bottom",
                 fontsize=TITLE_SIZE, fontweight="bold", color=INK)
        fig.text(xc, L["y_titles"] + 0.07 / H, model, ha="center", va="bottom", fontsize=8.4,
                 color="#666666")


def figure_regime_switching():
    L = build_layout()
    st, pN, pR = update_state(T_FIG)
    draw_panel(L["axL"], st, pN)
    draw_panel(L["axR"], st, pR)
    map_titles(L)
    draw_bottom_panels(*L["bottom"], st)
    leg = map_legend(L["fig"], MAP_KEYS, (LEFT - 0.05) / FIG_W, L["y_leg"], t_label=T_FIG)
    opacity_bars(L["fig"], leg, L["y_leg_in"], [0, 1], "Relative\nparticle weight")
    bottom_legend(L["fig"], 0.5, L["y_leg_bottom"])
    OUT.mkdir(parents=True, exist_ok=True)
    L["fig"].savefig(OUT / "pf_regime_switching.pdf", dpi=300, facecolor="white")
    L["fig"].savefig(OUT / "pf_regime_switching.png", dpi=300, facecolor="white")
    plt.close(L["fig"])
    print(f"OK -> {OUT / 'pf_regime_switching'}.pdf / .png  (t = {T_FIG})")


# =============================================================================
# 6. ANIMATION pf_regime.gif
# =============================================================================
FPS = 12
GIF_WIDTH_PX = 1800


class PillowWriterPalette(PillowWriter):
    """PillowWriter with ONE palette for all frames (the default quantizes each
    frame on its own and the colors flicker) that merges repeated
    frames into a longer pause (less memory, smaller file)."""

    def setup(self, fig, outfile, dpi=None):
        super().setup(fig, outfile, dpi=dpi)
        self._kept_frames, self._durations, self._last = [], [], None

    def grab_frame(self, **savefig_kwargs):
        from io import BytesIO
        from PIL import Image
        buf = BytesIO()
        self.fig.savefig(buf, **{**savefig_kwargs, "format": "rgba", "dpi": self.dpi})
        data = bytes(buf.getbuffer())
        step = int(round(1000 / self.fps))
        if data == self._last:
            self._durations[-1] += step
            return
        self._last = data
        self._kept_frames.append(Image.frombuffer("RGBA", self.frame_size, data, "raw", "RGBA",
                                                  0, 1).convert("RGB"))
        self._durations.append(step)

    def finish(self):
        from PIL import Image
        Q = self._kept_frames
        sample = Q[:: max(1, len(Q) // 16)]
        w, h = sample[0].size
        mosaic = Image.new("RGB", (w, h * len(sample)), "white")
        for i, q in enumerate(sample):
            mosaic.paste(q, (0, i * h))
        # 24 entries for the most frequent flat colors, EXACT (white,
        # land, water, ink...); the other 232 come from the median cut on the sample.
        frequent = sorted(mosaic.getcolors(maxcolors=w * h * len(sample)), reverse=True)
        exact = [c for _, c in frequent[:24]]
        base = mosaic.quantize(colors=232, method=Image.Quantize.MEDIANCUT)
        table = base.getpalette()[: 232 * 3]
        table += [v for c in exact for v in c]
        table += [0] * (768 - len(table))
        palette_colors = np.array(table, float).reshape(256, 3)
        P = []
        for q in Q:                      # exact nearest neighbor (without Pillow's cache)
            a = np.asarray(q).reshape(-1, 3)
            key = (a[:, 0].astype(np.uint32) << 16) | (a[:, 1].astype(np.uint32) << 8) | a[:, 2]
            unique_keys, inv = np.unique(key, return_inverse=True)
            rgb = np.column_stack([(unique_keys >> 16) & 255, (unique_keys >> 8) & 255,
                                   unique_keys & 255])
            d2 = ((rgb[:, None, :].astype(float) - palette_colors[None, :, :]) ** 2).sum(axis=2)
            idx = d2.argmin(axis=1).astype(np.uint8)[inv].reshape(h, w)
            im = Image.fromarray(idx, mode="P")
            im.putpalette(table)
            P.append(im)
        P[0].save(self.outfile, save_all=True, append_images=P[1:], duration=self._durations,
                  loop=0, disposal=1)
        self.n_frames = len(P)


def regime_storyboard():
    """(common state, panel without a regime, panel with a regime) per frame."""
    Q = []

    def pause(seconds):
        return [Q[-1]] * int(round(seconds * FPS))

    # t = 0: the prior (disk around the 1st reading; 10% of storm hypotheses)
    st = _common(0, truth[0], truth[:1], [], current_gps=obs[0], marg=_marg_post(0),
                 stage="initial")
    Q.append((st, _post_panel(NOREG, 0, True, [], None), _post_panel(REG, 0, False, [], None)))
    Q += pause(2.0)
    for t in range(1, T):
        estN_traj, estR_traj = NOREG["est"][:t], REG["est"][:t]
        # --- prediction: states switch (with a regime) and the cloud moves -----
        for f in smooth(7):
            b = lerp(truth[t - 1], truth[t], f)
            st = _common(t, b, list(truth[:t]) + [b], obs[:t], t_series=t - 1,
                         marg=_marg_post(t - 1), true_y=truth[t - 1, 1], stage="prediction")
            panels = []
            for F, ey, et in ((NOREG, True, estN_traj), (REG, False, estR_traj)):
                P = lerp(F["post"][t - 1], F["prop"][t], f)
                panels.append(dict(y_axis=ey, layers=[(P, F["s_prop"][t],
                                                       np.full(N_PARTICLES, ALPHA_UNI),
                                                       SIZES["part"])],
                                   trail=(F["prev"][t], P), trail_a=1.0, est_traj=et, est=None))
            Q.append((st, *panels))
        Q += pause(0.25)
        # --- update: the GPS arrives; opacity = weight; on land = × ----------
        for f in smooth(5):
            Q.append(update_state(t, f))
        Q += pause(1.6 if t in (T_STORM, T_STORM + 1) else 0.8)
        # --- resampling (when ESS/N < 0.5) -------------------------------
        if REG["resampled"][t] or NOREG["resampled"][t]:
            for f in smooth(4):                        # (a) the ones not chosen fade out
                st, pN, pR = update_state(t)
                st = dict(st, gps_a=1 - f, stage="resampling")
                new_panels = []
                for F, p in ((NOREG, pN), (REG, pR)):
                    if F["resampled"][t]:
                        chosen = np.zeros(N_PARTICLES, bool)
                        chosen[np.unique(F["idx"][t])] = True
                        P, s, a, size = p["layers"][1]
                        p = dict(p, layers=[(P, s, np.where(chosen, a, a * (1 - f)), size)],
                                 XA=0.35 * (1 - f), trail_a=1 - f)
                    new_panels.append(p)
                Q.append((st, *new_panels))
            for f in smooth(5):                        # (b) clones are born and spread out
                st = _common(t, truth[t], truth[:t + 1], obs[:t + 1], marg=_marg_post(t),
                             stage="resampling")
                new_panels = []
                for F, ey in ((NOREG, True), (REG, False)):
                    if F["resampled"][t]:
                        P = lerp(F["prop"][t][F["idx"][t]], F["post"][t], f)
                        a = np.full(N_PARTICLES, ALPHA_UNI)
                        new_panels.append(dict(y_axis=ey,
                                               layers=[(P, F["s_post"][t], a, SIZES["part"])],
                                               est_traj=F["est"][:t + 1], est=F["est"][t]))
                    else:
                        new_panels.append(_post_panel(F, t, ey, F["est"][:t + 1], F["est"][t]))
                Q.append((st, *new_panels))
            Q += pause(0.3)
        else:
            st = _common(t, truth[t], truth[:t + 1], obs[:t + 1], marg=_marg_post(t),
                         stage="resampling")
            Q.append((st, _post_panel(NOREG, t, True, NOREG["est"][:t + 1], NOREG["est"][t]),
                      _post_panel(REG, t, False, REG["est"][:t + 1], REG["est"][t])))
            Q += pause(0.3)
    Q += pause(3.0)
    return Q


STAGES = [("prediction", "Prediction"), ("update", "Update"),
          ("resampling", "Resampling")]


def stage_label(ax, t, stage, storm):
    """Label of the stage, above the maps (t = k · Prediction → Update → Resampling), and on
    the right the state of the river, in the color of its current."""
    ax.clear()
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 0.5, f"$t = {t}$", fontsize=12.5, ha="left", va="center", color=INK)
    if stage == "initial":
        ax.text(0.11, 0.5, "Prior distribution", fontsize=10.5, fontweight="bold",
                ha="left", va="center", color=INK)
    else:
        rend = ax.figure.canvas.get_renderer()
        inv = ax.transAxes.inverted()
        x = 0.11
        for i, (key, name) in enumerate(STAGES):
            active = key == stage
            pieces = [(name, "bold" if active else "normal", INK if active else STAGE_GRAY)]
            if i < len(STAGES) - 1:
                pieces.append(("→", "normal", STAGE_GRAY))
            for txt, weight, color in pieces:
                tx = ax.text(x, 0.5, txt, fontsize=10.5, fontweight=weight, ha="left",
                             va="center", color=color)
                x = inv.transform((tx.get_window_extent(rend).x1, 0))[0] + 0.012
    ax.text(1.0, 0.5, "River: storm, current flows upriver" if storm
            else "River: calm, current east", fontsize=10.0,
            fontweight="bold" if storm else "normal", ha="right", va="center",
            color=RED if storm else CURRENT_CALM)


def regime_animation(name="pf_regime.gif"):
    Q = regime_storyboard()
    L = build_layout(extra_top=0.30)
    fig = L["fig"]
    ax_stage = fig.add_axes([LEFT / FIG_W, (L["H"] - 0.30) / L["H"],
                             (FIG_W - LEFT - RIGHT) / FIG_W, 0.26 / L["H"]])
    leg = map_legend(fig, MAP_KEYS, (LEFT - 0.05) / FIG_W, L["y_leg"], t_label=None)
    opacity_bars(fig, leg, L["y_leg_in"], [0, 1], "Relative\nparticle weight")
    bottom_legend(fig, 0.5, L["y_leg_bottom"])
    map_titles(L)

    def draw_frame(i):
        st, pN, pR = Q[i]
        draw_panel(L["axL"], st, pN)
        draw_panel(L["axR"], st, pR)
        draw_bottom_panels(*L["bottom"], st)
        stage_label(ax_stage, st["t"], st["stage"], st["storm"])
        return []

    dpi = GIF_WIDTH_PX / FIG_W
    anim = FuncAnimation(fig, draw_frame, frames=len(Q), interval=1000 / FPS, blit=False)
    writer = PillowWriterPalette(fps=FPS)
    OUT.mkdir(parents=True, exist_ok=True)
    anim.save(OUT / name, writer=writer, dpi=dpi, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)
    mb = (OUT / name).stat().st_size / 2 ** 20
    print(f"OK -> {OUT / name}  ({len(Q)} frames at {FPS} fps = {len(Q) / FPS:.1f} s; "
          f"{writer.n_frames} distinct frames in the file; {mb:.2f} MB)")


# =============================================================================
# 7. CHECK (anchor numbers)
# =============================================================================
ANCHORS = {
    "errN": [0.5896, 1.2192, 1.3601, 0.7028, 1.0652, 0.0538, 0.2135, 2.8707, 5.892, 9.3296],
    "errR": [0.5896, 1.2821, 1.3785, 0.6532, 1.0154, 0.1305, 0.2388, 0.2639, 0.7861, 0.8353],
    "pstorm": [0.115, 0.0, 0.0, 0.0518, 0.0003, 0.0, 0.0, 0.9884, 0.9935, 1.0],
    "aliveN": [746, 674, 783, 795, 749, 488, 776, 792, 800, 800],
    "aliveR": [746, 586, 784, 790, 754, 539, 777, 796, 760, 761],
}


def storm_table():
    """At each t: filtered P(storm); the same from the GPS alone (likelihood without the map:
    if they agree, the map is not what reveals the storm); calm and storm particles alive in the
    filter with a regime; particles past the end of the river (x > 20) in each filter; errors."""
    print("   t  P(storm)  GPS only  calm alive  storm alive  past x=20 (with, without)"
          "  error (without, with)")
    for t in range(1, T):
        P, s, alive = REG["prop"][t], REG["s_prop"][t], REG["alive"][t]
        lik = np.exp(-0.5 * np.sum((P - obs[t]) ** 2, axis=1) / SIGMA_SENSOR ** 2)
        p_gps = float(np.sum(lik[s == 1]) / np.sum(lik))
        end_R = int(np.sum(P[:, 0] > WORLD_LIMITS["x_max"]))
        end_N = int(np.sum(NOREG["prop"][t][:, 0] > WORLD_LIMITS["x_max"]))
        calm, storm = int(np.sum(alive & (s == 0))), int(np.sum(alive & (s == 1)))
        print(f"  {t:2d}  {REG['pstorm'][t]:8.3f}  {p_gps:8.3f}  {calm:10d}  {storm:11d}"
              f"  {end_R:9d} {end_N:4d}  {errN[t]:13.2f} {errR[t]:5.2f}")


def check():
    r = {"errN": [round(float(v), 4) for v in errN], "errR": [round(float(v), 4) for v in errR],
         "pstorm": [round(float(v), 4) for v in REG["pstorm"]],
         "aliveN": [int(v.sum()) for v in NOREG["alive"]],
         "aliveR": [int(v.sum()) for v in REG["alive"]]}
    ok = True
    for k_, ref in ANCHORS.items():
        match = np.allclose(r[k_], ref, atol=1e-4)
        ok &= bool(match)
        print(f"  {k_:7s} {'ok' if match else 'DIFFERS'}  {r[k_]}")
    print(f"  t = {T_FIG}: error without a regime = {errN[T_FIG]:.2f}, "
          f"with a regime = {errR[T_FIG]:.2f}; P(storm) = {REG['pstorm'][T_FIG]:.3f}")
    print(f"  resamplings: without a regime {[t for t in range(T) if NOREG['resampled'][t]]},"
          f" with a regime {[t for t in range(T) if REG['resampled'][t]]}")
    print(f"  ceiling of the marginal: {DMAX:.3f}")
    storm_table()
    if not ok:
        raise SystemExit("ERROR: the simulation does not give the numbers of this version.")
    print("check: regime scenario done")


if __name__ == "__main__":
    apply_style()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("check", "all"):
        check()
    if mode in ("figure", "all"):
        figure_regime_switching()
    if mode in ("gif", "all"):
        regime_animation()
