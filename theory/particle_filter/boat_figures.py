# -*- coding: utf-8 -*-
"""boat_figures.py — teaching scenes of the particle filter (boat on the river).

Writes to ``OUTPUTS/theory/particle_filter``:

    pf_1_initial_cloud.pdf/.png   prior distribution (t = 0)
    pf_2_weights.pdf/.png   update: likelihood (t = 1)
    pf_3_resampling.pdf/.png   importance resampling (t = 1)
    pf_4_final_estimate.pdf/.png   convergence of the estimator (t = 2, arrival)
    pf_boat.gif  the prediction → update → resampling cycle up to the arrival

The mathematics, the seed (42) and the ORDER of the draws are those of the original teaching
script of the thesis: the scenes tell the same story and have the same numbers (the ``check``
mode compares them with its anchor values). Two details of the original are kept on purpose:
  * the weight is (likelihood × map)², the "trick" that exaggerates the differences;
  * the prior cloud is a uniform disk of radius 4 around the true position,
    without discarding the hypotheses that fall on land.

Format: the four scenes have the SAME size (3.7 in. wide, printed at
0.48\\textwidth ≈ 73 mm, and the same height, so that they line up in the 2 × 2 grid of
the thesis; pf_1 has no weight bar and leaves its place blank), the map in the same position
and scale (x from 0 to 20, y from 0 to 15) and the same symbols. For this reason they are
saved with a fixed size (without ``bbox_inches="tight"``, which would change the size from
scene to scene), PDF and PNG at 300 dpi.

The boat is drawn as a sailboat, in the scenes and in the GIF; the GIF is 1800 × 960 px.

Usage:
    python boat_figures.py            -> check + figures + GIF
    python boat_figures.py figures    -> only pf_1 to pf_4
    python boat_figures.py gif        -> only pf_boat.gif
    python boat_figures.py check      -> anchor numbers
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
from matplotlib.legend_handler import HandlerPatch, HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402
import scipy.stats as stats  # noqa: E402

from figure_style import apply_style, PALETTE  # noqa: E402

OUT = OUTPUTS / "theory" / "particle_filter"

# =============================================================================
# 1. WORLD AND FILTER — same as the original teaching script
# =============================================================================
WORLD_LIMITS = {"x_min": 0, "x_max": 20, "y_min": 0, "y_max": 15}
SEED = 42
N_PARTICLES = 800
SIGMA_SENSOR = 0.9
COV_SENSOR = [[SIGMA_SENSOR ** 2, 0], [0, SIGMA_SENSOR ** 2]]
SPREAD_RADIUS = 4.0
SIGMA_MOTION = 0.4
SIGMA_JITTER = 0.15

POS_T0 = np.array([2.0, 9.0])
COMMAND_T1 = np.array([6.0, -3.0])
COMMAND_T2 = np.array([5.0, -3.5])
GPS_T1 = np.array([8.0, 2.5])
GPS_T2 = np.array([13.0, 5.0])          # falls inside the island (on purpose)


def winding_river_map(x_points, y_points):
    """Water (True) × land (False): S-shaped river of half-width 4 with an island."""
    x_points = np.asarray(x_points, float)
    y_points = np.asarray(y_points, float)
    river_center_y = 7.5 + 3.0 * np.sin(x_points / 3.0)
    in_channel = np.abs(y_points - river_center_y) < 4.0
    on_island = (x_points - 12.0) ** 2 + (y_points - 5.5) ** 2 < 1.5 ** 2
    is_water = in_channel & (~on_island)
    outside_world = ((x_points < WORLD_LIMITS["x_min"]) | (x_points > WORLD_LIMITS["x_max"])
                     | (y_points < WORLD_LIMITS["y_min"]) | (y_points > WORLD_LIMITS["y_max"]))
    is_water[outside_world] = False
    return is_water


def move_particles(particles, command_vector):
    noise = np.random.normal(0, SIGMA_MOTION, size=(len(particles), 2))
    return particles + command_vector + noise


def bayesian_weights(particles, sensor_reading):
    """Gaussian likelihood of the GPS × map mask, SQUARED
    (as in the original) and normalized."""
    sensor_weights = stats.multivariate_normal(sensor_reading, COV_SENSOR).pdf(particles)
    water_mask = winding_river_map(particles[:, 0], particles[:, 1])
    weights = (sensor_weights * water_mask.astype(float)) ** 2
    total = np.sum(weights)
    weights = weights / total if total > 0 else np.ones(len(particles)) / len(particles)
    return weights, water_mask


def roulette_resample(particles, weights):
    n = len(particles)
    indices = np.random.choice(np.arange(n), size=n, p=weights)
    new_particles = particles[indices]
    new_particles += np.random.normal(0, SIGMA_JITTER, size=(n, 2))
    return new_particles, indices


def colors_by_weight(weights):
    """Color and opacity by relative weight (as in the original):
    color = Reds((w/w_max)^0.4), opacity = 0.15 + 0.85·(w/w_max)^0.4."""
    boost = np.power(weights / np.max(weights), 0.4)
    colors = plt.cm.Reds(boost)
    colors[:, 3] = np.clip(0.15 + 0.85 * boost, 0, 1)
    return colors


def simulate():
    """Same sequence of draws as the original (np.random.seed(42), legacy API)."""
    np.random.seed(SEED)
    radii = np.sqrt(np.random.uniform(0, 1, N_PARTICLES)) * SPREAD_RADIUS
    angles = np.random.uniform(0, 2 * np.pi, N_PARTICLES)
    prior = np.column_stack([POS_T0[0] + radii * np.cos(angles),
                             POS_T0[1] + radii * np.sin(angles)])
    gps_t0 = POS_T0 + np.random.normal(0, SIGMA_SENSOR, 2)
    # t = 1
    pos_t1 = POS_T0 + COMMAND_T1
    pred_t1 = move_particles(prior, COMMAND_T1)
    weights_t1, water_t1 = bayesian_weights(pred_t1, GPS_T1)
    resampled_t1, idx_t1 = roulette_resample(pred_t1, weights_t1)
    # t = 2
    pos_t2 = pos_t1 + COMMAND_T2
    pred_t2 = move_particles(resampled_t1, COMMAND_T2)
    weights_t2, water_t2 = bayesian_weights(pred_t2, GPS_T2)
    resampled_t2, idx_t2 = roulette_resample(pred_t2, weights_t2)

    colors_t1 = colors_by_weight(weights_t1)
    colors_t2 = colors_by_weight(weights_t2)
    colors_end = colors_t2[idx_t2].copy()
    colors_end[:, 3] = 0.8                # original final scene: alpha=0.8 on the inherited colors
    return dict(
        prior=prior, gps=[gps_t0, GPS_T1, GPS_T2], true=[POS_T0, pos_t1, pos_t2],
        pred_t1=pred_t1, weights_t1=weights_t1, water_t1=water_t1, colors_t1=colors_t1,
        resampled_t1=resampled_t1, idx_t1=idx_t1,
        pred_t2=pred_t2, weights_t2=weights_t2, water_t2=water_t2, colors_t2=colors_t2,
        resampled_t2=resampled_t2, idx_t2=idx_t2, colors_end=colors_end,
        est=[prior.mean(axis=0), resampled_t1.mean(axis=0), resampled_t2.mean(axis=0)],
    )


SIM = simulate()

# =============================================================================
# 2. PALETTE AND SYMBOLS
# =============================================================================
# Two looks share the drawing functions:
#   PRINT  the printed scenes pf_1 to pf_4: warm gray land, light water without transparency,
#          navy ink, a softer red for the GPS and a deeper cyan for the estimate;
#   GIF    the animation keeps the colors of the original scenes.
# In both, the boat is a sailboat (navy hull and mast, white sails).
INK = "#1d2b3a"
PRINT = dict(land="#efede8", water="#d5e8f5", water_alpha=1.0, coast="#7f9fb6", lw_coast=0.9,
             spine="#9aa3ab", lw_spine=0.7, ink=INK, lw_true=1.5, gps="#d62728",
             gps_ls=(0, (1.2, 1.6)), mew_x=1.0, gps_plus=9.5, mew_plus=1.7, est="#22b8d8",
             est_edge=INK, est_outline="white", outline_extra=1.3, lw_filter=1.6,
             est_ls=(0, (3.0, 1.5)), part=mcolors.to_rgba("#2f6db5", 0.55), dead="#9a9a9a",
             dead_s=6.0, lw_dead=0.5, dead_alpha=0.45, dead_legend_alpha=1.0, boat_legend=11.0,
             ticks=dict(length=2.5, width=0.6, color="#9aa3ab", labelcolor="#555555",
                        labelsize=8.0, pad=2),
             labels=dict(fontsize=9.0, color="#333333", labelpad=2),
             bar_label=dict(fontsize=8.3, color="#333333", labelpad=2),
             bar_ticks=dict(length=2.0, width=0.6, color="#9aa3ab", labelsize=7.6,
                            labelcolor="#555555", pad=1.5))
GIF = dict(land="#e6e6e6", water="#b3e0ff", water_alpha=0.5, coast="#666666", lw_coast=1.0,
           spine=PALETTE["spine"], lw_spine=0.8, ink="black", lw_true=1.4, gps="red",
           gps_ls=":", mew_x=0.9, gps_plus=9.0, mew_plus=1.5, est="cyan",
           est_edge="black", est_outline="black", outline_extra=1.1, lw_filter=1.3,
           est_ls=(0, (3.2, 1.6)), part=mcolors.to_rgba("tab:blue", 0.6), dead="gray",
           dead_s=7.0, lw_dead=0.55, dead_alpha=0.4, dead_legend_alpha=0.7, boat_legend=10.0,
           ticks={}, labels={}, bar_label=dict(fontsize=9.5),
           bar_ticks=dict(length=2.5, width=0.6, color=PALETTE["spine"]))
WEIGHT_CMAP = plt.cm.Reds
WEIGHT_NORM = mcolors.PowerNorm(gamma=0.4, vmin=0.0, vmax=1.0)  # = (w/w_max)^0.4
WEIGHT_TICKS = [0, 0.01, 0.1, 0.5, 1.0]

# Sizes for the static map, 3.05 in. wide; k rescales (GIF).
SIZES = dict(part=5.0, part_weight=9.0, boat=13.0, gps_x=4.2, lw_gps=0.9, est=6.5, lw_circ=1.0)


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
    """Decimal number without superfluous zeros."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s.replace("-", "−")


def lerp(a, b, f):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * f


def smooth(n):
    """n fractions in (0, 1] with smooth acceleration/deceleration."""
    u = np.linspace(0, 1, n + 1)[1:]
    return 0.5 - 0.5 * np.cos(np.pi * u)


# =============================================================================
# 3. DRAWING (functions reused by the figures and by the GIF; look = PRINT or GIF)
# =============================================================================
def draw_map(ax, look, k=1.0):
    """S-shaped river and island drawn from the analytic curves of the mask (smooth
    vector edges)."""
    L = look
    xs = np.linspace(0, 20, 801)
    yc = 7.5 + 3.0 * np.sin(xs / 3.0)
    ax.set_facecolor(L["land"])
    ax.fill_between(xs, yc - 4.0, yc + 4.0, color=L["water"], alpha=L["water_alpha"], lw=0,
                    zorder=0.5)
    for bank in (yc - 4.0, yc + 4.0):
        ax.plot(xs, bank, color=L["coast"], lw=L["lw_coast"] * k, zorder=1)
    ax.add_patch(mpatches.Circle((12.0, 5.5), 1.5, facecolor=L["land"], edgecolor=L["coast"],
                                 lw=L["lw_coast"] * k, zorder=1))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 15)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    ax.yaxis.set_major_locator(FixedLocator([0, 5, 10, 15]))
    ax.tick_params(**L["ticks"])
    ax.set_xlabel(r"$x$ coordinate", **L["labels"])
    ax.set_ylabel(r"$y$ coordinate", **L["labels"])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(L["spine"])
        sp.set_linewidth(L["lw_spine"])


def true_path(ax, pts, look, k=1.0):
    pts = np.asarray(pts)
    if len(pts) >= 2:
        ax.plot(pts[:, 0], pts[:, 1], color=look["ink"], lw=look["lw_true"] * k,
                solid_capstyle="round", zorder=6)


def boat(ax, pos, k=1.0, alpha=1.0):
    """Sailboat; it stays below the estimated position, which must show at the arrival."""
    s = (SIZES["boat"] * k) ** 2
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(SAILS), facecolors="white",
               edgecolors=INK, linewidths=0.55, zorder=10.5, alpha=alpha)
    ax.scatter([pos[0]], [pos[1]], s=s, marker=MarkerStyle(HULL), facecolors=INK,
               edgecolors=INK, linewidths=0.3, zorder=10.6, alpha=alpha)


def previous_gps(ax, pts, look, current=None, k=1.0, alpha=1.0):
    """GPS observations: × joined by a dotted line; the line goes on to the current one (+)."""
    pts = [np.asarray(p) for p in pts]
    line = pts + ([np.asarray(current)] if current is not None else [])
    if len(line) >= 2:
        L = np.array(line)
        ax.plot(L[:, 0], L[:, 1], color=look["gps"], ls=look["gps_ls"], lw=SIZES["lw_gps"] * k,
                zorder=5, alpha=alpha)
    if pts:
        P = np.array(pts)
        ax.plot(P[:, 0], P[:, 1], ls="none", marker="x", color=look["gps"],
                ms=SIZES["gps_x"] * k, mew=look["mew_x"] * k, zorder=5, alpha=alpha)


def current_gps(ax, z, look, k=1.0, circle=True, alpha=1.0):
    if circle:
        ax.add_patch(mpatches.Circle(z, SIGMA_SENSOR, fill=False, edgecolor=look["gps"],
                                     ls=(0, (3.0, 1.6)), lw=SIZES["lw_circ"] * k, zorder=8,
                                     alpha=alpha))
    ax.plot(z[0], z[1], ls="none", marker="+", color=look["gps"], ms=look["gps_plus"] * k,
            mew=look["mew_plus"] * k, zorder=9, alpha=alpha)


def _outline_effect(look, k):
    return [pe.Stroke(linewidth=(look["lw_filter"] + look["outline_extra"]) * k,
                      foreground=look["est_outline"]), pe.Normal()]


def estimated_path(ax, pts, look, k=1.0):
    pts = np.asarray(pts)
    if len(pts) >= 2:
        ax.plot(pts[:, 0], pts[:, 1], color=look["est"], ls=look["est_ls"],
                lw=look["lw_filter"] * k, zorder=7, path_effects=_outline_effect(look, k))


def estimated_position(ax, pos, look, k=1.0, alpha=1.0):
    ax.plot(pos[0], pos[1], ls="none", marker="o", color=look["est"], mec=look["est_edge"],
            mew=0.8 * k, ms=SIZES["est"] * k, zorder=11, alpha=alpha)


def particles(ax, P, colors, s, k=1.0, zorder=4):
    if len(P):
        colors = np.atleast_2d(np.asarray(colors, float))
        ax.scatter(P[:, 0], P[:, 1], s=np.asarray(s) * k ** 2, c=colors,
                   edgecolors="none", zorder=zorder)


def dead_particles(ax, P, look, k=1.0, alpha=None):
    alpha = look["dead_alpha"] if alpha is None else alpha
    if len(P) and alpha > 0:
        ax.scatter(P[:, 0], P[:, 1], s=look["dead_s"] * k ** 2, marker="x", color=look["dead"],
                   linewidths=look["lw_dead"] * k, alpha=alpha, zorder=3)


# ----------------------------------------------------------------- legend --- #
def _legend_circle(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return mpatches.Circle((width / 2 - xdescent, height / 2 - ydescent), 0.42 * height)


def legend_elements(look, k_leg=1.0):
    """Proxy artists: one per element, with a formal label."""
    L, k = look, k_leg
    plus = dict(ls="none", marker="+", color=L["gps"], ms=L["gps_plus"] * k,
                mew=L["mew_plus"] * k)
    sailboat = Overlay((Line2D([], [], ls="none", marker=MarkerStyle(SAILS), mfc="white", mec=INK,
                               mew=0.55, ms=L["boat_legend"]),
                        Line2D([], [], ls="none", marker=MarkerStyle(HULL), mfc=INK, mec=INK,
                               mew=0.3, ms=L["boat_legend"])))
    return {
        "true": (Line2D([], [], color=L["ink"], lw=L["lw_true"] * k), "True trajectory"),
        "boat": (sailboat, "Boat position"),
        "gps": (Line2D([], [], color=L["gps"], ls=L["gps_ls"], lw=SIZES["lw_gps"] * k, marker="x",
                       ms=SIZES["gps_x"] * k, mew=L["mew_x"] * k), "GPS observations"),
        "gps0": (Line2D([], [], **plus), r"GPS observation ($t=0$)"),
        "gps1": (Line2D([], [], **plus), r"GPS observation ($t=1$)"),
        "gpsk": (Line2D([], [], **plus), "Current GPS observation"),
        "circ": (mpatches.Circle((0, 0), 1, fill=False, edgecolor=L["gps"],
                                 ls=(0, (3.0, 1.6)), lw=SIZES["lw_circ"] * k),
                 "GPS standard deviation"),
        "filter": (Line2D([], [], color=L["est"], ls=L["est_ls"], lw=L["lw_filter"] * k,
                          path_effects=_outline_effect(L, k)), "Estimated trajectory"),
        "est": (Line2D([], [], ls="none", marker="o", color=L["est"], mec=L["est_edge"],
                       mew=0.8 * k, ms=SIZES["est"] * k), "Estimated position"),
        "part": (Line2D([], [], ls="none", marker="o", color=L["part"], mec="none",
                        ms=3.6 * k), "Particles"),
        "weight": (Line2D([], [], ls="none", marker="o", color=WEIGHT_CMAP(0.8), mec="none",
                          ms=3.6 * k), "Weighted particles"),
        "resampled": (Line2D([], [], ls="none", marker="o", color=WEIGHT_CMAP(0.8), mec="none",
                             ms=3.6 * k), "Resampled particles"),
        "dead": (Line2D([], [], ls="none", marker="x", color=L["dead"],
                        alpha=L["dead_legend_alpha"], ms=3.6 * k, mew=L["lw_dead"] * 1.4 * k),
                 "Particles on land"),
    }


def draw_legend(fig, keys, x, top_y, ncol, look, k_leg=1.0, loc="upper center", **kw):
    el = legend_elements(look, k_leg)
    hs = [el[c][0] for c in keys]
    ls = [el[c][1] for c in keys]
    return fig.legend(hs, ls, loc=loc, bbox_to_anchor=(x, top_y),
                      ncol=ncol, frameon=False, handlelength=2.0, columnspacing=1.0,
                      handletextpad=0.5, borderaxespad=0.0,
                      labelspacing=kw.pop("labelspacing", 0.45),
                      handler_map={mpatches.Circle: HandlerPatch(patch_func=_legend_circle),
                                   Overlay: HandlerTuple(ndivide=1, pad=0.0)},
                      **kw)


def weight_bar(fig, cax, label, look, orientation="horizontal"):
    sm = plt.cm.ScalarMappable(cmap=WEIGHT_CMAP, norm=WEIGHT_NORM)
    cb = fig.colorbar(sm, cax=cax, orientation=orientation)
    cb.set_ticks(WEIGHT_TICKS)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(decimal_label))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(decimal_label))
    cb.set_label(label, **look["bar_label"])
    cb.outline.set_edgecolor(look["spine"])
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(**look["bar_ticks"])
    return cb


# =============================================================================
# 4. STATIC FIGURES (fixed layout, in inches)
# =============================================================================
FIG_W = 3.70           # width of all scenes
MAP_LEFT, MAP_W = 0.52, 3.05
MAP_H = MAP_W * 15 / 20
TOP = 0.08
X_AXIS_BAND = 0.38     # tick labels and name of the x axis
LEGEND_LINE = 0.165
LEGEND_LINES = 4       # the most a scene uses (pf_2); the others leave the rest blank
COLORBAR_BAND = 0.52   # horizontal color bar + label
BOTTOM = 0.06
FIG_H = TOP + MAP_H + X_AXIS_BAND + LEGEND_LINES * LEGEND_LINE + 0.08 + COLORBAR_BAND + BOTTOM
LEGEND_FONT = 7.8      # legend font size in the half-width scenes


def new_scene(with_bar):
    """Figure of fixed size, the same for the four scenes (they line up in the 2 × 2 grid of
    the thesis); returns (fig, ax_map, cax_or_None, y_legend). Without the bar (pf_1), its
    place stays blank."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    y_map = FIG_H - TOP - MAP_H
    ax = fig.add_axes([MAP_LEFT / FIG_W, y_map / FIG_H, MAP_W / FIG_W, MAP_H / FIG_H])
    y_legend = y_map - X_AXIS_BAND
    cax = None
    if with_bar:
        bar_w = 0.62 * MAP_W
        cx = MAP_LEFT + (MAP_W - bar_w) / 2
        y_bar = y_legend - LEGEND_LINES * LEGEND_LINE - 0.08 - 0.20
        cax = fig.add_axes([cx / FIG_W, y_bar / FIG_H, bar_w / FIG_W, 0.085 / FIG_H])
    return fig, ax, cax, y_legend / FIG_H


def save_fixed(fig, name):
    """PDF and PNG at 300 dpi, fixed size."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=300, facecolor="white")
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"OK -> {OUT / name}.pdf / .png")


def figure_initial_cloud():
    """t = 0: prior cloud (uniform disk of radius 4 around the true position)."""
    S = SIM
    fig, ax, _, y_leg = new_scene(with_bar=False)
    draw_map(ax, PRINT)
    particles(ax, S["prior"], PRINT["part"], SIZES["part"])
    boat(ax, S["true"][0])
    current_gps(ax, S["gps"][0], PRINT, circle=False)
    draw_legend(fig, ["boat", "gps0", "part"], 0.5, y_leg, ncol=2, look=PRINT,
                fontsize=LEGEND_FONT)
    save_fixed(fig, "pf_1_initial_cloud")


def figure_weights():
    """t = 1, update: color and opacity = weight; on land = zero weight."""
    S = SIM
    fig, ax, cax, y_leg = new_scene(with_bar=True)
    draw_map(ax, PRINT)
    water = S["water_t1"]
    true_path(ax, S["true"][:2], PRINT)
    previous_gps(ax, S["gps"][:1], PRINT, current=S["gps"][1])
    current_gps(ax, S["gps"][1], PRINT)
    particles(ax, S["pred_t1"][water], S["colors_t1"][water], SIZES["part_weight"])
    dead_particles(ax, S["pred_t1"][~water], PRINT)
    boat(ax, S["true"][1])
    weight_bar(fig, cax, "Relative particle weight", PRINT)
    draw_legend(fig, ["true", "boat", "gps", "gps1", "circ", "weight", "dead"], 0.5, y_leg,
                ncol=2, look=PRINT, fontsize=LEGEND_FONT)
    save_fixed(fig, "pf_2_weights")


def figure_resampling():
    """t = 1, resampling: clones inherit the color (weight) of the parent particle."""
    S = SIM
    fig, ax, cax, y_leg = new_scene(with_bar=True)
    draw_map(ax, PRINT)
    true_path(ax, S["true"][:2], PRINT)
    previous_gps(ax, S["gps"][:2], PRINT)
    particles(ax, S["resampled_t1"], S["colors_t1"][S["idx_t1"]], SIZES["part"])
    boat(ax, S["true"][1])
    weight_bar(fig, cax, "Relative weight of the parent particle", PRINT)
    draw_legend(fig, ["true", "boat", "gps", "resampled"], 0.5, y_leg, ncol=2, look=PRINT,
                fontsize=LEGEND_FONT)
    save_fixed(fig, "pf_3_resampling")


def figure_final_estimate():
    """t = 2, arrival: estimated × true trajectory and final cloud."""
    S = SIM
    fig, ax, cax, y_leg = new_scene(with_bar=True)
    draw_map(ax, PRINT)
    true_path(ax, S["true"], PRINT)
    previous_gps(ax, S["gps"], PRINT)
    estimated_path(ax, S["est"], PRINT)
    particles(ax, S["resampled_t2"], S["colors_end"], SIZES["part"])
    boat(ax, S["true"][2])
    estimated_position(ax, S["est"][2], PRINT)
    weight_bar(fig, cax, "Relative weight of the parent particle", PRINT)
    draw_legend(fig, ["true", "boat", "gps", "filter", "resampled", "est"], 0.5, y_leg,
                ncol=2, look=PRINT, fontsize=LEGEND_FONT)
    save_fixed(fig, "pf_4_final_estimate")


# =============================================================================
# 5. ANIMATION (pf_boat.gif)
# =============================================================================
FPS = 12
GIF_W, GIF_H, GIF_DPI = 7.5, 4.0, 240           # 1800 × 960 px
GIF_MAP = (0.55, 0.45, 4.55)                    # left, bottom, width (in.)
K_GIF = GIF_MAP[2] / MAP_W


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


def layer(P, C, S=SIZES["part"]):
    return (np.asarray(P), np.atleast_2d(np.asarray(C, float)), S)


def with_alpha(C, a):
    """Copy of the RGBA colors with the opacity multiplied by a (scalar or vector)."""
    C = np.array(np.broadcast_to(np.atleast_2d(np.asarray(C, float)),
                                 (N_PARTICLES, 4)), copy=True)
    C[:, 3] *= a
    return C


def _state(**kw):
    base = dict(layers=[], X=None, XA=0.0, boat=None, true=[], gps=[], current_gps=None,
                circ=False, gps_a=1.0, est_traj=[], est=None, t=0, stage="initial")
    base.update(kw)
    return base


def boat_storyboard():
    """List of states (one per frame). Repeated frames become pauses in the GIF.
    Color changes are cross-fades of two layers (one fades out, the other fades in),
    so as not to create intermediate colors that do not exist in the figures."""
    S = SIM
    blue = np.tile(GIF["part"], (N_PARTICLES, 1))
    Q = []
    true0, true1, true2 = S["true"]
    g0, g1, g2 = S["gps"]
    e0, e1, e2 = S["est"]

    def prediction(P_from, P_to, b_from, b_to, true_prev, gps_prev, est_traj, t):
        out = []
        for f in smooth(12):
            b = lerp(b_from, b_to, f)
            out.append(_state(layers=[layer(lerp(P_from, P_to, f), blue)], boat=b,
                              true=true_prev + [b], gps=gps_prev, est_traj=est_traj,
                              t=t, stage="prediction"))
        return out + [out[-1]] * int(0.5 * FPS)

    def update(P, colors, water, b, true, gps_prev, z, est_traj, t):
        out = []
        target = with_alpha(colors, water.astype(float))  # on land: the dot fades out...
        for f in smooth(8):
            out.append(_state(layers=[layer(P, with_alpha(blue, 1 - f)),
                                      layer(P, with_alpha(target, f), SIZES["part_weight"])],
                              X=P[~water], XA=0.4 * f,       # ...and becomes a gray ×
                              boat=b, true=true, gps=gps_prev, current_gps=z, circ=True,
                              est_traj=est_traj, t=t, stage="update"))
        return out + [out[-1]] * int(1.8 * FPS)

    def resampling(P, colors, water, idx, P_new, colors_new, b, true, gps_all,
                   est_traj, t):
        out = []
        chosen = np.zeros(N_PARTICLES, bool)
        chosen[np.unique(idx)] = True
        alive = with_alpha(colors, water.astype(float))
        # (a) the ones not chosen fade out; × on land and the current observation fade
        for f in smooth(6):
            out.append(_state(layers=[layer(P, with_alpha(alive, np.where(chosen, 1, 1 - f)),
                                            SIZES["part_weight"])],
                              X=P[~water], XA=0.4 * (1 - f), boat=b, true=true,
                              gps=gps_all, current_gps=gps_all[-1], circ=True,
                              gps_a=1 - f, est_traj=est_traj, t=t, stage="resampling"))
        # (b) the clones are born at the parent's place and spread out (jitter)
        P_parent = P[idx]
        for f in smooth(10):
            out.append(_state(layers=[layer(lerp(P_parent, P_new, f), colors_new,
                                            SIZES["part_weight"]
                                            + (SIZES["part"] - SIZES["part_weight"]) * f)],
                              boat=b, true=true, gps=gps_all, est_traj=est_traj,
                              t=t, stage="resampling"))
        return out + [out[-1]] * int(1.5 * FPS)

    # --- t = 0: prior (= pf_1) ----------------------------------------------
    Q += [_state(layers=[layer(S["prior"], blue)], boat=true0, current_gps=g0,
                 t=0, stage="initial")] * int(1.8 * FPS)
    # --- t = 1 (update = pf_2; resampling = pf_3) --------------------------
    Q += prediction(S["prior"], S["pred_t1"], true0, true1, [true0], [g0], [], 1)
    Q += update(S["pred_t1"], S["colors_t1"], S["water_t1"], true1, [true0, true1],
                [g0], g1, [], 1)
    colors_inherited_t1 = S["colors_t1"][S["idx_t1"]]
    Q += resampling(S["pred_t1"], S["colors_t1"], S["water_t1"], S["idx_t1"],
                    S["resampled_t1"], colors_inherited_t1, true1, [true0, true1], [g0, g1], [], 1)
    # estimate at t = 1; the resampled cloud turns blue again (it is the new prior)
    for f in smooth(6):
        Q.append(_state(layers=[layer(S["resampled_t1"], with_alpha(colors_inherited_t1, 1 - f)),
                                layer(S["resampled_t1"], with_alpha(blue, f))],
                        boat=true1, true=[true0, true1], gps=[g0, g1],
                        est_traj=[e0, e1], est=e1, t=1, stage="resampling"))
    Q += [Q[-1]] * int(0.8 * FPS)
    # --- t = 2 ---------------------------------------------------------------
    Q += prediction(S["resampled_t1"], S["pred_t2"], true1, true2, [true0, true1],
                    [g0, g1], [e0, e1], 2)
    Q += update(S["pred_t2"], S["colors_t2"], S["water_t2"], true2,
                [true0, true1, true2], [g0, g1], g2, [e0, e1], 2)
    Q += resampling(S["pred_t2"], S["colors_t2"], S["water_t2"], S["idx_t2"],
                    S["resampled_t2"], S["colors_end"], true2, [true0, true1, true2],
                    [g0, g1, g2], [e0, e1], 2)
    # --- arrival: final estimate (= pf_4) -----------------------------------
    Q += [_state(layers=[layer(S["resampled_t2"], S["colors_end"])], boat=true2,
                 true=[true0, true1, true2], gps=[g0, g1, g2], est_traj=[e0, e1, e2],
                 est=e2, t=2, stage="arrival")] * int(3.5 * FPS)
    return Q


STAGES = [("prediction", "Prediction"), ("update", "Update"),
          ("resampling", "Resampling")]


def stage_panel(ax, t, stage):
    """Unobtrusive label of the stage, outside the map."""
    ax.clear()
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 0.97, f"$t = {t}$", fontsize=14, ha="left", va="top", color=PALETTE["ink"])
    fixed = {"initial": "Prior distribution", "arrival": "Arrival"}
    if stage in fixed:
        ax.text(0.0, 0.50, fixed[stage], fontsize=10.5, fontweight="bold",
                ha="left", va="center", color=PALETTE["ink"])
        return
    for i, (key, name) in enumerate(STAGES):
        active = key == stage
        ax.text(0.0, 0.56 - 0.24 * i, ("▶ " if active else "    ") + name, fontsize=10.5,
                fontweight="bold" if active else "normal", ha="left", va="center",
                color=PALETTE["ink"] if active else "#b5b5b5")


def draw_state(ax, st, k):
    ax.clear()
    draw_map(ax, GIF, k)
    true_path(ax, st["true"], GIF, k)
    if st["gps"] or st["current_gps"] is not None:
        previous_gps(ax, st["gps"], GIF, current=st["current_gps"], k=k)
    if st["current_gps"] is not None and st["gps_a"] > 0:
        current_gps(ax, st["current_gps"], GIF, k=k, circle=st["circ"], alpha=st["gps_a"])
    estimated_path(ax, st["est_traj"], GIF, k)
    if st["X"] is not None:
        dead_particles(ax, st["X"], GIF, k, alpha=st["XA"])
    for P, C, S_ in st["layers"]:
        particles(ax, P, C, S_, k)
    boat(ax, st["boat"], k)
    if st["est"] is not None:
        estimated_position(ax, st["est"], GIF, k)


def boat_animation(name="pf_boat.gif"):
    Q = boat_storyboard()
    fig = plt.figure(figsize=(GIF_W, GIF_H))
    e, b, w = GIF_MAP
    ax = fig.add_axes([e / GIF_W, b / GIF_H, w / GIF_W, w * 0.75 / GIF_H])
    x_col = (e + w + 0.28) / GIF_W
    ax_stage = fig.add_axes([x_col, (GIF_H - 1.02) / GIF_H, 1.0 - x_col - 0.01, 0.94 / GIF_H])
    draw_legend(fig, ["true", "boat", "gps", "gpsk", "circ", "filter", "est", "part", "weight",
                      "dead"], x_col - 0.01, (GIF_H - 1.08) / GIF_H, ncol=1, look=GIF, k_leg=1.2,
                loc="upper left", fontsize=8.3, labelspacing=0.32)
    cax = fig.add_axes([x_col + 0.005, 0.62 / GIF_H, (GIF_W - 0.25) / GIF_W - x_col - 0.005,
                        0.075 / GIF_H])
    weight_bar(fig, cax, "Relative particle weight", GIF)
    cax.xaxis.label.set_size(8.5)
    cax.tick_params(labelsize=7.8)

    def draw_frame(i):
        st = Q[i]
        draw_state(ax, st, K_GIF)
        stage_panel(ax_stage, st["t"], st["stage"])
        return []

    anim = FuncAnimation(fig, draw_frame, frames=len(Q), interval=1000 / FPS, blit=False)
    OUT.mkdir(parents=True, exist_ok=True)
    writer = PillowWriterPalette(fps=FPS)
    anim.save(OUT / name, writer=writer, dpi=GIF_DPI, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)
    mb = (OUT / name).stat().st_size / 2 ** 20
    print(f"OK -> {OUT / name}  ({len(Q)} frames at {FPS} fps = {len(Q) / FPS:.1f} s; "
          f"{writer.n_frames} distinct frames in the file; {mb:.2f} MB)")


# =============================================================================
# 6. CHECK (anchor numbers of the original script)
# =============================================================================
ANCHORS = {
    "gps_t0": (1.4765, 8.0867),
    "est_t1": (9.289382569886692, 3.901946497459515),
    "est_t2": (12.820269803154265, 2.2774917578881797),
    "alive_t1": 501, "alive_t2": 296, "parents_t1": 47, "parents_t2": 26, "prior_in_water": 603,
}


def check():
    S = SIM
    np.set_printoptions(precision=4, suppress=True)
    r = {
        "gps_t0": S["gps"][0], "est_t1": S["est"][1], "est_t2": S["est"][2],
        "alive_t1": int(S["water_t1"].sum()), "alive_t2": int(S["water_t2"].sum()),
        "parents_t1": len(np.unique(S["idx_t1"])), "parents_t2": len(np.unique(S["idx_t2"])),
        "prior_in_water": int(winding_river_map(S["prior"][:, 0], S["prior"][:, 1]).sum()),
    }
    ok = True
    for key, ref in ANCHORS.items():
        v = r[key]
        match = np.allclose(v, ref, atol=1e-4) if isinstance(ref, tuple) else v == ref
        ok &= bool(match)
        print(f"  {key:14s} = {np.round(v, 4) if isinstance(ref, tuple) else v}"
              f"   (old: {ref})  {'ok' if match else 'DIFFERS'}")
    ess = [1 / np.sum(S[f"weights_t{t}"] ** 2) for t in (1, 2)]
    error = np.linalg.norm(S["est"][2] - S["true"][2])
    print(f"  ESS t1 = {ess[0]:.2f}, ESS t2 = {ess[1]:.2f}; arrival error = {error:.3f}")
    print(f"  prior: {N_PARTICLES - r['prior_in_water']} of {N_PARTICLES} hypotheses outside "
          f"the water; {(S['prior'][:, 0] < 0).sum()} with x < 0 (outside the frame)")
    if not ok:
        raise SystemExit("ERROR: the simulation does not reproduce the old script.")
    print("check: boat scenario done")


if __name__ == "__main__":
    apply_style()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("check", "all"):
        check()
    if mode in ("figures", "all"):
        figure_initial_cloud()
        figure_weights()
        figure_resampling()
        figure_final_estimate()
    if mode in ("gif", "all"):
        boat_animation()
