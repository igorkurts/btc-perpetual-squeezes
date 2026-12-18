"""
============================================================================
TEACHING NUTS FOR THREE THESIS FIGURES
============================================================================

Generates three teaching figures about HMC and NUTS on a 2D Gaussian
mixture.

Visual metaphors:
  1. The blindfolded explorer: HMC with fixed length.
  2. The tree over time: NUTS doubles the trajectory by flipping a coin.
  3. The emergency brake: U-turn stop via dot product.

The selection of each figure is automatic: the script tests hundreds of seeds,
varies the integration step and the scale of the initial momentum, applies
visual scores and saves only the best examples.
============================================================================
"""

from pathlib import Path
import os

MPL_CACHE = Path("/tmp/matplotlib-cache")
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc


plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.labelcolor": "#111827",
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "font.size": 10.5,
        "axes.titlesize": 12.2,
        "axes.titleweight": "semibold",
    }
)


RNG = np.random.default_rng(42)
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import OUTPUTS  # noqa: E402

# Figures: outputs/nuts/.
FIG_DIR = OUTPUTS / "nuts"


# ============================================================================
# 1. STYLE AND TEACHING POSTERIOR
# ============================================================================
INK = "#111827"
HMC_GREY = "#6B7280"
HMC_LONG = "#7C3AED"
NUTS_GREEN = "#15803D"
FORWARD = "#2563EB"
BACKWARD = "#D97706"
WASTE = "#9F1239"
ACCENT = "#F59E0B"
LIGHT_BAND = "#DBEAFE"
SOFT_GREY = "#E5E7EB"
SPINE = "#CBD5E1"
DOUBLING_COLORS = ["#E9A03A", "#F2C94C", "#3B82F6", "#2F9E44", "#9B5DE5"]

# ----------------------------------------------------------------------------
# "Composite style" system: each visual role carries COLOR + MARKER +
# FILL + LINESTYLE. In grayscale the shape alone tells them apart.
# ----------------------------------------------------------------------------
STYLE_HMC_SHORT = {
    "color": HMC_GREY,
    "marker": "o",
    "fill": False,        # empty circle
    "edge_lw": 1.1,
    "linestyle": ":",     # short dash
    "endpoint_marker": "s",
    "hatch": None,
}
STYLE_HMC_USEFUL = {
    "color": HMC_LONG,
    "marker": "s",        # square
    "fill": False,
    "edge_lw": 1.4,
    "linestyle": "-",
    "endpoint_marker": "D",
    "hatch": None,
}
STYLE_HMC_WASTE = {
    "color": WASTE,
    "marker": "X",        # filled X - encodes "waste"
    "fill": True,
    "edge_lw": 1.0,
    "linestyle": "--",
    "endpoint_marker": "X",
    "hatch": "////",
}
STYLE_NUTS = {
    "color": NUTS_GREEN,
    "marker": "^",        # triangle - encodes "automatic stop"
    "fill": True,
    "edge_lw": 1.2,
    "linestyle": "-",
    "endpoint_marker": "h",  # hexagon
    "hatch": None,
}

DOUBLING_MARKERS = ["o", "s", "D", "^", "v"]
DOUBLING_FILLS = [True, False, True, False, True]

XMIN, XMAX = -4.4, 5.2
YMIN, YMAX = -3.7, 4.1

MU1 = np.array([-2.0, -1.0])
MU2 = np.array([0.0, 2.0])
MU3 = np.array([2.5, -0.5])

SIG1 = np.array([[0.5, 0.2], [0.2, 0.5]])
SIG2 = np.array([[0.8, -0.2], [-0.2, 0.8]])
SIG3 = np.array([[1.2, 0.3], [0.3, 1.2]])

WEIGHTS = np.array([0.1, 0.3, 0.6])
MODES = [MU1, MU2, MU3]
COVS = [SIG1, SIG2, SIG3]
INV_COVS = [np.linalg.inv(SIG1), np.linalg.inv(SIG2), np.linalg.inv(SIG3)]
LOG_DETS = [np.log(np.linalg.det(SIG1)), np.log(np.linalg.det(SIG2)), np.log(np.linalg.det(SIG3))]


def log_pdf_gauss(theta, mu, inv_cov, log_det):
    delta = theta - mu
    return -0.5 * (delta @ inv_cov @ delta) - 0.5 * log_det - np.log(2.0 * np.pi)


def log_target(theta):
    terms = []
    for mu, inv_cov, log_det, weight in zip(MODES, INV_COVS, LOG_DETS, WEIGHTS):
        terms.append(log_pdf_gauss(theta, mu, inv_cov, log_det) + np.log(weight))
    return np.logaddexp(np.logaddexp(terms[0], terms[1]), terms[2])


def grad_log_target(theta):
    weighted_logs = []
    grads = []
    for mu, inv_cov, log_det, weight in zip(MODES, INV_COVS, LOG_DETS, WEIGHTS):
        log_component = log_pdf_gauss(theta, mu, inv_cov, log_det) + np.log(weight)
        weighted_logs.append(log_component)
        grads.append(-inv_cov @ (theta - mu))

    total = np.logaddexp(np.logaddexp(weighted_logs[0], weighted_logs[1]), weighted_logs[2])
    probs = np.exp(np.array(weighted_logs) - total)
    return probs[0] * grads[0] + probs[1] * grads[1] + probs[2] * grads[2]


xx, yy = np.meshgrid(np.linspace(XMIN, XMAX, 260), np.linspace(YMIN, YMAX, 230))
grid_points = np.c_[xx.ravel(), yy.ravel()]
log_z = np.array([log_target(point) for point in grid_points]).reshape(xx.shape)
z = np.exp(log_z - log_z.max())


# ============================================================================
# 2. HAMILTONIAN ENGINE AND GEOMETRIC UTILITIES
# ============================================================================
def leapfrog(theta, momentum, step_size):
    momentum_half = momentum + 0.5 * step_size * grad_log_target(theta)
    theta_new = theta + step_size * momentum_half
    momentum_new = momentum_half + 0.5 * step_size * grad_log_target(theta_new)
    return theta_new, momentum_new


def integrate_segment(theta0, momentum0, step_size, n_steps):
    theta = theta0.copy()
    momentum = momentum0.copy()
    points = [theta.copy()]
    momenta = [momentum.copy()]

    for _ in range(n_steps):
        theta, momentum = leapfrog(theta, momentum, step_size)
        if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(momentum)):
            return None, None
        if theta[0] < XMIN - 0.8 or theta[0] > XMAX + 0.8 or theta[1] < YMIN - 0.8 or theta[1] > YMAX + 0.8:
            return None, None
        points.append(theta.copy())
        momenta.append(momentum.copy())

    return np.asarray(points, dtype=float), np.asarray(momenta, dtype=float)


def fixed_hamiltonian_path(theta0, momentum0, step_size, n_steps):
    return integrate_segment(theta0, momentum0, step_size, n_steps)


def norm(vec):
    return float(np.linalg.norm(vec))


def angle_degrees(v1, v2):
    n1 = norm(v1)
    n2 = norm(v2)
    if n1 <= 1e-12 or n2 <= 1e-12:
        return np.nan
    cosine = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def within_frame(points):
    points = np.asarray(points, dtype=float)
    return (
        np.all(np.isfinite(points))
        and points[:, 0].min() >= XMIN - 0.15
        and points[:, 0].max() <= XMAX + 0.15
        and points[:, 1].min() >= YMIN - 0.15
        and points[:, 1].max() <= YMAX + 0.15
    )


def path_length(points):
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def first_uturn_index(path, momenta):
    start = path[0]
    for idx in range(2, len(path)):
        span = path[idx] - start
        if np.dot(span, momenta[idx]) < 0.0:
            return idx
    return None


# ============================================================================
# Short chain simulations for the empirical panel of Figure 1
# ============================================================================
def hmc_chain(rng, theta0, step_size, L, n_iters):
    """HMC chain with fixed step size and number of steps.

    Accepts/rejects via Metropolis using the Hamiltonian. Returns the list
    of samples (one per iteration) and the total cost in gradients.
    """
    theta = np.asarray(theta0, dtype=float).copy()
    samples = [theta.copy()]
    grad_cost = 0
    for _ in range(n_iters):
        momentum = rng.normal(size=2)
        # evaluates the initial Hamiltonian
        H0 = -log_target(theta) + 0.5 * np.dot(momentum, momentum)
        theta_prop = theta.copy()
        p_prop = momentum.copy()
        diverged = False
        for _step in range(L):
            theta_prop, p_prop = leapfrog(theta_prop, p_prop, step_size)
            grad_cost += 2  # leapfrog makes 2 gradient evaluations per step
            if not (np.all(np.isfinite(theta_prop)) and np.all(np.isfinite(p_prop))):
                diverged = True
                break
        if diverged:
            samples.append(theta.copy())
            continue
        H1 = -log_target(theta_prop) + 0.5 * np.dot(p_prop, p_prop)
        log_alpha = H0 - H1
        if np.log(rng.uniform()) < log_alpha:
            theta = theta_prop
        samples.append(theta.copy())
    return np.asarray(samples, dtype=float), int(grad_cost)


def nuts_like_chain(rng, theta0, step_size, n_iters, max_depth=7):
    """Teaching variant of NUTS: doubles the trajectory forward/backward
    until it detects a U-turn in the current subtree. No slice sampling -- the
    sample of each iteration is the endpoint of the tree farthest
    from the origin of the iteration. Enough for teaching comparisons.
    """
    theta = np.asarray(theta0, dtype=float).copy()
    samples = [theta.copy()]
    grad_cost = 0

    for _ in range(n_iters):
        momentum0 = rng.normal(size=2)
        theta_minus = theta.copy()
        theta_plus = theta.copy()
        p_minus = momentum0.copy()
        p_plus = momentum0.copy()

        candidate = theta.copy()
        best_dist = 0.0
        stopped = False

        for depth in range(max_depth):
            n_steps = 2 ** depth
            direction = 1 if rng.uniform() < 0.5 else -1
            if direction == 1:
                pts, mom = integrate_segment(theta_plus, p_plus, step_size, n_steps)
                if pts is None:
                    stopped = True
                    break
                grad_cost += 2 * n_steps
                theta_plus = pts[-1].copy()
                p_plus = mom[-1].copy()
                # candidate: farthest point of this branch
                for q in pts[1:]:
                    d = norm(q - theta)
                    if d > best_dist:
                        best_dist = d
                        candidate = q.copy()
            else:
                pts, mom = integrate_segment(theta_minus, p_minus, -step_size, n_steps)
                if pts is None:
                    stopped = True
                    break
                grad_cost += 2 * n_steps
                theta_minus = pts[-1].copy()
                p_minus = mom[-1].copy()
                for q in pts[1:]:
                    d = norm(q - theta)
                    if d > best_dist:
                        best_dist = d
                        candidate = q.copy()

            # U-turn criterion at the endpoints
            span = theta_plus - theta_minus
            if np.dot(span, p_minus) < 0.0 or np.dot(span, p_plus) < 0.0:
                stopped = True
                break

        # Accepts the best candidate (teaching version, without slice/Metropolis)
        theta = candidate.copy()
        samples.append(theta.copy())
        if not stopped:
            pass  # reached max_depth without a U-turn

    return np.asarray(samples, dtype=float), int(grad_cost)


def coverage_metric(samples):
    """How well the samples cover the three modes.

    Returns the fraction of modes that have at least one sample within
    1.4 units, multiplied by the log of the dispersion of the samples.
    """
    if len(samples) < 2:
        return 0.0
    dists_to_modes = []
    for mode in MODES:
        dists = np.linalg.norm(samples - mode, axis=1)
        dists_to_modes.append(dists.min())
    visited = sum(d < 1.4 for d in dists_to_modes)
    spread = float(np.std(samples, axis=0).sum())
    return float(visited) / 3.0 * (1.0 + np.tanh(spread))


def effective_step(samples):
    """Mean distance between consecutive samples. Captures
    "how decorrelated" the samples are: low values
    indicate a random walk, high values indicate fast mixing.
    """
    if len(samples) < 2:
        return 0.0
    diffs = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    return float(diffs.mean())


def modes_visited(samples, threshold=1.2):
    """Number of posterior modes visited (passed nearby)."""
    if len(samples) == 0:
        return 0
    visited = 0
    for mode in MODES:
        dists = np.linalg.norm(samples - mode, axis=1)
        if dists.min() < threshold:
            visited += 1
    return int(visited)


def radial_monotonic_penalty(distances, apex_idx):
    if apex_idx <= 1 or apex_idx >= len(distances) - 1:
        return 10.0
    before = np.diff(distances[: apex_idx + 1])
    after = np.diff(distances[apex_idx:])
    penalty = np.sum(before < -0.03) + np.sum(after > 0.03)
    return float(penalty)


def ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(a, b, c, d):
    if (
        max(a[0], b[0]) < min(c[0], d[0])
        or max(c[0], d[0]) < min(a[0], b[0])
        or max(a[1], b[1]) < min(c[1], d[1])
        or max(c[1], d[1]) < min(a[1], b[1])
    ):
        return False
    return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)


def count_self_crossings(segments):
    line_segments = []
    for seg_idx, seg in enumerate(segments):
        pts = seg["points"]
        for i in range(len(pts) - 1):
            line_segments.append((seg_idx, i, pts[i], pts[i + 1]))

    crossings = 0
    for idx_a, (seg_a, sub_a, a0, a1) in enumerate(line_segments):
        for seg_b, sub_b, b0, b1 in line_segments[idx_a + 1:]:
            if seg_a == seg_b and abs(sub_a - sub_b) <= 1:
                continue
            if np.allclose(a0, b0) or np.allclose(a0, b1) or np.allclose(a1, b0) or np.allclose(a1, b1):
                continue
            if segments_intersect(a0, a1, b0, b1):
                crossings += 1
    return crossings


def count_close_approaches(segments, threshold=0.18):
    points = []
    owners = []
    for seg_idx, seg in enumerate(segments):
        for point in seg["points"]:
            points.append(point)
            owners.append(seg_idx)
    if len(points) < 4:
        return 0

    points = np.asarray(points, dtype=float)
    close_pairs = 0
    for i in range(len(points)):
        for j in range(i + 2, len(points)):
            if owners[i] == owners[j] and abs(i - j) <= 2:
                continue
            if norm(points[i] - points[j]) < threshold:
                close_pairs += 1
    return close_pairs


def total_segment_length(segments):
    return float(sum(path_length(seg["points"]) for seg in segments))


def frame_margin(point):
    return float(min(point[0] - XMIN, XMAX - point[0], point[1] - YMIN, YMAX - point[1]))


def stage_color(depth):
    return DOUBLING_COLORS[depth % len(DOUBLING_COLORS)]


def sample_start(rng):
    mode_idx = int(rng.choice(3, p=WEIGHTS / WEIGHTS.sum()))
    eigvals, eigvecs = np.linalg.eigh(COVS[mode_idx])
    offset = eigvecs @ (np.sqrt(eigvals) * rng.normal(scale=0.55, size=2))
    return MODES[mode_idx] + offset


def sample_momentum(rng):
    direction = rng.normal(size=2)
    direction /= max(norm(direction), 1e-9)
    return direction * rng.uniform(0.65, 1.65)


def simulate_bidirectional_tree(theta0, momentum0, step_size, directions, max_depth):
    theta_minus = theta0.copy()
    theta_plus = theta0.copy()
    p_minus = momentum0.copy()
    p_plus = momentum0.copy()

    segments = []
    stop = None

    for depth in range(max_depth):
        direction = int(directions[depth])
        n_steps = 2 ** depth

        if direction == 1:
            points, momenta = integrate_segment(theta_plus, p_plus, step_size, n_steps)
            if points is None or not within_frame(points):
                return {"valid": False}
            theta_plus = points[-1].copy()
            p_plus = momenta[-1].copy()
        else:
            points, momenta = integrate_segment(theta_minus, p_minus, -step_size, n_steps)
            if points is None or not within_frame(points):
                return {"valid": False}
            theta_minus = points[-1].copy()
            p_minus = momenta[-1].copy()

        segments.append(
            {
                "depth": depth,
                "direction": direction,
                "n_steps": n_steps,
                "points": points,
                "momenta": momenta,
                "start_point": points[0].copy(),
                "end_point": points[-1].copy(),
            }
        )

        span = theta_plus - theta_minus
        dot_minus = float(np.dot(span, p_minus))
        dot_plus = float(np.dot(span, p_plus))

        stop_candidates = []
        if dot_minus < 0.0:
            stop_candidates.append(
                {
                    "side": "minus",
                    "origin": theta_minus.copy(),
                    "momentum": p_minus.copy(),
                    "distance_vector": span.copy(),
                    "angle": angle_degrees(span, p_minus),
                    "dot": dot_minus,
                }
            )
        if dot_plus < 0.0:
            stop_candidates.append(
                {
                    "side": "plus",
                    "origin": theta_plus.copy(),
                    "momentum": p_plus.copy(),
                    "distance_vector": span.copy(),
                    "angle": angle_degrees(span, p_plus),
                    "dot": dot_plus,
                }
            )

        if stop_candidates:
            stop = {
                "depth": depth,
                "theta_minus": theta_minus.copy(),
                "theta_plus": theta_plus.copy(),
                "p_minus": p_minus.copy(),
                "p_plus": p_plus.copy(),
                "candidates": stop_candidates,
            }
            break

    return {
        "valid": True,
        "start": theta0.copy(),
        "momentum0": momentum0.copy(),
        "step_size": float(step_size),
        "directions": [int(d) for d in directions[: len(segments)]],
        "segments": segments,
        "theta_minus": theta_minus.copy(),
        "theta_plus": theta_plus.copy(),
        "p_minus": p_minus.copy(),
        "p_plus": p_plus.copy(),
        "stop": stop,
    }


# ============================================================================
# 3. GRID SEARCHES
# ============================================================================
def search_figure_1(n_seeds=300, n_short=5, n_long=30):
    eps_grid = np.linspace(0.16, 0.34, 10)
    momentum_scales = (0.85, 1.0, 1.15)
    best = None

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        theta0 = sample_start(rng)
        base_momentum = sample_momentum(rng)

        for eps in eps_grid:
            for scale in momentum_scales:
                momentum0 = base_momentum * scale
                long_path, long_momenta = fixed_hamiltonian_path(theta0, momentum0, eps, n_long)
                short_path, short_momenta = fixed_hamiltonian_path(theta0, momentum0, eps, n_short)

                if long_path is None or short_path is None:
                    continue
                if not within_frame(long_path):
                    continue

                stop_idx = first_uturn_index(long_path, long_momenta)
                if stop_idx is None:
                    continue

                distances = np.linalg.norm(long_path - long_path[0], axis=1)
                apex_idx = int(np.argmax(distances))
                max_radius = float(distances[apex_idx])
                end_distance = norm(long_path[-1] - long_path[0])
                short_distance = norm(short_path[-1] - short_path[0])

                if max_radius < 1.8 or end_distance > 0.85 or stop_idx < 7 or stop_idx > 24:
                    continue

                penalty = radial_monotonic_penalty(distances, apex_idx)
                short_ratio = short_distance / max(max_radius, 1e-9)
                closure_term = np.exp(-((end_distance - 0.22) / 0.22) ** 2)
                apex_term = np.exp(-((stop_idx - apex_idx) / 2.1) ** 2)
                short_term = np.exp(-((short_ratio - 0.32) / 0.14) ** 2)
                center_term = np.exp(-((stop_idx - 16.0) / 4.8) ** 2)
                radius_term = np.tanh(max_radius / 2.4)

                score = (
                    4.8 * closure_term
                    + 4.0 * apex_term
                    + 2.8 * short_term
                    + 2.0 * center_term
                    + 1.6 * radius_term
                    - 0.9 * penalty
                )

                candidate = {
                    "score": float(score),
                    "seed": seed,
                    "theta0": theta0.copy(),
                    "momentum0": momentum0.copy(),
                    "step_size": float(eps),
                    "short_path": short_path,
                    "long_path": long_path,
                    "long_momenta": long_momenta,
                    "short_momenta": short_momenta,
                    "stop_idx": int(stop_idx),
                    "apex_idx": int(apex_idx),
                    "end_distance": float(end_distance),
                    "short_distance": float(short_distance),
                    "max_radius": float(max_radius),
                }

                if best is None or candidate["score"] > best["score"]:
                    best = candidate

    if best is None:
        raise RuntimeError("Could not find a clear example for Figure 1.")

    best["nuts_path"] = best["long_path"][: best["stop_idx"] + 1]
    best["nuts_stop"] = best["long_path"][best["stop_idx"]].copy()
    waste_idx = min(len(best["long_path"]) - 1, best["stop_idx"] + max(4, (n_long - best["stop_idx"]) // 2))
    best["waste_idx"] = int(waste_idx)
    return best


def score_tree_candidate(sim):
    if not sim["valid"]:
        return -np.inf
    if len(sim["segments"]) != 4:
        return -np.inf

    directions = sim["directions"]
    if len(set(directions)) < 2:
        return -np.inf

    span = norm(sim["theta_plus"] - sim["theta_minus"])
    total_len = total_segment_length(sim["segments"])
    if span < 1.9 or total_len <= 0.0:
        return -np.inf

    crossings = count_self_crossings(sim["segments"])
    close_pairs = count_close_approaches(sim["segments"])
    switches = sum(directions[i] != directions[i - 1] for i in range(1, len(directions)))
    straightness = span / total_len
    start_margin = frame_margin(sim["start"])

    score = (
        6.0 * straightness
        + 1.3 * switches
        + 0.55 * span
        + 0.18 * start_margin
        - 3.8 * crossings
        - 0.4 * close_pairs
    )
    return float(score)


def search_figure_2(n_seeds=400, max_depth=4):
    eps_grid = np.linspace(0.18, 0.33, 9)
    momentum_scales = (0.85, 1.0, 1.2)
    best = None

    for seed in range(n_seeds):
        rng = np.random.default_rng(10_000 + seed)
        theta0 = sample_start(rng)
        base_momentum = sample_momentum(rng)
        base_directions = rng.choice([-1, 1], size=max_depth)

        for eps in eps_grid:
            for scale in momentum_scales:
                sim = simulate_bidirectional_tree(theta0, base_momentum * scale, eps, base_directions, max_depth=max_depth)
                score = score_tree_candidate(sim)
                if np.isfinite(score):
                    candidate = {
                        "score": score,
                        "seed": seed,
                        "theta0": theta0.copy(),
                        "momentum0": (base_momentum * scale).copy(),
                        "step_size": float(eps),
                        "simulation": sim,
                    }
                    if best is None or candidate["score"] > best["score"]:
                        best = candidate

    if best is None:
        raise RuntimeError("Could not find a clean tree with depth 3 for Figure 2.")
    return best


def score_uturn_candidate(sim, stop_candidate):
    """Scores a stopping candidate for Figure 3.

    The candidate already comes enriched with the simplified criterion of the
    chapter text, (theta_current - theta_initial) . r_current: `chord` is the
    initial->current displacement, `angle_house`/`dot_house` are the angle
    and the dot product between that displacement and the current momentum.
    """
    angle = stop_candidate["angle_house"]
    if not (95.0 < angle < 110.0):
        return -np.inf

    chord_norm = norm(stop_candidate["chord"])
    if chord_norm < 1.55:
        return -np.inf

    origin_margin = frame_margin(stop_candidate["origin"])
    momentum_norm = norm(stop_candidate["momentum"])
    crossings = count_self_crossings(sim["segments"])
    angle_term = np.exp(-((angle - 102.0) / 5.0) ** 2)
    depth_penalty = max(0, len(sim["segments"]) - 4)

    score = (
        5.0 * angle_term
        + 0.6 * chord_norm
        + 0.3 * momentum_norm
        + 0.18 * origin_margin
        - 2.5 * crossings
        - 0.55 * depth_penalty
    )
    return float(score)


def search_figure_3(n_seeds=500, max_depth=4):
    eps_grid = np.linspace(0.18, 0.34, 10)
    momentum_scales = (0.82, 1.0, 1.18)
    best = None

    for seed in range(n_seeds):
        rng = np.random.default_rng(20_000 + seed)
        theta0 = sample_start(rng)
        base_momentum = sample_momentum(rng)
        directions = rng.choice([-1, 1], size=max_depth)

        for eps in eps_grid:
            for scale in momentum_scales:
                sim = simulate_bidirectional_tree(theta0, base_momentum * scale, eps, directions, max_depth=max_depth)
                if not sim["valid"] or sim["stop"] is None:
                    continue

                for stop_candidate in sim["stop"]["candidates"]:
                    # Only the *forward* (plus) endpoint: there the stored
                    # momentum coincides with the visible direction of advance
                    # of the drawn branch. At the backward endpoint the
                    # forward-time momentum points against the drawn motion.
                    if stop_candidate["side"] != "plus":
                        continue

                    stop_candidate = dict(stop_candidate)
                    chord = stop_candidate["origin"] - sim["start"]
                    stop_candidate["chord"] = chord.copy()
                    stop_candidate["dot_house"] = float(np.dot(chord, stop_candidate["momentum"]))
                    stop_candidate["angle_house"] = angle_degrees(chord, stop_candidate["momentum"])

                    # Panel A illustrates the criterion in the simplified form
                    # of the text: (theta_current - theta_initial) . r < 0.
                    if stop_candidate["dot_house"] >= 0.0:
                        continue

                    score = score_uturn_candidate(sim, stop_candidate)
                    if not np.isfinite(score):
                        continue

                    candidate = {
                        "score": score,
                        "seed": seed,
                        "theta0": theta0.copy(),
                        "momentum0": (base_momentum * scale).copy(),
                        "step_size": float(eps),
                        "simulation": sim,
                        "stop_candidate": stop_candidate,
                    }
                    if best is None or candidate["score"] > best["score"]:
                        best = candidate

    if best is None:
        raise RuntimeError("Could not find a U-turn stop with a clear angle for Figure 3.")
    return best


# ============================================================================
# 4. DRAWING
# ============================================================================
def style_axes(ax):
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.set_xlabel(r"$\theta_1$")
    ax.set_ylabel(r"$\theta_2$")
    ax.contourf(xx, yy, z, levels=np.linspace(0.05, 0.95, 10), cmap="Greys", alpha=0.12, zorder=0)
    ax.contour(xx, yy, z, levels=np.linspace(0.12, 0.90, 8), colors="#CBD5E1", linewidths=0.8, alpha=0.7, zorder=1)
    for spine in ax.spines.values():
        spine.set_color(SPINE)
        spine.set_linewidth(0.9)
    ax.grid(False)
    ax.tick_params(labelsize=9.2)


def add_arrow(ax, start, end, color, lw=2.4, linestyle="-", alpha=1.0, zorder=8, mutation_scale=13):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            lw=lw,
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            mutation_scale=mutation_scale,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def draw_path(ax, points, color, lw=2.2, alpha=0.95, linestyle="-", zorder=7):
    points = np.asarray(points, dtype=float)
    ax.plot(
        points[:, 0],
        points[:, 1],
        color=color,
        lw=lw,
        alpha=alpha,
        linestyle=linestyle,
        solid_capstyle="round",
        zorder=zorder,
    )
    if len(points) >= 2:
        add_arrow(ax, points[-2], points[-1], color, lw=lw, linestyle=linestyle, alpha=alpha, zorder=zorder + 1)


def draw_start(ax, point, label=None):
    ax.scatter(
        point[0],
        point[1],
        s=64,
        facecolors=INK,
        edgecolors="white",
        linewidths=1.1,
        zorder=12,
    )
    if label:
        ax.text(point[0] + 0.12, point[1] - 0.22, label, color=INK, fontsize=9.1, fontweight="bold", zorder=13)


def draw_stop(ax, point, color, label=None, marker="o"):
    ax.scatter(
        point[0],
        point[1],
        s=86,
        marker=marker,
        facecolors=color,
        edgecolors="white",
        linewidths=1.2,
        zorder=13,
    )
    if label:
        ax.text(point[0], point[1] + 0.28, label, ha="center", color=color, fontsize=9.2, fontweight="bold", zorder=14)


def draw_vector(ax, origin, vector, color, label, scale=0.95, lw=2.5, label_offset=0.16, zorder=16):
    vec = np.asarray(vector, dtype=float)
    if norm(vec) <= 1e-12:
        return origin
    end = origin + scale * vec / norm(vec)
    add_arrow(ax, origin, end, color=color, lw=lw, zorder=zorder, mutation_scale=15)
    mid = origin + 0.60 * (end - origin)
    perp = np.array([-(end - origin)[1], (end - origin)[0]])
    perp /= max(norm(perp), 1e-9)
    text_pos = mid + label_offset * perp
    ax.text(
        text_pos[0],
        text_pos[1],
        label,
        color=color,
        fontsize=9.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=zorder + 1,
    )
    return end


def draw_angle_arc(ax, origin, v1, v2, radius=0.52, color=ACCENT):
    a1 = np.degrees(np.arctan2(v1[1], v1[0]))
    a2 = np.degrees(np.arctan2(v2[1], v2[0]))
    diff = (a2 - a1 + 180.0) % 360.0 - 180.0
    theta1 = a1
    theta2 = a1 + diff
    if theta2 < theta1:
        theta1, theta2 = theta2, theta1
    arc = Arc(origin, width=2 * radius, height=2 * radius, theta1=theta1, theta2=theta2, color=color, lw=2.0, zorder=17)
    ax.add_patch(arc)


def annotate_segment(ax, points, text, color, depth):
    mid_idx = max(0, len(points) // 2 - 1)
    a = points[mid_idx]
    b = points[mid_idx + 1]
    midpoint = 0.5 * (a + b)
    tangent = b - a
    tangent /= max(norm(tangent), 1e-9)
    perp = np.array([-tangent[1], tangent[0]])
    perp /= max(norm(perp), 1e-9)
    sign = 1.0 if color == FORWARD else -1.0
    offset_perp = (0.20 + 0.05 * depth) * sign
    offset_parallel = (0.10 + 0.04 * depth) * (-sign)
    extra_perp = {0: 0.10, 1: 0.08, 2: 0.03}.get(depth, 0.0) * sign
    extra_parallel = {0: 0.16, 1: 0.12, 2: 0.05}.get(depth, 0.0) * (-sign)
    pos = midpoint + (offset_perp + extra_perp) * perp + (offset_parallel + extra_parallel) * tangent
    ax.text(
        pos[0],
        pos[1],
        text,
        color=color,
        fontsize=9.0,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, alpha=0.92),
        zorder=14,
    )


def draw_step_segment_styled(
    ax,
    points,
    style,
    include_first_point=False,
    lw=2.2,
    line_alpha=0.95,
    point_alpha=0.98,
    point_size=30,
    zorder=8,
    draw_arrow=True,
):
    """Draws a stretch of trajectory using a *composite style*.

    `style` is a dict with keys color, marker, fill, edge_lw, linestyle.
    The combination ensures that even in grayscale the stretch remains
    distinguishable by the markers and by the line pattern.
    """
    points = np.asarray(points, dtype=float)
    color = style["color"]
    marker = style.get("marker", "o")
    fill = style.get("fill", False)
    edge_lw = style.get("edge_lw", 1.1)
    linestyle = style.get("linestyle", "-")

    ax.plot(
        points[:, 0],
        points[:, 1],
        color=color,
        lw=lw,
        alpha=line_alpha,
        linestyle=linestyle,
        solid_capstyle="round",
        dash_capstyle="round",
        zorder=zorder,
    )
    idx = slice(None) if include_first_point else slice(1, None)
    pts = points[idx]
    if len(pts) > 0:
        face = color if fill else "white"
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=point_size,
            marker=marker,
            facecolors=face,
            edgecolors=color,
            linewidths=edge_lw,
            alpha=point_alpha,
            zorder=zorder + 1,
        )
    if draw_arrow and len(points) >= 2:
        add_arrow(
            ax,
            points[-2],
            points[-1],
            color=color,
            lw=max(1.4, lw - 0.15),
            alpha=line_alpha,
            zorder=zorder + 2,
            mutation_scale=11,
        )


def draw_step_segment(
    ax,
    points,
    color,
    include_first_point=False,
    lw=2.15,
    line_alpha=0.95,
    point_alpha=0.98,
    point_size=26,
    zorder=8,
):
    points = np.asarray(points, dtype=float)
    ax.plot(
        points[:, 0],
        points[:, 1],
        color=color,
        lw=lw,
        alpha=line_alpha,
        solid_capstyle="round",
        zorder=zorder,
    )
    idx = slice(None) if include_first_point else slice(1, None)
    pts = points[idx]
    if len(pts) > 0:
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=point_size,
            facecolors="white",
            edgecolors=color,
            linewidths=1.05,
            alpha=point_alpha,
            zorder=zorder + 1,
        )
    if len(points) >= 2:
        add_arrow(
            ax,
            points[-2],
            points[-1],
            color=color,
            lw=max(1.4, lw - 0.15),
            alpha=line_alpha,
            zorder=zorder + 2,
            mutation_scale=11,
        )


def draw_endpoint_triangle(ax, point, direction, size=92):
    marker = ">" if direction == 1 else "<"
    color = FORWARD if direction == 1 else BACKWARD
    ax.scatter(
        point[0],
        point[1],
        s=size,
        marker=marker,
        facecolors=color,
        edgecolors="white",
        linewidths=1.1,
        zorder=14,
    )


def draw_origin_dot(ax, point, size=64):
    ax.scatter(
        point[0],
        point[1],
        s=size,
        facecolors=INK,
        edgecolors="white",
        linewidths=1.1,
        zorder=14,
    )


def draw_step_strip_styled(ax, total_steps, active_steps, style, ghost_color=SPINE,
                           waste_from=None, waste_style=None):
    """Version of the step strip that uses the composite style."""
    ax.set_xlim(-0.5, total_steps + 0.5)
    ax.set_ylim(-1.0, 1.0)
    ax.axis("off")

    color = style["color"]
    marker = style.get("marker", "o")
    fill = style.get("fill", False)
    edge_lw = max(0.8, style.get("edge_lw", 1.0))
    linestyle = style.get("linestyle", "-")
    endpoint_marker = style.get("endpoint_marker", "o")

    xs = np.arange(total_steps + 1, dtype=float)
    ys = np.zeros_like(xs)
    ax.plot([0, total_steps], [0, 0], color=ghost_color, lw=1.0, alpha=0.7, zorder=1)
    ax.scatter(xs, ys, s=10, facecolors="white", edgecolors=ghost_color, linewidths=0.7, zorder=2)

    if active_steps <= 0:
        return

    active_x = xs[: active_steps + 1]
    active_y = ys[: active_steps + 1]

    def _segment_marker_fill(active_color, active_fill):
        return active_color if active_fill else "white"

    if waste_from is not None and waste_from < active_steps and waste_style is not None:
        keep_x = xs[: waste_from + 1]
        waste_x = xs[waste_from: active_steps + 1]
        ax.plot(keep_x, np.zeros_like(keep_x), color=color, lw=2.0, alpha=0.95,
                linestyle=linestyle, zorder=4, dash_capstyle="round")
        ax.plot(waste_x, np.zeros_like(waste_x), color=waste_style["color"], lw=2.1, alpha=0.95,
                linestyle=waste_style.get("linestyle", "-"), zorder=5, dash_capstyle="round")
        # Markers of the useful stretch
        if waste_from > 1:
            ax.scatter(xs[1:waste_from], ys[1:waste_from], s=18,
                       marker=marker,
                       facecolors=_segment_marker_fill(color, fill),
                       edgecolors=color, linewidths=edge_lw, zorder=6)
        # Markers of the wasted stretch
        wf = waste_from + 1
        ax.scatter(xs[wf: active_steps], ys[wf: active_steps], s=18,
                   marker=waste_style.get("marker", "X"),
                   facecolors=_segment_marker_fill(waste_style["color"], waste_style.get("fill", True)),
                   edgecolors=waste_style["color"], linewidths=max(0.8, waste_style.get("edge_lw", 1.0)),
                   zorder=7)
        end_color = waste_style["color"]
        end_marker = waste_style.get("endpoint_marker", endpoint_marker)
    else:
        ax.plot(active_x, active_y, color=color, lw=2.0, alpha=0.95,
                linestyle=linestyle, zorder=3, dash_capstyle="round")
        if active_steps > 1:
            ax.scatter(active_x[1:-1], active_y[1:-1], s=18,
                       marker=marker,
                       facecolors=_segment_marker_fill(color, fill),
                       edgecolors=color, linewidths=edge_lw, zorder=6)
        end_color = color
        end_marker = endpoint_marker

    ax.scatter([0], [0], s=30, facecolors=INK, edgecolors="white", linewidths=0.9, zorder=8)
    ax.scatter(
        [active_steps],
        [0],
        s=46,
        marker=end_marker,
        facecolors=end_color,
        edgecolors="white",
        linewidths=1.0,
        zorder=9,
    )


def draw_step_strip(ax, total_steps, active_steps, color, ghost_color=SPINE, waste_from=None, waste_color=WASTE, endpoint_marker="o"):
    ax.set_xlim(-0.5, total_steps + 0.5)
    ax.set_ylim(-1.0, 1.0)
    ax.axis("off")

    xs = np.arange(total_steps + 1, dtype=float)
    ys = np.zeros_like(xs)
    ax.plot([0, total_steps], [0, 0], color=ghost_color, lw=1.0, alpha=0.8, zorder=1)
    ax.scatter(xs, ys, s=12, facecolors="white", edgecolors=ghost_color, linewidths=0.8, zorder=2)

    if active_steps <= 0:
        return

    active_x = xs[: active_steps + 1]
    active_y = ys[: active_steps + 1]
    ax.plot(active_x, active_y, color=color, lw=2.0, alpha=0.95, zorder=3)

    if waste_from is not None and waste_from < active_steps:
        keep_x = xs[: waste_from + 1]
        waste_x = xs[waste_from: active_steps + 1]
        ax.plot(keep_x, np.zeros_like(keep_x), color=color, lw=2.0, alpha=0.95, zorder=4)
        ax.plot(waste_x, np.zeros_like(waste_x), color=waste_color, lw=2.1, alpha=0.95, zorder=5)
        ax.scatter(xs[1:waste_from], ys[1:waste_from], s=16, facecolors="white", edgecolors=color, linewidths=0.95, zorder=6)
        ax.scatter(xs[waste_from + 1: active_steps], ys[waste_from + 1: active_steps], s=16, facecolors="white", edgecolors=waste_color, linewidths=0.95, zorder=7)
        end_color = waste_color
    else:
        ax.scatter(active_x[1:-1], active_y[1:-1], s=16, facecolors="white", edgecolors=color, linewidths=0.95, zorder=6)
        end_color = color

    ax.scatter([0], [0], s=28, facecolors=INK, edgecolors="white", linewidths=0.9, zorder=8)
    ax.scatter(
        [active_steps],
        [0],
        s=34,
        marker=endpoint_marker,
        facecolors=end_color,
        edgecolors="white",
        linewidths=1.0,
        zorder=9,
    )


def ordered_new_states(segment):
    if segment["direction"] == 1:
        return [point.copy() for point in segment["points"][1:]]
    return [point.copy() for point in segment["points"][:0:-1]]


def make_leaf(point, color, stage, is_start=False):
    return {
        "kind": "leaf",
        "point": np.asarray(point, dtype=float),
        "color": color,
        "stage": int(stage),
        "is_start": bool(is_start),
    }


def build_balanced_tree_from_leaves(leaves, color):
    if len(leaves) == 1:
        return leaves[0]
    mid = len(leaves) // 2
    left = build_balanced_tree_from_leaves(leaves[:mid], color)
    right = build_balanced_tree_from_leaves(leaves[mid:], color)
    return {"kind": "node", "left": left, "right": right, "color": color}


def join_trees(left, right):
    return {"kind": "node", "left": left, "right": right, "color": SPINE}


def build_tree_from_simulation(simulation, upto=None):
    if upto is None:
        upto = len(simulation["segments"])

    tree = make_leaf(simulation["start"], INK, stage=-1, is_start=True)
    ordered_points = [simulation["start"].copy()]

    for segment in simulation["segments"][:upto]:
        states = ordered_new_states(segment)
        color = stage_color(segment["depth"])
        leaves = [make_leaf(state, color, stage=segment["depth"]) for state in states]
        subtree = build_balanced_tree_from_leaves(leaves, color)
        if segment["direction"] == -1:
            tree = join_trees(subtree, tree)
            ordered_points = states + ordered_points
        else:
            tree = join_trees(tree, subtree)
            ordered_points = ordered_points + states

    return tree, ordered_points


def tree_height(tree):
    if tree["kind"] == "leaf":
        return 0
    return 1 + max(tree_height(tree["left"]), tree_height(tree["right"]))


def count_leaves(tree):
    if tree["kind"] == "leaf":
        return 1
    return count_leaves(tree["left"]) + count_leaves(tree["right"])


def layout_tree(tree):
    positions = {}
    n_leaves = count_leaves(tree)
    max_depth = tree_height(tree)
    counter = {"i": 0}

    def _walk(node, depth):
        if node["kind"] == "leaf":
            x = counter["i"]
            counter["i"] += 1
            positions[id(node)] = (x, max_depth - depth)
            return x
        left_x = _walk(node["left"], depth + 1)
        right_x = _walk(node["right"], depth + 1)
        positions[id(node)] = (0.5 * (left_x + right_x), max_depth - depth)
        return positions[id(node)][0]

    _walk(tree, 0)
    return positions, n_leaves, max_depth


def find_leaf_path(tree, target_point):
    if tree["kind"] == "leaf":
        if np.allclose(tree["point"], target_point, atol=1e-7):
            return [tree]
        return None
    left = find_leaf_path(tree["left"], target_point)
    if left is not None:
        return [tree] + left
    right = find_leaf_path(tree["right"], target_point)
    if right is not None:
        return [tree] + right
    return None


def subtree_color(tree):
    if tree["kind"] == "leaf":
        return tree["color"]
    return tree.get("color", SPINE)


def draw_tree_panel(ax, tree, highlight_point=None):
    positions, n_leaves, max_depth = layout_tree(tree)
    highlight_nodes = set()
    if highlight_point is not None:
        path = find_leaf_path(tree, highlight_point)
        if path is not None:
            highlight_nodes = {id(node) for node in path}

    def _draw(node):
        x, y = positions[id(node)]
        if node["kind"] == "node":
            for child in (node["left"], node["right"]):
                cx, cy = positions[id(child)]
                edge_color = SPINE
                lw = 2.0
                alpha = 0.85
                ls = "-"
                if id(node) in highlight_nodes and id(child) in highlight_nodes:
                    edge_color = WASTE
                    lw = 2.5
                    alpha = 0.98
                    ls = "-"
                ax.plot([x, cx], [y, cy], color=edge_color, lw=lw, alpha=alpha,
                        linestyle=ls, solid_capstyle="round", zorder=3)
                _draw(child)
            ax.scatter([x], [y], s=14, facecolors="white", edgecolors=SPINE, linewidths=0.9, zorder=4)
        else:
            stage = int(node.get("stage", -1))
            if node["is_start"]:
                size = 38
                marker = "o"
                face = INK
                edge = "white"
                lw = 1.1
            else:
                st = stage_style(stage) if stage >= 0 else stage_style(0)
                marker = st["marker"]
                color = st["color"]
                fill = st.get("fill", False)
                size = 34 if not fill else 32
                face = color if fill else "white"
                edge = color
                lw = st.get("edge_lw", 1.1)
            if id(node) in highlight_nodes:
                # highlights the stopping leaf with a filled X
                marker = "X"
                face = WASTE
                edge = "white"
                size = 60
                lw = 1.2
            ax.scatter([x], [y], s=size, marker=marker,
                       facecolors=face, edgecolors=edge, linewidths=lw, zorder=5)

    _draw(tree)
    ax.set_xlim(-0.6, max(1.2, n_leaves - 0.4))
    ax.set_ylim(-0.4, max_depth + 0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")


def draw_direction_header(ax, simulation):
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(simulation["segments"]) - 0.2)
    ax.axis("off")

    if not simulation["segments"]:
        return

    max_steps = max(seg["n_steps"] for seg in simulation["segments"])
    center = 0.58

    for seg in simulation["segments"]:
        depth = seg["depth"]
        st = stage_style(depth)
        color = st["color"]
        marker = st["marker"]
        fill = st.get("fill", False)
        ls = st.get("linestyle", "-")
        y = len(simulation["segments"]) - 1 - depth
        ax.text(0.06, y, f"h={depth}", ha="left", va="center", fontsize=10.0, color="#64748B", fontweight="bold")

        length = 0.08 + 0.27 * (seg["n_steps"] / max_steps)
        if seg["direction"] == 1:
            start = (center, y)
            end = (center + length, y)
            label_x = center + 0.5 * length
            label = "forward"
        else:
            start = (center, y)
            end = (center - length, y)
            label_x = center - 0.5 * length
            label = "backward"

        # Dashed line according to the style
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=2.4,
                linestyle=ls, solid_capstyle="round", dash_capstyle="round", zorder=4)
        # Arrowhead as an oriented triangular marker (preserves the linestyle of the line)
        head_marker = ">" if seg["direction"] == 1 else "<"
        ax.scatter(
            [end[0]], [end[1]],
            s=110, marker=head_marker,
            facecolors=color, edgecolors=color, linewidths=0.6,
            zorder=7,
        )
        # Marker at the start to tell the levels apart in B&W
        ax.scatter(
            [start[0]], [start[1]],
            s=42, marker=marker,
            facecolors=color if fill else "white",
            edgecolors=color, linewidths=st.get("edge_lw", 1.1),
            zorder=6,
        )
        ax.text(label_x, y + 0.27, label, ha="center", va="bottom", fontsize=9.3, color=color, fontweight="bold")


def stage_style(depth):
    """Composite style for one doubling level (B&W friendly)."""
    return {
        "color": DOUBLING_COLORS[depth % len(DOUBLING_COLORS)],
        "marker": DOUBLING_MARKERS[depth % len(DOUBLING_MARKERS)],
        "fill": DOUBLING_FILLS[depth % len(DOUBLING_FILLS)],
        "edge_lw": 1.3 if depth % 2 == 0 else 1.1,
        "linestyle": "-" if depth % 2 == 0 else (0, (4, 1.5)),
        "endpoint_marker": DOUBLING_MARKERS[depth % len(DOUBLING_MARKERS)],
    }


def draw_stage_trajectory(ax, simulation, highlight_point=None, highlight_vector=None):
    style_axes(ax)
    draw_origin_dot(ax, simulation["start"])
    first = True
    for segment in simulation["segments"]:
        style = stage_style(segment["depth"])
        draw_step_segment_styled(
            ax,
            segment["points"],
            style,
            include_first_point=first,
            lw=2.2,
            point_size=34,
            zorder=8 + segment["depth"],
        )
        first = False

    if highlight_point is not None:
        ax.scatter(
            [highlight_point[0]],
            [highlight_point[1]],
            s=110,
            marker="X",
            facecolors=WASTE,
            edgecolors="white",
            linewidths=1.3,
            zorder=15,
        )

    if highlight_vector is not None:
        # Geometry exactly as the chapter text states the criterion:
        #   Delta_theta = theta_current - theta_initial   (initial -> current)
        #   r           = momentum at the current position (visible direction of advance)
        #   stop when angle(Delta_theta, r) > 90  <=>  Delta_theta . r < 0
        chord = highlight_vector["chord"]
        momentum = highlight_vector["momentum"]
        origin = highlight_vector["origin"]
        start = origin - chord
        d_unit = chord / max(norm(chord), 1e-9)
        m_unit = momentum / max(norm(momentum), 1e-9)
        perp_1 = np.array([-d_unit[1], d_unit[0]])
        perp_2 = -perp_1
        right_ref = perp_1 if np.dot(perp_1, m_unit) >= np.dot(perp_2, m_unit) else perp_2

        angle_deg = float(highlight_vector["angle_house"])
        dot_val = float(highlight_vector["dot_house"])

        # Delta_theta: solid arrow from the initial position to the current position
        add_arrow(ax, start, origin - 0.12 * d_unit, ACCENT, lw=2.7, zorder=16)
        mid = start + 0.52 * chord
        label_pos = mid - 0.30 * right_ref
        ax.text(
            label_pos[0], label_pos[1], r"$\Delta\theta$",
            color="#B45309", fontsize=11.5, fontweight="bold",
            ha="center", va="center", zorder=18,
        )

        # Direction of Delta_theta extended beyond the stop: the angle of
        # the criterion is measured against it.
        cont_end = origin + 1.02 * d_unit
        ax.plot(
            [origin[0], cont_end[0]], [origin[1], cont_end[1]],
            color=ACCENT, lw=1.8, linestyle=(0, (2.2, 2.2)), alpha=0.9, zorder=16,
        )

        # Perpendicular reference (90 degrees) and right-angle corner
        add_arrow(ax, origin, origin + 1.10 * right_ref, "#94A3B8", lw=2.0, linestyle="--", zorder=15)
        corner = 0.20
        p1 = origin + corner * d_unit
        p2 = p1 + corner * right_ref
        p3 = origin + corner * right_ref
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#94A3B8", lw=1.9, zorder=18)
        ax.plot([p2[0], p3[0]], [p2[1], p3[1]], color="#94A3B8", lw=1.9, zorder=18)

        # Current momentum r: continues the visible motion of the trajectory and has already
        # crossed the perpendicular -- it is the emergency brake.
        r_end = origin + 0.95 * m_unit
        add_arrow(ax, origin, r_end, WASTE, lw=2.7, zorder=17)
        r_label = r_end + 0.20 * m_unit
        ax.text(
            r_label[0], r_label[1], r"$r$",
            color=WASTE, fontsize=11.5, fontweight="bold",
            ha="center", va="center", zorder=18,
        )

        draw_angle_arc(ax, origin, d_unit, right_ref, radius=0.36, color="#94A3B8")
        draw_angle_arc(ax, origin, d_unit, m_unit, radius=0.62, color=WASTE)

        # Text box with the reading of the criterion
        angle_txt = f"{angle_deg:.1f}"
        dot_txt = f"{dot_val:.2f}"
        text = (
            f"angle: {angle_txt}°  >  90°\n"
            f"dot product: {dot_txt}  <  0"
        )
        ax.text(
            0.025, 0.97, text,
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9.4, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=WASTE, alpha=0.95),
            zorder=22,
        )


def save_pdf_png(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    return [png_path, pdf_path]


# ============================================================================
# 5. FIGURES
# ============================================================================
def make_figure_1(best):
    """Three trajectory panels (row 1) + three
    sampling panels with the same gradient budget (row 2) +
    three step strips (row 3).
    """
    # ------------------------------------------------------------------
    # Chains with the same computational budget
    # L_short and L_long match the L shown in the titles of row 1
    # ------------------------------------------------------------------
    eps_chain = best["step_size"]
    L_short = 5
    L_long = 30
    target_grads = 240  # common budget, in # of gradient evaluations
    chain_start = best["long_path"][0].copy()

    n_iters_short = max(1, target_grads // (2 * L_short))
    n_iters_long = max(1, target_grads // (2 * L_long))

    samples_short, cost_short = hmc_chain(np.random.default_rng(7), chain_start, eps_chain, L_short, n_iters_short)
    samples_long, cost_long = hmc_chain(np.random.default_rng(8), chain_start, eps_chain, L_long, n_iters_long)

    # NUTS: run until ~target_grads is spent
    rng_nuts = np.random.default_rng(9)
    nuts_samples_acc = [chain_start.copy()]
    nuts_cost_acc = 0
    nuts_iters = 0
    theta_n = chain_start.copy()
    while nuts_cost_acc < target_grads and nuts_iters < 200:
        s_n, c_n = nuts_like_chain(rng_nuts, theta_n, eps_chain, n_iters=1, max_depth=6)
        nuts_samples_acc.append(s_n[-1].copy())
        nuts_cost_acc += c_n
        theta_n = s_n[-1]
        nuts_iters += 1
    samples_nuts = np.asarray(nuts_samples_acc)
    cost_nuts = nuts_cost_acc

    # ------------------------------------------------------------------
    # Layout: 3 columns, 3 rows (path, cloud, strip)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15.4, 10.4))
    gs = fig.add_gridspec(
        3, 3,
        height_ratios=[1.0, 1.0, 0.16],
        hspace=0.18, wspace=0.18,
    )
    ax_short = fig.add_subplot(gs[0, 0])
    ax_long = fig.add_subplot(gs[0, 1], sharex=ax_short, sharey=ax_short)
    ax_nuts = fig.add_subplot(gs[0, 2], sharex=ax_short, sharey=ax_short)

    ax_cs = fig.add_subplot(gs[1, 0], sharex=ax_short, sharey=ax_short)
    ax_cl = fig.add_subplot(gs[1, 1], sharex=ax_short, sharey=ax_short)
    ax_cn = fig.add_subplot(gs[1, 2], sharex=ax_short, sharey=ax_short)

    strip_short = fig.add_subplot(gs[2, 0])
    strip_long = fig.add_subplot(gs[2, 1])
    strip_nuts = fig.add_subplot(gs[2, 2])

    for ax in (ax_short, ax_long, ax_nuts, ax_cs, ax_cl, ax_cn):
        style_axes(ax)
        ax.set_box_aspect(1.0)

    # hide the X axis label of the top row so it does not collide with the title of row 2
    for ax in (ax_short, ax_long, ax_nuts):
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)

    # hide the Y axis label of the middle and right columns
    for ax in (ax_long, ax_nuts, ax_cl, ax_cn):
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)

    start = best["long_path"][0]
    stop_idx = best["stop_idx"]

    # ------------------------------------------------------------------
    # ROW 1 - trajectories (one iteration of each method)
    # ------------------------------------------------------------------
    ax_short.set_title("Panel A — HMC with a short path (L=5)", pad=8)
    ax_long.set_title("Panel B — HMC with a long path (L=30)", pad=8)
    ax_nuts.set_title("Panel C — NUTS (adaptive L)", pad=8)

    draw_origin_dot(ax_short, start)
    draw_step_segment_styled(ax_short, best["short_path"], STYLE_HMC_SHORT,
                             include_first_point=False, lw=2.25, point_size=34)
    ax_short.scatter(
        [best["short_path"][-1, 0]],
        [best["short_path"][-1, 1]],
        s=92,
        marker=STYLE_HMC_SHORT["endpoint_marker"],
        facecolors=STYLE_HMC_SHORT["color"],
        edgecolors="white",
        linewidths=1.1,
        zorder=15,
    )

    keep_path = best["long_path"][: stop_idx + 1]
    waste_path = best["long_path"][stop_idx:]
    draw_origin_dot(ax_long, start)
    draw_step_segment_styled(ax_long, keep_path, STYLE_HMC_USEFUL,
                             include_first_point=False, lw=2.2, point_size=34, zorder=8)
    draw_step_segment_styled(ax_long, waste_path, STYLE_HMC_WASTE,
                             include_first_point=True, lw=2.2, point_size=38, zorder=11)
    ax_long.scatter(
        [best["long_path"][-1, 0]],
        [best["long_path"][-1, 1]],
        s=110,
        marker=STYLE_HMC_WASTE["endpoint_marker"],
        facecolors=STYLE_HMC_WASTE["color"],
        edgecolors="white",
        linewidths=1.4,
        zorder=15,
    )

    draw_origin_dot(ax_nuts, start)
    ax_nuts.plot(best["long_path"][:, 0], best["long_path"][:, 1],
                 color=SPINE, lw=1.0, alpha=0.55, linestyle=(0, (1, 2)), zorder=4)
    draw_step_segment_styled(ax_nuts, best["nuts_path"], STYLE_NUTS,
                             include_first_point=False, lw=2.4, point_size=36, zorder=9)
    ax_nuts.scatter(
        [best["nuts_stop"][0]],
        [best["nuts_stop"][1]],
        s=110,
        marker=STYLE_NUTS["endpoint_marker"],
        facecolors=STYLE_NUTS["color"],
        edgecolors="white",
        linewidths=1.3,
        zorder=15,
    )

    # ------------------------------------------------------------------
    # ROW 2 - sample clouds (same gradient budget)
    # ------------------------------------------------------------------
    step_s = effective_step(samples_short)
    step_l = effective_step(samples_long)
    step_n = effective_step(samples_nuts)
    modes_s = modes_visited(samples_short)
    modes_l = modes_visited(samples_long)
    modes_n = modes_visited(samples_nuts)

    ax_cs.set_title(f"Panel D — {len(samples_short)-1} iter  |  {cost_short} grad", pad=8, fontsize=10.6)
    ax_cl.set_title(f"Panel E — {len(samples_long)-1} iter  |  {cost_long} grad", pad=8, fontsize=10.6)
    ax_cn.set_title(f"Panel F — {len(samples_nuts)-1} iter  |  {cost_nuts} grad", pad=8, fontsize=10.6)

    def _draw_cloud(ax, samples, style, step_val, modes_val):
        # Faint lines connecting consecutive samples (reveals the random walk)
        ax.plot(samples[:, 0], samples[:, 1], color=style["color"],
                lw=0.7, alpha=0.30, linestyle="-", zorder=8)
        ax.scatter(
            samples[1:, 0], samples[1:, 1],
            s=46,
            marker=style["marker"],
            facecolors=style["color"] if style.get("fill", False) else "white",
            edgecolors=style["color"],
            linewidths=style.get("edge_lw", 1.1),
            alpha=0.9,
            zorder=10,
        )
        # initial point highlighted
        ax.scatter([samples[0, 0]], [samples[0, 1]], s=64, facecolors=INK,
                   edgecolors="white", linewidths=1.1, zorder=14)
        # box with 2 metrics in the lower corner
        step_txt = f"{step_val:.2f}"
        text = f"mean step: {step_txt}\nmodes visited: {modes_val}/3"
        ax.text(
            0.985, 0.04, text,
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.8, color="#374151",
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=SPINE, alpha=0.92),
            zorder=20,
        )

    _draw_cloud(ax_cs, samples_short, STYLE_HMC_SHORT, step_s, modes_s)
    _draw_cloud(ax_cl, samples_long, STYLE_HMC_USEFUL, step_l, modes_l)
    _draw_cloud(ax_cn, samples_nuts, STYLE_NUTS, step_n, modes_n)

    # ------------------------------------------------------------------
    # ROW 3 - strip of steps per iteration (teaching aid)
    # ------------------------------------------------------------------
    draw_step_strip_styled(strip_short, total_steps=30, active_steps=5,
                           style=STYLE_HMC_SHORT)
    draw_step_strip_styled(strip_long, total_steps=30, active_steps=30,
                           style=STYLE_HMC_USEFUL,
                           waste_from=stop_idx, waste_style=STYLE_HMC_WASTE)
    draw_step_strip_styled(strip_nuts, total_steps=30, active_steps=stop_idx,
                           style=STYLE_NUTS)

    # ------------------------------------------------------------------
    # B&W friendly legend
    # ------------------------------------------------------------------
    def _legend_marker(style, label, fill_for_marker=None):
        fill_marker = fill_for_marker if fill_for_marker is not None else style.get("fill", False)
        return Line2D(
            [0], [0],
            color=style["color"],
            lw=2.4,
            linestyle=style.get("linestyle", "-"),
            marker=style["marker"],
            markersize=8,
            markerfacecolor=style["color"] if fill_marker else "white",
            markeredgecolor=style["color"],
            markeredgewidth=style.get("edge_lw", 1.1),
            label=label,
        )

    legend = [
        Line2D([0], [0], marker="o", markersize=8, markerfacecolor=INK,
               markeredgecolor="white", lw=0, label="initial state"),
        _legend_marker(STYLE_HMC_SHORT, "Short HMC: tiny steps"),
        _legend_marker(STYLE_HMC_USEFUL, "Long HMC: useful path"),
        _legend_marker(STYLE_HMC_WASTE, "Long HMC: U-turn / waste"),
        _legend_marker(STYLE_NUTS, "NUTS: automatic stop"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=5,
        frameon=True,
        framealpha=0.96,
        fontsize=9.2,
    )
    fig.subplots_adjust(left=0.045, right=0.995, top=0.96, bottom=0.07,
                        wspace=0.18, hspace=0.28)
    return fig



def make_figure_2(best):
    sim = best["simulation"]
    tree, _ = build_tree_from_simulation(sim)

    fig = plt.figure(figsize=(15.4, 6.9))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.18, 0.86], wspace=0.10)
    ax_traj = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[0.40, 1.0], hspace=0.05)
    ax_dir = fig.add_subplot(right[0, 0])
    ax_tree = fig.add_subplot(right[1, 0])

    draw_stage_trajectory(ax_traj, sim)
    draw_direction_header(ax_dir, sim)
    draw_tree_panel(ax_tree, tree)

    ax_traj.set_title("Panel A — Trajectory built by doublings", pad=8)
    ax_dir.set_title("Panel B — The tree structure", pad=6, fontsize=12.0, fontweight="semibold")

    legend = [
        Line2D([0], [0], marker="o", markersize=8, markerfacecolor=INK, markeredgecolor="white", lw=0, label="initial state"),
    ]
    for seg in sim["segments"]:
        n_steps = seg["n_steps"]
        step_label = "step" if n_steps == 1 else "steps"
        st = stage_style(seg["depth"])
        legend.append(
            Line2D(
                [0], [0],
                color=st["color"],
                lw=2.6,
                linestyle=st.get("linestyle", "-"),
                marker=st["marker"],
                markersize=8,
                markerfacecolor=st["color"] if st.get("fill", False) else "white",
                markeredgecolor=st["color"],
                markeredgewidth=st.get("edge_lw", 1.1),
                label=f"doubling {seg['depth']}: {n_steps} {step_label}",
            )
        )

    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=min(5, len(legend)),
        frameon=True,
        framealpha=0.96,
        fontsize=9.1,
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.94, bottom=0.12, wspace=0.10)
    return fig


def make_figure_3(best):
    sim = best["simulation"]
    stop_candidate = best["stop_candidate"]
    tree, _ = build_tree_from_simulation(sim)

    fig = plt.figure(figsize=(15.4, 6.9))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.18, 0.86], wspace=0.10)
    ax_traj = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[0.40, 1.0], hspace=0.05)
    ax_dir = fig.add_subplot(right[0, 0])
    ax_tree = fig.add_subplot(right[1, 0])

    draw_stage_trajectory(ax_traj, sim, highlight_point=stop_candidate["origin"], highlight_vector=stop_candidate)
    draw_direction_header(ax_dir, sim)
    draw_tree_panel(ax_tree, tree, highlight_point=stop_candidate["origin"])

    ax_traj.set_title("Panel A — The trajectory at the instant of the U-turn", pad=8)
    ax_dir.set_title("Panel B — The tree and the interrupted branch", pad=6, fontsize=12.0, fontweight="semibold")

    legend = [
        Line2D([0], [0], marker="o", markersize=8, markerfacecolor=INK, markeredgecolor="white", lw=0, label="initial state"),
        Line2D([0], [0], marker="X", markersize=10, markerfacecolor=WASTE, markeredgecolor="white", lw=0, label="stopping point"),
        Line2D([0], [0], color=ACCENT, lw=2.6, label=r"displacement $\Delta\theta$ (initial$\to$current)"),
        Line2D([0], [0], color=ACCENT, lw=1.8, ls=(0, (2.2, 2.2)), label=r"direction of $\Delta\theta$, extended"),
        Line2D([0], [0], color=WASTE, lw=2.6, label=r"current momentum ($r$)"),
        Line2D([0], [0], color="#94A3B8", lw=2.0, ls="--", label="perpendicular reference (90°)"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=3,
        frameon=True,
        framealpha=0.96,
        fontsize=9.1,
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.94, bottom=0.155, wspace=0.10)
    return fig


# ============================================================================
# 6. EXECUTION
# ============================================================================
def main():
    print("Searching for the best example for Figure 1...", flush=True)
    fig1 = search_figure_1()
    print(
        "Figure 1:",
        f"seed={fig1['seed']}",
        f"eps={fig1['step_size']:.3f}",
        f"stop={fig1['stop_idx']}",
        f"apex={fig1['apex_idx']}",
        f"closure={fig1['end_distance']:.3f}",
    )

    print("Searching for the best example for Figure 2...", flush=True)
    fig2 = search_figure_2()
    print(
        "Figure 2:",
        f"seed={fig2['seed']}",
        f"eps={fig2['step_size']:.3f}",
        f"directions={fig2['simulation']['directions']}",
        f"score={fig2['score']:.3f}",
    )

    print("Searching for the best example for Figure 3...", flush=True)
    fig3 = search_figure_3()
    print(
        "Figure 3:",
        f"seed={fig3['seed']}",
        f"eps={fig3['step_size']:.3f}",
        f"side={fig3['stop_candidate']['side']}",
        f"tree_angle={fig3['stop_candidate']['angle']:.2f}",
        f"text_angle={fig3['stop_candidate']['angle_house']:.2f}",
        f"text_dot={fig3['stop_candidate']['dot_house']:.3f}",
    )

    generated = []

    figure = make_figure_1(fig1)
    generated.extend(save_pdf_png(figure, "nuts_1_cost_of_blindness"))
    plt.close(figure)

    figure = make_figure_2(fig2)
    generated.extend(save_pdf_png(figure, "nuts_2_tree_over_time"))
    plt.close(figure)

    figure = make_figure_3(fig3)
    generated.extend(save_pdf_png(figure, "nuts_3_emergency_brake"))
    plt.close(figure)

    print("Saved files:")
    for path in generated:
        print(f"  {path}")


if __name__ == "__main__":
    main()
