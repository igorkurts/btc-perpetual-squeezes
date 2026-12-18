# -*- coding: utf-8 -*-
"""canonical_synthetic.py — single source for the generation of the synthetic laboratory.

Mirrors canonical.py, the one for the data: ALL the synthetic generation comes from here, with the
seeds and parameters fixed. Figures and tests consume these functions; no script
regenerates the synthetic data on its own.

Layers (truth known by construction):
  1. latent regime    (2-state Markov, seed 42)       -> ground truth
  2. intensity        (Gaussian with a jump, seed 123) -> observable that reveals it
  3. funding          (AR(1) blind to the regime, seed 2718)
  4. return           (2 channels: beta_regime*funding + sigma_regime*noise, seed 31415)
  Part B: surgical break (phase 2 changes only the beta of the squeeze; vol unchanged).

Parameters and seeds are not tuned to hit target numbers; a divergence means a bug.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Fixed constants
# --------------------------------------------------------------------------- #
N = 13140                       # hours (~1.5 years)
SEED_REGIME = 42
SEED_INTENSITY = 123
SEED_FUNDING = 2718
SEED_RETURN = 31415

# Layer 1 — regime (2-state Markov)
P_ENTER = 0.001                 # calm -> squeeze (rare)
P_STAY = 0.80                   # squeeze -> squeeze (sticky)
P_EXIT = 1.0 - P_STAY           # = 0.20


# --------------------------------------------------------------------------- #
# Layer 1 — latent regime (ground truth)
# --------------------------------------------------------------------------- #
def generate_regime(n: int = N, p_enter: float = P_ENTER, p_stay: float = P_STAY,
                 seed: int = SEED_REGIME) -> np.ndarray:
    """Markov chain: 1 draw per hour, conditional on the previous state.
    Starts in calm (0). State 1 = squeeze."""
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    s = np.zeros(n, dtype=np.int8)
    for t in range(1, n):
        if s[t - 1] == 0:
            s[t] = 1 if u[t] < p_enter else 0
        else:
            s[t] = 1 if u[t] < p_stay else 0
    return s


def episodes(s: np.ndarray):
    """Contiguous squeeze blocks. Returns (starts, ends, durations)."""
    d = np.diff(np.concatenate(([0], s.astype(int), [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return starts, ends, (ends - starts)


# --------------------------------------------------------------------------- #
# Layer 2 — intensity (observable that reveals the regime)
# --------------------------------------------------------------------------- #
MU_CALM = 0.0
MU_SQUEEZE = 4.5                # separation = 4.5 sigma (detectable, not for free)
SIGMA_INT = 1.0


def generate_intensity(state: np.ndarray, seed: int = SEED_INTENSITY) -> np.ndarray:
    """Gaussian with a level jump by regime."""
    rng = np.random.default_rng(seed)
    mu = np.where(state == 1, MU_SQUEEZE, MU_CALM).astype(float)
    return mu + SIGMA_INT * rng.standard_normal(len(state))


def auc_detector(state: np.ndarray, intensity: np.ndarray) -> float:
    """Hourly AUC = P(intensity_squeeze > intensity_calm)."""
    cal = np.sort(intensity[state == 0])
    sqz = intensity[state == 1]
    return float(np.mean(np.searchsorted(cal, sqz) / len(cal)))


def threshold_detects_all(state: np.ndarray, intensity: np.ndarray) -> float:
    """Largest threshold that still detects ALL episodes = smallest episode peak."""
    st, en, _ = episodes(state)
    peaks = np.array([intensity[a:b].max() for a, b in zip(st, en)])
    return float(peaks.min())


# --------------------------------------------------------------------------- #
# Layer 3 — funding (AR(1) BLIND to the regime)
# --------------------------------------------------------------------------- #
PHI_FUNDING = 0.40              # short persistence
BURN = 1000


def generate_funding(n: int = N, phi: float = PHI_FUNDING, seed: int = SEED_FUNDING) -> np.ndarray:
    """AR(1) standardized to SD=1, WITHOUT looking at the regime.
    The only funding->direction bridge is the beta of Layer 4."""
    rng = np.random.default_rng(seed)
    sig = np.sqrt(1 - phi ** 2)
    e = rng.standard_normal(n + BURN) * sig
    f = np.zeros(n + BURN)
    f[0] = rng.standard_normal()
    for t in range(1, n + BURN):
        f[t] = phi * f[t - 1] + e[t]
    funding = f[BURN:]
    return (funding - funding.mean()) / funding.std()


def acf1(x: np.ndarray) -> float:
    x = x - x.mean()
    return float((x[:-1] @ x[1:]) / (x @ x))


def df_stat(y: np.ndarray) -> float:
    """Dickey-Fuller: Δy = a + rho·y_{t-1} + e; returns rho/se."""
    dy = np.diff(y); ylag = y[:-1]
    X = np.column_stack([np.ones_like(ylag), ylag])
    beta, *_ = np.linalg.lstsq(X, dy, rcond=None)
    resid = dy - X @ beta
    n, k = X.shape
    s2 = (resid @ resid) / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt(cov[1, 1]))


# --------------------------------------------------------------------------- #
# Layer 4 — two-channel return (direction × scale)
# --------------------------------------------------------------------------- #
BETA_CALM = 0.0
BETA_SQUEEZE = 3.5             # direction switches on only in the squeeze
SIG_CALM = 1.0
SIG_SQUEEZE = 2.5             # scale 2.5x in the squeeze (vol)


def generate_return(state: np.ndarray, funding: np.ndarray, seed: int = SEED_RETURN) -> np.ndarray:
    """return = beta_regime·funding + sigma_regime·noise."""
    rng = np.random.default_rng(seed)
    beta_t = np.where(state == 1, BETA_SQUEEZE, BETA_CALM)
    sigma_t = np.where(state == 1, SIG_SQUEEZE, SIG_CALM)
    noise = rng.standard_normal(len(state))
    return beta_t * funding + sigma_t * noise


def ols_beta_r2(y: np.ndarray, x: np.ndarray):
    """(beta, R2) of y ~ const + x."""
    X = np.column_stack([np.ones_like(x), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    R2 = 1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))
    return float(b[1]), float(R2)


def generate_dataset() -> pd.DataFrame:
    """Generates the complete synthetic panel (layers 1–4) from the fixed seeds."""
    s = generate_regime()
    x = generate_intensity(s)
    f = generate_funding()
    r = generate_return(s, f)
    return pd.DataFrame({"hour": np.arange(N), "state": s,
                         "intensity": x, "funding": f, "return": r})


# --------------------------------------------------------------------------- #
# Part B — the surgical break (unobservable phase 2: only the beta of the squeeze changes)
# --------------------------------------------------------------------------- #
def split_phases(state: np.ndarray) -> int:
    """Split in the middle (N//2), pushed so that it falls in a calm hour."""
    sp = len(state) // 2
    while state[sp] == 1 or state[sp - 1] == 1:
        sp += 1
    return sp


def generate_break(state: np.ndarray, funding: np.ndarray, world: str = "reversal",
                 seed: int = SEED_RETURN):
    """Return with a break in phase 2. world: 'reversal' (beta_sq -> -3.5) or 'vanish'
    (beta_sq -> 0). Regime, intensity, funding and SCALE identical (vol unchanged);
    only the beta of the squeeze changes in phase 2. Same noise (seed 31415). Returns (ret, phase, split)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(state))
    sp = split_phases(state)
    phase = np.where(np.arange(len(state)) < sp, 1, 2)
    sq = state == 1
    beta_f2 = -BETA_SQUEEZE if world == "reversal" else 0.0
    beta_break = np.where(sq, np.where(phase == 1, BETA_SQUEEZE, beta_f2), 0.0)
    sigma_t = np.where(sq, SIG_SQUEEZE, SIG_CALM)
    return beta_break * funding + sigma_t * noise, phase, int(sp)


def phase2_hits(world: str = "reversal", mc: int = 0):
    """OOS directional hit rate in the phase-2 squeeze: (blind, oracle), SAME canonical world.

    blind  = applies the rule learned in phase 1 (beta>0 -> predicts sign(funding)).
    oracle = receives the true phase (reversal -> predicts -sign(funding); vanish -> beta=0,
             no direction, stays at chance 0.5).
    mc=0  -> single canonical realization (fixed seeds: 42/2718/31415).
    mc>0  -> mean over mc worlds of the SAME DGP (split 6570, beta+-3.5)."""
    def _one(s, f, sd):
        ret, phase, _ = generate_break(s, f, world, seed=sd)
        m2 = (s == 1) & (phase == 2)
        f2, r2 = f[m2], ret[m2]
        blind = float(np.mean(np.sign(f2) == np.sign(r2)))
        bf2 = -BETA_SQUEEZE if world == "reversal" else 0.0
        orac = 0.5 if bf2 == 0 else float(np.mean(np.sign(bf2 * f2) == np.sign(r2)))
        return blind, orac, int(m2.sum())

    if mc == 0:
        c, o, _ = _one(generate_regime(), generate_funding(), SEED_RETURN)
        return c, o
    C, O = [], []
    for r in range(mc):
        s = generate_regime(seed=90000 + r)
        if s.sum() < 20:
            continue
        f = generate_funding(seed=190000 + r)
        c, o, n = _one(s, f, 290000 + r)
        if n >= 8:
            C.append(c); O.append(o)
    return float(np.mean(C)), float(np.mean(O))


if __name__ == "__main__":
    s = generate_regime()
    st, en, dur = episodes(s)
    print(f"regime: N={len(s)} | episodes={len(dur)} | "
          f"fraction={s.mean()*100:.3f}% | mean_duration={dur.mean():.2f}h")
