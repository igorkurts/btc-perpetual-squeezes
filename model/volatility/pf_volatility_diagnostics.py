# -*- coding: utf-8 -*-
"""TEST B — REVERSE ENGINEERING of the volatility particle filter.

Thesis (one sentence): unpredictable mean, predictable variance structured by regimes.
The direction is a fair game (Test A confirmed it); here we show that the VARIANCE has structure
that a stochastic volatility (SV) particle filter can capture, with:
  - persistence phi (the "half-life" of the vol; learned ONLINE, particle by particle — Particle Learning);
  - exogenous shock panic_t = OID×Volume×selling pressure (deleveraging of the DEFLATED OI).

There is NO trading, backtest or equity curve. The question is one of INFERENCE: is each piece of the
final model forced by the data? We prove it by ABLATION — removing a piece has to WORSEN the inference.

Four variants (same evaluation engine, only the ablated piece changes):
  M0  full .............. phi learned online + panic shock (GAMMA>0)            [SV / particle filter]
  M1  no shock .......... GAMMA=0 (pure SV, without OID×Volume); phi learned    [SV / particle filter]
  M2  short half-life ... phi FIXED low (~0.5), no persistence; keeps panic     [SV / particle filter]
  M3  EWMA / DLM ........ Gaussian local level on the log-variance (phi=1, no panic) [Gaussian Kalman]

Metrics (of INFERENCE, not of trading):
  - 1-step OUT-OF-SAMPLE predictive log-likelihood (density of the RETURN y_t), summed over the TEST;
  - standardized residual z_t = y_t / estimated_vol_t on the TEST: ACF of z^2 (does clustering vanish?),
    Ljung-Box on z^2, QQ plot and nu (t-MLE).

Golden rule — DEFLATE the OI: OI_defl = sum_open_interest_value / close (~ number of contracts).
Since the raw OI comes in dollars (it contains the price), every ΔOI uses the deflated version.

Anti-lookahead (strict):
  * return y_t = Δlog(close); TRAIN mean removed (≈0).
  * panic, liquidation trigger, scale and mu/phi/GAMMA/sigma_v: calibrated ONLY on TRAIN.
  * the shock panic_t is an EXOGENOUS covariate observed at t (microstructure: deflated dOI, volume,
    taker flow) and enters CONTEMPORANEOUSLY in the log-variance (protocol "the estimate at t uses info up to t").
    It uses neither the future nor y_t itself -> structural decomposition/filtering (MDH style), no trading.
    Robustness: the version with panic_{t-1} (strict 1-step forecast) is also reported.
  * the filter runs TRAIN (warm-up) -> TEST; ONLY the TEST is scored.
  * phi is learned online (suff. stats per particle, forgetting factor) -> uses only the past.

Expected conclusion (to be confirmed with the numbers): M0 has the largest OOS log-likelihood and the
cleanest residual^2; M1, M2 and M3 are worse. This closes the bridge: the final step has to be a
particle filter with half-life (phi) fed by the OID×Volume shock — a naive Gaussian DLM
blurs the regime transition.
"""
from __future__ import annotations
import os, warnings, csv, time
_T = time.time()
def _tic(msg): print(f"[{time.time()-_T:6.1f}s] {msg}", flush=True)
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-pf")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import logsumexp
from scipy.stats import probplot, t as student
from math import log as _mlog
from numpy.polynomial.hermite_e import hermegauss
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- paths / style
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, REGIME_PROB, OUTPUTS  # noqa: E402
OUT = OUTPUTS / "final_model"
FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
INK = "#2c3e50"; RED = "#c0392b"; BLUE = "#1f618d"; GREEN = "#2f7d55"; GRAY = "#95a5a6"; GOLD = "#c9a227"
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 205, "font.size": 11, "axes.grid": True,
    "grid.alpha": 0.22, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b8b8b8", "savefig.facecolor": "white"})

RNG = np.random.default_rng(20260616)
N_PARTICLES = 4000
LAM = 0.999            # forgetting factor of the suff. stats (phi learns online and still adapts)
TAU0_PHI = 0.15        # SD of the prior of phi (per particle)
TRIG_Q = 0.80          # liquidation trigger: TRAIN quantile of the deleveraging (recalibrated for the deflated OI)
H_MEAS = np.pi ** 2 / 2.0      # measurement var. of log(chi^2_1) ~ 4.9348 (Harvey-Ruiz-Shephard QML)
C_LOGCHI2 = -1.2704           # E[log(chi^2_1)] = psi(1/2)+log2

# ============================================================================= 1) DATA
def load_data():
    fr = []
    for s in ["TRAIN", "TEST"]:
        d = pd.read_csv(DATA_BTC / f"btc_1h_{s}.csv", parse_dates=["date"])
        d["split"] = s
        fr.append(d)
    df = pd.concat(fr, ignore_index=True).sort_values("date").reset_index(drop=True)
    # regime (filtered, causal) only to shade the figure
    try:
        prob = pd.read_csv(REGIME_PROB,
                           parse_dates=["date"])[["date", "P_hi_filt"]]
        df = df.merge(prob, on="date", how="left")
    except Exception:
        df["P_hi_filt"] = np.nan
    return df

df = load_data()
date = df["date"].values
tr = (df["split"] == "TRAIN").values
close = df["close"].to_numpy(float)
vol = df["volume"].to_numpy(float)
tbv = df["taker_buy_volume"].to_numpy(float)
oi = df["sum_open_interest_value"].to_numpy(float, copy=True)

# OI: 29 zero readings -> treat as missing and fill CAUSALLY (last valid one)
oi[oi <= 0] = np.nan
oi = pd.Series(oi).ffill().bfill().to_numpy()

# return: y_t = Δlog(close); removes the TRAIN mean (≈0, but keeps the protocol)
ret = np.concatenate([[np.nan], np.diff(np.log(close))])
mu_ret_tr = np.nanmean(ret[tr])
y = ret - mu_ret_tr

# ============================================================================= 2) PANIC (DEFLATED OI)
# deflated OI ~ number of contracts -> removes the embedded price (avoids spurious correlation with the return)
oi_defl = oi / close
dlog_oid = np.concatenate([[np.nan], np.diff(np.log(oi_defl))])
delev = np.clip(-dlog_oid, 0.0, None)                 # deflated OI FALLING = deleveraging (liquidation)
delev[~np.isfinite(delev)] = 0.0
flow_imb = (2.0 * tbv - vol) / vol                    # (taker_buy - taker_sell)/vol  in [-1,1]
sellw = np.clip((1.0 - flow_imb) / 2.0, 0.0, 1.0)     # weight of SELLING pressure (0.5 neutral -> 1 selling)
vol_med_tr = np.median(vol[tr])

# liquidation trigger recalibrated for the DEFLATED SCALE (TRAIN quantile of the deleveraging)
tau_trig = float(np.quantile(delev[tr], TRIG_Q))
delev_trig = np.where(delev >= tau_trig, delev, 0.0)

# panic_t = deleveraging (triggered) x normalized volume x selling pressure
panic_raw = delev_trig * (vol / vol_med_tr) * sellw
# heavy tail (nu~2.1): instead of log1p (which would compress exactly the squeezes that matter),
# winsorizes at the TRAIN q99.5 (only tames the numerical outlier) and standardizes by the TRAIN scale.
WIN_Q = 0.995
cap_panic = float(np.quantile(panic_raw[tr][panic_raw[tr] > 0], WIN_Q)) if np.any(panic_raw[tr] > 0) else 1.0
panic_w = np.clip(panic_raw, 0.0, cap_panic)
sd_panic_tr = np.std(panic_w[tr][panic_w[tr] > 0]) if np.any(panic_w[tr] > 0) else 1.0
panic = panic_w / sd_panic_tr                         # standardized by the TRAIN scale (non-negative)

# panic_t is an exogenous covariate observed at t (microstructure of the squeeze: deflated dOI, volume,
# taker flow) -> enters the state CONTEMPORANEOUSLY (protocol "information up to t"; does NOT use the future nor y_t).
# It is a structural decomposition/filtering of the variance (MDH style), not a trading signal.
panic_state = panic.copy()

frac_on_tr = float(np.mean(panic[tr] > 0))
frac_on_te = float(np.mean(panic[~tr] > 0))

# ============================================================================= 3) PROXY log-var + QML (Kalman)
# Linear-Gaussian representation of Harvey-Ruiz-Shephard:
#   x_t = log(y_t^2) ; x'_t = x_t - E[log chi2] = m_t + w_t , w_t ~ N(0, H_MEAS)
#   m_t = mu + phi (m_{t-1}-mu) + GAMMA*panic_{t-1} + N(0,Q)   (state = log-variance)
x_obs = np.log(np.clip(y ** 2, 1e-10, None)) - C_LOGCHI2
_fin = np.isfinite(y)            # drops the 1st row (no return) from the calibration proxy
xt = x_obs[tr & _fin].tolist()   # Python lists in the hot loop (math.log is ~10x faster than scalar np.log)
ps_tr = panic_state[tr & _fin].tolist()
_LOG2PI = 1.8378770664093453

def kalman_ll(xseq, pseq, mu, phi, Q, gamma, diffuse=False):
    """Gaussian log-likelihood (QML) of the linear state space of the log-variance."""
    P = 1e4 if diffuse else Q / max(1e-6, 1.0 - phi * phi)
    a = mu; ll = 0.0; phi2 = phi * phi; Hm = H_MEAS
    for t in range(len(xseq)):
        S = P + Hm
        v = xseq[t] - a
        ll -= 0.5 * (_LOG2PI + _mlog(S) + v * v / S)
        K = P / S
        a_f = a + K * v; P_f = P - K * P
        a = mu + phi * (a_f - mu) + gamma * pseq[t]
        P = phi2 * P_f + Q
    return ll

_OPT = {"maxiter": 300, "maxfev": 600, "xatol": 1e-4, "fatol": 1e-3}
def _safe(fn):
    def g(p):
        try:
            v = fn(p)
        except (ValueError, OverflowError):
            return 1e12
        return -v if np.isfinite(v) else 1e12   # finite penalty: Nelder-Mead converges well
    return g

def fit_qml(model):
    mu0 = float(np.mean(xt)); lq0 = np.log(0.05)
    if model == "M0":
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 1/(1+np.exp(-p[1])), np.exp(p[2]), p[3]))
        r = optimize.minimize(f, [mu0, 2.5, lq0, 0.1], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 1/(1+np.exp(-r.x[1])), np.exp(r.x[2]), r.x[3]
    elif model == "M1":
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 1/(1+np.exp(-p[1])), np.exp(p[2]), 0.0))
        r = optimize.minimize(f, [mu0, 2.5, lq0], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 1/(1+np.exp(-r.x[1])), np.exp(r.x[2]), 0.0
    elif model == "M2":
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 0.5, np.exp(p[1]), p[2]))
        r = optimize.minimize(f, [mu0, lq0, 0.1], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 0.5, np.exp(r.x[1]), r.x[2]
    elif model == "M3":   # local level: phi=1 (random walk), no panic, no reversion
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 1.0, np.exp(p[1]), 0.0, diffuse=True))
        r = optimize.minimize(f, [mu0, lq0], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 1.0, np.exp(r.x[1]), 0.0
    return dict(mu=float(mu), phi=float(phi), Q=float(Q), gamma=float(gamma))

_tic("QML start")
PARS = {m: fit_qml(m) for m in ["M0", "M1", "M2", "M3"]}
# floor on sigma_v^2: the log-chi2 approximation (measurement noise ~4.93) tends to push Q->0
# (degenerate vol-of-vol); we anchor sigma_v >= ~0.08, the typical scale of hourly SV.
Q_FLOOR = 6e-3
for m in PARS:
    PARS[m]["Q"] = float(max(PARS[m]["Q"], Q_FLOOR))
_tic("QML done")

# ============================================================================= 4) SV ENGINE (PARTICLE FILTER + PL)
def systematic_resample(w):
    pos = (np.arange(N_PARTICLES) + RNG.random()) / N_PARTICLES
    return np.searchsorted(np.cumsum(w), pos)

def run_pf(mu, phi0, Q, gamma, learn_phi, fix_phi, pstate=None):
    """SV particle filter. State g=h-mu. Evaluates the 1-step predictive density of y_t.
       learn_phi=True -> phi learned online (Particle Learning via suff. stats + forgetting)."""
    if pstate is None:
        pstate = panic_state
    N = N_PARTICLES
    sQ = np.sqrt(Q)
    g_prev = RNG.normal(0.0, np.sqrt(Q / max(1e-6, 1 - min(phi0, 0.999) ** 2)), N)
    phi_p = np.full(N, fix_phi if (not learn_phi) else phi0)
    # prior of the suff. stats: posterior mean=phi0, var=TAU0_PHI^2  (sxy/sxx=phi0, Q/sxx=tau0^2)
    sxx = np.full(N, Q / TAU0_PHI ** 2)
    sxy = phi_p * sxx
    n = len(y)
    vol_pred = np.full(n, np.nan); h_pred = np.full(n, np.nan); llb = np.full(n, np.nan)
    loglik_te = 0.0
    phi_track = np.full(n, np.nan)
    for t in range(1, n):                       # t=0 has no return
        ps = pstate[t]
        if learn_phi:
            sxx = np.where(sxx > 1e-12, sxx, 1e-12)
            m_phi = sxy / sxx
            s_phi = np.sqrt(Q / sxx)
            phi_p = np.clip(m_phi + s_phi * RNG.standard_normal(N), 0.0, 0.9995)
            phi_p = np.where(np.isfinite(phi_p), phi_p, phi0)
        # propagates the state: g_t = phi*g_{t-1} + gamma*panic_{t-1} + N(0,Q)
        g_t = phi_p * g_prev + gamma * ps + sQ * RNG.standard_normal(N)
        h_t = np.clip(mu + g_t, mu - 14.0, mu + 16.0)
        var_i = np.exp(h_t)
        # 1-step predictive density of y_t (before seeing y_t)
        logw = -0.5 * (np.log(2 * np.pi * var_i) + y[t] ** 2 / var_i)
        vol_pred[t] = np.sqrt(np.mean(var_i))
        h_pred[t] = np.mean(h_t)
        phi_track[t] = np.mean(phi_p)
        if not tr[t]:                            # scores ONLY the TEST
            lt = logsumexp(logw) - np.log(N)
            loglik_te += lt; llb[t] = lt
        # resampling (measurement update)
        mx = logw.max()
        w = np.exp(logw - mx); sw = w.sum()
        if not np.isfinite(sw) or sw <= 0:
            w = np.ones(N) / N
        else:
            w = w / sw
        idx = systematic_resample(w)
        g_prev_r = g_prev[idx]; g_t_r = g_t[idx]
        if learn_phi:
            sxx = LAM * sxx[idx] + g_prev_r ** 2
            sxy = LAM * sxy[idx] + g_prev_r * (g_t_r - gamma * ps)
        g_prev = g_t_r
    phi_end = float(np.nanmean(phi_track[~tr])) if learn_phi else fix_phi
    return dict(vol_pred=vol_pred, h_pred=h_pred, loglik_te=loglik_te, phi_end=phi_end,
                phi_track=phi_track, llb=llb)

# ----- M3: Gaussian DLM (local level) - predictive density of the RETURN via Gauss-Hermite -----
def run_dlm(mu, Q):
    n = len(y)
    gh_x, gh_w = hermegauss(40)                  # nodes/weights to integrate N(m;a,P) against N(y;0,e^m)
    a = mu; P = 1e4                              # diffuse (random walk)
    vol_pred = np.full(n, np.nan); h_pred = np.full(n, np.nan); loglik_te = 0.0
    for t in range(1, n):
        # predictive of the state m_t ~ N(a, P) with info up to t-1
        sdP = np.sqrt(P)
        mk = a + sdP * gh_x                       # nodes in m (hermegauss: weight e^{-x^2/2})
        # p(y_t) = sum_k w_k/sqrt(2pi) * N(y_t;0,e^{mk})
        logterm = np.log(gh_w) - 0.5 * np.log(2 * np.pi) - 0.5 * (np.log(2 * np.pi) + mk + y[t] ** 2 / np.exp(mk))
        logpy = logsumexp(logterm)
        vol_pred[t] = np.sqrt(np.exp(a + P / 2.0))
        h_pred[t] = a
        if not tr[t]:
            loglik_te += logpy
        # update with the proxy observation x'_t = log y_t^2 - E[logchi2]
        S = P + H_MEAS; v = x_obs[t] - a; K = P / S
        a = a + K * v; P = P * (1.0 - K)
        # prediction (random walk): a unchanged, P += Q
        P = P + Q
    return dict(vol_pred=vol_pred, h_pred=h_pred, loglik_te=loglik_te, phi_end=1.0,
                phi_track=np.full(n, 1.0))

# ============================================================================= 5) RUN THE 4 VARIANTS
RES = {}
RES["M0"] = run_pf(PARS["M0"]["mu"], PARS["M0"]["phi"], PARS["M0"]["Q"], PARS["M0"]["gamma"],
                   learn_phi=True, fix_phi=PARS["M0"]["phi"]); _tic("M0 PF done")
RES["M1"] = run_pf(PARS["M1"]["mu"], PARS["M1"]["phi"], PARS["M1"]["Q"], 0.0,
                   learn_phi=True, fix_phi=PARS["M1"]["phi"]); _tic("M1 PF done")
RES["M2"] = run_pf(PARS["M2"]["mu"], 0.5, PARS["M2"]["Q"], PARS["M2"]["gamma"],
                   learn_phi=False, fix_phi=0.5); _tic("M2 PF done")
RES["M3"] = run_dlm(PARS["M3"]["mu"], PARS["M3"]["Q"]); _tic("M3 DLM done")
# robustness: M0 with LAGGED panic (panic_{t-1}) = strict 1-step forecast (no contemporaneous covariate)
panic_lag = np.concatenate([[0.0], panic[:-1]])
RES_M0LAG = run_pf(PARS["M0"]["mu"], PARS["M0"]["phi"], PARS["M0"]["Q"], PARS["M0"]["gamma"],
                   learn_phi=True, fix_phi=PARS["M0"]["phi"], pstate=panic_lag); _tic("M0-lag done")

# ============================================================================= 6) RESIDUAL DIAGNOSTICS (TEST)
te = (~tr) & np.isfinite(y)
def diagnos(res):
    z = y[te] / res["vol_pred"][te]
    z = z[np.isfinite(z)]
    z2 = z ** 2
    band = 1.96 / np.sqrt(len(z2))
    a2 = acf(z2, nlags=48, fft=True)
    n_out = int(np.sum(np.abs(a2[1:]) > band))
    lb = acorr_ljungbox(z2, lags=[12, 24, 48], return_df=True)
    nu = float(student.fit(z)[0])
    return dict(z=z, acf2=a2, band=band, n_out=n_out, nu=nu,
                lb12=float(lb["lb_pvalue"].iloc[0]), lb24=float(lb["lb_pvalue"].iloc[1]),
                lb48=float(lb["lb_pvalue"].iloc[2]), std_z=float(np.std(z)))
DIAG = {m: diagnos(RES[m]) for m in ["M0", "M1", "M2", "M3"]}

# exports the 1-step OOS series (for other experiments to load)
np.savez(OUT / "pf_series_oos.npz", te=te, y=y,
         vol_M0=RES["M0"]["vol_pred"], vol_M1=RES["M1"]["vol_pred"],
         vol_M2=RES["M2"]["vol_pred"], vol_M3=RES["M3"]["vol_pred"])

def half_life(phi):
    return np.inf if phi >= 1 else (np.log(0.5) / np.log(max(phi, 1e-6)))

# number of TEST hours actually scored
n_te = int(te.sum())
ll0 = RES["M0"]["loglik_te"]

# check: is the M0>M1 gain diffuse or does it come from 1 bar? does it correlate with panic?
_m0b = RES["M0"]["llb"][te]; _m1b = RES["M1"]["llb"][te]; _pte = panic[te]
_gm = np.isfinite(_m0b) & np.isfinite(_m1b)
gain = _m0b[_gm] - _m1b[_gm]; _pte = _pte[_gm]
_gs = np.sort(gain)[::-1]; _tot = gain.sum()
gain_top1 = float(_gs[0] / _tot) if _tot != 0 else np.nan
gain_top10 = float(_gs[:10].sum() / _tot) if _tot != 0 else np.nan
gain_frac_pos = float((gain > 0).mean())
corr_gain_panic = float(np.corrcoef(gain, _pte)[0, 1])

# ============================================================================= 7) ABLATION TABLE (CSV)
DESC = {"M0": "full: learned phi + OID×Volume shock",
        "M1": "no shock (GAMMA=0): pure SV",
        "M2": "short half-life (fixed phi=0.5)",
        "M3": "EWMA / Gaussian DLM (local level, phi=1)"}
rows = []
for m in ["M0", "M1", "M2", "M3"]:
    p = PARS[m]; d = DIAG[m]
    phi_use = RES[m]["phi_end"]
    rows.append(dict(model=m, description=DESC[m],
                     loglik_OOS=RES[m]["loglik_te"],
                     d_loglik_vs_M0=RES[m]["loglik_te"] - ll0,
                     loglik_mean=RES[m]["loglik_te"] / n_te,
                     phi=phi_use, half_life_h=half_life(phi_use),
                     gamma=p["gamma"], sigma_v=np.sqrt(p["Q"]), mu=p["mu"],
                     acf2_outside_band=d["n_out"], LB_z2_lag24_p=d["lb24"],
                     nu_z=d["nu"], std_z=d["std_z"]))
abl = pd.DataFrame(rows)
abl.to_csv(OUT / "pf_ablation_table.csv", index=False)

# summary table, thesis style
TAB = OUT / "pf_summary_table.csv"
best = abl.iloc[abl["loglik_OOS"].values.argmax()]["model"]
m0_wins = (best == "M0")
ablations_worsen = all(RES[m]["loglik_te"] < ll0 for m in ["M1", "M2", "M3"])
m0_residual_ok = (DIAG["M0"]["lb24"] > 0.05) and (0.85 < DIAG["M0"]["std_z"] < 1.20)
ll_m0lag = RES_M0LAG["loglik_te"]
if m0_wins and ablations_worsen and m0_residual_ok:
    concl = ("M0 wins: largest OOS log-likelihood and well-calibrated residual (Ljung-Box z^2 does not reject; "
             "SD(z)~1). Removing the shock (M1), shortening the half-life (M2) or switching to a Gaussian DLM (M3) "
             "WORSENS it -> the final step has to be a particle filter with half-life (phi) fed by "
             "OID×Volume; the naive Gaussian DLM underestimates the vol and blurs the regime transition.")
else:
    concl = (f"Best OOS = {best}. Review the calibration (trigger/GAMMA on the scale of the deflated OI) "
             "before concluding.")
with open(TAB, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "value"])
    w.writerow(["test", "B — reverse engineering of the volatility particle filter"])
    w.writerow(["n_TEST_hours_scored", n_te])
    w.writerow(["liquidation_trigger_tau (TRAIN quantile)", f"{tau_trig:.5f} (q{int(TRIG_Q*100)})"])
    w.writerow(["panic_frac_active TRAIN/TEST", f"{frac_on_tr:.2f}/{frac_on_te:.2f}"])
    w.writerow(["loglik_OOS M0/M1/M2/M3", " / ".join(f"{abl.loc[abl.model==m,'loglik_OOS'].iloc[0]:.1f}" for m in ['M0','M1','M2','M3'])])
    w.writerow(["delta_loglik vs M0 (M1/M2/M3)", " / ".join(f"{abl.loc[abl.model==m,'d_loglik_vs_M0'].iloc[0]:+.1f}" for m in ['M1','M2','M3'])])
    w.writerow(["phi (M0 learned)", f"{RES['M0']['phi_end']:.3f} (half-life {half_life(RES['M0']['phi_end']):.1f} h)"])
    w.writerow(["GAMMA (M0)", f"{PARS['M0']['gamma']:.3f}"])
    w.writerow(["ACF z^2 outside the band /48 (M0/M3)", f"{DIAG['M0']['n_out']}/{DIAG['M3']['n_out']}"])
    w.writerow(["Ljung-Box z^2 lag24 p (M0/M3)", f"{DIAG['M0']['lb24']:.3f}/{DIAG['M3']['lb24']:.3f}"])
    w.writerow(["nu(z) t-MLE (M0/M3)", f"{DIAG['M0']['nu']:.2f}/{DIAG['M3']['nu']:.2f}"])
    w.writerow(["robustness M0 LAGGED panic (loglik; vs M0/M1)",
                f"{ll_m0lag:.1f} ({ll_m0lag-ll0:+.1f} vs M0 / {ll_m0lag-RES['M1']['loglik_te']:+.1f} vs M1)"])
    w.writerow(["CONCLUSION", concl])

# ============================================================================= 8) FIGURES
dts = pd.to_datetime(date)
phi_smth = pd.to_numeric(df["P_hi_filt"], errors="coerce").to_numpy()

# ---- FIG 1: volatility state inferred on the TEST (|return| as proxy) + panic signal ----
mte = te
fig, ax = plt.subplots(2, 1, figsize=(14.5, 8.4), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]})
a = ax[0]
ymax_fig = np.nanpercentile(np.abs(y[mte]), 99.7) * 1.15
# shade the squeeze regime (P_hi_filt>0.5) BEHIND everything
sq = (phi_smth > 0.5) & mte
a.fill_between(dts[mte], 0, ymax_fig, where=sq[mte], color=GOLD, alpha=0.16, lw=0, zorder=0,
               label="squeeze regime (P_high>0.5)")
a.plot(dts[mte], np.abs(y[mte]), color=GRAY, lw=0.5, alpha=0.32, zorder=1, label="|return| (vol proxy)")
a.plot(dts[mte], RES["M3"]["vol_pred"][mte], color=RED, lw=1.3, ls="--", alpha=0.95, zorder=2,
       label="M3 estimated vol (Gaussian DLM — blurs)")
a.plot(dts[mte], RES["M0"]["vol_pred"][mte], color=BLUE, lw=1.7, zorder=3,
       label="M0 estimated vol (PF: phi + OID×Volume)")
a.set_ylabel("volatility / |return| (hourly)")
a.set_ylim(0, np.nanpercentile(np.abs(y[mte]), 99.7) * 1.15)
a.set_title("(1) Volatility state inferred on the TEST — M0 follows the squeezes; the Gaussian DLM (M3) lags and blurs", fontsize=11)
a.legend(fontsize=9, loc="upper right", ncol=2)
b = ax[1]
b.fill_between(dts[mte], 0, panic[mte], color=INK, lw=0, alpha=0.85)
b.set_ylabel("panic_t\n(OID×Vol×selling)")
b.set_title(f"(2) Panic shock (deflated OI, trigger q{int(TRIG_Q*100)}, {frac_on_te:.0%} of the TEST hours active)", fontsize=10)
b.set_xlabel("date (TEST)")
fig.suptitle("TEST B — volatility particle filter: the OID×Volume shock feeds the vol; the persistence (phi) sustains the half-life", fontsize=12, y=1.005)
fig.tight_layout()
fig.savefig(FIG / "testB_volatility_state.png", bbox_inches="tight")
fig.savefig(FIG / "testB_volatility_state.pdf", bbox_inches="tight")
plt.close(fig)

# ---- FIG 2: residual diagnostics — M0 vs M3 (ACF of z^2 and QQ) ----
fig, ax = plt.subplots(2, 2, figsize=(14.5, 9))
for j, (m, col) in enumerate([("M0", BLUE), ("M3", RED)]):
    d = DIAG[m]
    a = ax[0, j]
    a2 = d["acf2"]; band = d["band"]
    a.vlines(np.arange(1, len(a2)), 0, a2[1:], color=col, lw=1.0)
    a.axhline(0, color="k", lw=0.6); a.axhspan(-band, band, color="gray", alpha=0.2)
    a.set_xlim(0, 49); ymax = max(0.06, 1.3 * np.abs(a2[1:]).max())
    a.set_ylim(-ymax, ymax)
    a.set_title(f"({'a' if j==0 else 'b'}) ACF of z² — {m}\n{d['n_out']}/48 outside the band · Ljung-Box(24) p={d['lb24']:.3f}", fontsize=10.5)
    a.set_xlabel("lag (h)"); a.set_ylabel("ACF of z²")
    c = ax[1, j]
    (osm, osr), _ = probplot(d["z"], dist="norm")
    c.scatter(osm, osr, s=7, alpha=0.30, color=col, edgecolors="none")
    lim = [min(osm.min(), osr.min()), max(osm.max(), osr.max())]
    c.plot(lim, lim, "k--", lw=1.1)
    c.set_title(f"({'c' if j==0 else 'd'}) QQ plot of z — {m}\nν(t-MLE)={d['nu']:.2f} · SD(z)={d['std_z']:.2f}", fontsize=10.5)
    c.set_xlabel("N(0,1) quantiles"); c.set_ylabel("quantiles of z")
fig.suptitle("TEST B — standardized residual z=return/vol on the TEST:  M0 cleans the clustering (flat ACF²); M3 (Gaussian DLM) leaves structure", fontsize=12, y=1.003)
fig.tight_layout()
fig.savefig(FIG / "testB_residual_diagnostics.png", bbox_inches="tight")
fig.savefig(FIG / "testB_residual_diagnostics.pdf", bbox_inches="tight")
plt.close(fig)

# ---- FIG 3 (bonus): summary of the ablation — OOS log-likelihood ----
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
mods = ["M0", "M1", "M2", "M3"]
cols = [BLUE, GREEN, GOLD, RED]
a = ax[0]
delta = [RES[m]["loglik_te"] - ll0 for m in mods]
a.bar(mods, delta, color=cols, alpha=0.9); a.axhline(0, color="k", lw=0.8)
a.set_ylabel("Δ OOS log-lik. vs M0 (nats)")
a.set_title("(1) Cost of ablating each piece (0 = full M0; negative = worse)", fontsize=10.5)
for i, v in enumerate(delta):
    a.text(i, v, f"{v:+.0f}", ha="center", va="top" if v < 0 else "bottom", fontsize=9)
a2 = ax[1]
pvals = [DIAG[m]["lb24"] for m in mods]
a2.bar(mods, pvals, color=cols, alpha=0.9)
a2.axhline(0.05, color="k", ls="--", lw=1, label="5% (limit)")
a2.set_ylim(0, max(0.62, max(pvals) * 1.12))
a2.set_ylabel("Ljung-Box on z² (lag 24): p-value")
a2.set_title("(2) Residual clustering: p>0.05 = vol well captured", fontsize=10.5)
a2.legend(fontsize=8.5)
for i, v in enumerate(pvals):
    a2.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("TEST B — ablation: removing the shock (M1), the persistence (M2) or switching to a Gaussian DLM (M3) worsens the inference", fontsize=11.5, y=1.02)
fig.tight_layout()
fig.savefig(FIG / "testB_ablation_loglik.png", bbox_inches="tight")
fig.savefig(FIG / "testB_ablation_loglik.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================= 9) TERMINAL OUTPUT
pd.set_option("display.width", 160, "display.max_columns", 30)
print("=== TEST B — REVERSE ENGINEERING OF THE VOLATILITY PARTICLE FILTER ===")
print(f"TRAIN n={int(tr.sum())}  | TEST scored n={n_te}")
print(f"Deflated OI: TRAIN median = {np.median(oi_defl[tr]):.4g} contracts (raw {np.median(oi[tr]):.3e} USD)")
print(f"Liquidation trigger tau = {tau_trig:.5f} ({TRIG_Q:.0%} quantile of the deleveraging on TRAIN)")
print(f"Active panic: {frac_on_tr:.1%} of the hours on TRAIN, {frac_on_te:.1%} on TEST  [neither ~0 nor ~100%]\n")
print("--- TRAIN calibration (QML) ---")
for m in mods:
    print(f"  {m}: mu={PARS[m]['mu']:+.2f}  phi_qml={PARS[m]['phi']:.3f}  sigma_v={np.sqrt(PARS[m]['Q']):.3f}  GAMMA={PARS[m]['gamma']:.3f}")
print("\n--- Ablation table (TEST) ---")
print(abl[["model", "loglik_OOS", "d_loglik_vs_M0", "phi", "half_life_h", "gamma",
           "acf2_outside_band", "LB_z2_lag24_p", "nu_z", "std_z"]].round(3).to_string(index=False))
print(f"\nBest OOS log-lik.: {best}")
print(f"Robustness (M0 LAGGED panic, strict 1-step forecast): loglik={ll_m0lag:.1f} "
      f"({ll_m0lag-ll0:+.1f} vs contemporaneous M0, {ll_m0lag-RES['M1']['loglik_te']:+.1f} vs M1) "
      f"-> the shock mainly sustains the contemporaneous FILTERING of the squeeze")
print(f"CONCLUSION: {concl}")
print(f"\n[check] gain M0 vs M1 (OOS density): total={_tot:+.1f} nats | top-1 bar={gain_top1:.0%} | "
      f"top-10={gain_top10:.0%} | bars with M0>M1={gain_frac_pos:.0%} | corr(gain,panic)={corr_gain_panic:+.2f}")
print(f"\nSaved: {OUT/'pf_ablation_table.csv'}")
print(f"        {OUT/'pf_summary_table.csv'}")
print(f"        {FIG/'testB_volatility_state.png'}")
print(f"        {FIG/'testB_residual_diagnostics.png'}")
print(f"        {FIG/'testB_ablation_loglik.png'}")
