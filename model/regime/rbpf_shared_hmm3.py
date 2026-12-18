# -*- coding: utf-8 -*-
"""Functions of the three-state chain estimation (hurdle model of the intensity): load, median_deviation, fb3,
filt3, emis3, em3, fit3, stationary. Used to reproduce the EM and for the exact filter."""
import numpy as np, pandas as pd
from pathlib import Path
from numba import njit
import sys; sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common")); from paths import ROOT; MF = ROOT

def load(suffix):
    d = pd.concat([pd.read_csv(MF/f"data/btc/btc{suffix or '_1h'}_{s}.csv", parse_dates=["date"]).assign(split=s) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min" if suffix else "h")); d["split"] = d["split"].ffill()
    d["oid"] = d["sum_open_interest_value"].where(d["sum_open_interest_value"] > 0)/d["close"]; x = np.clip(-np.log(d["oid"]).diff(), 0, None)*d["volume"]
    d["D"] = (x > 0).astype(float).where(x.notna()); d["iota"] = np.log(x.where(x > 0)); d["r"] = np.log(d["close"]).diff(); d["amihud"] = d["r"].abs()/(d["volume"]*d["close"]); return d
def median_deviation(s, W, mp): return s - s.rolling(W, min_periods=mp).median().shift(1)
@njit(cache=True)
def fb3(B, P, pi):
    n = B.shape[0]; al = np.empty((n, 3)); c = np.empty(n)
    a = pi*B[0]; s = a.sum(); c[0] = s; al[0] = a/s
    for t in range(1, n):
        for j in range(3):
            a[j] = (al[t-1, 0]*P[0, j] + al[t-1, 1]*P[1, j] + al[t-1, 2]*P[2, j])*B[t, j]
        s = a[0] + a[1] + a[2]; c[t] = s
        for j in range(3): al[t, j] = a[j]/s
    be = np.ones((n, 3)); ga = np.empty((n, 3)); xi = np.zeros((3, 3))
    for j in range(3): ga[n-1, j] = al[n-1, j]
    for t in range(n-2, -1, -1):
        for i in range(3):
            v = 0.0
            for j in range(3): v += P[i, j]*B[t+1, j]*be[t+1, j]
            be[t, i] = v/c[t+1]
        s = 0.0
        for i in range(3): ga[t, i] = al[t, i]*be[t, i]; s += ga[t, i]
        for i in range(3): ga[t, i] /= s
        tot = 0.0
        for i in range(3):
            for j in range(3): tot += al[t, i]*P[i, j]*B[t+1, j]*be[t+1, j]
        for i in range(3):
            for j in range(3): xi[i, j] += al[t, i]*P[i, j]*B[t+1, j]*be[t+1, j]/tot
    ll = 0.0
    for t in range(n): ll += np.log(c[t])
    return al, ga, xi, ll
@njit(cache=True)
def filt3(B, P, pi):
    n = B.shape[0]; al = np.empty((n, 3)); a = pi*B[0]; s = a.sum(); al[0] = a/s
    for t in range(1, n):
        for j in range(3): a[j] = (al[t-1, 0]*P[0, j] + al[t-1, 1]*P[1, j] + al[t-1, 2]*P[2, j])*B[t, j]
        s = a[0] + a[1] + a[2]
        for j in range(3): al[t, j] = a[j]/s
    return al
def emis3(zero, zz, wv, wok, p, mu, sg, nu, tau):
    """p, mu, sg: hurdle by state (size 3; states 1 and 2 equal). nu, tau: Normal of w by state (0 and 1 equal)."""
    n = len(zero); Bm = np.empty((n, 3))
    for k in range(3):
        h = np.where(zero, p[k], (1-p[k])*np.exp(-0.5*((zz-mu[k])/sg[k])**2)/(sg[k]*np.sqrt(2*np.pi)))
        g = np.where(wok, np.exp(-0.5*((wv-nu[k])/tau[k])**2)/(tau[k]*np.sqrt(2*np.pi)), 1.0)
        Bm[:, k] = h*g
    return np.clip(Bm, 1e-300, None)
def em3(zero, zz, wv, wok, P, pi, p, mu, sg, nu, tau, it=400, tol=1e-7):
    pos = ~zero; prev = -np.inf
    for k in range(it):
        al, ga, xi, ll = fb3(emis3(zero, zz, wv, wok, p, mu, sg, nu, tau), P, pi)
        # M-step with ties: hurdle on {0} and {1,2}; w on {0,1} and {2}
        for group in ([0], [1, 2]):
            g = ga[:, group].sum(1); Nk = g.sum(); Np = g[pos].sum(); pk = g[zero].sum()/Nk
            m = (g[pos]*zz[pos]).sum()/Np; s = max(np.sqrt((g[pos]*(zz[pos]-m)**2).sum()/Np), 1e-3)
            for j in group: p[j] = pk; mu[j] = m; sg[j] = s
        for group in ([0, 1], [2]):
            g = ga[:, group].sum(1)*wok; Nw = g.sum(); m = (g*np.nan_to_num(wv)).sum()/Nw; s = max(np.sqrt((g*(np.nan_to_num(wv)-m)**2).sum()/Nw), 1e-3)
            for j in group: nu[j] = m; tau[j] = s
        P = xi/xi.sum(1, keepdims=True); P[0, 2] = 0.0; P[2, 0] = 0.0; P = P/P.sum(1, keepdims=True); pi = ga[0]
        if abs(ll-prev) < tol: break
        prev = ll
    return dict(P=P, pi=pi, p=p, mu=mu, sg=sg, nu=nu, tau=tau, ll=ll, it=k)
def fit3(zero, zz, wv, wok, side, n_init, seed):
    """side: −1 if the squeeze should have a smaller w (shallow book), +1 if larger (high Amihud)."""
    rng = np.random.default_rng(seed); zp = zz[~zero]; wq = np.nanpercentile(wv[wok], [10, 50, 90]); best = None
    for k in range(n_init):
        a, b, c, dd = rng.uniform(.02, .5, 4); P = np.array([[1-a, a, 0], [b, 1-b-c, c], [0, dd, 1-dd]])
        m0, m1 = np.sort(rng.uniform(zp.min(), zp.max(), 2)); mu = np.array([m0, m1, m1]); sg = np.array([1, 1, 1])*rng.uniform(.5, 1.5)*zp.std()
        p0, p1 = rng.uniform(.3, .8, 2); p = np.array([p0, p1, p1]); nw = wq[1] + rng.normal(0, .2); n2 = (wq[0] if side < 0 else wq[2]) + rng.normal(0, .2)
        nu = np.array([nw, nw, n2]); tau = np.array([1, 1, 1])*np.nanstd(wv[wok])*rng.uniform(.5, 1.5)
        R = em3(zero, zz, wv, wok, P, np.array([.6, .3, .1]), p, mu, sg, nu, tau)
        if R["mu"][0] >= R["mu"][1]: continue   # state 0 has to be the calm one (smaller ι); initializations that swap the roles are discarded
        if best is None or R["ll"] > best["ll"]: best = R
    if best is None: raise RuntimeError("no initialization with state 0 = calm")
    # ordering: state 0 = the hurdle one with the smallest (1−p)·E[ι]; among {1,2}, is the squeeze the one with w on the expected side? No: the tie already fixes 2 as the state with its own ν.
    return best
def stationary(P):
    w, v = np.linalg.eig(P.T); s = np.real(v[:, np.argmin(np.abs(w-1))]); return s/s.sum()
