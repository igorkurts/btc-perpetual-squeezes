# -*- coding: utf-8 -*-
"""Shared helpers for the direction analysis (Test A): the direction of a squeeze is a fair
game because the regime is unpredictable, not because there is no signal.

Conventions:
  - funding standardized by a CAUSAL ROLLING 30-day z-score (no look-ahead);
  - squeeze regime via P_hi_filt (the regime-switching model);
  - events: 15 squeezes, dir = +1 short / -1 long; sign learned on TRAIN;
  - state β: Kalman (RW and AR(1)), plus the RTS smoother (forward-backward).
SPLIT TRAIN->TEST = 2025-07-01 (the bull -> post-peak turn, the true change point).
"""
from __future__ import annotations
import os, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-ta")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import DATA_BTC, DATA_SQUEEZES, REGIME_PROB, OUTPUTS   # common/paths.py
FIG  = OUTPUTS / "figures"; RES = OUTPUTS / "results"

SPLIT = pd.Timestamp("2025-07-01")                          # true turning point
WINS  = [8, 16, 24, 48, 72, 96, 168]
SEED  = 20260619

# palette
INK="#2c3e50"; RED="#c0392b"; BLUE="#1f618d"; GREEN="#2f7d55"; GOLD="#c9a227"; GRAY="#95a5a6"
plt.rcParams.update({"figure.dpi":130,"savefig.dpi":205,"font.size":11,"axes.grid":True,
    "grid.alpha":0.22,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#b8b8b8","savefig.facecolor":"white"})

def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG/f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG/f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

# ----------------------------------------------------------------------
# real data + regime + causal funding
# ----------------------------------------------------------------------
def load_real():
    fr=[]
    for s in ["TRAIN","TEST"]:
        d=pd.read_csv(DATA_BTC/f"btc_1h_{s}.csv",parse_dates=["date"]); d["split"]=s; fr.append(d)
    df=pd.concat(fr,ignore_index=True).sort_values("date").reset_index(drop=True).set_index("date")
    df["fund"]=pd.to_numeric(df["fundingRate"],errors="coerce")
    df["ret"]=pd.to_numeric(df["target_return"],errors="coerce")
    prob=pd.read_csv(REGIME_PROB,
                     parse_dates=["date"]).set_index("date")
    df=df.join(prob[["P_hi_filt"]])
    df["fz24"]=fz_window(df["fund"],24)
    df["tr"]=(df.split=="TRAIN"); df["sq"]=(df["P_hi_filt"]>0.5)
    return df

def fz_window(fund, w, W=30):
    """causal rolling z: sum over w h, standardized by the last W days (past only)."""
    fa=fund.rolling(w,min_periods=w).sum()
    Wh=W*24; mp=7*24
    mu=fa.rolling(Wh,min_periods=mp).mean().shift(1)
    sd=fa.rolling(Wh,min_periods=mp).std(ddof=0).shift(1)
    return (fa-mu)/sd

def load_events(df=None):
    ev=pd.read_csv(DATA_SQUEEZES/"metadata"/"squeeze_events.csv",
                   parse_dates=["event"]).sort_values("event").reset_index(drop=True)
    ev["dir"]=np.where(ev.type=="short",1,-1)               # +1 short (rises), -1 long (falls)
    if df is not None:
        ev["fz24"]=[df["fz24"].get(t,np.nan) for t in ev.event]
        ev=ev.dropna(subset=["fz24"]).reset_index(drop=True)
        trm=ev.split=="TRAIN"
        sign_tr=np.sign(ev[trm].query("dir==1").fz24.mean()-ev[trm].query("dir==-1").fz24.mean())
        ev["pred"]=np.where(sign_tr*ev.fz24>0,1,-1); ev["hit"]=ev.pred==ev.dir
        ev.attrs["sign_tr"]=float(sign_tr)
    return ev

# ----------------------------------------------------------------------
# Kalman (state β) — observation r_t = β_t · x_t + ε  (x_t = fz24)
# ----------------------------------------------------------------------
def kalman_rw(y, x, se, sn, b0=0.0, P0=None):
    """Forward filter, random-walk state. Returns trajectories and loglik."""
    n=len(y); P0=(sn**2 if P0 is None else P0)
    bf=np.empty(n); Pf=np.empty(n); bp=np.empty(n); Pp=np.empty(n); ll=0.0
    b=b0; P=P0
    for t in range(n):
        bpt=b; Ppt=P+sn**2                                  # prediction (RW)
        F=x[t]**2*Ppt+se**2; e=y[t]-bpt*x[t]
        ll+=-0.5*(np.log(2*np.pi*F)+e**2/F)
        K=Ppt*x[t]/F; b=bpt+K*e; P=Ppt*(1-K*x[t])
        bf[t]=b; Pf[t]=P; bp[t]=bpt; Pp[t]=Ppt
    return dict(bf=bf,Pf=Pf,bp=bp,Pp=Pp,ll=float(ll))

def rts_smoother(y, x, se, sn, b0=0.0, P0=None):
    """RTS smoother (forward-backward) for the RW state. Uses all the data."""
    f=kalman_rw(y,x,se,sn,b0,P0); bf,Pf,bp,Pp=f["bf"],f["Pf"],f["bp"],f["Pp"]
    n=len(y); bs=bf.copy(); Ps=Pf.copy()
    for t in range(n-2,-1,-1):
        C=Pf[t]/Pp[t+1]
        bs[t]=bf[t]+C*(bs[t+1]-bp[t+1])
        Ps[t]=Pf[t]+C**2*(Ps[t+1]-Pp[t+1])
    return dict(bs=bs,Ps=Ps,bf=bf,Pf=Pf,ll=f["ll"])

def kalman_ar1(y, x, se, sn, phi, mu):
    n=len(y); bf=np.empty(n); Pf=np.empty(n); ll=0.0
    b=mu; P=sn**2/max(1-phi**2,1e-6)
    for t in range(n):
        bpt=mu+phi*(b-mu); Ppt=phi**2*P+sn**2
        F=x[t]**2*Ppt+se**2; e=y[t]-bpt*x[t]
        ll+=-0.5*(np.log(2*np.pi*F)+e**2/F)
        K=Ppt*x[t]/F; b=bpt+K*e; P=Ppt*(1-K*x[t])
        bf[t]=b; Pf[t]=P
    return dict(bf=bf,Pf=Pf,ll=float(ll))

def fit_rw_hyper(y, x, sd_scale=None):
    """Estimates (se, sn) of the RW by ML on TRAIN (Nelder-Mead)."""
    from scipy import optimize
    sdy=np.std(y) if sd_scale is None else sd_scale
    r=optimize.minimize(lambda p:-kalman_rw(y,x,np.exp(p[0]),np.exp(p[1]))["ll"],
                        [np.log(sdy),np.log(sdy*0.05)],method="Nelder-Mead",
                        options={"maxiter":800})
    return np.exp(r.x[0]), np.exp(r.x[1]), -r.fun

def squeeze_series(df):
    """Sub-series of the squeeze hours (calm gaps collapsed), with timestamps."""
    m=df["sq"].values & np.isfinite(df["ret"].values) & np.isfinite(df["fz24"].values)
    sub=df.loc[m, ["ret","fz24","tr"]].copy()
    return sub

if __name__=="__main__":
    df=load_real(); ev=load_events(df)
    print("OK _shared: rows",len(df),"| squeeze h",int(df.sq.sum()),
          "| events",len(ev),"| sign_tr",ev.attrs["sign_tr"])
    print("acc TRAIN",ev[ev.split=='TRAIN'].hit.mean(),"acc TEST",ev[ev.split=='TEST'].hit.mean())
