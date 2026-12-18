# -*- coding: utf-8 -*-
"""Stationarity tables of the funding (chapter 4).

1. Stationarity table: ADF (autolag AIC) and KPSS (constant, automatic lags) and the phi of the
   AR(1) of the raw series (fundingRate) and of the standardized one (column funding_zscore), in FULL, TRAIN and TEST.
   With the dataset of 19 Jun 2026, it reproduces the 18 numbers of the thesis table.
2. Simulated critical values: the raw funding is simulated in 8 h steps under two
   nulls, (A) random walk and (B) AR(1) with the phi estimated at 8 h, repeated on the hourly grid, standardized
   as in the thesis and tested in the same way. Reports the fraction of rejections and the empirical p-value of the
   observed statistics.

The numerator of the simulated standardization is fr_t by default (z_t = (fr_t - mu_t)/sigma_t, mu and sigma
over the 720 h up to t-1); `--lagged-numerator` uses fr_{t-1} instead.

    python experiments/descriptive/funding_stationarity.py [--base DIR] [--lagged-numerator] [--B 200] [--output FILE.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
import canonical  # noqa: E402
from paths import OUTPUTS  # noqa: E402

SEED, W = 20260616, 720


def run_tests(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    ad = adfuller(x, autolag="AIC")
    ks = kpss(x, regression="c", nlags="auto")
    return dict(adf_stat=float(ad[0]), adf_p=float(ad[1]), kpss_stat=float(ks[0]), kpss_p=float(ks[1]))


def phi(x: np.ndarray) -> float:
    x = pd.Series(x).dropna()
    return float(x.autocorr(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", help="folder with btc_1h_{TRAIN,TEST}.csv (default: data/btc)")
    ap.add_argument("--lagged-numerator", action="store_true", help="standardizes the simulation with fr_{t-1}, the lagged convention")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--output", default=str(OUTPUTS / "stationarity" / "funding_stationarity.json"))
    a = ap.parse_args()

    df = canonical.load_data_1h(tuple(Path(a.base) / f"btc_1h_{s}.csv" for s in ("TRAIN", "TEST"))) if a.base else canonical.load_data_1h()
    df["date"] = pd.to_datetime(df["date"])
    fund = pd.to_numeric(df["fundingRate"], errors="coerce")
    tr = (df["split"] == "TRAIN").to_numpy()
    splits = {"FULL": np.ones(len(df), bool), "TRAIN": tr, "TEST": ~tr}
    z_obs = pd.to_numeric(df["funding_zscore"], errors="coerce").to_numpy()

    def standardize(f):
        f = pd.Series(f)
        fp = f.shift(1)
        num = fp if a.lagged_numerator else f
        return ((num - fp.rolling(W).mean()) / fp.rolling(W).std()).to_numpy()

    # 1. stationarity table
    table = {}
    for name, s in (("raw", fund.to_numpy()), ("standardized", z_obs)):
        table[name] = {k: {**run_tests(s[m]), "phi_ar1": phi(s[m])} for k, m in splits.items()}
    print(json.dumps(table, indent=1))

    # 2. simulation
    obs = {k: {q: table["standardized"][k][q] for q in ("adf_stat", "adf_p", "kpss_stat", "kpss_p")} for k in splits}
    f8 = fund.to_numpy()[::8]
    f8 = f8[np.isfinite(f8)]
    phi8 = float(np.corrcoef(f8[1:], f8[:-1])[0, 1])
    sd8 = float(np.std(np.diff(f8)))
    print(f"phi(8 h) = {phi8:.4f}; sd(Δ8 h) = {sd8:.2e}; B = {a.B}; numerator = {'fr_t-1' if a.lagged_numerator else 'fr_t'}")
    rng = np.random.default_rng(SEED)
    res = {"base": a.base or "data/btc", "numerator": "fr_t-1" if a.lagged_numerator else "fr_t",
           "table": table, "obs": obs, "phi8": phi8, "sd8": sd8, "B": a.B, "sim": {}}
    for null, ph in (("A_random_walk", 1.0), ("B_AR1_estimated_phi", phi8)):
        t0 = time.time()
        st = {k: {"adf_stat": [], "adf_p": [], "kpss_stat": [], "kpss_p": []} for k in splits}
        for _ in range(a.B):
            n8 = int(np.ceil(len(df) / 8)) + 100
            e = rng.normal(0, sd8, n8)
            x8 = np.empty(n8)
            x8[0] = f8[0]
            for t in range(1, n8):
                x8[t] = ph * x8[t - 1] + e[t]
            x1 = np.repeat(x8, 8)[100 * 8: 100 * 8 + len(df)]   # forward-fill to 1 h, without the warm-up
            z = standardize(x1)
            for k, m in splits.items():
                r = run_tests(z[m])
                for q in st[k]:
                    st[k][q].append(r[q])
        out = {}
        for k in splits:
            S = {q: np.array(v) for q, v in st[k].items()}
            out[k] = dict(frac_adf_rejects=float(np.mean(S["adf_p"] < 0.05)), frac_kpss_rejects=float(np.mean(S["kpss_p"] < 0.05)),
                          p_emp_adf=float(np.mean(S["adf_stat"] <= obs[k]["adf_stat"])), p_emp_kpss=float(np.mean(S["kpss_stat"] >= obs[k]["kpss_stat"])),
                          adf_stat_q05=float(np.quantile(S["adf_stat"], .05)), kpss_stat_q95=float(np.quantile(S["kpss_stat"], .95)))
        res["sim"][null] = out
        print(f"{null}: {time.time() - t0:.0f} s")
        print(json.dumps(out, indent=1))
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(res, indent=1))
    print("saved to", target)


if __name__ == "__main__":
    main()
