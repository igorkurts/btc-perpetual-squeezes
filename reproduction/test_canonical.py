# -*- coding: utf-8 -*-
"""test_canonical.py — guardians of the invariants of canonical.py.

Each test is an alarm: if someone breaks the canonical definition, the test shouts
BEFORE it turns into a wrong figure/number. They all run in a few seconds.

Intensity: occurrence D_t = 1{drop*V > 0} and iota_t = log(drop*V) only with D_t = 1.

Run:
    python3 test_canonical.py              # 9 fast ones (no pytest)
    pytest test_canonical.py -m "not slow" # same, under pytest
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import canonical  # noqa: E402

# marks @slow if pytest is available; otherwise it is a no-op (runs standalone without friction)
try:
    import pytest
    slow = pytest.mark.slow
except Exception:  # pragma: no cover
    def slow(f):
        f._slow = True
        return f

# loads once (fast, ~1 s)
DF1 = canonical.load_data_1h()


# --------------------------------------------------------------------------- #
# 1) intensity only exists when there is a drop, and it is the log of the product
# --------------------------------------------------------------------------- #
def test_intensity_only_on_drop():
    D = canonical.drop_occurrence(DF1)
    i = canonical.intensity(DF1)
    x = canonical.oi_drop(DF1) * DF1["volume"]
    ok_dom = bool(((D == 1) == i.notna())[D.notna()].all())
    m = D == 1
    err = float((np.exp(i[m]) / x[m] - 1).abs().max())
    assert ok_dom and err < 1e-12, (
        f"iota should exist exactly where D=1 (ok={ok_dom}) and equal log(drop*V) "
        f"(relative error {err:.2e}). Did someone go back to log1p or change the drop?"
    )


# --------------------------------------------------------------------------- #
# 2) the drop is DROP-ONLY: zero exactly where the OI does not fall
# --------------------------------------------------------------------------- #
def test_drop_only_drop():
    dlog = canonical.dlog_deflated_oi(DF1)
    q = canonical.oi_drop(DF1)
    m = dlog.notna()
    match = bool(((q[m] == 0) == (dlog[m] >= 0)).all())
    assert match, (
        "oi_drop is not zero exactly where dlog>=0 — someone switched the drop on for "
        "OI build-up (probably went back to |.| instead of max(.,0))."
    )


# --------------------------------------------------------------------------- #
# 3) hours without a drop ~51% (calm). If it leaves 48–54%, the formula changed
# --------------------------------------------------------------------------- #
def test_fraction_without_drop():
    D = canonical.drop_occurrence(DF1).dropna()
    frac = float((D == 0).mean())
    assert 0.48 <= frac <= 0.54, (
        f"{frac:.1%} of the hours without a drop (D=0), expected 48–54%. Outside that, someone "
        f"changed the drop formula (e.g. went back to |.|, which zeroes almost nothing)."
    )


# --------------------------------------------------------------------------- #
# 4) 5m <-> 1h coherence: the 1h drop re-aggregated from the 5m matches the native one
# --------------------------------------------------------------------------- #
def test_alignment_5m_1h():
    d5 = canonical.load_data_5m()
    s1 = pd.Series(canonical.oi_drop(DF1).to_numpy(), index=pd.to_datetime(DF1["date"]))
    # The 5-minute base is realigned (data/download/fix_5m_alignment.py): row T carries the OI$ of
    # instant T+5 (same instant as the close). The 1 h base is NOT realigned: hour [T, T+60)
    # uses the OI$ at :55 (create_time) divided by the close at T+60. For the comparison to close,
    # we re-aggregate the 5-minute OI$ in the hourly-base convention (shift(1): row T = instant T, so
    # resample.last picks the :55) and deflate by the HOURLY close, as the 1 h base does.
    oi5_usd = pd.Series(d5["sum_open_interest_value"].to_numpy(), index=pd.to_datetime(d5["date"]))
    oi5_usd_1h = oi5_usd.shift(1).resample("1h").last()
    close1 = pd.Series(DF1["close"].to_numpy(), index=pd.to_datetime(DF1["date"]))
    oi5_1h = (oi5_usd_1h / close1).where(lambda s: s > 0)
    q5 = (-np.log(oi5_1h.where(oi5_1h > 0)).diff()).clip(lower=0)
    j = pd.concat([s1.rename("a"), q5.rename("b")], axis=1).dropna()
    corr = float(j["a"].corr(j["b"]))
    assert corr >= 0.999, (
        f"corr(native_1h_drop, reaggregated_5m_drop)={corr:.4f} < 0.999 — the 5m and 1h "
        f"grids diverged (did someone touch the deflation/aggregation of the OI?)."
    )


# --------------------------------------------------------------------------- #
# 5) funding without look-ahead: z[t] does not change when the future is hidden
# --------------------------------------------------------------------------- #
def test_no_lookahead_funding():
    z_full = canonical.funding_zscore_causal(DF1).to_numpy()
    err = 0.0
    for t in (2000, 6000, 10000, 14000, 17000):
        if t < len(z_full) and np.isfinite(z_full[t]):
            z_trunc = canonical.funding_zscore_causal(DF1.iloc[: t + 1]).to_numpy()[t]
            err = max(err, abs(z_full[t] - z_trunc))
    assert err < 3e-14, (
        f"funding_zscore[t] changes when the future is truncated (error={err:.1e}) — there is "
        f"look-ahead (the window/shift must use only the past)."
    )


# --------------------------------------------------------------------------- #
# 5b) the funding enters the settlement candle (0 h, 8 h, 16 h UTC), with no delay
#     (data/download/fix_funding_hour.py)
# --------------------------------------------------------------------------- #
def test_funding_changes_at_settlement():
    for name, d in (("1h", DF1), ("5m", canonical.load_data_5m())):
        dates = pd.to_datetime(d["date"])
        fr = pd.to_numeric(d["fundingRate"], errors="coerce").to_numpy()
        change = np.r_[False, fr[1:] != fr[:-1]]
        t = pd.DatetimeIndex(dates[change])
        outside = t[~((t.minute == 0) & (t.hour % 8 == 0))]
        assert len(outside) == 0, (
            f"{name} base: {len(outside)} fundingRate changes outside 0/8/16 h UTC "
            f"(first: {outside[0]}) — the funding is lagging one candle again."
        )


# --------------------------------------------------------------------------- #
# 5c) the funding z standardizes the hour's own rate: z_t = (fr_t - mu_t)/sigma_t,
#     mu_t and sigma_t over the 720 h up to t-1
# --------------------------------------------------------------------------- #
def test_z_funding_current_rate():
    for name, d in (("1h", DF1), ("5m", canonical.load_data_5m())):
        g = {c: pd.to_numeric(d[c], errors="coerce").to_numpy() for c in
             ("fundingRate", "funding_prev", "funding_mean", "funding_std", "funding_zscore")}
        z_ft = (g["fundingRate"] - g["funding_mean"]) / g["funding_std"]
        z_ft1 = (g["funding_prev"] - g["funding_mean"]) / g["funding_std"]
        ok = np.isfinite(z_ft) & np.isfinite(g["funding_zscore"])
        change = ok & (g["fundingRate"] != g["funding_prev"])
        err = float(np.max(np.abs(g["funding_zscore"][ok] - z_ft[ok])))
        old = float(np.max(np.abs(g["funding_zscore"][change] - z_ft1[change])))
        assert err < 1e-10 and old > 0.1, (
            f"{name} base: the stored funding_zscore is not (fr_t - mean)/sd "
            f"(error {err:.1e}; distance to the old form with fr_t-1: {old:.2e})."
        )
    # the canonical function uses the same numerator (compared where the grid has no gaps)
    zf = canonical.funding_zscore_causal(DF1).to_numpy()
    m = (pd.to_datetime(DF1["date"]) >= "2025-03-01").to_numpy()
    diff = float(np.nanmax(np.abs(zf[m] - pd.to_numeric(DF1["funding_zscore"]).to_numpy()[m])))
    assert diff < 1e-9, f"canonical.funding_zscore_causal differs from the stored column by {diff:.1e} (numerator?)"


# --------------------------------------------------------------------------- #
# 6) TRAIN/TEST split with no overlap, fixed boundary
# --------------------------------------------------------------------------- #
def test_split_no_overlap():
    tr, te = canonical.split_train_test(DF1)
    inter = set(tr["date"]) & set(te["date"])
    assert not inter, f"TRAIN and TEST share {len(inter)} timestamps."
    cutoff = pd.Timestamp(canonical.SPLIT_DATE)
    assert tr["date"].max() < cutoff <= te["date"].min(), (
        f"split boundary != {canonical.SPLIT_DATE} "
        f"(TRAIN max={tr['date'].max()}, TEST min={te['date'].min()})."
    )


# --------------------------------------------------------------------------- #
# 7) [SLOW] the regime detects: rho(P_high, intensity) >= 0.85. Protects pillar B1
# --------------------------------------------------------------------------- #
def test_anchor_intensity_5min():
    """The canonical definition reproduces the numbers of the 5-minute intensity figure
    (experiments/results/intensity_5min.json): training candles, mean and SD of iota."""
    import json
    from paths import RES_EXPERIMENTS
    d = canonical.load_data_5m()
    d = d.set_index(pd.to_datetime(d["date"]))
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))   # full grid, as in the figures
    d["split"] = d["split"].ffill()
    D, i = canonical.drop_occurrence(d), canonical.intensity(d)
    tr = (d["split"] == "TRAIN").to_numpy()
    ref = json.loads((RES_EXPERIMENTS / "intensity_5min.json").read_text())
    n, z = int(D[tr].notna().sum()), i[tr].dropna().to_numpy()
    ok = (n == ref["train_bars"], abs(z.mean() - ref["iota_mean"]) < 1e-9, abs(z.std() - ref["iota_sd"]) < 1e-9)
    assert all(ok), f"5-minute anchor does not match: candles {n} x {ref['train_bars']}, mean {z.mean():.12f}, sd {z.std():.12f} ({ok})"


# --------------------------------------------------------------------------- #
# standalone runner (no pytest)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    import time

    fast = [
        test_intensity_only_on_drop, test_drop_only_drop, test_fraction_without_drop,
        test_alignment_5m_1h, test_no_lookahead_funding, test_funding_changes_at_settlement,
        test_z_funding_current_rate, test_split_no_overlap, test_anchor_intensity_5min,
    ]
    failures = 0
    t0 = time.time()
    for fn in fast:
        try:
            fn(); print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failures += 1; print(f"FAIL  {fn.__name__}\n      {e}")
    print(f"--- {len(fast)-failures}/{len(fast)} OK in {time.time()-t0:.2f}s ---")

    sys.exit(1 if failures else 0)
