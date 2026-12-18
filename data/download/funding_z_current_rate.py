# -*- coding: utf-8 -*-
"""The funding z standardizes the hour's own rate.

BEFORE (earlier definition of ch. 4):
    z_t = (fr_{t-1} - mu_t) / sigma_t,   funding_prev = fundingRate[t-1]
AFTER:
    z_t = (fr_t - mu_t) / sigma_t
In both cases, mu_t and sigma_t are the mean and the standard deviation of fr over the 720 h ending at
t-1 (8,640 candles in the 5-minute dataset): the funding_mean and funding_std columns do not change.
z remains causal. The rate fr_t is known at the open of candle t, because the funding is settled on the
hour (00:00, 08:00 and 16:00 UTC) and enters the settlement candle (fix_funding_hour.py).

REASON: the funding is available at the hour in which it is released; there is no reason to delay it by one candle.

WHAT CHANGES: only the funding_zscore column. z_new - z_old = (fr_t - fr_{t-1}) / sigma_t, which is
nonzero only in the candles in which the rate changes (the settlement candle). In the other candles the
value stays byte-identical. The columns fundingRate, funding_prev, funding_mean and funding_std stay as
they are.

Files: the four datasets (btc_{1h,5m}_{TRAIN,TEST}.csv) and the copies of funding_zscore in
clean_data_1h.csv and in the squeeze windows (data/squeezes and
data/corrected_squeezes_inputs), updated by date.

Usage:  python data/download/funding_z_current_rate.py [--dry-run]
Idempotent: run again, it finds z already in the new form and changes nothing. The originals go to
data/_pre_funding_z_20261103/ (outside git), with the same folder structure.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA, DATA_BTC, DATA_SQUEEZES  # noqa: E402
from fix_funding_hour import read_rows, num, to_float, sha, to_text  # noqa: E402

BACKUP = DATA / "_pre_funding_z_20261103"
TOL_STATE = 1e-10   # stored z × recomputed formula (the 5-minute dataset has the mean and SD stored with 16 digits)
TOL_COPY = 1e-12    # copy × dataset


def write_file(p: Path, header, rows, dry: bool) -> bool:
    new = to_text(header, rows)
    if new == p.read_text(encoding="utf-8"):
        return False
    if not dry:
        target = BACKUP / p.relative_to(DATA)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
        p.write_text(new, encoding="utf-8")
    return True


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(np.abs(b[ok]), 1.0))) if ok.any() else 0.0


def convert_dataset(freq: str, dry: bool) -> dict:
    prefix = "" if freq == "1h" else "_5m"
    files = [DATA_BTC / f"btc{prefix or '_1h'}_{s}.csv" for s in ("TRAIN", "TEST")]
    contents = [read_rows(a) for a in files]
    for a, (header, rows) in zip(files, contents):
        assert to_text(header, rows) == a.read_text(encoding="utf-8"), f"{a.name}: the CSV does not round-trip exactly"
    header = contents[0][0]
    assert contents[1][0] == header
    n_tr = len(contents[0][1])
    rows = contents[0][1] + contents[1][1]
    cols = ["date", "fundingRate", "funding_prev", "funding_mean", "funding_std", "funding_zscore"]
    ix = {c: header.index(c) for c in cols}
    dates = pd.DatetimeIndex(pd.to_datetime([l[ix["date"]] for l in rows]))
    v = {c: np.array([to_float(l[ix[c]]) for l in rows]) for c in cols[1:]}

    z_old = (v["funding_prev"] - v["funding_mean"]) / v["funding_std"]
    z_new = (v["fundingRate"] - v["funding_mean"]) / v["funding_std"]
    d_old, d_new = rel_diff(v["funding_zscore"], z_old), rel_diff(v["funding_zscore"], z_new)
    if d_new < TOL_STATE and not np.all(z_old[np.isfinite(z_old)] == z_new[np.isfinite(z_new)]):
        state = "already uses fr_t"
    elif d_old < TOL_STATE:
        state = "uses fr_{t-1}"
    else:
        raise AssertionError(f"{freq}: the stored z matches neither of the two formulas "
                             f"(relative diff. {d_old:.2e} with fr_t-1, {d_new:.2e} with fr_t)")

    rep = dict(freq=freq, rows=len(dates), state_found=state,
               stored_z_check=d_old if state == "uses fr_{t-1}" else d_new)
    if state == "already uses fr_t":
        rep["changed_rows"] = 0
        return dict(report=rep, old=pd.Series(v["funding_zscore"], index=dates), new=pd.Series(v["funding_zscore"], index=dates))

    # 1-hour dataset: mean and SD stored with full precision, the new z is the direct formula (the same number
    # that prepare_btc_data.py would give). 5-minute dataset: mean and SD stored with 16 digits; recomputing the
    # whole z from them would be off by up to 6e-12, so only the difference is added to the stored z.
    direct = d_old < 1e-14
    increment = (v["fundingRate"] - v["funding_prev"]) / v["funding_std"]
    if not direct:
        z_new = v["funding_zscore"] + increment
    rep["new_z_computed"] = "(fr_t - funding_mean) / funding_std" if direct else "stored z + (fr_t - fr_{t-1}) / funding_std"
    # replace only where the new formula gives another number; in the other rows the text stays as it is
    ok = np.isfinite(z_new)
    changes = ok & (v["fundingRate"] != v["funding_prev"])
    for i in np.flatnonzero(changes):
        rows[i][ix["funding_zscore"]] = num(z_new[i])
    z_final = np.where(changes, z_new, v["funding_zscore"])

    # checks: it changes only where the rate changes, and the change is in the settlement candle
    rate_change = v["fundingRate"] != v["funding_prev"]
    t_changes = dates[changes]
    rep.update(
        changed_rows=int(changes.sum()),
        rows_with_rate_change=int((rate_change & ok).sum()),
        UTC_hours_of_changed_rows={int(k): int(n) for k, n in pd.Series(t_changes.hour).value_counts().sort_index().items()},
        outside_0_8_16h=int((~((t_changes.minute == 0) & (t_changes.hour % 8 == 0))).sum()),
        max_abs_dz=float(np.max(np.abs(increment[changes]))) if changes.any() else 0.0,
        median_abs_dz=float(np.median(np.abs(increment[changes]))) if changes.any() else 0.0,
        identity_dz=float(np.max(np.abs((z_new - v["funding_zscore"]) - increment)[ok])),
        no_change_where_rate_does_not_change=bool(np.all((z_new == v["funding_zscore"]) | ~ok | changes) if direct else True),
    )
    assert rep["no_change_where_rate_does_not_change"] and rep["outside_0_8_16h"] == 0 and rep["identity_dz"] < 1e-12
    rep["files"] = {}
    for a, part in zip(files, (rows[:n_tr], rows[n_tr:])):
        before = sha(a)
        written_now = write_file(a, header, part, dry)
        rep["files"][a.name] = (before, sha(a) if (written_now and not dry) else before)
    return dict(report=rep, old=pd.Series(v["funding_zscore"], index=dates), new=pd.Series(z_final, index=dates))


def update_copy(path: Path, res: dict, dry: bool) -> dict:
    header, rows = read_rows(path)
    assert to_text(header, rows) == path.read_text(encoding="utf-8"), f"{path}: the CSV does not round-trip exactly"
    if "funding_zscore" not in header:
        return dict(file=str(path.relative_to(DATA)), changed_rows=0, written=False)
    j, idate = header.index("funding_zscore"), header.index("date")
    old, new = res["old"], res["new"]
    n_changed, largest = 0, 0.0
    for l in rows:
        t = pd.Timestamp(l[idate])
        if t not in new.index:
            continue
        v_file, v_old, v_new = to_float(l[j]), old.at[t], new.at[t]
        if not (np.isnan(v_file) and np.isnan(v_old)):
            largest = max(largest, abs(v_file - v_old) / max(abs(v_old), 1.0))
        if v_new != v_old:
            l[j] = num(v_new)
            n_changed += 1
    assert largest < TOL_COPY, f"{path}: funding_zscore is not a copy of the dataset (relative diff. {largest:.2e})"
    written = write_file(path, header, rows, dry) if n_changed else False
    return dict(file=str(path.relative_to(DATA)), changed_rows=n_changed, written=written)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="measures and reports, without writing")
    a = ap.parse_args()

    res = {f: convert_dataset(f, a.dry_run) for f in ("1h", "5m")}
    for f, r in res.items():
        print(f"\n== {f} dataset")
        for k, x in r["report"].items():
            print(f"   {k}: {x}")

    copies = [(DATA_BTC / "clean_data_1h.csv", "1h")]
    for root in (DATA_SQUEEZES, DATA / "corrected_squeezes_inputs"):
        for p in sorted(root.rglob("*.csv")):
            parts = p.relative_to(root).parts
            if "1h" in parts or "5m" in parts:
                copies.append((p, "1h" if "1h" in parts else "5m"))
    print("\ncopies of funding_zscore:")
    total = 0
    for p, f in copies:
        r = update_copy(p, res[f], a.dry_run)
        if r["changed_rows"]:
            total += 1
            print(f"   {r['file']}: {r['changed_rows']} rows")
    print(f"   ({total} of {len(copies)} files with changes)")
    print("\n(dry-run: nothing was written)" if a.dry_run else f"\noriginals in {BACKUP.relative_to(DATA.parent)}/")


if __name__ == "__main__":
    main()
