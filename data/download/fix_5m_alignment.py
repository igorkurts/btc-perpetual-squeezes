# -*- coding: utf-8 -*-
"""Corrects the open interest alignment in the 5-minute dataset.

PROBLEM: in prepare_btc_data.py the Binance metrics (create_time = END of the interval) were joined
to the klines (open_time = START) by the index. In row T of the 5-minute file,
sum_open_interest_value is the OI at instant T and close is the price at T+5. Deflating OI$(T) by
close(T+5) creates a spurious -r_t term in Δlog OI_defl.

CORRECTION: row T now carries the OI of instant T+5 (that of the next row), which is the same
instant as the close of the row. This is equivalent to indexing the metrics by create_time - 5 min
(convention of Garcia Seuma 2026b, app. A). If the next row is not exactly T+5 (a gap), the OI is NaN.
delta_oi (= OI.pct_change().shift(1), as in the preparation) is recomputed. Nothing else changes.

THE HOURLY DATASET IS NOT TOUCHED (5-minute mismatch, stated as a limitation).

Usage:  python fix_5m_alignment.py <folder_with_the_csvs> [--dry-run]
The originals are preserved as btc_5m_{TRAIN,TEST}_pre_alignment_20261016.csv.
"""
import sys, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd

SUFFIX = "_pre_alignment_20261016"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]

def main(folder: Path, dry: bool):
    f_tr, f_te = folder / "btc_5m_TRAIN.csv", folder / "btc_5m_TEST.csv"
    print(f"before: TRAIN {sha(f_tr)}  TEST {sha(f_te)}")
    tr = pd.read_csv(f_tr, parse_dates=["date"]); te = pd.read_csv(f_te, parse_dates=["date"])
    tr["_split"] = "TRAIN"; te["_split"] = "TEST"
    df = pd.concat([tr, te], ignore_index=True).sort_values("date").reset_index(drop=True)
    assert df["date"].is_unique, "duplicate dates"
    oi_old = df["sum_open_interest_value"].astype(float)
    next_ok = (df["date"].shift(-1) - df["date"]) == pd.Timedelta("5min")
    oi_new = oi_old.shift(-1).where(next_ok)              # OI of instant T+5 in row T
    n_nan_new = int(oi_new.isna().sum() - oi_old.isna().sum())
    df["sum_open_interest_value"] = oi_new
    df["delta_oi"] = df["sum_open_interest_value"].pct_change().shift(1)   # same definition as in prepare_btc_data.py
    # diagnostic: does the -r_t term vanish?
    close = df["close"].astype(float); r = np.log(close).diff()
    d_old = np.log(oi_old.where(oi_old > 0) / close).diff(); d_new = np.log(oi_new.where(oi_new > 0) / close).diff()
    ok_o = r.notna() & d_old.notna(); ok_n = r.notna() & d_new.notna()
    print(f"corr(r_t, Δlog OI_defl_t): before {np.corrcoef(r[ok_o], d_old[ok_o])[0,1]:+.3f}  →  after {np.corrcoef(r[ok_n], d_new[ok_n])[0,1]:+.3f}")
    print(f"rows: {len(df)}; new OI NaN due to a gap/end of file: {n_nan_new}")
    if dry:
        print("dry-run: nothing written"); return
    for f in (f_tr, f_te):
        bak = f.with_name(f.stem + SUFFIX + ".csv")
        if not bak.exists(): shutil.copy2(f, bak); print(f"backup: {bak.name}")
    cols = [c for c in tr.columns if c != "_split"]
    for split, f in (("TRAIN", f_tr), ("TEST", f_te)):
        out = df[df["_split"] == split][cols]
        out.to_csv(f, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"after: TRAIN {sha(f_tr)}  TEST {sha(f_te)}")

if __name__ == "__main__":
    folder = Path(sys.argv[1]); dry = "--dry-run" in sys.argv
    main(folder, dry)
