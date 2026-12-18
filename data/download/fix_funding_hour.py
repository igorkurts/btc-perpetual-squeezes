# -*- coding: utf-8 -*-
"""Corrects the one-candle delay in the funding rate change.

PROBLEM: in some of the cycles, the Binance API returns
fundingTime a few milliseconds after the full hour (for example, 08:00:00.005). In
prepare_btc_data.fetch_funding_history, resample(freq).ffill() only sees the new rate in the next
candle. In the official dataset (19 Jun 2026), 539 cycles change at 01:00, 09:00 and 17:00 UTC in the
1-hour dataset and at 00:05, 08:05 and 16:05 in the 5-minute one. They are the same cycles in both.

RULE: the funding is available at the hour in which it is settled (00:00, 08:00 and 16:00 UTC), so
the change goes back to the settlement candle. In this correction, the definition of z did not change:
720 h window (8,640 candles at 5 min), with funding_prev = fundingRate[t-1], as in ch. 4.

NOTE: z now standardizes fr_t, with the same mean and the same SD
(data/download/funding_z_current_rate.py). Run again, this script finds no delayed cycles and changes
nothing; only the stored_z_check row is no longer zero, because the stored z already uses fr_t.

CORRECTION:
1. fundingRate: the new rate now holds from the settlement candle on.
2. funding_prev = fundingRate[t-1], on the grid on which the window was computed.
3. funding_mean and funding_std: corrected by difference over the stored values, adding to the sum
   and to the sum of squares of the window only the change in funding_prev. The original composition
   of the window is preserved: the December 2023 warm-up and the candles that the dropna of the
   TRAIN/TEST split removed after the window was computed (in the 1-hour dataset, 7 hours with zeroed
   OI: July 2024 and 05 Jan 2025; recognized by delta_oi = -1 in the previous candle).
4. funding_zscore = (funding_prev - funding_mean) / funding_std.
5. The copies of these columns in clean_data_1h.csv and in the squeeze windows (data/squeezes and
   data/corrected_squeezes_inputs) are updated by date; funding_bp = 10^4 x rate.

Rows out of reach of the correction stay byte-identical.

LIMITATIONS (measured and printed by the script):
- Warm-up: until 30 Jan 2024 the window includes December 2023, which is not in the dataset; a delayed
  cycle of December 2023 cannot be corrected.
- 5-minute dataset: the grid on which the 8,640-candle window was computed cannot be recovered candle
  by candle (the OI was realigned by fix_5m_alignment.py). The window uses the grid of the file, plus the
  removed candle that still leaves a trace in funding_prev. The script measures the largest effect of
  this choice on z. No figure uses the 5-minute z.

Usage:  python data/download/fix_funding_hour.py [--dry-run]
Idempotent: run again, it finds no delayed cycles and changes nothing. The originals go to
data/_pre_funding_20261103/ (outside git), with the same folder structure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA, DATA_BTC, DATA_SQUEEZES  # noqa: E402

BACKUP = DATA / "_pre_funding_20261103"
COLS = ["fundingRate", "funding_prev", "funding_mean", "funding_std", "funding_zscore"]
DATASETS = {"1h": ("", 720, pd.Timedelta("1h")), "5m": ("_5m", 8640, pd.Timedelta("5min"))}
TOL = 1e-14


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def read_rows(p: Path) -> tuple[list[str], list[list[str]]]:
    with p.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def to_text(header: list[str], rows: list[list[str]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def num(x: float) -> str:
    """Same format as pandas.to_csv: the shortest repr that reconstructs the float."""
    return repr(float(x))


def write_file(p: Path, header, rows, dry: bool):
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


def to_float(s: str) -> float:
    return float(s) if s != "" else np.nan


# ---------------------------------------------------------------------------------------------
# 1. datasets
# ---------------------------------------------------------------------------------------------
def window_grid(dates: pd.DatetimeIndex, fr: np.ndarray, fp: np.ndarray, doi: np.ndarray, step, freq: str):
    """Candles that are not in the file, but were on the grid when the window was computed."""
    full = pd.date_range(dates[0], dates[-1], freq=step)
    missing = full.difference(dates)
    extra: list[pd.Timestamp] = []
    for t in missing:
        k = dates.searchsorted(t) - 1                      # last candle of the file before t
        if freq == "1h":
            if doi[k] == -1.0 or (extra and t - extra[-1] == step):
                extra.append(t)
        else:
            # 5 min: only the removed candle that left a trace (the funding_prev of the next candle is not the rate of the previous one)
            j = k + 1
            if j < len(dates) and dates[j] - t == step and fp[j] != fr[k]:
                extra.append(t)
    return pd.DatetimeIndex(extra)


def corrected_statistics(G, fr_g, fp_old_g, fp_new_g, m_old, s_old, N, in_file):
    """Mean and standard deviation of the N-candle window on grid G, corrected by difference."""
    d1 = pd.Series(fp_new_g - fp_old_g, index=G)
    d2 = pd.Series(fp_new_g ** 2 - fp_old_g ** 2, index=G)
    rs1 = d1.rolling(N, min_periods=1).sum().to_numpy()[in_file]
    rs2 = d2.rolling(N, min_periods=1).sum().to_numpy()[in_file]
    S1 = N * m_old + rs1
    S2 = (N - 1) * s_old ** 2 + N * m_old ** 2 + rs2
    m_new = S1 / N
    s_new = np.sqrt(np.maximum((S2 - N * m_new ** 2) / (N - 1), 0.0))
    touched = (rs1 != 0) | (rs2 != 0)
    return m_new, s_new, touched


def fix_dataset(freq: str, dry: bool) -> dict:
    prefix, N, step = DATASETS[freq]
    files = [DATA_BTC / f"btc{prefix or '_1h'}_{s}.csv" for s in ("TRAIN", "TEST")]
    contents = [read_rows(a) for a in files]
    for a, (header, rows) in zip(files, contents):
        assert to_text(header, rows) == a.read_text(encoding="utf-8"), f"{a.name}: the CSV does not round-trip exactly"
    header = contents[0][0]
    assert contents[1][0] == header
    n_tr = len(contents[0][1])
    rows = contents[0][1] + contents[1][1]
    ix = {c: header.index(c) for c in COLS + ["date", "delta_oi"]}
    dates = pd.DatetimeIndex(pd.to_datetime([l[ix["date"]] for l in rows]))
    assert dates.is_monotonic_increasing and dates.is_unique
    v = {c: np.array([to_float(l[ix[c]]) for l in rows]) for c in COLS + ["delta_oi"]}

    # grid of the window: file + candles removed later
    extra = window_grid(dates, v["fundingRate"], v["funding_prev"], v["delta_oi"], step, freq)
    G = dates.union(extra)
    in_file = G.get_indexer(dates)
    fr_g = pd.Series(np.nan, index=G)
    fr_g.iloc[in_file] = v["fundingRate"]
    # rate of a removed candle = funding_prev of the next candle (when consecutive), otherwise the previous rate
    for t in extra:
        j = dates.searchsorted(t)
        if j < len(dates) and dates[j] - t == step:
            fr_g[t] = v["funding_prev"][j]
    fr_g = fr_g.ffill()
    fp_old_g = fr_g.shift(1).to_numpy(copy=True)
    fp_old_g[0] = v["funding_prev"][0]
    check_fp = np.abs(fp_old_g[in_file] - v["funding_prev"])
    assert np.nanmax(check_fp) == 0.0, f"{freq}: stored funding_prev differs from fundingRate[t-1] on the grid"

    # delayed cycles (on the grid)
    fr_old = fr_g.to_numpy(copy=True)
    fr_new = fr_old.copy()
    change = np.r_[False, fr_old[1:] != fr_old[:-1]]
    cycles = []
    for i in np.flatnonzero(change):
        t = G[i]
        if t.minute == 0 and t.hour % 8 == 0:
            continue
        H = t.floor("8h")
        assert t - H <= 2 * step, f"{freq}: change outside the pattern at {t}"
        ks = [k for k in range(i - 1, -1, -1) if G[k] >= H]
        assert ks, f"{freq}: no candle between {H} and {t}"
        assert all(fr_old[k] == fr_old[i - 1] for k in ks)
        for k in ks:
            fr_new[k] = fr_old[i]
        cycles.append(dict(settlement=H, change_in_dataset=t, previous_rate=fr_old[i - 1], new_rate=fr_old[i]))
    fp_new_g = pd.Series(fr_new, index=G).shift(1).to_numpy(copy=True)
    fp_new_g[0] = fp_old_g[0]

    m_new, s_new, touched = corrected_statistics(G, fr_g, fp_old_g, fp_new_g, v["funding_mean"], v["funding_std"], N, in_file)
    new = {
        "fundingRate": fr_new[in_file],
        "funding_prev": fp_new_g[in_file],
        "funding_mean": np.where(touched, m_new, v["funding_mean"]),
        "funding_std": np.where(touched, s_new, v["funding_std"]),
    }
    z_recalc = (v["funding_prev"] - v["funding_mean"]) / v["funding_std"]
    check_z = float(np.nanmax(np.abs(z_recalc - v["funding_zscore"])))
    new["funding_zscore"] = np.where(touched, (new["funding_prev"] - new["funding_mean"]) / new["funding_std"], v["funding_zscore"])

    rep = dict(freq=freq, rows=len(dates), removed_candles_in_window=len(extra), delayed_cycles=len(cycles),
               stored_z_check=check_z)

    # check: direct recalculation on the grid (exact after the warm-up, if the grid is the original one)
    fp_new_s = pd.Series(fp_new_g, index=G)
    m_direct = fp_new_s.rolling(N).mean().to_numpy()[in_file]
    s_direct = fp_new_s.rolling(N).std().to_numpy()[in_file]
    fp_old_s = pd.Series(fp_old_g, index=G)
    m_direct_old = fp_old_s.rolling(N).mean().to_numpy()[in_file]
    ok = ~np.isnan(m_direct)
    rep["window_reproduces_stored"] = float(np.nanmax(np.abs(m_direct_old[ok] - v["funding_mean"][ok])))
    rep["difference_vs_direct_recalc_mean"] = float(np.nanmax(np.abs(m_direct[ok] - new["funding_mean"][ok])))
    rep["difference_vs_direct_recalc_sd"] = float(np.nanmax(np.abs(s_direct[ok] - new["funding_std"][ok])))
    rep["warmup_until"] = str(dates[~ok].max()) if (~ok).any() else None
    if freq == "1h":
        assert rep["window_reproduces_stored"] < TOL, "the inferred grid does not reproduce the stored mean"
        assert rep["difference_vs_direct_recalc_mean"] < TOL and rep["difference_vs_direct_recalc_sd"] < TOL
    else:
        # bound on the effect of the grid: redo with the full grid (all the missing candles) and compare z
        Gc = pd.date_range(dates[0], dates[-1], freq=step)
        in_full = Gc.get_indexer(dates)
        frc = pd.Series(np.nan, index=Gc)
        frc.iloc[in_full] = v["fundingRate"]
        frc_new = frc.copy()
        frc_new.iloc[in_full] = new["fundingRate"]
        frc, frc_new = frc.ffill().to_numpy(), frc_new.ffill().to_numpy()
        fpo = pd.Series(frc, index=Gc).shift(1).to_numpy(copy=True); fpo[0] = v["funding_prev"][0]
        fpn = pd.Series(frc_new, index=Gc).shift(1).to_numpy(copy=True); fpn[0] = v["funding_prev"][0]
        mc, sc, tc = corrected_statistics(Gc, None, fpo, fpn, v["funding_mean"], v["funding_std"], N, in_full)
        zc = np.where(tc, (new["funding_prev"] - np.where(tc, mc, v["funding_mean"])) / np.where(tc, sc, v["funding_std"]), v["funding_zscore"])
        rep["grid_effect_bound_on_z_5m"] = float(np.nanmax(np.abs(zc - new["funding_zscore"])))

    # write (only the rows that changed)
    differs = {c: ~((new[c] == v[c]) | (np.isnan(new[c]) & np.isnan(v[c]))) for c in COLS}
    rep["changed_rows"] = {c: int(differs[c].sum()) for c in COLS}
    for i in np.flatnonzero(np.any([differs[c] for c in COLS], axis=0)):
        for c in COLS:
            if differs[c][i]:
                rows[i][ix[c]] = num(new[c][i])
    rep["files"] = {}
    for a, part in zip(files, (rows[:n_tr], rows[n_tr:])):
        before = sha(a)
        written_now = write_file(a, header, part, dry)
        rep["files"][a.name] = (before, sha(a) if (written_now and not dry) else before)
    table = pd.DataFrame({c: new[c] for c in COLS}, index=dates)
    table_old = pd.DataFrame({c: v[c] for c in COLS}, index=dates)
    return dict(report=rep, cycles=cycles, new=table, old=table_old)


# ---------------------------------------------------------------------------------------------
# 2. copies of the columns in other files
# ---------------------------------------------------------------------------------------------
def update_copies(path: Path, res: dict, columns: list[str], dry: bool) -> dict:
    header, rows = read_rows(path)
    assert to_text(header, rows) == path.read_text(encoding="utf-8"), f"{path}: the CSV does not round-trip exactly"
    new, old = res["new"], res["old"]
    ix = {c: header.index(c) for c in columns if c in header}
    ib = header.index("funding_bp") if "funding_bp" in header else None
    idate = header.index("date")
    n_changed, max_diff_old = 0, 0.0
    for l in rows:
        t = pd.Timestamp(l[idate])
        if t not in new.index:
            continue
        row_changed = False
        for c, j in ix.items():
            v_file = to_float(l[j])
            v_old, v_new = old.at[t, c], new.at[t, c]
            if not (np.isnan(v_file) and np.isnan(v_old)):
                max_diff_old = max(max_diff_old, abs(v_file - v_old) / max(abs(v_old), 1e-300))
            if v_new != v_old:
                l[j] = num(v_new)
                row_changed = True
                if c == "fundingRate" and ib is not None:
                    l[ib] = num(v_new * 10000)
        n_changed += row_changed
    assert max_diff_old < 1e-12, f"{path}: the funding columns are not copies of the dataset (relative diff. {max_diff_old:.2e})"
    written_now = write_file(path, header, rows, dry) if n_changed else False
    return dict(file=str(path.relative_to(DATA)), changed_rows=n_changed, written=written_now)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="measures and reports, without writing")
    a = ap.parse_args()

    res = {f: fix_dataset(f, a.dry_run) for f in ("1h", "5m")}
    for f, r in res.items():
        rep = r["report"]
        print(f"\n== {f} dataset")
        for k, x in rep.items():
            print(f"   {k}: {x}")

    # the same cycles in both datasets
    c1 = {c["settlement"]: c for c in res["1h"]["cycles"]}
    c5 = {c["settlement"]: c for c in res["5m"]["cycles"]}
    print(f"\ndelayed cycles: 1 h {len(c1)}, 5 min {len(c5)}, in both {len(set(c1) & set(c5))}")
    tab = pd.DataFrame([dict(settlement=H, delayed_change_1h=c1[H]["change_in_dataset"], delayed_change_5m=c5[H]["change_in_dataset"] if H in c5 else pd.NaT,
                             previous_rate=c1[H]["previous_rate"], new_rate=c1[H]["new_rate"]) for H in sorted(c1)])
    if len(tab) and not a.dry_run:
        tab.to_csv(DATA_BTC / "corrected_funding_cycles_20261103.csv", index=False)

    # copies
    copies = [(DATA_BTC / "clean_data_1h.csv", "1h", ["funding_zscore"])]
    for root in (DATA_SQUEEZES, DATA / "corrected_squeezes_inputs"):
        for p in sorted(root.rglob("*.csv")):
            parts = p.relative_to(root).parts
            if "1h" in parts or "5m" in parts:
                copies.append((p, "1h" if "1h" in parts else "5m", COLS))
    print("\ncopies of the funding columns:")
    for p, f, cols in copies:
        r = update_copies(p, res[f], cols, a.dry_run)
        if r["changed_rows"]:
            print(f"   {r['file']}: {r['changed_rows']} rows")
    print("\n(dry-run: nothing was written)" if a.dry_run else f"\noriginals in {BACKUP.relative_to(DATA.parent)}/")


if __name__ == "__main__":
    main()
