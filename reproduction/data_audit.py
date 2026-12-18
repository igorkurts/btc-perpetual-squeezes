# -*- coding: utf-8 -*-
"""Data audit: runs before any figure is regenerated.

Prints, and writes to outputs/audit/data_audit.json, the numbers of each item of the
checklist: period, n, 1 h grid, NaN and gaps in the critical series, causal
funding_zscore, drop-only intensity (equal to the descriptive one), split, the 15 events, leakage,
24 h cumulative funding, and the match against the reference (clean_data_1h.csv and
SHA-256 from data/README.md).

    python reproduction/data_audit.py
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import canonical  # noqa: E402
from paths import DATA_BTC, DATA_SQUEEZES, OUTPUTS  # noqa: E402

EXPECTED_SHA = {  # data/README.md: 19 Jun 2026 base with the realigned 5-minute OI, the funding at the settlement hour and z with fr_t
    "btc_1h_TRAIN.csv": "646f7a80b01e",
    "btc_1h_TEST.csv": "8c4218517eca",
    "btc_5m_TRAIN.csv": "42ebd5ebc088",
    "btc_5m_TEST.csv": "82c25e93c192",
    "clean_data_1h.csv": "4a340106daac",  # English header; body byte-identical to the Portuguese version (1f2a8db9eb7a)
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def grid(dates: pd.Series, step: str) -> dict:
    d = pd.to_datetime(dates).sort_values()
    diff = d.diff().dropna()
    expected = pd.Timedelta(step)
    gaps = diff[diff > expected]
    return {
        "start": str(d.iloc[0]), "end": str(d.iloc[-1]), "n": int(len(d)),
        "modal_step": str(diff.mode().iloc[0]), "duplicates": int(d.duplicated().sum()),
        "gaps": int(len(gaps)), "missing_hours": int(((gaps / expected) - 1).sum()),
    }


def main() -> dict:
    out: dict = {}

    # 0. Hashes
    out["sha256"] = {n: {"obtained": sha(DATA_BTC / n), "expected": e, "ok": sha(DATA_BTC / n) == e}
                     for n, e in EXPECTED_SHA.items()}

    # 1. 1 h base: period, n, grid
    df = canonical.load_data_1h()
    df["date"] = pd.to_datetime(df["date"])
    tr, te = canonical.split_train_test(df)
    out["base_1h"] = {"total": grid(df["date"], "1h"), "train": grid(tr["date"], "1h"), "test": grid(te["date"], "1h")}

    # 2. NaN in the critical series
    oi_defl = canonical.deflated_oi(df)
    critical = {
        "return (target_return)": pd.to_numeric(df["target_return"], errors="coerce"),
        "funding (fundingRate)": pd.to_numeric(df["fundingRate"], errors="coerce"),
        "OI value (sum_open_interest_value)": pd.to_numeric(df["sum_open_interest_value"], errors="coerce"),
        "OI value <= 0": (pd.to_numeric(df["sum_open_interest_value"], errors="coerce") <= 0),
        "deflated OI (OI/close)": oi_defl,
        "volume": pd.to_numeric(df["volume"], errors="coerce"),
    }
    out["nan_1h"] = {k: int(v.sum()) if v.dtype == bool else int(v.isna().sum()) for k, v in critical.items()}

    # 3. funding_zscore: z_t = (fr_t - mu_t)/sigma_t, mu_t and sigma_t over the 720 h up to t-1 (causal), and the stored column
    z_can = canonical.funding_zscore_causal(df)
    z_sto = pd.to_numeric(df["funding_zscore"], errors="coerce")
    pos = slice(canonical.FUNDING_WIN + 1, None)  # after the warm-up of the trimmed panel
    ref_z = pd.read_csv(DATA_BTC / "clean_data_1h.csv", usecols=["funding_zscore"])["funding_zscore"]
    dz = (z_can - z_sto).abs()
    dz.index = df["date"]
    dz_pos = dz.iloc[pos]
    differs = dz_pos[dz_pos > 1e-9]
    fr_v = pd.to_numeric(df["fundingRate"], errors="coerce")
    z_ft = (fr_v - pd.to_numeric(df["funding_mean"])) / pd.to_numeric(df["funding_std"])
    z_ft1 = (pd.to_numeric(df["funding_prev"]) - pd.to_numeric(df["funding_mean"])) / pd.to_numeric(df["funding_std"])
    fr_change = fr_v != pd.to_numeric(df["funding_prev"])
    rt = pd.concat([pd.read_csv(DATA_BTC / f"btc_1h_{s}.csv", float_precision="round_trip") for s in ("TRAIN", "TEST")])
    out["funding_zscore"] = {
        "definition": "z_t = (fr_t - mu_t)/sigma_t; mu_t, sigma_t = mean and SD of fr over the 720 h up to t-1 (numerator fr_t)",
        "max_diff_stored_vs_formula_fr_t_exact_read": float((rt["funding_zscore"] - (rt["fundingRate"] - rt["funding_mean"]) / rt["funding_std"]).abs().max()),
        "max_diff_stored_vs_formula_fr_t_default_pandas_read": float((z_sto - z_ft).abs().max()),
        "reading_note": "the default pandas 3 reader gets funding_mean and funding_std wrong by up to 1e-16 (absolute); with float_precision='round_trip' the formula reproduces the stored z",
        "hours_where_fr_t_differs_from_fr_t_minus_1": int(fr_change.sum()),
        "median_abs_z_fr_t_minus_z_fr_t_minus_1_in_those_hours": float((z_ft - z_ft1).abs()[fr_change].median()),
        "window_h": canonical.FUNDING_WIN,
        "max_diff_stored_vs_clean_data": float((z_sto.to_numpy() - ref_z.to_numpy()).__abs__().max()),
        "max_diff_function_vs_stored_after_warmup": float(dz_pos.max()),
        "hours_where_function_differs_from_stored": int(len(differs)),
        "difference_period": [str(differs.index.min()), str(differs.index.max())] if len(differs) else None,
        "explanation": "the function's window counts 720 ROWS of the file. The stored column was computed before the "
                       "dropna of the TRAIN/TEST cut, on a grid that still had 7 hours with zeroed OI (July 2024 and "
                       "05 Jan 2025); the 8 hours of 16 Feb 2024 were already missing. With that grid, the stored mean is "
                       "reproduced to 1e-19 (data/download/fix_funding_hour.py). The "
                       "models use the stored column, which matches clean_data_1h.csv.",
        "frac_abs_z_ge_2": float((z_sto.abs() >= 2).mean()),
    }
    # the funding enters the settlement candle (0 h, 8 h, 16 h UTC), with no delay
    fr = pd.to_numeric(df["fundingRate"], errors="coerce").to_numpy()
    t_change = pd.DatetimeIndex(df["date"][np.r_[False, fr[1:] != fr[:-1]]])
    out["funding_change_hour"] = {
        "changes": int(len(t_change)),
        "outside_0_8_16h": int((~((t_change.minute == 0) & (t_change.hour % 8 == 0))).sum()),
        "by_hour": {int(k): int(v) for k, v in pd.Series(t_change.hour).value_counts().sort_index().items()},
        "cycles_corrected_on_20261103": int(len(pd.read_csv(DATA_BTC / "corrected_funding_cycles_20261103.csv"))),
    }
    # leakage: perturbing the funding from hour `cut` on must not change the z of the earlier hours.
    # (z_t uses fr_t, known at the open of candle t: hour `cut` itself may change, and that is not leakage.)
    cut = len(df) // 2
    df_p = df.copy()
    df_p.loc[df_p.index[cut:], "fundingRate"] = pd.to_numeric(df_p["fundingRate"].iloc[cut:]) * 7.0 + 0.01
    z_p = canonical.funding_zscore_causal(df_p)
    leak = float((z_p.iloc[:cut] - z_can.iloc[:cut]).abs().max())
    out["funding_leakage"] = {"max_diff_past_when_perturbing_future": leak, "limit": 3e-14, "ok": leak < 3e-14}

    # 4. 24 h cumulative funding = 3 cycles of 8 h (causal window ending at t)
    cum = z_sto.rolling(24).sum()
    df_p2 = df.copy()
    df_p2.loc[df_p2.index[cut:], "funding_zscore"] = 99.0
    cum_p = pd.to_numeric(df_p2["funding_zscore"]).rolling(24).sum()
    out["funding_cum_24h"] = {
        "window_h": 24, "cycles_8h": 3,
        "max_diff_past_when_perturbing_future": float((cum_p.iloc[:cut] - cum.iloc[:cut]).abs().max()),
    }

    # 5. Intensity: D_t = 1{drop·V > 0}; ι_t = log(drop·V) only with D_t = 1
    ref = pd.read_csv(DATA_BTC / "clean_data_1h.csv")
    ref["date"] = pd.to_datetime(ref["date"])
    D = canonical.drop_occurrence(df)
    ii = canonical.intensity(df)
    vol = pd.to_numeric(df["volume"])
    x_hand = np.maximum(-np.log(oi_defl.where(oi_defl > 0)).diff(), 0) * vol
    hand = np.log(x_hand.where(x_hand > 0))
    x_abs = np.log(oi_defl.where(oi_defl > 0)).diff().abs() * vol
    # in clean_data, "intensity" is the raw one (drop × volume): ι must be its log in the hours with a drop
    j = pd.DataFrame({"date": df["date"], "iota": ii.values}).merge(ref[["date", "intensity"]], on="date", how="inner")
    j = j[j["intensity"] > 0]
    ref5 = json.loads((ROOT / "experiments" / "results" / "intensity_5min.json").read_text())
    out["intensity"] = {
        "formula": "drop = max(-Δlog OI_defl, 0); D = 1{drop·V > 0}; ι = log(drop·V) only with D = 1",
        "hours_with_drop_D1": int((D == 1).sum()), "hours_without_drop_D0": int((D == 0).sum()), "hours_without_D": int(D.isna().sum()),
        "frac_no_drop": float((D == 0).mean()),
        "iota_mean_train": float(ii[df["split"] == "TRAIN"].mean()), "iota_sd_train": float(ii[df["split"] == "TRAIN"].std(ddof=0)),
        "max_diff_canonical_vs_hand_recalc": float((ii - hand).abs().max()),
        "max_diff_canonical_vs_log_of_raw_in_clean_data": float((j["iota"] - np.log(j["intensity"])).abs().max()),
        "extra_drop_hours_in_absolute_value_version": int(((x_abs > 0) & (D == 0)).sum()),
        "anchor_5min_figure": {k: ref5[k] for k in ("train_bars", "iota_mean", "iota_sd")},
    }

    # 6. 5-minute base
    d5 = canonical.load_data_5m()
    out["base_5m"] = grid(pd.to_datetime(d5["date"]), "5min")
    out["nan_5m"] = {c: int(pd.to_numeric(d5[c], errors="coerce").isna().sum())
                     for c in ("close", "volume", "sum_open_interest_value", "fundingRate") if c in d5.columns}

    # 7. Split and the 15 events
    ev = pd.read_csv(DATA_SQUEEZES / "metadata" / "squeeze_events.csv", parse_dates=["event"]).sort_values("event")
    out["split"] = {
        "boundary": canonical.SPLIT_DATE,
        "last_train": str(tr["date"].max()), "first_test": str(te["date"].min()),
        "first_test_event": str(ev.loc[ev["split"] == "TEST", "event"].min()),
        "event_split_matches_date": bool(((ev["event"] >= pd.Timestamp(canonical.SPLIT_DATE)) == (ev["split"] == "TEST")).all()),
    }
    out["events"] = {
        "n": int(len(ev)),
        "by_split": ev["split"].value_counts().to_dict(),
        "by_type": ev["type"].value_counts().to_dict(),
        "list": [f"{r.event:%Y-%m-%d %H:%M} | {r.type} | {r.split} | {r.title}" for r in ev.itertuples()],
    }
    out["alignment"] = ("contemporaneous (t) in the diagnostics; the predictive step uses only up to t-1; the funding z is always causal "
                        "(mean and SD up to t-1; fr_t is known at the open of candle t)")
    return out


if __name__ == "__main__":
    res = main()
    dest = OUTPUTS / "audit"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "data_audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
