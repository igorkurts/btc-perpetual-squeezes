# -*- coding: utf-8 -*-
"""canonical.py — single source of truth of the pipeline.

Gathers the definitions and checks shared by the scripts (loading data, deflated OI, DROP-ONLY
occurrence and intensity, split, causal funding). Figure and analysis scripts import from here
instead of reimplementing them, so each variable has ONE definition (for example, the OI drop is
max(.,0), never |.|).

INTENSITY: two parts,
  occurrence  D_t    = 1{ drop_t * V_t > 0 }
  intensity   iota_t = log( drop_t * V_t ),  only when D_t = 1 (NaN when D_t = 0)
with drop_t = max(-Delta log deflated_OI_t, 0). The form log(1 + drop*V) is not used:
canonical_intensity() raises an error.

Do not confuse:
  - intensity (D_t, iota_t) -> descriptive, 5-minute regime, risk map.
  - the RICH shock of the PF (triggered deleverage x volume x selling pressure, without
    log1p) -> lives in the PF script (pf_volatility_diagnostics.py).
    These are distinct variables. This module does NOT touch the PF or the VB-Kalman-t.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
from paths import DATA_BTC                       # common/paths.py

DATA = DATA_BTC                                   # data/btc/
DATA_1H = (DATA / "btc_1h_TRAIN.csv", DATA / "btc_1h_TEST.csv")
DATA_5M = (DATA / "btc_5m_TRAIN.csv", DATA / "btc_5m_TEST.csv")

# --------------------------------------------------------------------------- #
# 1.4 Protocol constants (one place only)
# --------------------------------------------------------------------------- #
SPLIT_DATE = "2025-07-01"      # TRAIN/TEST boundary, fixed, academic (no optimization)
FUNDING_WIN = 720              # funding z-score: 30-day rolling window = 720 h
VAR_FLOOR = 0.05              # regime variance floor = 0.05 * Var_TRAIN
SEED = 20260616               # CANONICAL seed (particle filter / reproducibility)
SEED_MCMC = 42                # seed of the NumPyro/JAX samplers (chapter 3) — a DIFFERENT thing

# Columns the clean panel ALWAYS delivers.
KEY_COLUMNS_1H = [
    "deflated_oi", "dlog_oi_defl", "oi_drop", "occurrence", "intensity",
    "volume", "target_return", "funding_zscore",
]


# --------------------------------------------------------------------------- #
# 1.2 Canonical variables — the SINGLE definition
# --------------------------------------------------------------------------- #
def deflated_oi(df: pd.DataFrame) -> pd.Series:
    """sum_open_interest_value / close. Approximates the NUMBER of contracts
    (removes the mechanical price part). Non-positive values become NaN."""
    oi = pd.to_numeric(df["sum_open_interest_value"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    oi = oi.where(oi > 0)
    close = close.where(close > 0)
    return oi / close


def dlog_deflated_oi(df: pd.DataFrame) -> pd.Series:
    """Log change of the deflated OI, Delta log. Assumes df sorted by
    date and contiguous (TRAIN+TEST are contiguous: global diff, 1st bar = NaN)."""
    oi = deflated_oi(df)
    return np.log(oi.where(oi > 0)).diff().replace([np.inf, -np.inf], np.nan)


def oi_drop(df: pd.DataFrame) -> pd.Series:
    """max(-Delta log(deflated_OI), 0). DROP-ONLY (deleverage).

    Not |.|: it is positive only when the OI FALLS; when flat/rising, it is 0.
    """
    return (-dlog_deflated_oi(df)).clip(lower=0)


def _drop_times_volume(df: pd.DataFrame) -> pd.Series:
    """drop_t * V_t (unit: contracts-log x BTC; NaN where OI or volume is missing)."""
    vol = pd.to_numeric(df["volume"], errors="coerce")
    return oi_drop(df) * vol


def drop_occurrence(df: pd.DataFrame) -> pd.Series:
    """D_t = 1{drop_t * V_t > 0}: there was deleveraging with volume in the bar (1) or not (0).
    NaN where drop or volume is missing (1st bar, zeroed OI)."""
    x = _drop_times_volume(df)
    return (x > 0).astype(float).where(x.notna())


def intensity(df: pd.DataFrame) -> pd.Series:
    """iota_t = log(drop_t * V_t), only in bars with D_t = 1; NaN elsewhere.

    Same computation as the scripts of the chapter 4 figures
    (fig_intensity_catalog, fig_risk_map, fig_granularity, fig_seasonality,
    rbpf_shared_hmm3): np.log(x.where(x > 0)) with x = clip(-dlog OI_defl, 0) * volume.
    The RICH shock of the PF is a different variable; it lives in the PF script.
    """
    x = _drop_times_volume(df)
    return np.log(x.where(x > 0))


def canonical_intensity(df: pd.DataFrame) -> pd.Series:  # pragma: no cover
    """Deprecated form log(1 + drop * V). Use drop_occurrence() and intensity()."""
    raise RuntimeError("canonical_intensity (log1p) is no longer used: "
                       "use canonical.drop_occurrence() and canonical.intensity().")


# --------------------------------------------------------------------------- #
# 1.3 Split and causal protocol
# --------------------------------------------------------------------------- #
def split_train_test(df: pd.DataFrame, split: str = SPLIT_DATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits by date at the fixed boundary (loc[:split], loc[split:]). No
    optimization of the cut point. Expects a 'date' column (datetime)."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    cutoff = pd.Timestamp(split)
    train = d[d["date"] < cutoff].reset_index(drop=True)
    test = d[d["date"] >= cutoff].reset_index(drop=True)
    return train, test


def funding_zscore_causal(df: pd.DataFrame, window: int = FUNDING_WIN) -> pd.Series:
    """30-day (720 h) rolling z-score of the funding: z_t = (fr_t - mu_t) / sigma_t.

    mu_t and sigma_t: mean and SD of fundingRate over the 720 h up to t-1 (past only). The numerator
    is the hour's own rate, known at the open of candle t. Reproduces the definition in
    prepare_btc_data.py.

    Note: applied to the already-trimmed panel (without the pre-2024 warm-up of the original
    dataset), the first ~720 points differ from the STORED funding_zscore —
    this is burn-in, not look-ahead. The models use the stored column (with warm-up).
    """
    fr = pd.to_numeric(df["fundingRate"], errors="coerce")
    fp = fr.shift(1)
    return (fr - fp.rolling(window).mean()) / fp.rolling(window).std()


# --------------------------------------------------------------------------- #
# 1.1 Loading
# --------------------------------------------------------------------------- #
def _read_pair(pair: tuple[Path, Path]) -> pd.DataFrame:
    frames = []
    for split, path in zip(["TRAIN", "TEST"], pair):
        d = pd.read_csv(path, parse_dates=["date"])
        d["split"] = split
        frames.append(d)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )


def _validate(df: pd.DataFrame, key: list[str], label: str) -> None:
    missing = [c for c in key if c not in df.columns]
    if missing:
        raise KeyError(f"[canonical.{label}] missing columns: {missing}")
    # close and volume must be complete; oi/intensity may have NaN (invalid bars/1st bar)
    for col in ("close", "volume"):
        n = int(pd.to_numeric(df[col], errors="coerce").isna().sum())
        if n:
            raise ValueError(f"[canonical.{label}] key column '{col}' has {n} NaN — corrupted data?")


def load_data_1h(path: tuple[Path, Path] = DATA_1H) -> pd.DataFrame:
    """Clean hourly panel (TRAIN+TEST), with the canonical variables.

    Guaranteed columns: deflated_oi, dlog_oi_defl, oi_drop, occurrence (D_t),
    intensity (iota_t, NaN when D_t = 0),
    volume, target_return, funding_zscore (+ raw OHLCV, sum_open_interest_value,
    fundingRate, split, date). Raises an error if a key column is missing or if there
    are NaN in close/volume.
    """
    df = _read_pair(path)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df.loc[df["volume"] < 0, "volume"] = np.nan
    df["oi_value"] = pd.to_numeric(df["sum_open_interest_value"], errors="coerce").where(
        lambda s: s > 0
    )

    df["deflated_oi"] = deflated_oi(df)
    df["dlog_oi_defl"] = dlog_deflated_oi(df)
    df["oi_drop"] = oi_drop(df)
    df["occurrence"] = drop_occurrence(df)           # D_t
    df["intensity"] = intensity(df)                  # iota_t = log(drop x volume), only with D_t = 1

    _validate(df, ["sum_open_interest_value", "close", "volume", "target_return",
                   "funding_zscore"] + ["deflated_oi", "oi_drop", "occurrence", "intensity"],
              "load_data_1h")
    return df


def load_data_5m(path: tuple[Path, Path] = DATA_5M) -> pd.DataFrame:
    """5-minute panel (for event alignment and granularity diagnostics).

    Same canonical variables computed on the 5-minute grid.
    """
    df = _read_pair(path)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["deflated_oi"] = deflated_oi(df)
    df["dlog_oi_defl"] = dlog_deflated_oi(df)
    df["oi_drop"] = oi_drop(df)
    df["occurrence"] = drop_occurrence(df)
    df["intensity"] = intensity(df)

    _validate(df, ["sum_open_interest_value", "close", "volume"]
              + ["deflated_oi", "oi_drop", "occurrence", "intensity"], "load_data_5m")
    return df


if __name__ == "__main__":
    d1 = load_data_1h()
    print(f"1h: {len(d1)} rows | hours without a drop (D=0): {100*(d1['occurrence']==0).mean():.1f}%")
    tr, te = split_train_test(d1)
    print(f"split: TRAIN {len(tr)} ({tr['date'].min().date()}..{tr['date'].max().date()})"
          f" | TEST {len(te)} ({te['date'].min().date()}..{te['date'].max().date()})")
    d5 = load_data_5m()
    print(f"5m: {len(d5)} rows")
