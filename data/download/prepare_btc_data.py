# -*- coding: utf-8 -*-
"""Downloads and builds the BTC/USDT datasets used in the thesis.

The script is deliberately functional: each step can be called
separately in audits or notebooks.

Default outputs:
    data/btc/btc_1h_TRAIN.csv
    data/btc/btc_1h_TEST.csv
    data/btc/btc_5m_TRAIN.csv
    data/btc/btc_5m_TEST.csv
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests


sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC  # noqa: E402

DATA_DIR = DATA_BTC


@dataclass(frozen=True)
class DatasetConfig:
    symbol: str = "BTCUSDT"
    interval: str = "1h"
    train_start: str = "2024-01-01"
    train_end: str = "2025-06-30 23:59:59"
    test_start: str = "2025-07-01"
    test_end: str = "2025-12-31 23:59:59"
    fetch_start: str = "2023-12-01"
    funding_window: int = 720

    @property
    def pandas_freq(self) -> str:
        if self.interval == "1h":
            return "1h"
        if self.interval == "5m":
            return "5min"
        raise ValueError(f"Unsupported interval: {self.interval}")

    @property
    def output_prefix(self) -> str:
        return "" if self.interval == "1h" else f"_{self.interval}"


def _timestamp_ms(value: str) -> int:
    return int(pd.Timestamp(value, tz="UTC").timestamp() * 1000)


def download_metrics(
    symbol: str,
    start_date: str,
    end_date: str,
    freq: str,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Downloads the daily Binance metrics and aggregates them to the target frequency."""
    base_url = "https://data.binance.vision/data/futures/um/daily/metrics"
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    session = session or requests.Session()
    frames: list[pd.DataFrame] = []

    for i, day in enumerate(date_range, start=1):
        date_str = day.strftime("%Y-%m-%d")
        file_name = f"{symbol}-metrics-{date_str}.zip"
        url = f"{base_url}/{symbol}/{file_name}"
        print(f"Metrics {i:4d}/{len(date_range)}: {date_str}", end="\r")

        response = session.get(url, timeout=30)
        if response.status_code == 404:
            continue
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as zipped:
            csv_name = zipped.namelist()[0]
            with zipped.open(csv_name) as handle:
                df = pd.read_csv(handle)

        df["create_time"] = pd.to_datetime(df["create_time"])
        df = df.set_index("create_time")
        aggregations = {"sum_open_interest_value": "last"}
        if "long_short_ratio" in df.columns:
            aggregations["long_short_ratio"] = "last"
        frames.append(df.resample(freq).agg(aggregations))

    print()
    if not frames:
        raise RuntimeError("No metrics were downloaded.")

    out = pd.concat(frames).sort_index()
    return out.loc[~out.index.duplicated(keep="last")]


def fetch_klines_complete(
    symbol: str,
    start_time_ms: int,
    end_time_ms: int,
    interval: str = "1h",
) -> pd.DataFrame:
    """Downloads the Binance Futures OHLCV candles, moving forward in time."""
    base_url = "https://fapi.binance.com/fapi/v1/klines"
    rows = []
    current_start = start_time_ms

    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": 1000,
            "startTime": current_start,
            "endTime": end_time_ms,
        }
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        if not data:
            break

        rows.extend(data)
        last_time = data[-1][0]
        if last_time == current_start or last_time >= end_time_ms:
            break
        current_start = last_time + 1
        time.sleep(0.05)

    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "q_vol",
        "trades",
        "tb_base_vol",
        "tb_quote_vol",
        "ignore",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms")
    for col in ["open", "high", "low", "close", "volume", "tb_base_vol"]:
        df[col] = df[col].astype(float)
    df = df.rename(columns={"tb_base_vol": "taker_buy_volume"})
    df = df.drop_duplicates(subset=["date"]).set_index("date").sort_index()
    return df[["open", "high", "low", "close", "volume", "taker_buy_volume"]]


def fetch_funding_history(
    symbol: str,
    start_time_ms: int,
    end_time_ms: int,
    freq: str,
) -> pd.DataFrame:
    """Downloads the funding rate history and places it on the grid of the target frequency."""
    base_url = "https://fapi.binance.com/fapi/v1/fundingRate"
    rows = []
    current_start = start_time_ms

    while True:
        params = {
            "symbol": symbol,
            "limit": 1000,
            "startTime": current_start,
            "endTime": end_time_ms,
        }
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        if not data:
            break

        rows.extend(data)
        last_timestamp = data[-1]["fundingTime"]
        if last_timestamp == current_start or last_timestamp >= end_time_ms:
            break
        current_start = last_timestamp + 1
        time.sleep(0.05)

    df = pd.DataFrame(rows)
    # The API sometimes returns fundingTime a few milliseconds after the full hour (08:00:00.005).
    # Without the rounding, resample().ffill() would only show the new rate in the next candle
    # (see data/download/fix_funding_hour.py).
    df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms").dt.round("min")
    df["fundingRate"] = df["fundingRate"].astype(float)
    return df.set_index("fundingTime").sort_index()[["fundingRate"]].resample(freq).ffill()


def build_full_dataset(config: DatasetConfig = DatasetConfig()) -> pd.DataFrame:
    """Builds the full dataset before the training/test split."""
    start_ms = _timestamp_ms(config.fetch_start)
    end_ms = _timestamp_ms(config.test_end)
    freq = config.pandas_freq

    df_oi = download_metrics(config.symbol, config.fetch_start, config.test_end, freq)
    df_price = fetch_klines_complete(config.symbol, start_ms, end_ms, config.interval)
    df_fund = fetch_funding_history(config.symbol, start_ms, end_ms, freq)

    df_price.index = df_price.index.tz_localize(None)
    df_fund.index = df_fund.index.tz_localize(None)
    df_oi.index = df_oi.index.tz_localize(None)

    df = df_price.join(df_fund.reindex(df_price.index).ffill(), how="left").join(df_oi, how="left")
    df["sum_open_interest_value"] = df["sum_open_interest_value"].ffill(limit=2)
    if "long_short_ratio" in df.columns:
        df["long_short_ratio"] = df["long_short_ratio"].ffill(limit=2)
    df = df.dropna()

    df["log_price"] = np.log(df["close"])
    df["target_return"] = df["log_price"].diff()
    df["funding_prev"] = df["fundingRate"].shift(1)
    df["funding_mean"] = df["funding_prev"].rolling(window=config.funding_window).mean()
    df["funding_std"] = df["funding_prev"].rolling(window=config.funding_window).std()
    # z_t = (fr_t - mu_t) / sigma_t, with mu_t and sigma_t over the 720 h up to t-1
    # (the rate is known at the settlement hour, with no delay).
    df["funding_zscore"] = (df["fundingRate"] - df["funding_mean"]) / df["funding_std"]
    df["delta_oi"] = df["sum_open_interest_value"].pct_change().shift(1)
    df["taker_sell_volume"] = df["volume"] - df["taker_buy_volume"]
    df["flow_imbalance"] = (df["taker_buy_volume"] - df["taker_sell_volume"]) / df["volume"]
    return df


def split_train_test(
    df: pd.DataFrame,
    config: DatasetConfig = DatasetConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Applies the fixed academic training/test split."""
    train = df.loc[config.train_start : config.train_end].copy().dropna()
    test = df.loc[config.test_start : config.test_end].copy().dropna()
    return train, test


def save_datasets(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: DatasetConfig = DatasetConfig(),
    output_dir: Path = DATA_DIR,
) -> dict[str, Path]:
    """Saves the CSVs in the central data folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = config.output_prefix
    paths = {
        "train": output_dir / f"btc{prefix or '_1h'}_TRAIN.csv",
        "test": output_dir / f"btc{prefix or '_1h'}_TEST.csv",
    }
    train.index.name = "date"
    test.index.name = "date"
    train.to_csv(paths["train"])
    test.to_csv(paths["test"])
    return paths


def prepare_datasets(config: DatasetConfig = DatasetConfig(), output_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Full pipeline: downloads, builds, splits and saves."""
    df = build_full_dataset(config)
    train, test = split_train_test(df, config)
    return save_datasets(train, test, config, output_dir)


def prepare_all_frequencies(output_dir: Path = DATA_DIR) -> dict[str, dict[str, Path]]:
    """Generates the 1h and 5m datasets used in the thesis."""
    configs = {
        "1h": DatasetConfig(interval="1h", funding_window=24 * 30),
        "5m": DatasetConfig(interval="5m", funding_window=12 * 24 * 30),
    }
    return {freq: prepare_datasets(config, output_dir) for freq, config in configs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Builds the BTC/USDT datasets of the thesis.")
    parser.add_argument(
        "--freq",
        choices=["1h", "5m", "all"],
        default="all",
        help="Frequency to generate. Default: all.",
    )
    args = parser.parse_args()

    if args.freq == "all":
        all_paths = prepare_all_frequencies()
    else:
        config = DatasetConfig(
            interval=args.freq,
            funding_window=24 * 30 if args.freq == "1h" else 12 * 24 * 30,
        )
        all_paths = {args.freq: prepare_datasets(config)}

    print("Saved datasets:")
    for freq, paths in all_paths.items():
        for split, path in paths.items():
            print(f"  {freq} {split}: {path}")


if __name__ == "__main__":
    main()
