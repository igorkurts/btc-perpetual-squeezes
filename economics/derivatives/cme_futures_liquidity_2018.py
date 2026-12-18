from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import sys

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_EXTERNAL, MPL_CACHE, OUTPUTS  # noqa: E402

DATA_DIR = DATA_EXTERNAL / "yahoo"                  # local cache of the Yahoo Finance series, not versioned: downloaded if missing
OUT_DIR = OUTPUTS / "economics"
FIG_DIR = OUTPUTS / "economics" / "figures"            # optional copy (--no-mirror-figures turns it off)

for directory in (DATA_DIR, OUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from figure_style import apply_style, clean_axis  # noqa: E402


START_SPOT = "2017-08-01"
START_CME = "2017-12-17"
END = "2019-03-01"

DATE_CBOE = pd.Timestamp("2017-12-10")
DATE_CME = pd.Timestamp("2017-12-18")
DATE_ATH = pd.Timestamp("2017-12-17")
DATE_CASCADE = pd.Timestamp("2018-11-14")

COLORS = {
    "black": "#2f2f2f",
    "blue": "#1F77B4",
    "red": "#C62828",
    "orange": "#F28E2B",
    "gray": "#6f6f6f",
    "spot": "#8f8f8f",
    "volume": "#5f6b7a",
    "light_gray": "#ECEFF1",
    "grid": "#d9d9d9",
    "spine": "#b8b8b8",
}


def fmt_int(value: float, _pos: int | None = None) -> str:
    if pd.isna(value):
        return ""
    return f"{int(value):,}"


def unix_timestamp(date_text: str) -> int:
    dt = datetime.fromisoformat(date_text).replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def cache_path(symbol: str, start: str, end: str) -> Path:
    clean_symbol = symbol.replace("=", "-").replace("^", "")
    return DATA_DIR / f"yahoo_{clean_symbol}_{start}_{end}.csv"


def download_yahoo_chart(symbol: str, start: str, end: str) -> pd.DataFrame:
    period1 = unix_timestamp(start)
    period2 = unix_timestamp(end)
    url = (
        "https://query2.finance.yahoo.com/v8/finance/chart/"
        f"{quote(symbol)}?period1={period1}&period2={period2}"
        "&interval=1d&events=history&includeAdjustedClose=true"
    )
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0"
            )
        },
    )

    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Failed to download {symbol} from Yahoo Finance: {exc}") from exc

    result = payload.get("chart", {}).get("result")
    if not result:
        error = payload.get("chart", {}).get("error")
        raise RuntimeError(f"Yahoo Finance returned no data for {symbol}: {error}")

    item = result[0]
    timestamps = item.get("timestamp", [])
    quote_data = item.get("indicators", {}).get("quote", [{}])[0]
    adjclose_data = item.get("indicators", {}).get("adjclose", [{}])[0]

    if not timestamps:
        raise RuntimeError(f"Yahoo Finance returned an empty series for {symbol}.")

    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize(),
            "Open": quote_data.get("open"),
            "High": quote_data.get("high"),
            "Low": quote_data.get("low"),
            "Close": quote_data.get("close"),
            "Adj Close": adjclose_data.get("adjclose", quote_data.get("close")),
            "Volume": quote_data.get("volume"),
        }
    )
    df = df.dropna(subset=["Close"]).drop_duplicates(subset=["Date"])
    df = df.sort_values("Date").set_index("Date")
    return df


def load_yahoo_series(symbol: str, start: str, end: str, force_download: bool) -> pd.DataFrame:
    path = cache_path(symbol, start, end)
    if path.exists() and not force_download:
        return pd.read_csv(path, parse_dates=["Date"]).set_index("Date")

    df = download_yahoo_chart(symbol, start, end)
    df.to_csv(path, index_label="Date")
    return df


def plot_liquidity(df_spot: pd.DataFrame, df_cme: pd.DataFrame, mirror_figures: bool) -> list[Path]:
    apply_style()

    fig, (ax_price, ax_volume) = plt.subplots(
        2,
        1,
        figsize=(12.4, 7.8),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
    )
    fig.get_layout_engine().set(h_pad=0.1)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "CME futures and the Bitcoin cycle correction (2017–2019)",
        fontsize=14,
        fontweight="bold",
    )

    # the era without regulated futures: the same light band in both panels
    for ax in (ax_price, ax_volume):
        ax.axvspan(pd.Timestamp(START_SPOT), DATE_CME, color=COLORS["orange"], alpha=0.10, linewidth=0, zorder=0)
    ax_price.plot(df_spot.index, df_spot["Close"], color=COLORS["spot"], linewidth=1.8, zorder=2)
    ax_price.plot(df_cme.index, df_cme["Close"], color=COLORS["black"], linewidth=2.2, zorder=3)
    ax_price.scatter(
        [DATE_ATH],
        [df_spot["Close"].reindex(df_spot.index.union([DATE_ATH])).interpolate().loc[DATE_ATH]],
        s=46,
        color=COLORS["red"],
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
    )
    ax_price.axvline(DATE_CBOE, color=COLORS["red"], linestyle=":", linewidth=1.3)
    ax_price.axvline(DATE_CME, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax_price.set_ylabel("Price (US$)")
    ax_price.yaxis.set_major_formatter(FuncFormatter(fmt_int))

    # what changes when futures arrive: two short headers above the panel, outside the data
    above = ax_price.get_xaxis_transform()
    era_middle = pd.Timestamp(START_SPOT) + (DATE_CME - pd.Timestamp(START_SPOT)) / 2
    ax_price.text(
        era_middle,
        1.015,
        "Asymmetric market:\neasy buying, limited regulated selling",
        transform=above,
        ha="center",
        va="bottom",
        fontsize=9.6,
        color="#7a4d00",
    )
    ax_price.text(
        DATE_CME + pd.Timedelta(days=12),
        1.015,
        "Futures open an institutional\nchannel for shorting",
        transform=above,
        ha="left",
        va="bottom",
        fontsize=9.6,
        color=COLORS["black"],
    )

    ax_volume.bar(df_cme.index, df_cme["Volume"], width=1.0, color=COLORS["volume"], zorder=2)
    ax_volume.axvline(DATE_CME, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax_volume.axvline(DATE_CASCADE, color=COLORS["black"], linestyle="-.", linewidth=1.3, zorder=3)
    ax_volume.set_ylabel("Contracts per day")
    ax_volume.yaxis.set_major_formatter(FuncFormatter(fmt_int))
    for ax in (ax_price, ax_volume):
        clean_axis(ax)

    ax_volume.set_xlabel("Date")
    ax_volume.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_volume.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    for label in ax_volume.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")

    # one legend, below the panels: each line with its date
    handles = [
        Line2D([], [], color=COLORS["spot"], linewidth=1.8, label="Spot price (BTC-USD)"),
        Line2D([], [], color=COLORS["black"], linewidth=2.2, label="CME futures (BTC=F)"),
        Line2D([], [], color=COLORS["red"], marker="o", linewidth=0, markersize=6.5, label="Dec 2017 peak"),
        Patch(facecolor=COLORS["volume"], label="CME contracts traded per day"),
        Line2D([], [], color=COLORS["red"], linestyle=":", linewidth=1.3, label=f"CBOE futures launch ({DATE_CBOE:%d %b %Y})"),
        Line2D([], [], color=COLORS["red"], linestyle="--", linewidth=1.3, label=f"CME futures launch ({DATE_CME:%d %b %Y})"),
        Line2D([], [], color=COLORS["black"], linestyle="-.", linewidth=1.3, label=f"Liquidation cascade ({DATE_CASCADE:%d %b %Y})"),
        Patch(facecolor=COLORS["orange"], alpha=0.18, label="Before regulated futures"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9.2)

    outputs = [
        OUT_DIR / "cme_futures_liquidity_2018.pdf",
        OUT_DIR / "cme_futures_liquidity_2018.png",
    ]
    if mirror_figures:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        outputs.extend(
            [
                FIG_DIR / "cme_futures_liquidity_2018.pdf",
                FIG_DIR / "cme_futures_liquidity_2018.png",
            ]
        )

    for output in outputs:
        fig.savefig(output, bbox_inches="tight", dpi=300)

    plt.close(fig)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Makes the chart of the spot price, CME futures and liquidity of Bitcoin "
            "in the 2017-2019 cycle using Yahoo Finance data."
        )
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Ignores the local cache and downloads the Yahoo Finance series again.",
    )
    parser.add_argument(
        "--no-mirror-figures",
        action="store_true",
        help="Does not save the copy in outputs/economics/figures; saves only in outputs/economics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df_spot = load_yahoo_series("BTC-USD", START_SPOT, END, args.force_download)
    df_cme = load_yahoo_series("BTC=F", START_CME, END, args.force_download)

    if df_spot.empty or df_cme.empty:
        raise RuntimeError("One of the downloaded series came back empty; check the connection or the cache.")

    outputs = plot_liquidity(df_spot, df_cme, mirror_figures=not args.no_mirror_figures)
    print("Chart written successfully:")
    for output in outputs:
        print(f"- {output}")


if __name__ == "__main__":
    main()
