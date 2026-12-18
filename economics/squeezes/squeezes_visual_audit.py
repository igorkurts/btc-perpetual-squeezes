from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Purpose of the script
# -----------------------------------------------------------------------------
# 1) Make figures of real long/short squeeze events.
# 2) Audit the exact point of the Open Interest drop, instead of marking only
#    the time of the news.
# 3) Print simple numerical readings: price, Open Interest, funding and volume.
# 4) Produce auxiliary tables to help decide which window is clearest for teaching.
#
# Important: this step does NOT use an advanced statistical model narrative.
# The idea is only to document the visual mechanism of the squeezes.
# -----------------------------------------------------------------------------


import sys  # noqa: E402

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, MPL_CACHE, ROOT, OUTPUTS  # noqa: E402

OUT = OUTPUTS / "economics" / "squeezes"
FIGS = OUT / "figures"
WINDOW_FIGS = FIGS / "windows"
FOCUS_FIGS = FIGS / "windows_oi_focus"
TABLES = OUT / "tables"
AUDIT = OUT / "audit"

for folder in (OUT, FIGS, WINDOW_FIGS, FOCUS_FIGS, TABLES, AUDIT):
    folder.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


COLORS = {
    "black": "#2f2f2f",
    "blue": "#1F77B4",
    "red": "#C62828",
    "green": "#2E7D32",
    "orange": "#F28E2B",
    "purple": "#8E63B0",
    "gray": "#777777",
    "light_gray": "#ECEFF1",
    "grid": "#d9d9d9",
    "spine": "#b8b8b8",
}

MONTHS = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}

# Audit settings. For more or less sensitivity, change them here.
OI_AUDIT_COL = "open_interest_proxy"  # avoids confusing a mechanical drop of the notional OI with a price drop
HORIZONS_HOURS = (1, 2, 3, 6, 12)
SEARCH_RADIUS_HOURS = 48
PRE_POST_HOURS = 12
FOCUS_PAD_HOURS = 24
TOP_N_CANDIDATES = 8


@dataclass(frozen=True)
class RealSqueezeEvent:
    slug: str
    kind: str  # "long" or "short"
    title: str
    event_time: str
    window_start: str
    window_end: str
    liquidation_claim: str
    source_name: str
    source_url: str
    source_note: str


EVENTS = [
    RealSqueezeEvent(
        slug="2024-03-05_ath_long_flush",
        kind="long",
        title="ATH rejected and long liquidation",
        event_time="2024-03-05 15:00",
        window_start="2024-03-04 00:00",
        window_end="2024-03-07 23:00",
        liquidation_claim="CoinDesk reported more than US$1.1bn liquidated, about US$870M in longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/03/05/bitcoin-tumbles-6-after-hitting-record-high-as-mounting-sell-orders-cap-price-gains",
        source_note="BTC hit a new all-time high near US$69.2k and fell below US$60k the same day.",
    ),
    RealSqueezeEvent(
        slug="2024-03-20_longs_600m_reset",
        kind="long",
        title="Rebound after long liquidation",
        event_time="2024-03-20 10:00",
        window_start="2024-03-19 00:00",
        window_end="2024-03-21 23:00",
        liquidation_claim="CoinDesk reported about US$600M in long liquidations while BTC climbed back above US$63k.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/03/20/bitcoin-climbs-above-63k-crypto-longs-take-on-600m-in-liquidations",
        source_note="Kept in the sample to avoid cherry-picking: the news is about long liquidations, but the chart mixes the earlier drop and the rebound.",
    ),
    RealSqueezeEvent(
        slug="2024-08-05_black_monday_long_flush",
        kind="long",
        title="Crypto Black Monday",
        event_time="2024-08-05 06:00",
        window_start="2024-08-02 00:00",
        window_end="2024-08-08 23:00",
        liquidation_claim="CoinDesk reported more than US$1bn in liquidations; 87% of affected traders were long.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/08/05/crypto-futures-witness-840m-in-liquidations-as-bitcoin-nosedives-ether-records-biggest-fall-since-2021",
        source_note="Crypto Briefing estimated about US$900M in longs wiped out in the drop.",
    ),
    RealSqueezeEvent(
        slug="2024-12-19_under_100k_longs_700m",
        kind="long",
        title="BTC below 100k and longs liquidated",
        event_time="2024-12-19 06:00",
        window_start="2024-12-18 00:00",
        window_end="2024-12-21 23:00",
        liquidation_claim="CoinDesk reported about US$700M in long liquidations with BTC below US$100k.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/12/19/bitcoins-nosedive-to-under-100-k-shaves-700-m-crypto-longs-xrp-drops-5",
        source_note="Deleveraging event of a leveraged rally at the end of 2024.",
    ),
    RealSqueezeEvent(
        slug="2025-04-23_short_liquidations_530m",
        kind="short",
        title="BTC rally and shorts liquidated",
        event_time="2025-04-23 06:00",
        window_start="2025-04-21 00:00",
        window_end="2025-04-25 23:00",
        liquidation_claim="CoinDesk reported almost US$530M in short liquidations after a rally in BTC, ETH and DOGE.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/04/23/bitcoin-ether-dogecoin-surge-spurs-usd500m-in-short-liquidations",
        source_note="Included in the full sample despite being visually less clean than the main cases.",
    ),
    RealSqueezeEvent(
        slug="2025-07-10_bears_460m_short_liquidations",
        kind="short",
        title="Bears lose US$460M",
        event_time="2025-07-10 03:00",
        window_start="2025-07-09 00:00",
        window_end="2025-07-11 23:00",
        liquidation_claim="CoinDesk reported more than US$460M in shorts liquidated as BTC, ETH and SOL rose.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/07/10/bears-lose-400m-to-liquidations-largest-since-may-as-btc-eth-sol-spike-higher",
        source_note="First article of the July squeeze sequence; partly overlapping the 11 Jul event.",
    ),
    RealSqueezeEvent(
        slug="2025-07-11_record_short_wipeout",
        kind="short",
        title="Largest short wipeout of 2025",
        event_time="2025-07-11 04:00",
        window_start="2025-07-10 00:00",
        window_end="2025-07-12 23:00",
        liquidation_claim="CoinDesk reported US$1.13bn liquidated, with US$1.01bn coming from shorts.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/07/11/over-1b-in-shorts-wiped-out-in-biggest-liquidation-since-january-as-btc-doge-xrp-zoom-5",
        source_note="Kept for completeness of the CoinDesk sample, although it was not previously chosen as the main figure.",
    ),
    RealSqueezeEvent(
        slug="2025-07-14_bearish_trader_426m_shorts",
        kind="short",
        title="Bearish trader loses US$92M",
        event_time="2025-07-14 05:00",
        window_start="2025-07-13 00:00",
        window_end="2025-07-15 23:00",
        liquidation_claim="CoinDesk reported more than US$680M liquidated, including US$426M in bearish bets.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/07/14/bearish-bitcoin-trader-loses-92m-as-surge-wipes-out-426m-in-short-liquidations",
        source_note="Continuation of the July squeeze wave, with BTC above US$121k.",
    ),
    RealSqueezeEvent(
        slug="2025-08-25_flash_crash_550m",
        kind="long",
        title="Sunday flash crash",
        event_time="2025-08-25 06:00",
        window_start="2025-08-23 00:00",
        window_end="2025-08-26 23:00",
        liquidation_claim="CoinDesk reported more than US$550M liquidated after a BTC flash crash below US$111k.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/08/25/bitcoin-flash-crash-triggers-usd550m-in-sunday-liquidations-as-ether-rotation-builds",
        source_note="The article explicitly discusses long liquidations and short wipes as reset mechanisms.",
    ),
    RealSqueezeEvent(
        slug="2025-10-10_10_10_long_cascade",
        kind="long",
        title="10/10: historic long cascade",
        event_time="2025-10-10 21:00",
        window_start="2025-10-09 00:00",
        window_end="2025-10-13 23:00",
        liquidation_claim="CoinDesk reported more than US$19bn liquidated in 24 h and a 43% drop in perp OI.",
        source_name="CoinDesk Research",
        source_url="https://www.coindesk.com/research/market-spotlight-the-19-billion-liquidation-that-shook-crypto",
        source_note=(
            "CoinGecko also highlights the extreme concentration: about US$6.93bn "
            "in 40 minutes."
        ),
    ),
    RealSqueezeEvent(
        slug="2025-10-26_trump_xi_short_squeeze",
        kind="short",
        title="Rebound with shorts liquidated",
        event_time="2025-10-26 09:00",
        window_start="2025-10-24 00:00",
        window_end="2025-10-27 23:00",
        liquidation_claim="CoinDesk reported US$393.74M liquidated, including US$319.18M in shorts.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/10/26/bitcoin-rebounds-as-usd319m-in-shorts-are-liquidated-while-traders-eye-u-s-china-talks",
        source_note="The breakout above US$112k came with volume about 318% above the session average.",
    ),
    RealSqueezeEvent(
        slug="2025-11-04_longs_1b_crushed",
        kind="long",
        title="Longs crushed in November drop",
        event_time="2025-11-04 03:00",
        window_start="2025-11-03 00:00",
        window_end="2025-11-05 23:00",
        liquidation_claim="CoinDesk reported US$1.27bn in liquidations, with US$1.14bn from longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/11/04/bitcoin-ether-solana-traders-liquidated-for-over-usd1b-as-prices-dump-5-10",
        source_note="Included as a large event after 10/10 to test whether the mechanism appears outside the extreme case.",
    ),
    RealSqueezeEvent(
        slug="2025-12-11_longs_376m_post_fed",
        kind="long",
        title="Post-Fed drop and longs liquidated",
        event_time="2025-12-11 07:00",
        window_start="2025-12-10 00:00",
        window_end="2025-12-12 23:00",
        liquidation_claim="CoinDesk reported US$514M liquidated, with US$376M in longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/12/11/ether-dogecoin-solana-slide-as-bitcoin-fails-to-sustain-early-week-breakout",
        source_note="The same coverage describes an earlier rally that produced a smaller short squeeze, but the main event is the deleveraging of longs.",
    ),
    RealSqueezeEvent(
        slug="2025-12-16_ai_stock_slide_longs_584m",
        kind="long",
        title="Drop with concentrated longs",
        event_time="2025-12-16 03:00",
        window_start="2025-12-15 00:00",
        window_end="2025-12-17 23:00",
        liquidation_claim="CoinDesk reported more than US$584M liquidated, mostly longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/12/16/bitcoin-ai-stock-slide-sees-over-usd500-million-in-bullish-bets-wiped-out",
        source_note="Year-end fragility event, with long positioning being forced out.",
    ),
    RealSqueezeEvent(
        slug="2025-12-17_shorts_scramble_exit",
        kind="short",
        title="Shorts rush for the exit",
        event_time="2025-12-17 15:00",
        window_start="2025-12-17 00:00",
        window_end="2025-12-18 23:00",
        liquidation_claim="CoinDesk reported an intraday BTC rally driven by spot buying and short liquidations.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/12/17/bitcoin-shorts-scramble-for-the-exits-as-btc-climbs",
        source_note="Included for completeness, although the article is short and gives less numerical detail than the other cases.",
    ),
]


# -----------------------------------------------------------------------------
# Formatting
# -----------------------------------------------------------------------------


def configure_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.7,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "mathtext.fontset": "dejavuserif",
            "figure.dpi": 160,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.62,
            "grid.alpha": 0.68,
        }
    )


def clean_axis(ax: plt.Axes, xgrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["spine"])
    ax.spines["bottom"].set_color(COLORS["spine"])
    ax.grid(True, axis="y", color=COLORS["grid"], linewidth=0.62, alpha=0.68)
    if xgrid:
        ax.grid(True, axis="x", color=COLORS["grid"], linewidth=0.50, alpha=0.45)
    else:
        ax.grid(False, axis="x")


def usd_k(x: float, _pos: int | None = None) -> str:
    return f"{x / 1000:.0f}k"


def usd_bn(x: float, _pos: int | None = None) -> str:
    return f"{x / 1_000_000_000:.1f} bn"


def oi_proxy_fmt(x: float, _pos: int | None = None) -> str:
    return f"{x / 1000:.0f}k"


def funding_fmt(x: float, _pos: int | None = None) -> str:
    return f"{x * 100:.3f}%"


def fmt_pct(x: float | int | np.floating | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x):.2%}"


def fmt_signed_pct(x: float | int | np.floating | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x):+.2%}"


def fmt_funding_delta(x: float | int | np.floating | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x) * 100:+.4f} pp"


def fmt_dt(x: pd.Timestamp | str | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")


def day_month_hour(x: float, _pos: int | None = None) -> str:
    dt = mdates.num2date(x)
    return f"{dt.day:02d} {MONTHS[dt.month]}\n{dt.hour:02d}:00"


def save(fig: plt.Figure, path_without_ext: Path) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(path_without_ext.with_suffix(f".{ext}"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------


def require_columns(df: pd.DataFrame, cols: Iterable[str], context: str = "") -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {context}: {missing}")


def load_hourly_data() -> pd.DataFrame:
    paths = [
        DATA_BTC / "btc_1h_TRAIN.csv",
        DATA_BTC / "btc_1h_TEST.csv",
    ]

    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run data/download/download_btc_monthly.py "
                "to build the datasets in data/btc/."
            )
        frame = pd.read_csv(path, parse_dates=["date"])
        frame["source_file"] = path.name
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True).sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last").set_index("date")

    required = ["open", "high", "low", "close", "volume", "fundingRate", "sum_open_interest_value"]
    require_columns(df, required, context="in the hourly dataset")

    df["open_interest_proxy"] = df["sum_open_interest_value"] / df["close"]
    df["ret_1h"] = df["close"].pct_change()
    df["oi_value_ret_1h"] = df["sum_open_interest_value"].pct_change()
    df["oi_proxy_ret_1h"] = df["open_interest_proxy"].pct_change()
    df["funding_delta_1h"] = df["fundingRate"].diff()
    df["volume_ratio_24h"] = df["volume"] / df["volume"].rolling(24, min_periods=6).mean()

    return df


def print_data_audit(df: pd.DataFrame) -> None:
    print("\n" + "#" * 100)
    print("GENERAL DATA AUDIT")
    print("#" * 100)
    print(f"ROOT detected: {ROOT}")
    print(f"Script output: {OUT}")
    print(f"Full period: {fmt_dt(df.index.min())} -> {fmt_dt(df.index.max())}")
    print(f"Number of rows: {len(df):,}")
    print("Files used:")
    print(df["source_file"].value_counts().to_string())

    median_step = df.index.to_series().diff().median()
    max_gap = df.index.to_series().diff().max()
    print(f"Observed median frequency: {median_step}")
    print(f"Largest time gap observed: {max_gap}")
    if median_step != pd.Timedelta(hours=1):
        print("[WARNING] The median frequency does not seem to be exactly hourly.")
    if max_gap > pd.Timedelta(hours=3):
        print("[WARNING] There are large time gaps; check whether this affects the event windows.")

    missing = df[["open", "high", "low", "close", "volume", "fundingRate", "sum_open_interest_value"]].isna().sum()
    print("Missing values in the main columns:")
    print(missing.to_string())


def event_window(df: pd.DataFrame, event: RealSqueezeEvent) -> pd.DataFrame:
    start = pd.Timestamp(event.window_start)
    end = pd.Timestamp(event.window_end)
    out = df.loc[(df.index >= start) & (df.index <= end)].copy()
    if out.empty:
        raise ValueError(f"Empty window for {event.slug}: {start} to {end}")
    return out


def nearest_timestamp(index: pd.DatetimeIndex, ts: pd.Timestamp) -> pd.Timestamp:
    pos = index.get_indexer([ts], method="nearest")[0]
    return index[pos]


# -----------------------------------------------------------------------------
# Squeeze audit
# -----------------------------------------------------------------------------


def build_interval_candidates(
    view: pd.DataFrame,
    event: RealSqueezeEvent,
    *,
    oi_col: str = OI_AUDIT_COL,
    horizons: tuple[int, ...] = HORIZONS_HOURS,
    search_radius_hours: int = SEARCH_RADIUS_HOURS,
) -> pd.DataFrame:
    """Creates OI drop candidates at several horizons."""
    require_columns(view, ["close", "volume", "fundingRate", "sum_open_interest_value", "open_interest_proxy"], context=event.slug)

    event_time = pd.Timestamp(event.event_time)
    search_start = max(view.index.min(), event_time - pd.Timedelta(hours=search_radius_hours))
    search_end = min(view.index.max(), event_time + pd.Timedelta(hours=search_radius_hours))
    search_view = view.loc[(view.index >= search_start) & (view.index <= search_end)].copy()

    rows: list[dict[str, object]] = []
    if search_view.empty:
        return pd.DataFrame(rows)

    full_volume_mean = float(view["volume"].mean())
    idx = search_view.index

    for h in horizons:
        if len(search_view) <= h:
            continue
        for i in range(0, len(search_view) - h):
            start_t = idx[i]
            end_t = idx[i + h]
            start = search_view.iloc[i]
            end = search_view.iloc[i + h]
            interval = search_view.iloc[i : i + h + 1]

            oi_ret = float(end[oi_col] / start[oi_col] - 1)
            oi_value_ret = float(end["sum_open_interest_value"] / start["sum_open_interest_value"] - 1)
            oi_proxy_ret = float(end["open_interest_proxy"] / start["open_interest_proxy"] - 1)
            price_ret = float(end["close"] / start["close"] - 1)
            funding_delta = float(end["fundingRate"] - start["fundingRate"])
            vol_max_ratio = float(interval["volume"].max() / full_volume_mean) if full_volume_mean > 0 else np.nan
            mid_t = start_t + (end_t - start_t) / 2
            hours_from_news = abs((mid_t - event_time) / pd.Timedelta(hours=1))

            direction_ok = price_ret < 0 if event.kind == "long" else price_ret > 0
            oi_drop_ok = oi_ret < 0

            # Score used only to rank candidates. It is not statistical; it only helps to
            # find the window that is visually clearest for teaching.
            direction_component = abs(price_ret) if direction_ok else -abs(price_ret) * 0.25
            oi_component = -oi_ret if oi_drop_ok else -abs(oi_ret) * 0.25
            distance_penalty = 0.002 * float(hours_from_news)
            score = oi_component + 0.65 * direction_component + 0.015 * np.log1p(max(vol_max_ratio, 0)) - distance_penalty

            rows.append(
                {
                    "slug": event.slug,
                    "kind": event.kind,
                    "horizon_h": h,
                    "start": start_t,
                    "end": end_t,
                    "mid": mid_t,
                    "hours_from_news_mid": float(hours_from_news),
                    "oi_col_audited": oi_col,
                    "oi_audit_ret": oi_ret,
                    "oi_value_ret": oi_value_ret,
                    "oi_proxy_ret": oi_proxy_ret,
                    "price_ret": price_ret,
                    "funding_start": float(start["fundingRate"]),
                    "funding_end": float(end["fundingRate"]),
                    "funding_delta": funding_delta,
                    "volume_max_ratio_window": vol_max_ratio,
                    "direction_ok": bool(direction_ok),
                    "oi_drop_ok": bool(oi_drop_ok),
                    "score": float(score),
                }
            )

    return pd.DataFrame(rows)


def select_oi_drop_candidate(candidates: pd.DataFrame) -> tuple[pd.Series, str]:
    if candidates.empty:
        raise ValueError("There are no Open Interest drop candidates in this window.")

    # Preference 1: OI drop + price move in the expected direction.
    valid = candidates[(candidates["oi_drop_ok"]) & (candidates["direction_ok"])].copy()
    reason = "OI drop with price move in the expected direction"

    # Preference 2: OI drop, even if the price does not help. This is useful to
    # detect the case in which the OI drops after the squeeze or in a badly chosen window.
    if valid.empty:
        valid = candidates[candidates["oi_drop_ok"]].copy()
        reason = "OI drop, but without clear alignment with the price"

    # Preference 3: no OI drop. In this case the figure is probably not good
    # for showing a squeeze through Open Interest.
    if valid.empty:
        valid = candidates.copy()
        reason = "no clean OI drop; selected by visual score"

    selected = valid.sort_values(["score", "oi_audit_ret"], ascending=[False, True]).iloc[0]
    return selected, reason


def select_price_impulse(view: pd.DataFrame, event: RealSqueezeEvent, horizons: tuple[int, ...] = HORIZONS_HOURS) -> pd.Series:
    rows: list[dict[str, object]] = []
    idx = view.index
    for h in horizons:
        if len(view) <= h:
            continue
        for i in range(0, len(view) - h):
            start_t = idx[i]
            end_t = idx[i + h]
            start = view.iloc[i]
            end = view.iloc[i + h]
            interval = view.iloc[i : i + h + 1]
            price_ret = float(end["close"] / start["close"] - 1)
            rows.append(
                {
                    "horizon_h": h,
                    "start": start_t,
                    "end": end_t,
                    "price_ret": price_ret,
                    "volume_max_ratio_window": float(interval["volume"].max() / view["volume"].mean()),
                }
            )
    impulses = pd.DataFrame(rows)
    if impulses.empty:
        raise ValueError(f"Could not compute the price impulse for {event.slug}")
    if event.kind == "long":
        return impulses.sort_values("price_ret", ascending=True).iloc[0]
    return impulses.sort_values("price_ret", ascending=False).iloc[0]


def interval_relation(a_start: pd.Timestamp, a_end: pd.Timestamp, b_start: pd.Timestamp, b_end: pd.Timestamp) -> str:
    if a_end < b_start:
        return "OI BEFORE the price impulse"
    if a_start > b_end:
        return "OI AFTER the price impulse"
    return "OI OVERLAPPING the price impulse"


def summarize_period(view: pd.DataFrame, label: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, object]:
    sub = view.loc[(view.index >= start) & (view.index <= end)].copy()
    if sub.empty:
        return {
            "period": label,
            "start": start,
            "end": end,
            "n": 0,
            "price_ret": np.nan,
            "oi_value_ret": np.nan,
            "oi_proxy_ret": np.nan,
            "funding_start": np.nan,
            "funding_end": np.nan,
            "funding_delta": np.nan,
            "volume_max_vs_window_mean": np.nan,
        }
    return {
        "period": label,
        "start": sub.index.min(),
        "end": sub.index.max(),
        "n": len(sub),
        "price_ret": float(sub["close"].iloc[-1] / sub["close"].iloc[0] - 1),
        "oi_value_ret": float(sub["sum_open_interest_value"].iloc[-1] / sub["sum_open_interest_value"].iloc[0] - 1),
        "oi_proxy_ret": float(sub["open_interest_proxy"].iloc[-1] / sub["open_interest_proxy"].iloc[0] - 1),
        "funding_start": float(sub["fundingRate"].iloc[0]),
        "funding_end": float(sub["fundingRate"].iloc[-1]),
        "funding_delta": float(sub["fundingRate"].iloc[-1] - sub["fundingRate"].iloc[0]),
        "volume_max_vs_window_mean": float(sub["volume"].max() / view["volume"].mean()),
    }


def period_table(view: pd.DataFrame, oi_start: pd.Timestamp, oi_end: pd.Timestamp) -> pd.DataFrame:
    rows = [
        summarize_period(view, f"pre {PRE_POST_HOURS}h", oi_start - pd.Timedelta(hours=PRE_POST_HOURS), oi_start - pd.Timedelta(hours=1)),
        summarize_period(view, "during OI drop", oi_start, oi_end),
        summarize_period(view, f"post {PRE_POST_HOURS}h", oi_end + pd.Timedelta(hours=1), oi_end + pd.Timedelta(hours=PRE_POST_HOURS)),
    ]
    return pd.DataFrame(rows)


def micro_timeline(view: pd.DataFrame, oi_start: pd.Timestamp, oi_end: pd.Timestamp, pad_hours: int = 6) -> pd.DataFrame:
    start = oi_start - pd.Timedelta(hours=pad_hours)
    end = oi_end + pd.Timedelta(hours=pad_hours)
    cols = [
        "close",
        "ret_1h",
        "sum_open_interest_value",
        "oi_value_ret_1h",
        "open_interest_proxy",
        "oi_proxy_ret_1h",
        "fundingRate",
        "funding_delta_1h",
        "volume",
        "volume_ratio_24h",
    ]
    out = view.loc[(view.index >= start) & (view.index <= end), cols].copy()
    out["phase"] = np.where(out.index < oi_start, "pre", np.where(out.index <= oi_end, "oi_drop", "post"))
    return out


def format_candidates_for_print(candidates: pd.DataFrame, n: int = TOP_N_CANDIDATES) -> pd.DataFrame:
    cols = [
        "start",
        "end",
        "horizon_h",
        "oi_audit_ret",
        "oi_value_ret",
        "oi_proxy_ret",
        "price_ret",
        "funding_delta",
        "volume_max_ratio_window",
        "direction_ok",
        "score",
    ]
    table = candidates.sort_values("score", ascending=False).head(n)[cols].copy()
    table["start"] = table["start"].map(fmt_dt)
    table["end"] = table["end"].map(fmt_dt)
    for col in ["oi_audit_ret", "oi_value_ret", "oi_proxy_ret", "price_ret"]:
        table[col] = table[col].map(fmt_signed_pct)
    table["funding_delta"] = table["funding_delta"].map(fmt_funding_delta)
    table["volume_max_ratio_window"] = table["volume_max_ratio_window"].map(lambda x: f"{x:.2f}x")
    table["score"] = table["score"].map(lambda x: f"{x:.4f}")
    return table


def format_period_table_for_print(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out["start"] = out["start"].map(fmt_dt)
    out["end"] = out["end"].map(fmt_dt)
    for col in ["price_ret", "oi_value_ret", "oi_proxy_ret"]:
        out[col] = out[col].map(fmt_signed_pct)
    out["funding_start"] = out["funding_start"].map(funding_fmt)
    out["funding_end"] = out["funding_end"].map(funding_fmt)
    out["funding_delta"] = out["funding_delta"].map(fmt_funding_delta)
    out["volume_max_vs_window_mean"] = out["volume_max_vs_window_mean"].map(lambda x: "NA" if pd.isna(x) else f"{x:.2f}x")
    return out


def format_timeline_for_print(timeline: pd.DataFrame) -> pd.DataFrame:
    out = timeline.copy().reset_index(names="date")
    out["date"] = out["date"].map(fmt_dt)
    out["close"] = out["close"].map(lambda x: f"{x:,.0f}")
    out["sum_open_interest_value"] = out["sum_open_interest_value"].map(lambda x: f"{x / 1_000_000_000:.2f} bn")
    out["open_interest_proxy"] = out["open_interest_proxy"].map(lambda x: f"{x / 1000:.1f}k")
    for col in ["ret_1h", "oi_value_ret_1h", "oi_proxy_ret_1h"]:
        out[col] = out[col].map(fmt_signed_pct)
    out["fundingRate"] = out["fundingRate"].map(funding_fmt)
    out["funding_delta_1h"] = out["funding_delta_1h"].map(fmt_funding_delta)
    out["volume"] = out["volume"].map(lambda x: f"{x:,.0f}")
    out["volume_ratio_24h"] = out["volume_ratio_24h"].map(lambda x: "NA" if pd.isna(x) else f"{x:.2f}x")
    return out


def audit_event(df: pd.DataFrame, event: RealSqueezeEvent) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    view = event_window(df, event)
    event_time = pd.Timestamp(event.event_time)
    nearest_news = nearest_timestamp(view.index, event_time)

    candidates = build_interval_candidates(view, event)
    selected, selection_reason = select_oi_drop_candidate(candidates)
    price_impulse = select_price_impulse(view, event)

    oi_start = pd.Timestamp(selected["start"])
    oi_end = pd.Timestamp(selected["end"])
    price_start = pd.Timestamp(price_impulse["start"])
    price_end = pd.Timestamp(price_impulse["end"])
    relation = interval_relation(oi_start, oi_end, price_start, price_end)

    ptable = period_table(view, oi_start, oi_end)
    timeline = micro_timeline(view, oi_start, oi_end)

    stats = {
        "slug": event.slug,
        "type": event.kind,
        "title": event.title,
        "event_utc_news": event.event_time,
        "event_utc_nearest_in_dataset": nearest_news,
        "window_start": event.window_start,
        "window_end": event.window_end,
        "n_rows_window": len(view),
        "source_files_in_window": ", ".join(sorted(view["source_file"].unique())),
        "oi_col_audited": OI_AUDIT_COL,
        "oi_drop_start": oi_start,
        "oi_drop_end": oi_end,
        "oi_drop_horizon_h": int(selected["horizon_h"]),
        "oi_drop_var_col_audited": float(selected["oi_audit_ret"]),
        "oi_drop_var_value": float(selected["oi_value_ret"]),
        "oi_drop_var_proxy": float(selected["oi_proxy_ret"]),
        "oi_drop_price_ret": float(selected["price_ret"]),
        "oi_drop_funding_start": float(selected["funding_start"]),
        "oi_drop_funding_end": float(selected["funding_end"]),
        "oi_drop_funding_delta": float(selected["funding_delta"]),
        "oi_drop_volume_max_ratio": float(selected["volume_max_ratio_window"]),
        "oi_drop_direction_ok": bool(selected["direction_ok"]),
        "selection_reason": selection_reason,
        "price_impulse_start": price_start,
        "price_impulse_end": price_end,
        "price_impulse_horizon_h": int(price_impulse["horizon_h"]),
        "price_impulse_ret": float(price_impulse["price_ret"]),
        "price_impulse_volume_max_ratio": float(price_impulse["volume_max_ratio_window"]),
        "oi_vs_price_relation": relation,
        "window_price_start": float(view["close"].iloc[0]),
        "window_price_end": float(view["close"].iloc[-1]),
        "window_return": float(view["close"].iloc[-1] / view["close"].iloc[0] - 1),
        "window_price_min": float(view["close"].min()),
        "window_price_max": float(view["close"].max()),
        "volume_max_vs_window_mean": float(view["volume"].max() / view["volume"].mean()),
        "window_funding_min": float(view["fundingRate"].min()),
        "window_funding_max": float(view["fundingRate"].max()),
        "news": event.liquidation_claim,
        "source": event.source_name,
        "url": event.source_url,
        "source_note": event.source_note,
    }
    relation_bonus = 0.04 if relation == "OI OVERLAPPING the price impulse" else 0.0
    direction_bonus = 0.03 if stats["oi_drop_direction_ok"] else -0.03
    stats["didactic_score"] = float(
        abs(stats["oi_drop_var_proxy"])
        + 0.65 * abs(stats["oi_drop_price_ret"])
        + 0.018 * np.log1p(max(stats["oi_drop_volume_max_ratio"], 0))
        + relation_bonus
        + direction_bonus
    )

    print_event_audit(event, stats, candidates, ptable, timeline)
    return stats, candidates, ptable, timeline


def print_event_audit(
    event: RealSqueezeEvent,
    stats: dict[str, object],
    candidates: pd.DataFrame,
    ptable: pd.DataFrame,
    timeline: pd.DataFrame,
) -> None:
    print("\n" + "=" * 100)
    print(f"EVENT: {event.slug}")
    print(f"Title: {event.title}")
    print(f"Reported type: {event.kind}")
    print("=" * 100)

    print("1) Window coverage")
    print(f"   Requested window: {event.window_start} -> {event.window_end} UTC")
    print(f"   Rows in the window: {stats['n_rows_window']}")
    print(f"   Files in the window: {stats['source_files_in_window']}")
    print(f"   Time of the news/event: {stats['event_utc_news']}")
    print(f"   Nearest row in the dataset: {fmt_dt(stats['event_utc_nearest_in_dataset'])}")
    print(f"   Source used to choose the window: {event.source_name} | {event.liquidation_claim}")

    print("\n2) Automatic interval of the Open Interest drop")
    print(f"   Audited column: {stats['oi_col_audited']}")
    print(f"   Selection criterion: {stats['selection_reason']}")
    print(f"   Start -> end: {fmt_dt(stats['oi_drop_start'])} -> {fmt_dt(stats['oi_drop_end'])}")
    print(f"   Horizon: {stats['oi_drop_horizon_h']}h")
    print(f"   Change in audited OI: {fmt_signed_pct(stats['oi_drop_var_col_audited'])}")
    print(f"   Change in notional OI: {fmt_signed_pct(stats['oi_drop_var_value'])}")
    print(f"   Change in proxy OI: {fmt_signed_pct(stats['oi_drop_var_proxy'])}")
    print(f"   Price return over the same interval: {fmt_signed_pct(stats['oi_drop_price_ret'])}")
    print(f"   Funding start -> end: {funding_fmt(stats['oi_drop_funding_start'])} -> {funding_fmt(stats['oi_drop_funding_end'])}")
    print(f"   Change in funding: {fmt_funding_delta(stats['oi_drop_funding_delta'])}")
    print(f"   Max volume/window mean in this interval: {stats['oi_drop_volume_max_ratio']:.2f}x")
    print(f"   Price direction consistent with the squeeze type? {stats['oi_drop_direction_ok']}")

    print("\n3) Main price impulse in the window")
    print(f"   Start -> end: {fmt_dt(stats['price_impulse_start'])} -> {fmt_dt(stats['price_impulse_end'])}")
    print(f"   Horizon: {stats['price_impulse_horizon_h']}h")
    print(f"   Impulse return: {fmt_signed_pct(stats['price_impulse_ret'])}")
    print(f"   Max volume/window mean in the impulse: {stats['price_impulse_volume_max_ratio']:.2f}x")
    print(f"   OI vs price timing: {stats['oi_vs_price_relation']}")
    if stats["oi_vs_price_relation"] == "OI AFTER the price impulse":
        print("   [TEACHING WARNING] The OI drop came after the price move.")
        print("   For a squeeze figure, consider centering the image on the automatic interval of the OI drop,")
        print("   or treating this event as a less clean example.")
    elif stats["oi_vs_price_relation"] == "OI BEFORE the price impulse":
        print("   [TEACHING OK] The OI drops before the main price impulse; good for explaining fragility/buildup.")
    else:
        print("   [TEACHING OK] The OI drop overlaps the price impulse; good for explaining liquidation/capitulation.")

    print("\n4) Before / during / after the OI drop")
    print(format_period_table_for_print(ptable).to_string(index=False))

    print("\n5) Micro-timeline around the OI drop")
    print(format_timeline_for_print(timeline).to_string(index=False))

    print("\n6) Top OI drop candidates")
    print(format_candidates_for_print(candidates).to_string(index=False))


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------


def candle_width_days(df: pd.DataFrame) -> float:
    if len(df.index) < 2:
        return 0.025
    delta_days = df.index.to_series().diff().median() / pd.Timedelta(days=1)
    if pd.isna(delta_days) or delta_days <= 0:
        return 0.025
    return float(delta_days) * 0.70


def plot_candles(
    ax: plt.Axes,
    x_values,
    open_values,
    high_values,
    low_values,
    close_values,
    *,
    width: float,
    up_color: str = COLORS["green"],
    down_color: str = COLORS["red"],
    alpha: float = 0.88,
    linewidth: float = 0.8,
    zorder: int = 3,
) -> None:
    if len(x_values) == 0:
        return
    x = mdates.date2num(pd.to_datetime(x_values).to_pydatetime())
    for xi, open_, high, low, close in zip(x, open_values, high_values, low_values, close_values):
        color = up_color if close >= open_ else down_color
        ax.vlines(xi, low, high, color=color, linewidth=linewidth, alpha=alpha, zorder=zorder)
        lower = min(open_, close)
        body = max(abs(close - open_), 1e-3)
        ax.add_patch(
            Rectangle(
                (xi - width / 2, lower),
                width,
                body,
                facecolor=color,
                edgecolor=color,
                linewidth=linewidth,
                alpha=alpha,
                zorder=zorder,
            )
        )


def add_volume_overlay(ax_price: plt.Axes, df: pd.DataFrame, candle_width: float) -> None:
    ax_vol = ax_price.twinx()
    colors = np.where(df["close"] >= df["open"], COLORS["green"], COLORS["red"])
    ax_vol.bar(df.index, df["volume"], color=colors, width=candle_width, alpha=0.22, zorder=0)
    ax_vol.set_ylim(0, df["volume"].max() * 4.0)
    ax_vol.set_yticks([])
    for spine in ax_vol.spines.values():
        spine.set_visible(False)
    ax_vol.grid(False)
    ax_vol.set_zorder(0)
    ax_price.set_zorder(2)
    ax_price.patch.set_alpha(0)


def set_event_axis(ax: plt.Axes, df: pd.DataFrame) -> None:
    ticks = pd.date_range(df.index.min().ceil("D"), df.index.max().floor("D"), freq="1D")
    if len(ticks) < 3:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    else:
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(day_month_hour))


def add_event_marks(ax: plt.Axes, event: RealSqueezeEvent, stats: dict[str, object]) -> None:
    news_time = pd.Timestamp(event.event_time)
    oi_start = pd.Timestamp(stats["oi_drop_start"])
    oi_end = pd.Timestamp(stats["oi_drop_end"])

    ax.axvline(news_time, color=COLORS["black"], linestyle=":", linewidth=1.15, zorder=4, label="_nolegend_")
    ax.axvspan(oi_start, oi_end, color=COLORS["orange"], alpha=0.18, zorder=1, label="OI drop interval")
    ax.axvline(oi_start, color=COLORS["orange"], linestyle="--", linewidth=0.95, zorder=4)
    ax.axvline(oi_end, color=COLORS["orange"], linestyle="--", linewidth=0.95, zorder=4)


def plot_event(df: pd.DataFrame, event: RealSqueezeEvent, stats: dict[str, object], out_path: Path, *, focus: bool = False) -> None:
    view = event_window(df, event)
    if focus:
        oi_start = pd.Timestamp(stats["oi_drop_start"])
        oi_end = pd.Timestamp(stats["oi_drop_end"])
        start = max(view.index.min(), oi_start - pd.Timedelta(hours=FOCUS_PAD_HOURS))
        end = min(view.index.max(), oi_end + pd.Timedelta(hours=FOCUS_PAD_HOURS))
        view = view.loc[(view.index >= start) & (view.index <= end)].copy()

    width = candle_width_days(view)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11.6, 7.5 if not focus else 7.0),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.25, 1.05, 0.90]},
    )

    ax_price, ax_oi_value, ax_funding = axes
    kind_label = "Long squeeze" if event.kind == "long" else "Short squeeze"
    focus_label = ""

    add_volume_overlay(ax_price, view, width)
    plot_candles(
        ax_price,
        view.index,
        view["open"].values,
        view["high"].values,
        view["low"].values,
        view["close"].values,
        width=width,
        alpha=0.90,
        linewidth=0.70,
    )
    add_event_marks(ax_price, event, stats)
    ax_price.set_title(f"{kind_label}: {event.title}{focus_label}")
    ax_price.set_ylabel("Price (US$)")
    ax_price.yaxis.set_major_formatter(FuncFormatter(usd_k))
    clean_axis(ax_price)

    ax_oi_value.fill_between(view.index, view["sum_open_interest_value"], color=COLORS["blue"], alpha=0.14)
    ax_oi_value.plot(view.index, view["sum_open_interest_value"], color=COLORS["blue"], linewidth=1.9)
    add_event_marks(ax_oi_value, event, stats)
    ax_oi_value.set_ylabel("Notional OI")
    ax_oi_value.yaxis.set_major_formatter(FuncFormatter(usd_bn))
    clean_axis(ax_oi_value)

    funding_colors = np.where(view["fundingRate"] >= 0, COLORS["green"], COLORS["red"])
    ax_funding.bar(view.index, view["fundingRate"], color=funding_colors, width=width, alpha=0.86)
    ax_funding.axhline(0, color=COLORS["black"], linewidth=0.85)
    add_event_marks(ax_funding, event, stats)
    ax_funding.set_ylabel("Funding")
    ax_funding.set_xlabel("Time (UTC)")
    ax_funding.yaxis.set_major_formatter(FuncFormatter(funding_fmt))
    set_event_axis(ax_funding, view)
    clean_axis(ax_funding)

    # Single, discreet legend at the top.
    handles, labels = ax_price.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=False)

    save(fig, out_path)


# -----------------------------------------------------------------------------
# Reports
# -----------------------------------------------------------------------------


def make_markdown_report(stats: pd.DataFrame) -> None:
    lines = [
        "# Visual audit of real squeeze events",
        "",
        "This report is only descriptive. It is used to choose windows that work well for teaching, before the economic narrative.",
        "",
        "## Inclusion criterion of the CoinDesk sample",
        "",
        "- Main source: CoinDesk or CoinDesk Research.",
        "- Period: event within the interval covered by our hourly data, from 01 Jan 2024 to 31 Dec 2025.",
        "- Content: the article mentions liquidations, short squeeze, long liquidations, long flush or forced selling in derivatives.",
        "- Near duplicates were kept when CoinDesk published separate articles on the same squeeze wave, to avoid convenient selection.",
        "",
        "## How to read the figures",
        "",
        "- Dotted black line: time mark used to align the news window, without a label in the chart.",
        "- Orange band: automatic interval of the Open Interest drop selected by the script.",
        "- Notional OI: aggregate value reported in the dataset.",
        "- Proxy OI stays only in the audit tables; it does not appear in the figures, to keep the charts clean.",
        "",
        "## Summary of the events",
        "",
        "| event | type | OI/price relation | proxy OI drop | notional OI drop | return in the OI interval | funding delta | max volume/mean | visual score | visual recommendation |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for _, row in stats.sort_values("didactic_score", ascending=False).iterrows():
        if row["oi_vs_price_relation"] == "OI AFTER the price impulse":
            rec = "use with care; OI drops after the move"
        elif row["oi_drop_direction_ok"]:
            rec = "good teaching candidate"
        else:
            rec = "less clean event"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["title"]),
                    str(row["type"]),
                    str(row["oi_vs_price_relation"]),
                    fmt_signed_pct(row["oi_drop_var_proxy"]),
                    fmt_signed_pct(row["oi_drop_var_value"]),
                    fmt_signed_pct(row["oi_drop_price_ret"]),
                    fmt_funding_delta(row["oi_drop_funding_delta"]),
                    f"{row['oi_drop_volume_max_ratio']:.2f}x",
                    f"{row['didactic_score']:.3f}",
                    rec,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Files written",
            "",
            "- `figures/windows/*.png` and `.pdf`: full window of each event.",
            "- `figures/windows_oi_focus/*.png` and `.pdf`: shorter window of the events.",
            "- `tables/real_squeeze_events_audit.csv`: one row per event with the selected interval.",
            "- `tables/coindesk_teaching_ranking.csv`: visual ranking of the events, without removing any case from the sample.",
            "- `tables/oi_drop_candidates.csv`: all the candidates tested.",
            "- `audit/*_periods.csv`: before/during/after the OI drop.",
            "- `audit/*_micro_timeline.csv`: hourly table around the OI drop.",
            "- `sources.md`: news sources used to build the sample.",
            "- `thesis_recommendation.md`: suggested reading for presenting the full sample without cherry-picking.",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_sources_file() -> None:
    lines = [
        "# Sources of the windows",
        "",
        "The sources are kept out of the charts to preserve the visual reading of the figures.",
        "",
        "Inclusion criterion: CoinDesk/CoinDesk Research articles within the period of our hourly data that mention liquidations, forced selling, short squeeze or long liquidations. Events about future liquidation risk were left out when the news did not describe a liquidation that had occurred.",
        "",
    ]
    for event in EVENTS:
        lines.extend(
            [
                f"## {event.slug}",
                "",
                f"- Event: {event.title}",
                f"- Type: {event.kind}",
                f"- Window analyzed: {event.window_start} to {event.window_end} UTC",
                f"- Main source: [{event.source_name}]({event.source_url})",
                f"- News used as criterion: {event.liquidation_claim}",
                f"- Remark: {event.source_note}",
                "",
            ]
        )
    lines.extend(
        [
            "## Additional source for 10/10",
            "",
            "- [CoinGecko: What Is October 10th? Crypto's 10/10 Mass Market Liquidation Event](https://www.coingecko.com/learn/october-10-crypto-crash-explained)",
            "- Use: reinforces the reading of the speed of the cascade, with liquidations concentrated in a few minutes.",
            "",
        ]
    )
    (OUT / "sources.md").write_text("\n".join(lines), encoding="utf-8")


def make_recommendation_file(stats: pd.DataFrame) -> None:
    ranked = stats.sort_values("didactic_score", ascending=False).reset_index(drop=True)
    lines = [
        "# Recommendation for the thesis",
        "",
        "The full sample is preserved to answer the criticism of cherry-picking. The recommendation below does not remove events; it only separates which windows are better for the main figure and which work as robustness/control.",
        "",
        "## Suggested visual order",
        "",
    ]
    for i, row in ranked.iterrows():
        if i == 0:
            role = "main figure"
        elif i <= 3:
            role = "good secondary candidates"
        else:
            role = "control/robustness"
        lines.extend(
            [
                f"### {i + 1}. {row['title']} ({row['slug']})",
                "",
                f"- Suggested role: {role}",
                f"- CoinDesk type: {row['type']}",
                f"- Visual score: {row['didactic_score']:.3f}",
                f"- OI/price relation: {row['oi_vs_price_relation']}",
                f"- Proxy OI drop in the highlighted interval: {fmt_signed_pct(row['oi_drop_var_proxy'])}",
                f"- Return in the highlighted interval: {fmt_signed_pct(row['oi_drop_price_ret'])}",
                f"- Max volume/mean in the highlighted interval: {row['oi_drop_volume_max_ratio']:.2f}x",
                f"- Source: [{row['source']}]({row['url']})",
                "",
            ]
        )
    lines.extend(
        [
            "## My substantive reading",
            "",
            "The 10/10 case remains the best main example because it combines a price drop, a contraction of OI and extreme volume in the same interval. Black Monday and 05 Mar are also good visual long squeezes. The July and 26 Oct shorts come in as a counterpoint: in upward squeezes, the OI can drop less or even rise again because the closing of shorts happens together with the opening of new longs.",
            "",
        ]
    )
    (OUT / "thesis_recommendation.md").write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    configure_style()
    df = load_hourly_data()
    print_data_audit(df)

    all_stats: list[dict[str, object]] = []
    all_candidates: list[pd.DataFrame] = []

    for event in EVENTS:
        stats, candidates, ptable, timeline = audit_event(df, event)
        all_stats.append(stats)
        all_candidates.append(candidates)

        candidates.to_csv(AUDIT / f"{event.slug}_oi_drop_candidates.csv", index=False, float_format="%.10f")
        ptable.to_csv(AUDIT / f"{event.slug}_periods.csv", index=False, float_format="%.10f")
        timeline.to_csv(AUDIT / f"{event.slug}_micro_timeline.csv", index=True, float_format="%.10f")

        plot_event(df, event, stats, WINDOW_FIGS / event.slug, focus=False)
        plot_event(df, event, stats, FOCUS_FIGS / f"{event.slug}_foco_oi", focus=True)

    stats_df = pd.DataFrame(all_stats)
    cand_df = pd.concat(all_candidates, ignore_index=True) if all_candidates else pd.DataFrame()

    stats_df.to_csv(TABLES / "real_squeeze_events_audit.csv", index=False, float_format="%.10f")
    stats_df.sort_values("didactic_score", ascending=False).to_csv(
        TABLES / "coindesk_teaching_ranking.csv", index=False, float_format="%.10f"
    )
    cand_df.to_csv(TABLES / "oi_drop_candidates.csv", index=False, float_format="%.10f")

    make_markdown_report(stats_df)
    make_sources_file()
    make_recommendation_file(stats_df)

    print("\n" + "#" * 100)
    print("END")
    print("#" * 100)
    print(f"Full figures: {WINDOW_FIGS}")
    print(f"Detailed figures: {FOCUS_FIGS}")
    print(f"Main tables: {TABLES}")
    print(f"Audits by event: {AUDIT}")
    print("Most important file to look at first:")
    print(f"  {TABLES / 'real_squeeze_events_audit.csv'}")


if __name__ == "__main__":
    main()
