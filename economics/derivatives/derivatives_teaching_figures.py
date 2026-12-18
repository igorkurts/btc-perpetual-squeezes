from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import MPL_CACHE, OUTPUTS  # noqa: E402

OUT = OUTPUTS / "economics"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter


SEED = 20260527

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

CONTRACT_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#9D755D"]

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


def day_month(x: float, _pos: int | None = None) -> str:
    dt = mdates.num2date(x)
    return f"{dt.day:02d} {MONTHS[dt.month]}"


def month_year(x: float, _pos: int | None = None) -> str:
    dt = mdates.num2date(x)
    return f"{MONTHS[dt.month]} {dt.year}"


def usd_k(x: float, _pos: int | None = None) -> str:
    return f"{x / 1000:.0f}k"


def pct_2(x: float, _pos: int | None = None) -> str:
    return f"{x:.2f}%"


def fmt_dec(x: float) -> str:
    return f"{x:,.2f}"


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_ohlc(close: pd.Series, rng: np.random.Generator, intraday_scale: float = 260.0) -> pd.DataFrame:
    open_ = close.shift(1).fillna(close.iloc[0] - rng.normal(0, intraday_scale))
    open_ = open_ + rng.normal(0, intraday_scale * 0.40, len(close))
    wick = np.abs(rng.normal(intraday_scale, intraday_scale * 0.35, len(close))) + intraday_scale * 0.25
    high = np.maximum(open_.values, close.values) + wick
    low = np.minimum(open_.values, close.values) - wick
    return pd.DataFrame({"open": open_.values, "high": high, "low": low, "close": close.values}, index=close.index)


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
    first = x_values[0]
    if isinstance(first, (pd.Timestamp, np.datetime64)):
        x = mdates.date2num(pd.to_datetime(x_values).to_pydatetime())
    else:
        x = np.asarray(x_values, dtype=float)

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


def format_roll_axis(ax: plt.Axes) -> None:
    ticks = pd.to_datetime(
        [
            "2026-01-01",
            "2026-01-31",
            "2026-02-28",
            "2026-03-31",
            "2026-04-30",
            "2026-05-31",
        ]
    )
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(day_month))


def format_month_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(FuncFormatter(month_year))


def build_monthly_roll() -> dict[str, object]:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2026-01-01", "2026-05-31", freq="D")
    n = len(dates)
    t = np.linspace(0, 1, n)

    base = 81_200 + 3_700 * t + 2_000 * np.sin(2.65 * np.pi * t - 0.42)
    base = base + rng.normal(0, 150, n).cumsum()
    base = pd.Series(base, index=dates)

    specs = [
        ("Jan", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31"), 0.0),
        ("Feb", pd.Timestamp("2026-02-01"), pd.Timestamp("2026-02-28"), 5_600.0),
        ("Mar", pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-31"), 8_400.0),
        ("Apr", pd.Timestamp("2026-04-01"), pd.Timestamp("2026-04-30"), 1_700.0),
        ("May", pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-31"), 5_300.0),
    ]

    contracts: dict[str, pd.DataFrame] = {}
    frames: list[pd.DataFrame] = []
    for idx, (code, start, end, basis) in enumerate(specs):
        local_dates = dates[(dates >= start) & (dates <= end)]
        local_t = np.linspace(0, 1, len(local_dates))
        close = (
            base.loc[local_dates]
            + basis
            + 430 * np.sin(2.4 * np.pi * local_t + idx * 0.75)
            + rng.normal(0, 185, len(local_dates))
        )
        ohlc = make_ohlc(close, rng, intraday_scale=150)
        ohlc["contract"] = code
        ohlc["active_start"] = start
        ohlc["active_end"] = end
        contracts[code] = ohlc
        frames.append(ohlc)

    rolls = [
        ("Jan", "Feb", pd.Timestamp("2026-01-31"), pd.Timestamp("2026-02-01")),
        ("Feb", "Mar", pd.Timestamp("2026-02-28"), pd.Timestamp("2026-03-01")),
        ("Mar", "Apr", pd.Timestamp("2026-03-31"), pd.Timestamp("2026-04-01")),
        ("Apr", "May", pd.Timestamp("2026-04-30"), pd.Timestamp("2026-05-01")),
    ]
    nearest = pd.concat(frames).sort_index()

    gaps = {
        f"{old}_{new}": float(contracts[new].loc[new_date, "close"] - contracts[old].loc[old_date, "close"])
        for old, new, old_date, new_date in rolls
    }

    continuous = nearest.copy()
    adjustment_by_contract: dict[str, float] = {"May": 0.0}
    for old, new, old_date, new_date in reversed(rolls):
        new_adjusted_close = float(contracts[new].loc[new_date, "close"] + adjustment_by_contract[new])
        old_raw_close = float(contracts[old].loc[old_date, "close"])
        adjustment_by_contract[old] = new_adjusted_close - old_raw_close
    for code, adj in adjustment_by_contract.items():
        mask = continuous["contract"] == code
        continuous.loc[mask, ["open", "high", "low", "close"]] += adj
    adjustment_series = pd.Series([adjustment_by_contract[contract] for contract in continuous["contract"]], index=continuous.index, name="adjustment")
    return {
        "contracts": contracts,
        "nearest": nearest,
        "continuous": continuous,
        "rolls": rolls,
        "gaps": gaps,
        "adjustment": adjustment_series,
    }


def add_roll_markers(ax: plt.Axes, rolls: list[tuple[str, str, pd.Timestamp, pd.Timestamp]]) -> None:
    for _old, _new, old_date, new_date in rolls:
        ax.axvline(old_date, color=COLORS["red"], linestyle="--", linewidth=1.05, alpha=0.84)
        ax.axvspan(old_date, new_date, color=COLORS["red"], alpha=0.045)


def reserve_month_label_band(ax: plt.Axes) -> None:
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.11 * (ymax - ymin))


def add_month_labels(ax: plt.Axes) -> None:
    ymin, ymax = ax.get_ylim()
    y = ymin + 0.965 * (ymax - ymin)
    spans = [
        ("Jan", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31")),
        ("Feb", pd.Timestamp("2026-02-01"), pd.Timestamp("2026-02-28")),
        ("Mar", pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-31")),
        ("Apr", pd.Timestamp("2026-04-01"), pd.Timestamp("2026-04-30")),
        ("May", pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-31")),
    ]
    for label, start, end in spans:
        center = start + (end - start) / 2
        ax.text(
            center,
            y,
            label,
            ha="center",
            va="top",
            fontsize=8.8,
            color=COLORS["red"],
            fontweight="bold",
        )


def format_gap_value(value: float) -> str:
    sign = "+" if value >= 0 else "-"
    return f"{sign}{abs(value) / 1000:.1f}k"


def add_gap_labels(ax: plt.Axes, data: dict[str, object]) -> None:
    contracts = data["contracts"]
    rolls = data["rolls"]
    ymin, ymax = ax.get_ylim()
    for old, new, old_date, new_date in rolls:
        old_close = float(contracts[old].loc[old_date, "close"])
        new_close = float(contracts[new].loc[new_date, "close"])
        gap = new_close - old_close
        y = (old_close + new_close) / 2
        y = min(max(y, ymin + 0.10 * (ymax - ymin)), ymin + 0.82 * (ymax - ymin))
        ax.text(
            old_date + pd.Timedelta(hours=14),
            y,
            format_gap_value(gap),
            ha="left",
            va="center",
            fontsize=8.0,
            color=COLORS["green"] if gap >= 0 else COLORS["red"],
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            zorder=6,
        )


def plot_nearest(data: dict[str, object]) -> None:
    contracts = data["contracts"]
    nearest = data["nearest"]

    fig, ax = plt.subplots(figsize=(12.2, 5.6), constrained_layout=True)
    ax.plot(nearest.index, nearest["close"], color=COLORS["black"], linewidth=2.2, alpha=0.42, label="Nearest-contract series", zorder=2)
    for color, (code, ohlc) in zip(CONTRACT_COLORS, contracts.items()):
        ax.plot(ohlc.index, ohlc["close"], color=color, linewidth=2.05, alpha=0.96, label=f"{code} contract", zorder=3)

    ax.set_title("Nearest futures: roll gaps")
    ax.set_ylabel("Futures price (US$)")
    ax.yaxis.set_major_formatter(FuncFormatter(usd_k))
    format_roll_axis(ax)
    clean_axis(ax)
    reserve_month_label_band(ax)
    add_roll_markers(ax, data["rolls"])
    add_gap_labels(ax, data)
    add_month_labels(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=6, frameon=True, framealpha=0.94)
    save(fig, "nearest_contract")


def plot_continuous(data: dict[str, object]) -> None:
    contracts = data["contracts"]
    nearest = data["nearest"]
    continuous = data["continuous"]

    fig, ax = plt.subplots(figsize=(12.2, 5.6), constrained_layout=True)
    ax.fill_between(
        continuous.index,
        continuous["close"].values,
        nearest["close"].values,
        color=COLORS["red"],
        alpha=0.10,
        interpolate=True,
        zorder=1,
    )
    for color, (code, ohlc) in zip(CONTRACT_COLORS, contracts.items()):
        ax.plot(ohlc.index, ohlc["close"], color=color, linewidth=1.75, alpha=0.70, label=f"{code} contract", zorder=2)
    ax.plot(continuous.index, continuous["close"], color=COLORS["red"], linewidth=2.45, label="Adjusted continuous series", zorder=4)

    ax.set_title("Continuous futures: roll adjustment")
    ax.set_ylabel("Adjusted price (US$)")
    ax.yaxis.set_major_formatter(FuncFormatter(usd_k))
    format_roll_axis(ax)
    clean_axis(ax)
    reserve_month_label_band(ax)
    add_roll_markers(ax, data["rolls"])
    add_month_labels(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=6, frameon=True, framealpha=0.94)
    save(fig, "continuous_futures")


def build_funding_series() -> dict[str, pd.DataFrame | pd.Series]:
    rng = np.random.default_rng(SEED + 8)
    dates = pd.date_range("2026-01-10", "2026-06-25", freq="D")
    n = len(dates)
    t = np.linspace(0, 1, n)

    spot_close = 80_000 + 9_000 * t + 2_200 * np.sin(2.3 * np.pi * t - 0.3)
    spot_close = spot_close + rng.normal(0, 115, n).cumsum()
    spot = pd.Series(spot_close, index=dates)
    premium = (
        0.018 * np.exp(-((t - 0.18) / 0.14) ** 2)
        - 0.024 * np.exp(-((t - 0.52) / 0.15) ** 2)
        + 0.020 * np.exp(-((t - 0.82) / 0.12) ** 2)
        + 0.0035 * np.sin(5 * np.pi * t)
        + rng.normal(0, 0.0013, n)
    )
    perp_close = spot * (1 + premium) + rng.normal(0, 70, n)
    perp = make_ohlc(pd.Series(perp_close, index=dates), rng, intraday_scale=170)
    funding = pd.Series(premium * 2.1 + rng.normal(0, 0.0030, n), index=dates)
    return {"spot": spot, "perp": perp, "funding": funding}


def plot_funding() -> None:
    data = build_funding_series()
    spot = data["spot"]
    perp = data["perp"]
    funding = data["funding"]

    fig, (ax_price, ax_funding) = plt.subplots(
        2,
        1,
        figsize=(12.4, 6.6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.2, 0.85]},
    )
    plot_candles(ax_price, perp.index, perp["open"], perp["high"], perp["low"], perp["close"], width=0.58, alpha=0.78, linewidth=0.62)
    ax_price.plot(spot.index, spot, color=COLORS["black"], linewidth=1.45, linestyle=":", label="Spot")
    ax_price.plot(perp.index, perp["close"], color=COLORS["blue"], linewidth=1.55, label="Perpetual")
    ax_price.fill_between(spot.index, perp["close"].values, spot.values, where=perp["close"].values >= spot.values, color=COLORS["green"], alpha=0.12, interpolate=True)
    ax_price.fill_between(spot.index, perp["close"].values, spot.values, where=perp["close"].values < spot.values, color=COLORS["red"], alpha=0.12, interpolate=True)
    ax_price.set_title("Funding rate: premium of the perpetual")
    ax_price.set_ylabel("Price (US$)")
    ax_price.yaxis.set_major_formatter(FuncFormatter(usd_k))
    ax_price.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=2)
    clean_axis(ax_price)

    colors = np.where(funding >= 0, COLORS["green"], COLORS["red"])
    ax_funding.bar(funding.index, funding.values, color=colors, width=0.78, alpha=0.86)
    ax_funding.axhline(0, color=COLORS["black"], linewidth=0.9)
    ax_funding.set_ylabel("Funding (%)")
    ax_funding.set_xlabel("Date")
    ax_funding.yaxis.set_major_formatter(FuncFormatter(pct_2))
    format_month_axis(ax_funding)
    clean_axis(ax_funding)
    save(fig, "funding_rate")


SLIPPAGE_PRICE_STEP = 0.05
SLIPPAGE_ORDER = 2.0
SLIPPAGE_LEVELS = 22


def first_nonzero(values: np.ndarray) -> int:
    indexes = np.nonzero(values)[0]
    return int(indexes[0]) if len(indexes) else 0


def fill_level(values: np.ndarray, quantity: float) -> int:
    cumulative = np.cumsum(values)
    idx = int(np.searchsorted(cumulative, quantity))
    return min(idx, len(values) - 1)


def draw_slippage_panel(
    ax: plt.Axes,
    bid_increments: np.ndarray,
    ask_increments: np.ndarray,
    title: str,
    *,
    bid_price: float,
    ask_price: float,
    xlim: float,
) -> None:
    prices = 100.50 - SLIPPAGE_PRICE_STEP * np.arange(SLIPPAGE_LEVELS)
    bid_cumulative = np.cumsum(bid_increments)
    ask_cumulative = np.cumsum(ask_increments)
    filled = fill_level(ask_increments, SLIPPAGE_ORDER)
    best = first_nonzero(ask_increments)
    bar_height = SLIPPAGE_PRICE_STEP * 0.86

    for i in range(SLIPPAGE_LEVELS):
        price = prices[i]

        if bid_increments[i] > 0:
            ax.barh(
                price,
                -bid_cumulative[i],
                height=bar_height,
                color=COLORS["green"],
                alpha=0.55,
                edgecolor="white",
                linewidth=0.28,
                zorder=3,
            )

        if ask_increments[i] > 0:
            executed = i <= filled
            ax.barh(
                price,
                ask_cumulative[i],
                height=bar_height,
                color="#E57373" if executed else COLORS["red"],
                alpha=0.40 if executed else 0.58,
                edgecolor="white",
                linewidth=0.28,
                zorder=3,
            )

    ax.axvline(0, color=COLORS["spine"], linewidth=1.0, zorder=4)

    y_top = prices[max(best, 0)] + SLIPPAGE_PRICE_STEP * 0.45
    y_bottom = prices[filled] - SLIPPAGE_PRICE_STEP * 0.45
    ax.add_patch(
        Rectangle(
            (0, y_bottom),
            xlim * 0.92,
            y_top - y_bottom,
            facecolor=COLORS["red"],
            alpha=0.06,
            edgecolor="none",
            zorder=2,
        )
    )

    brace_x = xlim * 0.62
    ax.add_patch(
        FancyArrowPatch(
            (brace_x, y_top),
            (brace_x, y_bottom),
            arrowstyle="<->",
            mutation_scale=12,
            color=COLORS["gray"],
            linewidth=1.05,
            zorder=6,
        )
    )
    ax.text(
        brace_x + xlim * 0.045,
        (y_top + y_bottom) / 2,
        "executed\norder",
        color=COLORS["black"],
        fontsize=8.7,
        va="center",
        ha="left",
        zorder=6,
    )

    gap = np.where((bid_increments == 0) & (ask_increments == 0))[0]
    if len(gap):
        gap_x = xlim * 0.20
        gap_top = prices[int(gap[0])] + SLIPPAGE_PRICE_STEP * 0.44
        gap_bottom = prices[int(gap[-1])] - SLIPPAGE_PRICE_STEP * 0.44
        ax.add_patch(
            FancyArrowPatch(
                (gap_x, gap_top),
                (gap_x, gap_bottom),
                arrowstyle="<->",
                mutation_scale=11,
                color=COLORS["gray"],
                linewidth=1.0,
                zorder=6,
            )
        )
        ax.text(
            gap_x + xlim * 0.045,
            (gap_top + gap_bottom) / 2,
            "slippage",
            color=COLORS["gray"],
            fontsize=8.5,
            va="center",
            ha="left",
            zorder=6,
        )

    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(prices[-1] - SLIPPAGE_PRICE_STEP * 0.8, prices[0] + SLIPPAGE_PRICE_STEP * 0.8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Cumulative volume (BTC)")
    price_ticks = np.array([100.50, 100.00, 99.50])
    price_offsets = 100.50 - price_ticks
    ax.set_yticks(price_ticks)
    ax.set_yticklabels([f"{bid_price - offset:.2f}" for offset in price_offsets])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.0f}"))
    ax.tick_params(axis="y", right=False, labelright=False, labelleft=True, labelsize=8.2)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.text(
        -xlim * 0.96,
        prices[0] + SLIPPAGE_PRICE_STEP * 0.33,
        f"BID\nbuy {bid_price:.2f}",
        color=COLORS["green"],
        fontsize=8.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.text(
        xlim * 0.96,
        prices[0] + SLIPPAGE_PRICE_STEP * 0.33,
        f"ASK\nsell {ask_price:.2f}",
        color=COLORS["red"],
        fontsize=8.2,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    clean_axis(ax)
    ask_axis = ax.secondary_yaxis("right", functions=(lambda y: y, lambda y: y))
    ask_axis.set_yticks(price_ticks)
    ask_axis.set_yticklabels([f"{ask_price - offset:.2f}" for offset in price_offsets])
    ask_axis.tick_params(axis="y", labelsize=8.2, length=0)
    ask_axis.spines["right"].set_color(COLORS["spine"])


def plot_slippage() -> None:
    deep_bid_inc = np.array(
        [0.9, 1.3, 0.8, 1.9, 1.2, 2.7, 1.4, 3.2, 1.0, 2.5, 4.1, 1.6, 3.4, 2.0, 1.3, 4.6, 1.5, 2.9, 1.8, 3.8, 1.4, 2.6],
        dtype=float,
    )
    deep_ask_inc = np.array(
        [1.2, 0.7, 1.8, 1.1, 2.6, 1.5, 3.1, 1.3, 2.2, 1.6, 3.9, 1.7, 2.8, 4.4, 1.4, 2.5, 1.9, 3.6, 1.5, 2.7, 1.2, 3.0],
        dtype=float,
    )
    shallow_bid_inc = np.array(
        [0.16, 0.08, 0.24, 0.11, 0.31, 0, 0, 0, 0, 0.18, 0.42, 0.16, 0.55, 0.22, 0.31, 0.68, 0.20, 0.49, 0.27, 0.74, 0.30, 0.44],
        dtype=float,
    )
    shallow_ask_inc = np.array(
        [0.20, 0.12, 0.33, 0.09, 0.28, 0, 0, 0, 0, 0.24, 0.62, 0.20, 0.39, 0.76, 0.26, 0.51, 0.30, 0.88, 0.34, 0.47, 0.72, 0.41],
        dtype=float,
    )
    xlim = max(np.cumsum(deep_bid_inc).max(), np.cumsum(deep_ask_inc).max()) * 1.12

    fig, (ax_deep, ax_shallow) = plt.subplots(1, 2, figsize=(12.8, 5.8), sharex=True, sharey=True, constrained_layout=True)
    fig.suptitle("Slippage in market orders", fontsize=13.5, fontweight="bold")

    draw_slippage_panel(
        ax_deep,
        deep_bid_inc,
        deep_ask_inc,
        "(A) Deep market",
        bid_price=100.48,
        ask_price=100.52,
        xlim=xlim,
    )
    draw_slippage_panel(
        ax_shallow,
        shallow_bid_inc,
        shallow_ask_inc,
        "(B) Shallow market",
        bid_price=100.30,
        ask_price=100.70,
        xlim=xlim,
    )
    ax_deep.set_ylabel("Price (US$)")
    save(fig, "slippage")


def build_squeeze_series(kind: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + (101 if kind == "long" else 113))
    days = np.arange(1, 41)
    event_day = 30

    if kind == "long":
        close = 50_000 + 78 * days + rng.normal(0, 150, len(days))
        close += np.where(days > 18, 90 * (days - 18), 0)
        crash = days >= event_day
        close[crash] = np.linspace(41_000, 42_000, crash.sum()) + rng.normal(0, 115, crash.sum())
        oi = np.where(days < event_day, 14.6 + 0.55 * days, 12.1 + 0.10 * (days - event_day))
        funding = np.where(days < event_day, 0.004 + 0.00075 * days, -0.010 + 0.0010 * (days - event_day))
        volume_delta = np.where(days < event_day, 1.0, -1.0)
    else:
        close = 30_400 - 92 * days + rng.normal(0, 125, len(days))
        jump = days >= event_day
        close[jump] = np.linspace(39_000, 38_000, jump.sum()) + rng.normal(0, 105, jump.sum())
        oi = np.where(days < event_day, 14.4 + 0.52 * days, 12.0 + 0.12 * (days - event_day))
        funding = np.where(days < event_day, -0.004 - 0.00070 * days, 0.010 - 0.0007 * (days - event_day))
        volume_delta = np.where(days < event_day, -1.0, 1.0)

    oi = oi + rng.normal(0, 0.25, len(days))
    funding = funding + rng.normal(0, 0.0021, len(days))

    volume = 6.0 + 3.2 * rng.random(len(days)) + np.linspace(5.0, -0.8, len(days))
    spike = np.maximum(0, 1 - np.abs(days - event_day) / 3.0)
    volume += 24.0 * spike
    volume += rng.normal(0, 0.65, len(days))
    volume = np.clip(volume, 1.2, None)

    open_ = np.r_[close[0] + rng.normal(0, 130), close[:-1] + rng.normal(0, 95, len(days) - 1)]
    wick = np.abs(rng.normal(185, 70, len(days))) + 55
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick

    return pd.DataFrame(
        {
            "day": days,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "oi": oi,
            "funding": funding,
            "volume": volume,
            "volume_delta": volume_delta,
        }
    )


def add_volume_overlay(ax_price: plt.Axes, df: pd.DataFrame) -> None:
    ax_vol = ax_price.twinx()
    colors = np.where(df["volume_delta"] >= 0, COLORS["green"], COLORS["red"])
    ax_vol.bar(df["day"], df["volume"], color=colors, width=0.72, alpha=0.28, zorder=0)
    ax_vol.set_ylim(0, df["volume"].max() * 4.2)
    ax_vol.set_yticks([])
    for spine in ax_vol.spines.values():
        spine.set_visible(False)
    ax_vol.grid(False)
    ax_vol.set_zorder(0)
    ax_price.set_zorder(2)
    ax_price.patch.set_alpha(0)


def plot_squeeze() -> None:
    long_df = build_squeeze_series("long")
    short_df = build_squeeze_series("short")
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(13.4, 8.2),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.25, 0.85, 0.85]},
    )

    specs = [
        (long_df, "A. Long squeeze", axes[:, 0]),
        (short_df, "B. Short squeeze", axes[:, 1]),
    ]
    for df, title, col_axes in specs:
        ax_price, ax_oi, ax_funding = col_axes
        event_day = 30
        add_volume_overlay(ax_price, df)
        plot_candles(ax_price, df["day"].values, df["open"].values, df["high"].values, df["low"].values, df["close"].values, width=0.62, alpha=0.90, linewidth=0.75)
        ax_price.axvline(event_day, color=COLORS["black"], linestyle=":", linewidth=1.2)
        ax_price.set_title(title)
        ax_price.set_ylabel("Price (US$)")
        ax_price.yaxis.set_major_formatter(FuncFormatter(usd_k))
        clean_axis(ax_price)

        ax_oi.fill_between(df["day"], df["oi"], color=COLORS["blue"], alpha=0.15)
        ax_oi.plot(df["day"], df["oi"], color=COLORS["blue"], linewidth=2.0)
        ax_oi.axvline(event_day, color=COLORS["black"], linestyle=":", linewidth=1.1)
        ax_oi.set_ylabel("Open interest")
        clean_axis(ax_oi)

        funding_colors = np.where(df["funding"] >= 0, COLORS["green"], COLORS["red"])
        ax_funding.bar(df["day"], df["funding"], color=funding_colors, width=0.72, alpha=0.88)
        ax_funding.axhline(0, color=COLORS["black"], linewidth=0.85)
        ax_funding.axvline(event_day, color=COLORS["black"], linestyle=":", linewidth=1.1)
        ax_funding.set_ylabel("Funding (%)")
        ax_funding.set_xlabel("Time (days)")
        ax_funding.yaxis.set_major_formatter(FuncFormatter(pct_2))
        clean_axis(ax_funding)

    save(fig, "squeeze_schematic")


def main() -> None:
    configure_style()
    futures = build_monthly_roll()
    plot_nearest(futures)
    plot_continuous(futures)
    plot_funding()
    plot_slippage()
    plot_squeeze()
    print(f"Figures written to: {OUT}")


if __name__ == "__main__":
    main()
