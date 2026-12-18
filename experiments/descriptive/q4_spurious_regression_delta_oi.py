# Reads the corrected squeezes (data/corrected_squeezes_inputs) and writes to outputs/originais.
# -*- coding: utf-8 -*-
"""Q4. Spurious regression on the Delta OI in value, by event.

The figure uses the 15 events at 1 h frequency. For each event, it picks the
critical hour in which the deflated OI falls and the price moves in the
direction of the squeeze. The decomposition is done in that hour:

    Delta OI value ~= price contribution + contracts contribution

Panel (a) uses horizontal bars by event, in the style of the Q1 audit. Panels
(b) and (c) compare, respectively, the mechanical price part and the deflated
contracts part against the return observed over the 3 h episode that starts at
the critical hour. Using the episode, instead of the same candle, avoids the
mechanical identity price = return.

Outputs:
    figures/q4_spurious_regression_delta_oi.png/.pdf
    results/q4_spurious_regression_delta_oi_events.csv
    results/q4_spurious_regression_delta_oi_summary.csv
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-eda-mld-final")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import COMMON, DATA, output_dir  # noqa: E402
sys.path.insert(0, str(COMMON))
from paths import DATA_BTC, DATA_SQUEEZES, OUTPUTS  # noqa: E402
DATA_SQUEEZES = DATA / "corrected_squeezes_inputs"   # corrected squeezes
OUTPUTS = output_dir("originais")   # output folder

FOLDER = OUTPUTS  # outputs/
FIG_PDF = FOLDER / "figures" / "descriptive"          # PDF
FIG_PNG = FOLDER / "figures-png" / "descriptive"      # PNG preview
RES = FOLDER / "results"
FIG_PDF.mkdir(parents=True, exist_ok=True)
FIG_PNG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

COLOR_LONG = "#c0392b"
COLOR_SHORT = "#1f618d"
COLOR_PRICE = "#f0b429"
COLOR_CONTRACTS = "#34495e"
COLOR_TOTAL = "#111111"
COLOR_REF = "#7f8c8d"

EPISODE_RETURN_H = 3
TYPE_ORDER = ["long", "short"]
TYPE_LABELS = {
    "long": "Long squeeze",
    "short": "Short squeeze",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 240,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
})


def load_windows_1h() -> pd.DataFrame:
    frames = []
    for split in ["train", "test"]:
        path = DATA_SQUEEZES / "1h" / split / f"squeezes_1h_{split}.csv"
        frames.append(
            pd.read_csv(
                path,
                parse_dates=["date", "event", "window_start", "window_end"],
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["slug", "date"]).reset_index(drop=True)
    out["squeeze_type"] = out["squeeze_type"].str.lower()
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out["oi_value"] = pd.to_numeric(out["sum_open_interest_value"], errors="coerce")
    out["deflated_oi"] = out["oi_value"] / out["close"]

    grp = out.groupby("slug", sort=False)
    out["delta_oi_value_pct"] = 100.0 * grp["oi_value"].pct_change()
    out["delta_oi_defl_pct"] = 100.0 * grp["deflated_oi"].pct_change()
    out["contrib_price_pct"] = out["delta_oi_value_pct"] - out["delta_oi_defl_pct"]
    out["candle_return_pct"] = 100.0 * grp["close"].transform(
        lambda s: np.log(s).diff()
    )
    out["target_return_pct"] = 100.0 * pd.to_numeric(
        out["target_return"], errors="coerce"
    )
    return out


def _pick_critical_hour(g: pd.DataFrame) -> tuple[pd.Series, str]:
    kind = str(g["squeeze_type"].iloc[0]).lower()
    cand = g.dropna(
        subset=[
            "delta_oi_value_pct",
            "delta_oi_defl_pct",
            "contrib_price_pct",
            "candle_return_pct",
        ]
    ).copy()
    if cand.empty:
        raise ValueError(f"No valid candidates for {g['slug'].iloc[0]}")

    if kind == "long":
        pool = cand[(cand["delta_oi_defl_pct"] < 0) & (cand["candle_return_pct"] < 0)]
        if not pool.empty:
            score = (-pool["delta_oi_defl_pct"]) * (-pool["candle_return_pct"])
            return pool.loc[score.idxmax()], "oi_defl_falls_price_falls"
    elif kind == "short":
        pool = cand[(cand["delta_oi_defl_pct"] < 0) & (cand["candle_return_pct"] > 0)]
        if not pool.empty:
            score = (-pool["delta_oi_defl_pct"]) * pool["candle_return_pct"]
            return pool.loc[score.idxmax()], "oi_defl_falls_price_rises"

    idx = cand["delta_oi_defl_pct"].idxmin()
    return cand.loc[idx], "fallback_largest_oi_defl_drop"


def build_events(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for slug, g in df.groupby("slug", sort=False):
        g = g.sort_values("date").copy()
        crit, criterion = _pick_critical_hour(g)
        start = crit["date"]
        end = start + pd.Timedelta(hours=EPISODE_RETURN_H)
        episode = g[(g["date"] >= start) & (g["date"] < end)]

        denom = abs(float(crit["contrib_price_pct"])) + abs(float(crit["delta_oi_defl_pct"]))
        share_price = 100.0 * abs(float(crit["contrib_price_pct"])) / denom if denom else np.nan

        rows.append({
            "slug": slug,
            "title": crit["event_title"],
            "type": crit["squeeze_type"],
            "split": crit["squeeze_split"],
            "original_event": crit["event"],
            "critical_hour_1h": start,
            "critical_hour_criterion": criterion,
            "episode_return_h": EPISODE_RETURN_H,
            "event_return_pct": float(episode["target_return_pct"].sum()),
            "candle_return_pct": float(crit["candle_return_pct"]),
            "delta_oi_value_pct": float(crit["delta_oi_value_pct"]),
            "contrib_price_pct": float(crit["contrib_price_pct"]),
            "contrib_contracts_pct": float(crit["delta_oi_defl_pct"]),
            "share_price_abs_pct": float(share_price),
            "n_candles_episode": int(len(episode)),
        })

    events = pd.DataFrame(rows)
    events["type"] = events["type"].str.lower()
    return events.sort_values(["type", "critical_hour_1h"]).reset_index(drop=True)


def build_summary(events: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "event_return_pct": "event_return_mean_pct",
        "candle_return_pct": "candle_return_mean_pct",
        "delta_oi_value_pct": "delta_oi_value_mean_pct",
        "contrib_price_pct": "contrib_price_mean_pct",
        "contrib_contracts_pct": "contrib_contracts_mean_pct",
        "share_price_abs_pct": "share_price_abs_mean_pct",
    }
    summary = (
        events.groupby("type")
        .agg(
            n_events=("slug", "size"),
            **{new: (col, "mean") for col, new in cols.items()},
        )
        .reindex(TYPE_ORDER)
        .reset_index()
    )

    total = {
        "type": "total",
        "n_events": int(len(events)),
        **{new: float(events[col].mean()) for col, new in cols.items()},
    }
    summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)

    summary["corr_price_event_return"] = np.nan
    summary["corr_contracts_event_return"] = np.nan
    for idx, row in summary.iterrows():
        if row["type"] == "total":
            sub = events
        else:
            sub = events[events["type"] == row["type"]]
        if len(sub) >= 3:
            summary.loc[idx, "corr_price_event_return"] = sub[
                "contrib_price_pct"
            ].corr(sub["event_return_pct"])
            summary.loc[idx, "corr_contracts_event_return"] = sub[
                "contrib_contracts_pct"
            ].corr(sub["event_return_pct"])
    return summary


def _pct(x: float, _pos: int | None = None) -> str:
    return f"{x:.0f}%"


def _plot_event_bars(ax: plt.Axes, events: pd.DataFrame) -> None:
    df_plot = events.copy()
    df_plot["type_order"] = df_plot["type"].map({"long": 0, "short": 1})
    df_plot = df_plot.sort_values(["type_order", "critical_hour_1h"]).reset_index(drop=True)
    df_plot["label"] = pd.to_datetime(df_plot["original_event"]).dt.strftime("%d %b %Y")

    y = np.arange(len(df_plot))
    contract_colors = [
        COLOR_LONG if kind == "long" else COLOR_SHORT for kind in df_plot["type"]
    ]
    contracts = df_plot["contrib_contracts_pct"].to_numpy()
    price = df_plot["contrib_price_pct"].to_numpy()
    price_left = np.where(np.sign(contracts) == np.sign(price), contracts, 0.0)

    contract_bars = ax.barh(y, contracts, color=contract_colors, alpha=0.9, label="contracts")
    for _b, _t in zip(contract_bars, df_plot["type"]):          # B&W: short with hatching
        if _t == "short":
            _b.set_hatch("////")
    ax.barh(y, price, left=price_left, color=COLOR_PRICE, alpha=0.9, label="price")
    ax.scatter(
        df_plot["delta_oi_value_pct"],
        y,
        color=COLOR_TOTAL,
        zorder=4,
        s=20,
        label="Delta OI in value",
    )

    ax.axvline(0, color="#333333", lw=0.75)
    if (df_plot["type"] == "long").any() and (df_plot["type"] == "short").any():
        separator = int((df_plot["type"] == "long").sum()) - 0.5
        ax.axhline(separator, color="#d0d0d0", lw=0.8, ls=":")

    price_end = price_left + price
    x_min = min(0.0, float(contracts.min()), float(price_end.min()), float(df_plot["delta_oi_value_pct"].min()))
    x_max = max(0.0, float(contracts.max()), float(price_end.max()), float(df_plot["delta_oi_value_pct"].max()))
    pad = 0.08 * (x_max - x_min)
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["label"], fontsize=7)
    ax.xaxis.set_major_formatter(FuncFormatter(_pct))
    ax.set_xlabel("components in the critical hour (%)")
    ax.set_title("Panel A — Decomposition by event", loc="left", fontsize=10)
    ax.tick_params(axis="both", length=0)
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_LONG, edgecolor="white", label="long contracts"),
            Patch(facecolor=COLOR_SHORT, edgecolor="white", hatch="////", label="short contracts"),
            Patch(facecolor=COLOR_PRICE, edgecolor="white", label="price"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_TOTAL,
                   markersize=4.5, label="Delta OI value"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=7,
    )


def _scatter_with_jitter(
    events: pd.DataFrame,
    x_col: str,
    y_col: str = "event_return_pct",
) -> pd.DataFrame:
    out = events.copy()
    out["plot_x"] = out[x_col]
    out["plot_y"] = out[y_col]

    # Two short squeeze events share the same critical hour. The jitter is only
    # visual and small, so that the 15 points are visible.
    key = out[["plot_x", "plot_y"]].round(6).astype(str).agg("|".join, axis=1)
    for _, idxs in out.groupby(key).groups.items():
        idxs = list(idxs)
        if len(idxs) <= 1:
            continue
        offsets = np.linspace(-0.07, 0.07, len(idxs))
        out.loc[idxs, "plot_x"] = out.loc[idxs, "plot_x"].to_numpy() + offsets
        out.loc[idxs, "plot_y"] = out.loc[idxs, "plot_y"].to_numpy() - offsets
    return out


def _plot_scatter(
    ax: plt.Axes,
    events: pd.DataFrame,
    x_col: str,
    title: str,
    xlabel: str,
    diagonal: bool = False,
    show_legend: bool = False,
    show_ylabel: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    plot_df = _scatter_with_jitter(events, x_col=x_col)
    for kind, color in [("long", COLOR_LONG), ("short", COLOR_SHORT)]:
        sub = plot_df[plot_df["type"] == kind]
        ax.scatter(
            sub["plot_x"],
            sub["plot_y"],
            s=48,
            marker="o" if kind == "long" else "s",   # B&W: long circle, short square
            color=color,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
            label=f"{TYPE_LABELS[kind]} (n={len(sub)})",
            zorder=3,
        )

    x_vals = events[x_col].to_numpy()
    y_vals = events["event_return_pct"].to_numpy()
    if xlim is None:
        x_pad = 0.08 * (np.nanmax(x_vals) - np.nanmin(x_vals))
        xlim = (float(np.nanmin(x_vals) - x_pad), float(np.nanmax(x_vals) + x_pad))
    if ylim is None:
        y_pad = 0.08 * (np.nanmax(y_vals) - np.nanmin(y_vals))
        ylim = (float(np.nanmin(y_vals) - y_pad), float(np.nanmax(y_vals) + y_pad))

    if diagonal:
        lim_min = min(xlim[0], ylim[0])
        lim_max = max(xlim[1], ylim[1])
        xlim = (lim_min, lim_max)
        ylim = (lim_min, lim_max)
        ax.plot(
            [lim_min, lim_max],
            [lim_min, lim_max],
            color=COLOR_REF,
            lw=1.1,
            ls=(0, (4, 3)),
            label="1:1",
            zorder=1,
        )
        ax.set_aspect("equal", adjustable="box")

    ax.axhline(0, color="#333333", lw=0.75, alpha=0.65)
    ax.axvline(0, color="#333333", lw=0.75, alpha=0.65)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_formatter(FuncFormatter(_pct))
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{EPISODE_RETURN_H} h return (%)" if show_ylabel else "")
    corr = events[x_col].corr(events["event_return_pct"])
    ax.set_title(f"{title}  (r={corr:.2f})", loc="left", fontsize=10)
    ax.tick_params(axis="both", length=0)

    if show_legend:
        ax.legend(loc="lower right", frameon=False, fontsize=8)


def plot_figure(events: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.4, 5.4),
        gridspec_kw={"width_ratios": [1.35, 1.05, 1.05]},
        constrained_layout=True,
    )

    _plot_event_bars(axes[0], events)

    y_vals = events["event_return_pct"].to_numpy()
    y_pad = 0.08 * (np.nanmax(y_vals) - np.nanmin(y_vals))
    shared_ylim = (
        float(np.nanmin(y_vals) - y_pad),
        float(np.nanmax(y_vals) + y_pad),
    )

    _plot_scatter(
        axes[1],
        events,
        x_col="contrib_price_pct",
        title="Panel B — Raw",
        xlabel="price part of the Delta OI (%)",
        diagonal=True,
        show_legend=True,
        show_ylabel=True,
        ylim=shared_ylim,
    )
    _plot_scatter(
        axes[2],
        events,
        x_col="contrib_contracts_pct",
        title="Panel C — Deflated",
        xlabel="Deflated Delta OI (%)",
        diagonal=False,
        show_legend=False,
        show_ylabel=False,
        ylim=shared_ylim,
    )
    fig.savefig(FIG_PNG / "oi_decomposition.png", bbox_inches="tight")
    fig.savefig(FIG_PDF / "oi_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load_windows_1h()
    events = build_events(data)
    summary = build_summary(events)

    events.to_csv(RES / "q4_spurious_regression_delta_oi_events.csv", index=False)
    summary.to_csv(RES / "q4_spurious_regression_delta_oi_summary.csv", index=False)
    plot_figure(events, summary)

    print("Events:", len(events), events["type"].value_counts().to_dict())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
