from pathlib import Path
import os
import sys
import warnings

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import MPL_CACHE, OUTPUTS  # noqa: E402

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(MPL_CACHE),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.stats import norm, pearsonr, ttest_1samp
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, adfuller, kpss


OUT_DIR = OUTPUTS / "foundations" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Figures: outputs/foundations/fama.
FIG_DIR = OUTPUTS / "foundations" / "fama"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.autolayout": True,
    }
)

BLUE = "#1f77b4"
GREEN = "#16833a"
DARK_GREEN = "#0f5f2a"
LIGHT_GREEN = "#41ab5d"
RED = "#c23b3b"
YELLOW = "#d8a100"
ORANGE = "#ff7f0e"
BROWN = "#8b5a2b"
GRAY = "#444444"


def format_pvalue(value):
    if value is None or not np.isfinite(value):
        return "n/a"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def random_walk_diagnostics(returns, log_price):
    lb_ret_10 = acorr_ljungbox(returns, lags=[10], return_df=True)
    lb_ret_20 = acorr_ljungbox(returns, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(returns**2, lags=[20], return_df=True)
    arch_lm = het_arch(returns, nlags=10)
    adf_price = adfuller(log_price, regression="c", autolag="AIC")
    adf_ret = adfuller(returns, regression="c", autolag="AIC")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            kpss_price = kpss(log_price, regression="c", nlags="auto")
        except Exception:
            kpss_price = (np.nan, np.nan)

    return {
        "ljung_box_ret_lag10_p": float(lb_ret_10["lb_pvalue"].iloc[-1]),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "adf_log_price_p": float(adf_price[1]),
        "adf_returns_p": float(adf_ret[1]),
        "kpss_log_price_p": float(kpss_price[1]),
    }


def score_bowl_with_breakout(prices):
    left = np.max(prices[:, 30:75], axis=1)
    bottom = np.min(prices[:, 95:165], axis=1)
    bottom_idx = 95 + np.argmin(prices[:, 95:165], axis=1)
    right = np.max(prices[:, 190:235], axis=1)
    handle_bottom = np.min(prices[:, 230:265], axis=1)
    breakout = np.percentile(prices[:, 275:315], 90, axis=1)
    close = prices[:, -1]

    resistance = np.maximum(left, right)
    depth = (resistance - bottom) / resistance
    rim_symmetry = np.abs(left - right) / resistance
    right_recovery = right / resistance
    handle_pullback = (resistance - handle_bottom) / resistance
    breakout_rel = (breakout - resistance) / resistance
    close_rel = (close - resistance) / resistance

    score = (
        5.0 * depth
        - 9.0 * np.abs(depth - 0.25)
        - 7.0 * rim_symmetry
        + 2.0 * right_recovery
        - 8.0 * np.abs(handle_pullback - 0.07)
        + 8.0 * breakout_rel
        + 2.0 * close_rel
    )

    score = np.where((depth > 0.16) & (depth < 0.38), score, score - 4.0)
    score = np.where(rim_symmetry < 0.08, score, score - 3.0)
    score = np.where((handle_pullback > 0.025) & (handle_pullback < 0.16), score, score - 3.0)
    score = np.where(breakout_rel > 0.14, score, score - 5.0)
    score = np.where(close_rel > 0.10, score, score - 3.0)
    score = np.where((bottom_idx >= 115) & (bottom_idx <= 155), score, score - 2.0)
    return score


def select_bowl_random_walk(
    seed=20260602,
    n=320,
    sigma=0.016,
    n_simulations=450000,
    batch=5000,
):
    rng = np.random.default_rng(seed)
    best = None
    top_records = []

    for _ in range(n_simulations // batch):
        returns = rng.normal(0.0, sigma, size=(batch, n))
        log_prices = np.cumsum(np.column_stack([np.zeros(batch), returns]), axis=1)
        prices = 100 * np.exp(log_prices)
        scores = score_bowl_with_breakout(prices)

        for idx in np.argpartition(scores, -12)[-12:]:
            r = returns[idx].copy()
            lp = log_prices[idx].copy()
            diag = random_walk_diagnostics(r, lp)
            passes = (
                diag["ljung_box_ret_lag20_p"] > 0.05
                and diag["ljung_box_ret2_lag20_p"] > 0.05
                and diag["arch_lm_lag10_p"] > 0.05
                and diag["adf_log_price_p"] > 0.05
                and diag["adf_returns_p"] < 0.05
            )
            record = (float(scores[idx]), r, lp, prices[idx].copy(), diag, passes)
            top_records.append(record)
            if passes and (best is None or record[0] > best[0]):
                best = record

    if best is None:
        best = max(top_records, key=lambda item: item[0])

    score, returns, log_prices, prices, diagnostics, passes = best
    return {
        "score": score,
        "returns": returns,
        "log_prices": log_prices,
        "prices": prices,
        "diagnostics": diagnostics,
        "passes_filters": passes,
        "seed": seed,
        "n_simulations": n_simulations,
        "sigma": sigma,
    }


def save_figure(fig, base_name):
    for ext, dpi in (("pdf", 300), ("png", 180)):
        fig.savefig(FIG_DIR / f"{base_name}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def draw_bowl_curve(ax, x, y, stop_idx):
    window = slice(35, 232)
    coef = np.polyfit(x[window], y[window], deg=2)
    end = min(stop_idx, 232)
    segment = slice(35, end + 1)
    y_fit = np.polyval(coef, x[segment])
    ax.plot(
        x[segment],
        y_fit,
        color=YELLOW,
        linewidth=3.2,
        linestyle=(0, (8, 4)),
        alpha=0.95,
        zorder=5,
    )
    return coef


def build_ohlc(prices, seed=9301):
    rng = np.random.default_rng(seed)
    open_ = prices[:-1]
    close = prices[1:]
    body = np.abs(np.log(close / open_))
    wick = 0.0035 + 0.45 * body + rng.uniform(0.0005, 0.0040, size=len(close))
    high = np.maximum(open_, close) * (1 + wick)
    low = np.minimum(open_, close) * (1 - wick)
    return open_, high, low, close


def draw_candles(ax, x, open_, high, low, close, width=0.72):
    for xi, o, h, l, c in zip(x, open_, high, low, close):
        up = c >= o
        color = GREEN if up else RED
        face = GREEN if up else RED
        ax.vlines(xi, l, h, color=color, linewidth=0.75, alpha=0.26, zorder=1)
        base = min(o, c)
        height = max(abs(c - o), 0.08)
        if abs(c - o) < 0.08:
            base -= height / 2
        ax.add_patch(
            Rectangle(
                (xi - width / 2, base),
                width,
                height,
                facecolor=face,
                edgecolor=color,
                linewidth=0.85,
                alpha=0.19,
                zorder=2,
            )
        )


def technical_points(prices):
    left_idx = 30 + int(np.argmax(prices[30:75]))
    bottom_idx = 95 + int(np.argmin(prices[95:165]))
    right_idx = 190 + int(np.argmax(prices[190:235]))
    resistance = max(prices[left_idx], prices[right_idx])
    candidates = np.flatnonzero(prices[220:] > resistance * 1.03)
    breakout_idx = int(candidates[0] + 220) if len(candidates) else 275 + int(np.argmax(prices[275:315]))
    return {
        "left_idx": left_idx,
        "bottom_idx": bottom_idx,
        "right_idx": right_idx,
        "resistance": resistance,
        "breakout_idx": breakout_idx,
    }


def draw_trader_lines(ax, prices):
    points = technical_points(prices)
    resistance = points["resistance"]
    breakout_idx = points["breakout_idx"]
    support = prices[points["bottom_idx"]]

    ax.axhspan(
        support * 0.985,
        support * 1.040,
        color=GREEN,
        alpha=0.15,
        linewidth=0,
        zorder=0,
    )
    ax.axhspan(
        resistance * 0.988,
        resistance * 1.012,
        color=RED,
        alpha=0.15,
        linewidth=0,
        zorder=0,
    )

    ax.annotate(
        "",
        xy=(breakout_idx + 7, prices[-1] * 1.03),
        xytext=(breakout_idx + 7, resistance * 1.03),
        arrowprops={
            "arrowstyle": "-|>",
            "color": YELLOW,
            "lw": 3.0,
            "mutation_scale": 21,
            "connectionstyle": "arc3,rad=0.00",
        },
        zorder=7,
    )
    return points


def draw_close(ax, x, prices, breakout_idx):
    ax.plot(
        x[: breakout_idx + 1],
        prices[: breakout_idx + 1],
        color=BLUE,
        linewidth=1.85,
        alpha=0.92,
        zorder=8,
    )
    ax.plot(
        x[breakout_idx:],
        prices[breakout_idx:],
        color=BLUE,
        linewidth=2.45,
        linestyle=(0, (2.2, 3.0)),
        alpha=0.98,
        zorder=8,
    )


def random_walk_bowl_figure():
    result = select_bowl_random_walk()
    returns = result["returns"]
    prices = result["prices"]
    x_price = np.arange(len(prices))
    x_ret = np.arange(1, len(prices))
    open_, high, low, close = build_ohlc(prices)
    x_candles = np.arange(1, len(prices))

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12.5, 8.2),
        gridspec_kw={"height_ratios": [2.35, 1.0]},
    )

    ax = axes[0]
    draw_candles(ax, x_candles, open_, high, low, close)
    points = draw_trader_lines(ax, prices)
    breakout_idx = points["breakout_idx"]
    draw_bowl_curve(ax, x_price, prices, breakout_idx)
    draw_close(ax, x_price, prices, breakout_idx)
    ax.set_title("Panel A — Synthetic price with a bowl pattern", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Synthetic price")
    ax.set_xlim(30, len(prices) - 1)

    ax = axes[1]
    pre_break = x_ret <= breakout_idx
    post_break = x_ret >= breakout_idx
    ax.plot(x_ret[pre_break], returns[pre_break], color=BLUE, linewidth=0.95)
    ax.plot(
        x_ret[post_break],
        returns[post_break],
        color=BLUE,
        linewidth=1.05,
        linestyle=(0, (2, 3)),
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.65)
    sd = np.std(returns, ddof=1)
    ax.axhline(2 * sd, color=GRAY, linestyle=":", linewidth=1.0, alpha=0.65)
    ax.axhline(-2 * sd, color=GRAY, linestyle=":", linewidth=1.0, alpha=0.65)
    ax.set_title(r"Panel B — Returns $\Delta \log(P_t)=\varepsilon_t$", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Log return")
    ax.set_xlim(30, len(prices) - 1)

    save_figure(fig, "fama_01_random_walk_bowl")
    write_report(result)
    return result


def write_report(result):
    diagnostics = result["diagnostics"]
    lines = [
        "# Diagnostics - Random Walk with bowl and breakout",
        "",
        "Generating model:",
        "",
        r"$\log P_t = \log P_{t-1} + \varepsilon_t$, with $\varepsilon_t \sim iid(0,\sigma^2)$.",
        "",
        "The path was selected ex post among independent random walk simulations.",
        "The goal is to show a strong visual formation, resembling a bowl and a resistance breakout,",
        "without the returns having been generated by a predictive mechanism.",
        "",
        "## Configuration",
        "",
        f"- Seed: `{result['seed']}`.",
        f"- Candidate simulations: `{result['n_simulations']}`.",
        f"- Standard deviation of the shocks: `{result['sigma']}`.",
        f"- Passed the diagnostic filters: `{result['passes_filters']}`.",
        "",
        "## Tests",
        "",
        "| Diagnostic | p-value | Interpretation |",
        "|---|---:|---|",
        f"| Ljung-Box of returns, lag 10 | {format_pvalue(diagnostics['ljung_box_ret_lag10_p'])} | linear autocorrelation of returns |",
        f"| Ljung-Box of returns, lag 20 | {format_pvalue(diagnostics['ljung_box_ret_lag20_p'])} | linear autocorrelation of returns |",
        f"| Ljung-Box of squared returns, lag 20 | {format_pvalue(diagnostics['ljung_box_ret2_lag20_p'])} | simple variance dependence |",
        f"| ARCH-LM, lag 10 | {format_pvalue(diagnostics['arch_lm_lag10_p'])} | conditional heteroskedasticity |",
        f"| ADF of the log price | {format_pvalue(diagnostics['adf_log_price_p'])} | unit root in the level |",
        f"| ADF of returns | {format_pvalue(diagnostics['adf_returns_p'])} | stationarity of the increments |",
        f"| KPSS of the log price | {format_pvalue(diagnostics['kpss_log_price_p'])} | complementary check of the nonstationarity of the level |",
        "",
    ]
    (OUT_DIR / "fama_01_random_walk_tests.md").write_text("\n".join(lines), encoding="utf-8")


def simulate_volatility_martingale(seed=1000, n=260):
    rng = np.random.default_rng(seed)
    time = np.arange(n)
    sigma = np.full(n, 0.006)
    sigma += 0.018 * np.exp(-0.5 * ((time - 78) / 14) ** 2)
    sigma += 0.022 * np.exp(-0.5 * ((time - 176) / 18) ** 2)
    sigma += 0.014 * np.exp(-0.5 * ((time - 222) / 10) ** 2)

    returns = sigma * rng.normal(0.0, 1.0, size=n)
    returns = np.clip(returns, -0.11, 0.11)
    prices = 100 * np.cumprod(1 + returns)
    prices = np.r_[100.0, prices]
    return {
        "returns": returns,
        "prices": prices,
        "sigma": sigma,
        "seed": seed,
    }


def martingale_diagnostics(returns):
    lb_ret_20 = acorr_ljungbox(returns, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(returns**2, lags=[20], return_df=True)
    arch_lm = het_arch(returns, nlags=10)
    return {
        "mean_return": float(np.mean(returns)),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
    }


def simulate_martingale_fan(price_t, future_sigma, seed=271828, n_traj=120):
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.0, future_sigma, size=(n_traj, len(future_sigma)))
    shocks = np.clip(shocks, -0.11, 0.11)
    trajectories = price_t * np.cumprod(1 + shocks, axis=1)
    return np.column_stack([np.full(n_traj, price_t), trajectories])


CI_LEVELS = (
    (0.99, 0.055),
    (0.95, 0.075),
    (0.90, 0.095),
    (0.75, 0.125),
)


def draw_price_ci_bands(ax, time, prices, sigma):
    center = prices[1:]
    for level, alpha in CI_LEVELS:
        z = norm.ppf((1 + level) / 2)
        ax.fill_between(
            time,
            center * (1 - z * sigma),
            center * (1 + z * sigma),
            color=ORANGE,
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def draw_return_ci_bands(ax, time, sigma):
    for level, alpha in CI_LEVELS:
        z = norm.ppf((1 + level) / 2)
        ax.fill_between(
            time,
            -z * sigma,
            z * sigma,
            color=ORANGE,
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def ci_legend(ax, loc="upper left"):
    handles = [
        Patch(facecolor=ORANGE, alpha=0.125, label="75% CI"),
        Patch(facecolor=ORANGE, alpha=0.095, label="90% CI"),
        Patch(facecolor=ORANGE, alpha=0.075, label="95% CI"),
        Patch(facecolor=ORANGE, alpha=0.055, label="99% CI"),
        Patch(facecolor=BROWN, alpha=0.16, label="conditional window"),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        ncol=3,
        fontsize=8,
        framealpha=0.90,
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.45,
    )


def draw_return_bands(ax, time, center, sigma, color, zorder=0):
    for level, alpha in CI_LEVELS:
        z = norm.ppf((1 + level) / 2)
        ax.fill_between(
            time,
            center - z * sigma,
            center + z * sigma,
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=zorder,
        )


def green_ci_legend(ax, loc="upper left"):
    handles = [
        Patch(facecolor=GREEN, alpha=0.125, label="75% CI"),
        Patch(facecolor=GREEN, alpha=0.095, label="90% CI"),
        Patch(facecolor=GREEN, alpha=0.075, label="95% CI"),
        Patch(facecolor=GREEN, alpha=0.055, label="99% CI"),
        Patch(facecolor=BROWN, alpha=0.16, label="conditional window"),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        ncol=3,
        fontsize=8,
        framealpha=0.90,
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.45,
    )


def green_error_ci_legend(ax, loc="upper left"):
    handles = [
        Patch(facecolor=GREEN, alpha=0.125, label="75% CI"),
        Patch(facecolor=GREEN, alpha=0.095, label="90% CI"),
        Patch(facecolor=GREEN, alpha=0.075, label="95% CI"),
        Patch(facecolor=GREEN, alpha=0.055, label="99% CI"),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        ncol=4,
        fontsize=8,
        framealpha=0.90,
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.45,
    )


def draw_martingale_close(ax, x, prices, t0, t1):
    ax.plot(
        x[: t0 + 1],
        prices[: t0 + 1],
        color=ORANGE,
        linewidth=1.9,
        alpha=0.95,
        zorder=8,
    )
    ax.plot(
        x[t0 : t1 + 1],
        prices[t0 : t1 + 1],
        color=BROWN,
        linewidth=2.25,
        alpha=0.95,
        zorder=9,
    )
    ax.plot(
        x[t1:],
        prices[t1:],
        color=ORANGE,
        linewidth=1.55,
        alpha=0.82,
        zorder=8,
    )


def conditional_martingale_figure():
    result = simulate_volatility_martingale()
    returns = result["returns"]
    prices = result["prices"]
    sigma = result["sigma"]
    diagnostics = martingale_diagnostics(returns)

    t0 = 170
    horizon = 36
    t1 = t0 + horizon
    time_price = np.arange(len(prices))
    time_ret = np.arange(1, len(prices))

    open_, high, low, close = build_ohlc(prices, seed=1701)
    x_candles = np.arange(1, len(prices))

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12.5, 8.2),
        gridspec_kw={"height_ratios": [2.35, 1.0]},
    )

    ax = axes[0]
    draw_price_ci_bands(ax, time_ret, prices, sigma)
    ax.axvspan(t0, t1, color=BROWN, alpha=0.12, linewidth=0, zorder=1)
    draw_candles(ax, x_candles, open_, high, low, close)
    draw_martingale_close(ax, time_price, prices, t0, t1)

    ax.axvline(t0, color=BROWN, linewidth=1.2, alpha=0.55, zorder=5)
    ax.axvline(t1, color=BROWN, linewidth=1.2, alpha=0.55, zorder=5)
    x_center = (t0 + t1) / 2
    ax.text(
        x_center,
        91.2,
        r"$E[P_{t+h}\mid\mathcal{F}_t]=P_t$",
        color=ORANGE,
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.86, "edgecolor": "none"},
    )

    ax.set_title("Panel A — Price and conditional forecast", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Synthetic price")
    ax.set_xlim(25, len(prices) - 1)
    ax.scatter(
        [t0, t1],
        [prices[t0], prices[t1]],
        color=RED,
        edgecolor="white",
        linewidth=1.3,
        s=70,
        zorder=10,
    )
    ax.text(
        t0,
        -0.085,
        r"$t$",
        transform=ax.get_xaxis_transform(),
        color=BROWN,
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="top",
        clip_on=False,
    )
    ax.text(
        t1,
        -0.085,
        r"$t+h$",
        transform=ax.get_xaxis_transform(),
        color=BROWN,
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="top",
        clip_on=False,
    )
    ci_legend(ax, loc="upper left")

    ax = axes[1]
    draw_return_ci_bands(ax, time_ret, sigma)
    ax.axvspan(t0, t1, color=BROWN, alpha=0.12, linewidth=0, zorder=1)
    ax.plot(time_ret, returns, color=ORANGE, linewidth=0.92, zorder=6)
    cond = (time_ret > t0) & (time_ret <= t1)
    ax.plot(time_ret[cond], returns[cond], color=BROWN, linewidth=1.18, alpha=0.88, zorder=7)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.axvline(t0, color=BROWN, linewidth=1.2, alpha=0.55)
    ax.axvline(t1, color=BROWN, linewidth=1.2, alpha=0.55)
    ax.set_title("Panel B — Returns", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Simple return")
    ax.set_xlim(25, len(prices) - 1)
    ci_legend(ax, loc="upper left")

    save_figure(fig, "fama_02_conditional_martingale")
    write_martingale_report(result, diagnostics, t0, t1)
    return result, diagnostics


def write_martingale_report(result, diagnostics, t0, t1):
    lines = [
        "# Diagnostics - Martingale with conditional volatility",
        "",
        "Generating model:",
        "",
        r"$P_t=P_{t-1}(1+r_t)$, with $E[r_t\mid\mathcal{F}_{t-1}]=0$ and time-varying conditional variance.",
        "",
        "The figure uses orange bands of 75%, 90%, 95% and 99% along the whole series,",
        "both for the price and for the returns. The brown window highlights the",
        "conditional interval between `t0` and `t1`; in that stretch, the conditional mean of the price",
        "stays anchored at `P_t`.",
        "",
        "## Configuration",
        "",
        f"- Seed: `{result['seed']}`.",
        f"- Start of the conditional interval: `{t0}`.",
        f"- End of the conditional interval: `{t1}`.",
        "",
        "## Tests",
        "",
        "| Diagnostic | Value | Interpretation |",
        "|---|---:|---|",
        f"| Mean of returns | {diagnostics['mean_return']:.5f} | close to zero in the simulation |",
        f"| Ljung-Box of returns, lag 20 | {format_pvalue(diagnostics['ljung_box_ret_lag20_p'])} | linear autocorrelation of returns |",
        f"| Ljung-Box of squared returns, lag 20 | {format_pvalue(diagnostics['ljung_box_ret2_lag20_p'])} | persistence of the magnitude/risk |",
        f"| ARCH-LM, lag 10 | {format_pvalue(diagnostics['arch_lm_lag10_p'])} | conditional heteroskedasticity |",
        "",
    ]
    (OUT_DIR / "fama_02_martingale_tests.md").write_text("\n".join(lines), encoding="utf-8")


def simulate_fair_game(seed=473, n=280):
    rng = np.random.default_rng(seed)
    time = np.arange(n)
    mu = -0.0075 + 0.000070 * time + 0.0018 * np.sin(2 * np.pi * (time - 18) / 118)
    sigma = np.full(n, 0.0065)
    sigma += 0.015 * np.exp(-0.5 * ((time - 74) / 13) ** 2)
    sigma += 0.019 * np.exp(-0.5 * ((time - 188) / 17) ** 2)
    sigma += 0.012 * np.exp(-0.5 * ((time - 232) / 11) ** 2)

    innovation = sigma * rng.normal(0.0, 1.0, size=n)
    innovation = np.clip(innovation, -0.09, 0.09)
    returns = mu + innovation

    realized_price = 100 * np.cumprod(1 + returns)
    expected_price = 100 * np.cumprod(1 + mu)
    realized_price = np.r_[100.0, realized_price]
    expected_price = np.r_[100.0, expected_price]

    return {
        "time": time,
        "returns": returns,
        "mu": mu,
        "innovation": innovation,
        "sigma": sigma,
        "realized_price": realized_price,
        "expected_price": expected_price,
        "seed": seed,
    }


def fair_game_diagnostics(result):
    innovation = result["innovation"]
    mu = result["mu"]
    sigma = result["sigma"]
    mean_test = ttest_1samp(innovation, 0.0)
    lb_innov = acorr_ljungbox(innovation, lags=[20], return_df=True)
    lb_innov2 = acorr_ljungbox(innovation**2, lags=[20], return_df=True)
    arch_lm = het_arch(innovation, nlags=10)
    corr_mu = pearsonr(innovation, mu)
    corr_sigma = pearsonr(innovation, sigma)
    corr_abs_sigma = pearsonr(np.abs(innovation), sigma)
    return {
        "mean_innovation": float(np.mean(innovation)),
        "zero_mean_test_p": float(mean_test.pvalue),
        "ljung_box_innov_lag20_p": float(lb_innov["lb_pvalue"].iloc[-1]),
        "ljung_box_innov2_lag20_p": float(lb_innov2["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "corr_innov_mu": float(corr_mu.statistic),
        "corr_innov_mu_p": float(corr_mu.pvalue),
        "corr_innov_sigma": float(corr_sigma.statistic),
        "corr_innov_sigma_p": float(corr_sigma.pvalue),
        "corr_abs_innov_sigma": float(corr_abs_sigma.statistic),
        "corr_abs_innov_sigma_p": float(corr_abs_sigma.pvalue),
    }


def draw_fair_game_close(ax, time, ts, t0, t1, color=GREEN):
    ax.plot(time[: t0 + 1], ts[: t0 + 1], color=color, linewidth=1.85, alpha=0.93, zorder=8)
    ax.plot(time[t0 : t1 + 1], ts[t0 : t1 + 1], color=BROWN, linewidth=2.2, alpha=0.92, zorder=9)
    ax.plot(time[t1:], ts[t1:], color=color, linewidth=1.55, alpha=0.84, zorder=8)


def fair_game_figure():
    result = simulate_fair_game()
    diagnostics = fair_game_diagnostics(result)

    returns = result["returns"]
    mu = result["mu"]
    innovation = result["innovation"]
    sigma = result["sigma"]
    price = result["realized_price"]
    expected_price = result["expected_price"]

    time_price = np.arange(len(price))
    time_ret = np.arange(1, len(price))

    open_, high, low, close = build_ohlc(price, seed=3303)
    x_candles = np.arange(1, len(price))

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12.5, 8.9),
        gridspec_kw={"height_ratios": [1.70, 1.0, 1.0]},
    )

    ax = axes[0]
    draw_candles(ax, x_candles, open_, high, low, close)
    ax.plot(
        time_price,
        price,
        color=LIGHT_GREEN,
        linewidth=1.65,
        alpha=0.88,
        zorder=8,
        label="realized price",
    )
    ax.plot(
        time_price,
        expected_price,
        color="white",
        linewidth=6.2,
        linestyle=(0, (10, 4)),
        alpha=0.95,
        zorder=10,
    )
    ax.plot(
        time_price,
        expected_price,
        color=DARK_GREEN,
        linewidth=3.6,
        linestyle=(0, (10, 4)),
        alpha=0.98,
        zorder=11,
        label=r"expected trend",
    )
    ax.set_title("Panel A — Price and expected trend", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Synthetic price")
    ax.set_xlim(25, len(price) - 1)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.90)

    ax = axes[1]
    ax.plot(
        time_ret,
        returns,
        color=LIGHT_GREEN,
        linewidth=0.95,
        alpha=0.88,
        zorder=6,
        label="realized return",
    )
    ax.plot(
        time_ret,
        mu,
        color="white",
        linewidth=5.8,
        linestyle=(0, (10, 4)),
        alpha=0.92,
        zorder=8,
    )
    ax.plot(
        time_ret,
        mu,
        color=DARK_GREEN,
        linewidth=3.5,
        linestyle=(0, (10, 4)),
        zorder=9,
        label=r"$E[r_t\mid\mathcal{F}_{t-1}]=\mu_t$",
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(r"Panel B — Returns and $\mu_t$", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Simple return")
    ax.set_xlim(25, len(price) - 1)
    ax.set_ylim(-0.055, 0.060)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.90)

    ax = axes[2]
    zeros = np.zeros_like(innovation)
    draw_return_bands(ax, time_ret, zeros, sigma, GREEN)
    ax.vlines(time_ret, zeros, innovation, color=GREEN, linewidth=0.78, alpha=0.48, zorder=6)
    ax.scatter(
        time_ret,
        innovation,
        color=DARK_GREEN,
        s=9,
        alpha=0.68,
        linewidth=0,
        zorder=7,
    )
    ax.axhline(0, color=DARK_GREEN, linewidth=1.9, alpha=0.92)
    ax.set_title("Panel C — Forecast error", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Error/innovation")
    ax.set_xlim(25, len(price) - 1)
    ax.set_ylim(-0.080, 0.080)
    green_error_ci_legend(ax, loc="upper left")

    save_figure(fig, "fama_03_fair_game_innovation")
    write_fair_game_report(result, diagnostics)
    return result, diagnostics


def write_fair_game_report(result, diagnostics):
    lines = [
        "# Diagnostics - Fair Game with trend and time-varying risk",
        "",
        "Generating model:",
        "",
        r"$r_t=\mu_t+\varepsilon_t$, with $\mu_t=E[r_t\mid\mathcal{F}_{t-1}]$ and $E[\varepsilon_t\mid\mathcal{F}_{t-1}]=0$.",
        "",
        "The figure allows a trend in the price, a time-varying expected return and a time-varying volatility.",
        "The Fair Game property is evaluated on the innovation: after removing the expected",
        "component, the forecast error stays centered at zero and without relevant linear",
        "predictability.",
        "",
        "## Configuration",
        "",
        f"- Seed: `{result['seed']}`.",
        "- The expected path is generated by `mu_t`, a time-varying conditional mean.",
        "- The green bands of the error use the conditional volatility `sigma_t`.",
        "",
        "## Tests",
        "",
        "| Diagnostic | Value | Interpretation |",
        "|---|---:|---|",
        f"| Mean of the innovation | {diagnostics['mean_innovation']:.5f} | sample estimate of the mean error |",
        f"| t test, mean of the innovation = 0 | {format_pvalue(diagnostics['zero_mean_test_p'])} | does not reject a zero-mean error |",
        f"| Ljung-Box of the innovation, lag 20 | {format_pvalue(diagnostics['ljung_box_innov_lag20_p'])} | linear predictability of the innovation |",
        f"| Correlation innovation vs. expected return | {diagnostics['corr_innov_mu']:.3f} (p={format_pvalue(diagnostics['corr_innov_mu_p'])}) | innovation not explained by the expected component |",
        f"| Correlation innovation vs. volatility | {diagnostics['corr_innov_sigma']:.3f} (p={format_pvalue(diagnostics['corr_innov_sigma_p'])}) | conditional mean does not depend on risk |",
        f"| Ljung-Box of the squared innovation, lag 20 | {format_pvalue(diagnostics['ljung_box_innov2_lag20_p'])} | dependence of the magnitude/risk allowed |",
        f"| ARCH-LM of the innovation, lag 10 | {format_pvalue(diagnostics['arch_lm_lag10_p'])} | conditional heteroskedasticity allowed |",
        f"| Correlation |innovation| vs. volatility | {diagnostics['corr_abs_innov_sigma']:.3f} (p={format_pvalue(diagnostics['corr_abs_innov_sigma_p'])}) | volatility clusters |",
        "",
    ]
    (OUT_DIR / "fama_03_fair_game_tests.md").write_text("\n".join(lines), encoding="utf-8")


def ar1_coefficient(ts):
    ts = np.asarray(ts, dtype=float)
    centered = ts - np.mean(ts)
    x = centered[:-1]
    y = centered[1:]
    denominator = np.dot(x, x)
    if denominator <= 0:
        return 0.0
    return float(np.dot(x, y) / denominator)


def impulse_acf_diagnostic(ts, test_lags=20, lags_plot=40):
    ts = np.asarray(ts, dtype=float)
    acf_values = acf(ts, nlags=lags_plot, fft=False)
    squared_acf_values = acf(ts**2, nlags=lags_plot, fft=False)
    lb_series = acorr_ljungbox(ts, lags=[test_lags], return_df=True)
    lb_squared = acorr_ljungbox(ts**2, lags=[test_lags], return_df=True)
    return {
        "phi_ar1": ar1_coefficient(ts),
        "max_abs_acf_lag40": float(np.max(np.abs(acf_values[1:]))),
        "max_abs_acf2_lag40": float(np.max(np.abs(squared_acf_values[1:]))),
        "ljung_box_lag20_p": float(lb_series["lb_pvalue"].iloc[-1]),
        "ljung_box_squared_lag20_p": float(lb_squared["lb_pvalue"].iloc[-1]),
    }


def draw_manual_acf(ax, ts, color, title, lags=40, ylim=(-0.18, 0.62)):
    ts = np.asarray(ts, dtype=float)
    values = acf(ts, nlags=lags, fft=False)[1:]
    x = np.arange(1, lags + 1)
    ci = 1.96 / np.sqrt(len(ts))

    ax.axhspan(-ci, ci, color=color, alpha=0.12, linewidth=0, zorder=0)
    ax.vlines(x, 0, values, color=color, linewidth=1.1, alpha=0.55, zorder=2)
    ax.scatter(x, values, color=color, s=16, alpha=0.88, linewidth=0, zorder=3)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.set_xlim(0.5, lags + 0.5)
    ax.set_ylim(*ylim)


def draw_impulse(ax, ts, color, title, series_label, h_max=24):
    phi = ar1_coefficient(ts)
    h = np.arange(h_max + 1)
    series_impulse = np.array([phi**hi for hi in h])
    price_impulse = np.ones_like(h, dtype=float)

    ax.plot(
        h,
        price_impulse,
        color=color,
        linewidth=3.0,
        linestyle=(0, (8, 4)),
        alpha=0.96,
        label="impact on the price",
    )
    ax.plot(
        h,
        series_impulse,
        color=color,
        linewidth=1.75,
        marker="o",
        markersize=3.2,
        alpha=0.88,
        label=series_label,
    )
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.55)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("Response")
    ax.set_xlim(0, h_max)
    ax.set_ylim(-0.18, 1.16)
    ax.legend(loc="upper right", fontsize=7.7, framealpha=0.90)


def impulse_autocorrelation_figure(rw, martingale, fair_game):
    data = [
        {
            "name": "Random Walk",
            "subtitle": "i.i.d. returns",
            "series_color": BLUE,
            "test_series": rw["returns"],
            "plot_series": rw["returns"],
            "plot_label": r"return $r_t$",
            "test_label": r"return $r_t$",
        },
        {
            "name": "Martingale",
            "subtitle": "fair direction, clustered risk",
            "series_color": ORANGE,
            "test_series": martingale["returns"],
            "plot_series": martingale["returns"],
            "plot_label": r"return $r_t$",
            "test_label": r"return $r_t$",
        },
        {
            "name": "Fair Game",
            "subtitle": "expected trend + fair error",
            "series_color": GREEN,
            "test_series": fair_game["innovation"],
            "plot_series": fair_game["returns"],
            "mu": fair_game["mu"],
            "plot_label": r"return $r_t$",
            "test_label": r"error $\varepsilon_t$",
        },
    ]

    diagnostics = {
        item["name"]: impulse_acf_diagnostic(item["test_series"]) for item in data
    }

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(16.0, 9.4),
        gridspec_kw={"width_ratios": [1.25, 1.0, 1.0, 1.0]},
    )

    for line, item in enumerate(data):
        color = item["series_color"]
        test_series = item["test_series"]
        plot_series = item["plot_series"]
        time = np.arange(1, len(plot_series) + 1)

        ax = axes[line, 0]
        ax.plot(time, plot_series, color=color, linewidth=0.95, alpha=0.88, label=item["plot_label"])
        if item["name"] == "Fair Game":
            ax.plot(
                time,
                item["mu"],
                color=DARK_GREEN,
                linewidth=2.65,
                linestyle=(0, (8, 4)),
                alpha=0.96,
                label=r"$\mu_t$",
            )
        ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
        ax.set_title(f"{item['name']}: {item['subtitle']}", fontweight="bold")
        ax.set_xlabel("Time")
        ax.set_ylabel("Return/error")
        ax.set_xlim(25, len(plot_series))
        ax.legend(loc="upper left", fontsize=7.7, framealpha=0.90)

        ax = axes[line, 1]
        draw_impulse(
            ax,
            test_series,
            color,
            "Response to the shock",
            item["test_label"],
        )

        ax = axes[line, 2]
        acf_title = "ACF: return" if item["name"] != "Fair Game" else "ACF: error"
        draw_manual_acf(ax, test_series, color, acf_title)

        ax = axes[line, 3]
        acf2_title = "ACF: return²" if item["name"] != "Fair Game" else "ACF: error²"
        draw_manual_acf(ax, test_series**2, color, acf2_title, ylim=(-0.18, 0.78))

    fig.suptitle(
        "Fama hierarchy: impulse, autocorrelation and visual tests",
        fontsize=15,
        fontweight="bold",
    )
    save_figure(fig, "fama_04_impulse_autocorrelation")
    write_impulse_autocorrelation_report(diagnostics)
    return diagnostics


def write_impulse_autocorrelation_report(diagnostics):
    lines = [
        "# Diagnostics - Impulse and autocorrelation in the Fama hierarchy",
        "",
        "The figure uses the same synthetic series as the three previous plots:",
        "",
        "- Random Walk: returns of the series with bowl and breakout.",
        "- Martingale: returns with time-varying conditional volatility.",
        "- Fair Game: innovation after removing the expected return `mu_t`.",
        "",
        "The impulse column shows two kinds of memory: the cumulative impact on the price",
        "and the directional response of the return/error. The ACF columns show the",
        "linear predictability of the direction and of the magnitude.",
        "",
        "## Tests",
        "",
        "| Definition | Tested series | AR(1) | Ljung-Box Q(20) | Ljung-Box Q(20) of series² | Largest abs. ACF | Largest abs. ACF² |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    tested_series = {
        "Random Walk": "returns",
        "Martingale": "returns",
        "Fair Game": "innovations",
    }
    for name, diag in diagnostics.items():
        lines.append(
            "| "
            + f"{name} | {tested_series[name]} | "
            + f"{diag['phi_ar1']:.3f} | "
            + f"{format_pvalue(diag['ljung_box_lag20_p'])} | "
            + f"{format_pvalue(diag['ljung_box_squared_lag20_p'])} | "
            + f"{diag['max_abs_acf_lag40']:.3f} | "
            + f"{diag['max_abs_acf2_lag40']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Expected reading:",
            "",
            "- Random Walk: low autocorrelation in returns and in squared returns.",
            "- Martingale: low directional autocorrelation, but strong autocorrelation in the magnitude.",
            "- Fair Game: after removing `mu_t`, the innovation remains without directional memory; the magnitude can still have clusters.",
            "",
        ]
    )
    (OUT_DIR / "fama_04_impulse_autocorrelation_tests.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def acf_hierarchy_diagnostics(rw, martingale, fair_game):
    series = {
        "Random Walk": {
            "direction": rw["returns"],
            "magnitude": rw["returns"] ** 2,
            "direction_series": "returns",
            "magnitude_series": "returns^2",
        },
        "Martingale": {
            "direction": martingale["returns"],
            "magnitude": martingale["returns"] ** 2,
            "direction_series": "returns",
            "magnitude_series": "returns^2",
        },
        "Fair Game": {
            "direction": fair_game["returns"],
            "magnitude": fair_game["innovation"],
            "direction_series": "return before removing mu_t",
            "magnitude_series": "innovations",
            "innovation2": fair_game["innovation"] ** 2,
        },
    }
    diagnostics = {}
    for name, item in series.items():
        lb_direction = acorr_ljungbox(item["direction"], lags=[20], return_df=True)
        lb_magnitude = acorr_ljungbox(item["magnitude"], lags=[20], return_df=True)
        record = {
            "direction_series": item["direction_series"],
            "magnitude_series": item["magnitude_series"],
            "ljung_direction_p": float(lb_direction["lb_pvalue"].iloc[-1]),
            "ljung_magnitude_p": float(lb_magnitude["lb_pvalue"].iloc[-1]),
        }
        if name == "Fair Game":
            lb_innovation2 = acorr_ljungbox(item["innovation2"], lags=[20], return_df=True)
            record["ljung_innovation2_p"] = float(lb_innovation2["lb_pvalue"].iloc[-1])
        diagnostics[name] = record
    return diagnostics


def acf_hierarchy_figure(rw, martingale, fair_game):
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.0))
    lags = 40

    # Random Walk
    time_rw = np.arange(1, len(rw["returns"]) + 1)
    ax = axes[0, 0]
    ax.plot(time_rw, rw["returns"], color=BLUE, linewidth=0.90, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel A — Random walk", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Return")
    ax.set_xlim(0, len(rw["returns"]))

    draw_manual_acf(
        axes[0, 1],
        rw["returns"],
        BLUE,
        "Panel B — ACF of returns",
        lags=lags,
        ylim=(-0.16, 0.52),
    )
    draw_manual_acf(
        axes[0, 2],
        rw["returns"] ** 2,
        BLUE,
        "Panel C — ACF of returns²",
        lags=lags,
        ylim=(-0.16, 0.52),
    )

    # Martingale
    time_m = np.arange(1, len(martingale["returns"]) + 1)
    ax = axes[1, 0]
    ax.plot(time_m, martingale["returns"], color=ORANGE, linewidth=0.95, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel D — Martingale", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Return")
    ax.set_xlim(0, len(martingale["returns"]))

    draw_manual_acf(
        axes[1, 1],
        martingale["returns"],
        ORANGE,
        "Panel E — ACF of returns",
        lags=lags,
        ylim=(-0.16, 0.52),
    )
    draw_manual_acf(
        axes[1, 2],
        martingale["returns"] ** 2,
        ORANGE,
        "Panel F — ACF of returns²",
        lags=lags,
        ylim=(-0.16, 0.62),
    )

    # Fair Game
    time_fg = np.arange(1, len(fair_game["returns"]) + 1)
    ax = axes[2, 0]
    ax.plot(
        time_fg,
        fair_game["returns"],
        color=GRAY,
        linewidth=0.92,
        alpha=0.52,
        label=r"return $r_t$",
    )
    ax.plot(
        time_fg,
        fair_game["mu"],
        color=DARK_GREEN,
        linewidth=2.45,
        linestyle=(0, (8, 4)),
        alpha=0.96,
        label=r"expected component $\mu_t$",
    )
    ax.plot(
        time_fg,
        fair_game["innovation"],
        color=GREEN,
        linewidth=0.88,
        alpha=0.82,
        label=r"innovation $\varepsilon_t$",
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel G — Fair game", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Return/error")
    ax.set_xlim(0, len(fair_game["returns"]))
    ax.legend(loc="upper left", fontsize=7.7, framealpha=0.90)

    draw_manual_acf(
        axes[2, 1],
        fair_game["returns"],
        GRAY,
        "Panel H — ACF of the return with $\\mu_t$",
        lags=lags,
        ylim=(-0.28, 0.52),
    )
    draw_manual_acf(
        axes[2, 2],
        fair_game["innovation"],
        GREEN,
        "Panel I — ACF of the innovation $\\varepsilon_t$",
        lags=lags,
        ylim=(-0.16, 0.52),
    )

    save_figure(fig, "fama_04_acf_hierarchy")
    diagnostics = acf_hierarchy_diagnostics(rw, martingale, fair_game)
    write_acf_hierarchy_report(diagnostics)
    return diagnostics


def write_acf_hierarchy_report(diagnostics):
    lines = [
        "# Diagnostics - ACF in the Fama hierarchy",
        "",
        "The figure replicates the structure of the old ACF panel, now using the same synthetic series",
        "as the previous plots of the hierarchy.",
        "",
        "For the Random Walk and the Martingale, the visual reading is on the returns and on the squared returns.",
        "For the Fair Game, the panel first shows the return with the expected component `mu_t`; the test",
        "of the fair game property appears in the innovation `epsilon_t = r_t - mu_t`.",
        "",
        "## Ljung-Box Q(20)",
        "",
        "| Definition | Center panel | p-value | Right panel | p-value |",
        "|---|---|---:|---|---:|",
    ]
    for name, diag in diagnostics.items():
        lines.append(
            "| "
            + f"{name} | {diag['direction_series']} | {format_pvalue(diag['ljung_direction_p'])} | "
            + f"{diag['magnitude_series']} | {format_pvalue(diag['ljung_magnitude_p'])} |"
        )
    lines.extend(
        [
            "",
            "In the Fair Game, the raw return can carry predictable structure because it contains `mu_t`.",
            "The relevant restriction is that the remaining innovation shows no linear dependence.",
        ]
    )
    if "Fair Game" in diagnostics:
        lines.extend(
            [
                "",
                f"Ljung-Box Q(20) of the squared innovation in the Fair Game: {format_pvalue(diagnostics['Fair Game']['ljung_innovation2_p'])}.",
                "This preserves the possibility of volatility clusters even when the direction of the error remains fair.",
            ]
        )
    (OUT_DIR / "fama_04_acf_hierarchy_tests.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    rw = random_walk_bowl_figure()
    martingale, diag_martingale = conditional_martingale_figure()
    fair_game, diag_fair_game = fair_game_figure()
    diag_acf = acf_hierarchy_figure(rw, martingale, fair_game)
    diagnostics = rw["diagnostics"]
    print("Figure written to:", FIG_DIR / "fama_01_random_walk_bowl.png")
    print("Random Walk - main diagnostics:")
    print(f"  Ljung-Box returns lag 20 p={format_pvalue(diagnostics['ljung_box_ret_lag20_p'])}")
    print(f"  Ljung-Box returns^2 lag 20 p={format_pvalue(diagnostics['ljung_box_ret2_lag20_p'])}")
    print(f"  ARCH-LM lag 10 p={format_pvalue(diagnostics['arch_lm_lag10_p'])}")
    print(f"  ADF log price p={format_pvalue(diagnostics['adf_log_price_p'])}")
    print(f"  ADF returns p={format_pvalue(diagnostics['adf_returns_p'])}")
    print("Figure written to:", FIG_DIR / "fama_02_conditional_martingale.png")
    print("Martingale - main diagnostics:")
    print(f"  Mean of returns {diag_martingale['mean_return']:.5f}")
    print(f"  Ljung-Box returns lag 20 p={format_pvalue(diag_martingale['ljung_box_ret_lag20_p'])}")
    print(f"  Ljung-Box returns^2 lag 20 p={format_pvalue(diag_martingale['ljung_box_ret2_lag20_p'])}")
    print(f"  ARCH-LM lag 10 p={format_pvalue(diag_martingale['arch_lm_lag10_p'])}")
    print("Figure written to:", FIG_DIR / "fama_03_fair_game_innovation.png")
    print("Fair Game - main diagnostics:")
    print(f"  Mean of the innovation {diag_fair_game['mean_innovation']:.5f}")
    print(f"  t test zero mean p={format_pvalue(diag_fair_game['zero_mean_test_p'])}")
    print(f"  Ljung-Box innovation lag 20 p={format_pvalue(diag_fair_game['ljung_box_innov_lag20_p'])}")
    print(f"  Corr innovation vs expected return p={format_pvalue(diag_fair_game['corr_innov_mu_p'])}")
    print(f"  Corr innovation vs volatility p={format_pvalue(diag_fair_game['corr_innov_sigma_p'])}")
    print(f"  ARCH-LM innovation lag 10 p={format_pvalue(diag_fair_game['arch_lm_lag10_p'])}")
    print("Figure written to:", FIG_DIR / "fama_04_acf_hierarchy.png")
    print("ACF - Ljung-Box Q(20):")
    for name, diag in diag_acf.items():
        print(
            f"  {name}: center panel p={format_pvalue(diag['ljung_direction_p'])}; "
            f"right panel p={format_pvalue(diag['ljung_magnitude_p'])}"
        )


if __name__ == "__main__":
    main()
