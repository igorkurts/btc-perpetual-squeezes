import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import f_oneway, levene
from statsmodels.tsa.stattools import acf, kpss

from config import BLUE, GRAY, ORANGE, OUT_DIR, PURPLE, format_pvalue, save_figure


def generate_stationary_block(rng, size, lags=24):
    for _ in range(5000):
        block = rng.normal(0.0, 1.0, size)
        block = (block - np.mean(block)) / np.std(block)
        values = acf(block, nlags=lags, fft=False)[1:]
        if abs(values[0]) < 0.04 and np.max(np.abs(values)) < 0.16:
            return block
    return block


def build_constant_acf_base(rng, n, lags=24):
    size = n // 3
    block = generate_stationary_block(rng, size, lags=lags)
    return np.r_[block, -block[::-1], -block]


def ar1_by_regime(shocks, phis):
    n = len(shocks)
    cut = n // 3
    ts = np.zeros(n)
    for idx, phi in enumerate(phis):
        start = idx * cut
        end = (idx + 1) * cut if idx < 2 else n
        segment = np.zeros(end - start)
        shock_scale = np.sqrt(max(1 - phi**2, 0.01))
        segment_shocks = shocks[start:end] * shock_scale
        for t in range(1, len(segment)):
            segment[t] = phi * segment[t - 1] + segment_shocks[t]
        segment = (segment - np.mean(segment)) / np.std(segment)
        segment = np.clip(segment, -2.7, 2.7)
        segment = (segment - np.mean(segment)) / np.std(segment)
        ts[start:end] = segment
    return ts


def thirds_windows(ts):
    n = len(ts)
    return [
        ("start", 0, n // 3),
        ("middle", n // 3, 2 * n // 3),
        ("end", 2 * n // 3, n),
    ]


def parts(ts):
    return [ts[start:end] for _, start, end in thirds_windows(ts)]


def acfs_by_window(ts, lags=18):
    return [
        (label, acf(ts[start:end], nlags=lags, fft=False)[1:])
        for label, start, end in thirds_windows(ts)
    ]


def kpss_pvalue(ts):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(kpss(ts, regression="c", nlags="auto")[1])
        except Exception:
            return np.nan


def diagnose(ts):
    blocks = parts(ts)
    means = np.array([np.mean(block) for block in blocks])
    variances = np.array([np.var(block) for block in blocks])
    window_acfs = np.array([values for _, values in acfs_by_window(ts)])
    window_acf1s = window_acfs[:, 0]
    return {
        "kpss_p": kpss_pvalue(ts),
        "anova_mean_p": float(f_oneway(*blocks).pvalue),
        "levene_variance_p": float(levene(*blocks, center="median").pvalue),
        "mean_range": float(np.max(means) - np.min(means)),
        "variance_ratio": float(np.max(variances) / np.min(variances)),
        "window_acf1_range": float(np.max(window_acf1s) - np.min(window_acf1s)),
        "window_acf_dispersion": float(np.mean(np.std(window_acfs, axis=0))),
    }


def plot_window_bands(ax, color, n):
    for _, start, end in thirds_windows(np.zeros(n)):
        ax.axvspan(start, end, color=color, alpha=0.045, linewidth=0)


def draw_series(ax, ts, color, title, mean=None, scale=None, phis=None):
    time = np.arange(len(ts))
    ax.plot(time, ts, color=color, linewidth=0.95, alpha=0.92)
    if mean is not None:
        ax.plot(time, mean, color="black", linewidth=1.8, linestyle=(0, (7, 4)), alpha=0.68)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Series")


def draw_bars(ax, values, color, title, ylabel, line=None, ylim=None):
    labels = ["start", "middle", "end"]
    x = np.arange(len(labels))
    ax.bar(x, values, color=color, alpha=0.72, width=0.62)
    if line is not None:
        ax.axhline(line, color="black", linewidth=1.1, linestyle=(0, (5, 3)), alpha=0.68)
    ax.set_xticks(x, labels)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)


def draw_global_acf(ax, ts, color, title, lags=60, squared=False):
    target = ts**2 if squared else ts
    values = acf(target, nlags=lags, fft=False)[1:]
    x = np.arange(1, lags + 1)
    ci = 1.96 / np.sqrt(len(target))
    ax.axhspan(-ci, ci, color=color, alpha=0.12, linewidth=0)
    ax.vlines(x, 0, values, color=color, linewidth=1.15, alpha=0.58)
    ax.scatter(x, values, color=color, s=18, alpha=0.88, linewidth=0)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.set_xlim(0.5, lags + 0.5)
    ax.set_ylim(-0.24, 0.86)


def draw_window_acfs(ax, ts, color, title, lags=40):
    x = np.arange(1, lags + 1)
    styles = [("-", 0.95), ((0, (5, 3)), 0.88), ((0, (1.6, 2.2)), 0.88)]
    ci = 1.96 / np.sqrt(len(ts) // 3)
    ax.axhspan(-ci, ci, color=color, alpha=0.12, linewidth=0)
    for (label, values), (style, alpha) in zip(acfs_by_window(ts, lags), styles):
        ax.plot(x, values, color=color, linewidth=2.0, linestyle=style, marker="o", markersize=3.0, alpha=alpha, label=label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.set_xlim(1, lags)
    ax.set_ylim(-0.30, 0.95)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.90)


def make_stationarity_acf_plot(series):
    n = 480
    rng = np.random.default_rng(7)
    shocks = rng.normal(0.0, 1.0, n)
    base = build_constant_acf_base(rng, n)

    cut = n // 3
    broken_mean = np.r_[np.full(cut, -2.0), np.zeros(cut), np.full(n - 2 * cut, 2.0)]
    broken_scale = np.r_[np.full(cut, 0.45), np.ones(cut), np.full(n - 2 * cut, 2.2)]
    phis = (0.08, 0.50, 0.76)

    experiment_series = [
        {
            "name": "Stationary control",
            "violation": "none",
            "color": GRAY,
            "series": base,
            "series_title": "Panel A — Stationary control",
            "property_type": "acf1",
            "property_title": "Panel B — ACF(1) by window",
            "acf": "global",
            "acf_title": "Panel C — Global ACF",
        },
        {
            "name": "Nonconstant mean",
            "violation": "constant mean",
            "color": BLUE,
            "series": base + broken_mean,
            "mean": broken_mean,
            "series_title": "Panel D — Nonconstant mean",
            "property_type": "mean",
            "property_title": "Panel E — Mean by window",
            "acf": "global",
            "acf_title": "Panel F — Global ACF",
        },
        {
            "name": "Nonconstant variance",
            "violation": "constant variance",
            "color": ORANGE,
            "series": base * broken_scale,
            "scale": broken_scale,
            "series_title": "Panel G — Nonconstant variance",
            "property_type": "variance",
            "property_title": "Panel H — Variance by window",
            "acf": "squared",
            "acf_title": "Panel I — ACF of the magnitude",
        },
        {
            "name": "Autocovariance changes over time",
            "violation": "constant autocovariance",
            "color": PURPLE,
            "series": ar1_by_regime(shocks, phis),
            "phis": phis,
            "series_title": "Panel J — Nonconstant autocovariance",
            "property_type": "acf1",
            "property_title": "Panel K — ACF(1) by window",
            "acf": "windows",
            "acf_title": "Panel L — ACF by window",
        },
    ]

    fig, axes = plt.subplots(
        4,
        3,
        figsize=(15.2, 11.5),
        gridspec_kw={"width_ratios": [1.22, 0.88, 1.05]},
    )

    diagnostics = {}
    for line, item in enumerate(experiment_series):
        ts = item["series"]
        color = item["color"]
        blocks = parts(ts)
        means = np.array([np.mean(block) for block in blocks])
        variances = np.array([np.var(block) for block in blocks])
        acf1 = np.array([acf(block, nlags=1, fft=False)[1] for block in blocks])

        draw_series(
            axes[line, 0],
            ts,
            color,
            item["series_title"],
            mean=item.get("mean"),
            scale=item.get("scale"),
            phis=item.get("phis"),
        )
        if item["property_type"] == "mean":
            draw_bars(axes[line, 1], means, color, item["property_title"], "Mean", line=0)
        elif item["property_type"] == "variance":
            draw_bars(axes[line, 1], variances, color, item["property_title"], "Variance", line=np.mean(variances))
        else:
            ylim = (-0.08, 0.16) if item["violation"] == "none" else (0.0, 0.92)
            draw_bars(axes[line, 1], acf1, color, item["property_title"], "ACF(1)", line=np.mean(acf1), ylim=ylim)

        if item["acf"] == "global":
            draw_global_acf(axes[line, 2], ts, color, item["acf_title"])
        elif item["acf"] == "squared":
            draw_global_acf(axes[line, 2], ts, color, item["acf_title"], squared=True)
        else:
            draw_window_acfs(axes[line, 2], ts, color, item["acf_title"])

        diagnostics[item["name"]] = diagnose(ts)
        diagnostics[item["name"]]["violation"] = item["violation"]

    save_figure(fig, "stationarity_acf")
    write_stationarity_acf_report(diagnostics)
    return diagnostics


def write_stationarity_acf_report(diagnostics):
    lines = [
        "# Diagnostics - Assumptions of weak stationarity and the ACF",
        "",
        "The experiment starts from a single stationary base with a fixed local ACF(1).",
        "The first row is the weakly stationary control. In the following rows, only",
        "one property is altered at a time: mean, variance or autocovariance.",
        "In the first three cases, the range of the ACF(1) by window is locked at zero;",
        "thus, any visual persistence comes from the broken assumption, not from different",
        "local memory.",
        "",
        "| Series | Altered assumption | KPSS p-value | ANOVA means | Levene variances | Mean range | Variance ratio | ACF(1) range | ACF dispersion |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, diag in diagnostics.items():
        lines.append(
            f"| {name} | {diag['violation']} | {format_pvalue(diag['kpss_p'])} | "
            f"{format_pvalue(diag['anova_mean_p'])} | "
            f"{format_pvalue(diag['levene_variance_p'])} | "
            f"{diag['mean_range']:.3f} | "
            f"{diag['variance_ratio']:.2f} | "
            f"{diag['window_acf1_range']:.3f} | "
            f"{diag['window_acf_dispersion']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Reading:",
            "",
            "- If the mean changes, a global ACF computed with a single mean creates spurious persistence.",
            "- If the variance changes, the lagged products enter on different scales; the magnitude starts to carry structure.",
            "- If the autocovariance changes over time, the ACF by window shows that there is no single function of `h` for the whole sample.",
            "",
            "The figure of OLS versus the dynamic linear model should come later: there the question is no longer",
            "`which assumption was broken?` and becomes `do the residuals/innovations look like",
            "white noise after modeling the dynamic component?`.",
        ]
    )
    (OUT_DIR / "fama_stationarity_acf_tests.md").write_text("\n".join(lines), encoding="utf-8")
