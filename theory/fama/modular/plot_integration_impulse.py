import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

from config import BLUE, OUT_DIR, PURPLE, GREEN, format_pvalue, save_figure


def adf_p(ts, regression="c"):
    return float(adfuller(np.asarray(ts, dtype=float), regression=regression, autolag="AIC")[1])


def stationary_return_with_memory(shocks, phi=0.72):
    returns = np.zeros_like(shocks, dtype=float)
    for t in range(1, len(shocks)):
        returns[t] = phi * returns[t - 1] + shocks[t]
    return returns


def draw_response(ax, response, color, title, label):
    h = np.arange(len(response))
    ax.plot(h, response, color=color, linewidth=2.8, marker="o", markersize=3.0, label=label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.55)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("Response")
    ax.set_xlim(0, h[-1])
    ax.legend(loc="upper right", fontsize=8, framealpha=0.90)


def make_integration_impulse_plot(series):
    fair_game = series["fair_game"]
    innovation = fair_game["innovation"] - np.mean(fair_game["innovation"])
    phi_i0 = 0.72

    return_i0 = stationary_return_with_memory(innovation, phi=phi_i0)
    log_price_i1 = np.log(fair_game["realized_price"])
    adjusted_return_i1 = fair_game["innovation"]
    trend_i2 = np.cumsum(np.cumsum(innovation))
    second_difference_i2 = np.diff(np.diff(trend_i2))

    h = np.arange(31)
    response_i0 = phi_i0**h
    response_i1 = np.ones_like(h, dtype=float)
    response_i2 = h + 1.0

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(14.8, 9.0),
        gridspec_kw={"width_ratios": [1.14, 1.0, 1.14]},
    )

    # I(0)
    time_i0 = np.arange(len(return_i0))
    ax = axes[0, 0]
    ax.plot(time_i0, return_i0, color=GREEN, linewidth=0.95)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel A — I(0) series", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Return")

    draw_response(
        axes[0, 1],
        response_i0,
        GREEN,
        "Panel B — Shock to I(0)",
        rf"$\phi^h$, $\phi={phi_i0:.2f}$",
    )
    axes[0, 1].set_ylim(-0.05, 1.08)

    ax = axes[0, 2]
    ax.plot(time_i0, return_i0, color=GREEN, linewidth=0.95)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel C — Level already stationary", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$r_t$")

    # I(1)
    time_i1 = np.arange(len(log_price_i1))
    time_ret = np.arange(1, len(log_price_i1))
    ax = axes[1, 0]
    ax.plot(time_i1, log_price_i1, color=BLUE, linewidth=1.25)
    ax.set_title("Panel D — I(1) series, log price", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$\log P_t$")

    draw_response(
        axes[1, 1],
        response_i1,
        BLUE,
        "Panel E — Shock to I(1)",
        "constant impact",
    )
    axes[1, 1].set_ylim(-0.05, 1.12)

    ax = axes[1, 2]
    ax.plot(time_ret, adjusted_return_i1, color=BLUE, linewidth=0.90)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(r"Panel F — $\Delta\log P_t-\mu_t$", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$\varepsilon_t$")

    # I(2)
    time_i2 = np.arange(len(trend_i2))
    ax = axes[2, 0]
    ax.plot(time_i2, trend_i2, color=PURPLE, linewidth=1.2)
    ax.set_title("Panel G — I(2) series", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$y_t=\sum\sum\varepsilon_t$")

    draw_response(
        axes[2, 1],
        response_i2,
        PURPLE,
        "Panel H — Shock to I(2)",
        r"$h+1$",
    )

    ax = axes[2, 2]
    ax.plot(np.arange(2, len(trend_i2)), second_difference_i2, color=PURPLE, linewidth=0.90)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(r"Panel I — $\Delta^2 y_t$", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$\Delta^2 y_t$")

    save_figure(fig, "fama_integration_impulse")

    diagnostics = {
        "I(0) stationary return": {
            "order": "I(0)",
            "adf_level_p": adf_p(return_i0),
            "adf_stationary_p": adf_p(return_i0),
            "stationary_series": "level",
        },
        "I(1) Fair Game/log price": {
            "order": "I(1)",
            "adf_level_p": adf_p(log_price_i1),
            "adf_stationary_p": adf_p(adjusted_return_i1),
            "stationary_series": "Delta log P_t - mu_t",
        },
        "I(2) stochastic trend": {
            "order": "I(2)",
            "adf_level_p": adf_p(trend_i2),
            "adf_first_difference_p": adf_p(np.diff(trend_i2)),
            "adf_stationary_p": adf_p(second_difference_i2),
            "stationary_series": "Delta^2 y_t",
        },
    }
    write_integration_report(diagnostics)
    return diagnostics


def write_integration_report(diagnostics):
    lines = [
        "# Diagnostics - I(0), I(1), I(2) and the memory of shocks",
        "",
        "The figure separates the intuition of integration from the Fama hierarchy. The ACF remains the",
        "main diagnostic of the difference between Random Walk, Martingale and Fair Game;",
        "here the focus is the memory of shocks by order of integration.",
        "",
        "| Series | Order | ADF level | Stationary series used | ADF stationary |",
        "|---|---|---:|---|---:|",
    ]
    for name, diag in diagnostics.items():
        lines.append(
            f"| {name} | {diag['order']} | {format_pvalue(diag['adf_level_p'])} | "
            f"{diag['stationary_series']} | {format_pvalue(diag['adf_stationary_p'])} |"
        )
    lines.extend(
        [
            "",
            "Reading:",
            "",
            "- I(0): the shock affects the stationary series and decays to zero.",
            "- I(1): the shock to the level remains; in the Fair Game, the relevant stationary series is `Delta log P_t - mu_t`.",
            "- I(2): the shock accumulates on the trend and produces a linear response; only the second difference becomes stationary again.",
        ]
    )
    if "I(2) stochastic trend" in diagnostics:
        p_d1 = diagnostics["I(2) stochastic trend"]["adf_first_difference_p"]
        lines.extend(
            [
                "",
                f"ADF of the first difference of the I(2): {format_pvalue(p_d1)}. It is not stationary yet; hence the second difference is necessary.",
            ]
        )
    (OUT_DIR / "fama_integration_impulse_tests.md").write_text("\n".join(lines), encoding="utf-8")
