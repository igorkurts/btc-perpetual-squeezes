import numpy as np
import matplotlib.pyplot as plt

from config import BLUE, GRAY, OUT_DIR, GREEN, DARK_GREEN, ORANGE, format_pvalue, save_figure
from plot_utils import draw_manual_acf
from diagnostics import ljung_diagnostic


def acf_hierarchy_diagnostics(series):
    rw = series["random_walk"]
    martingale = series["martingale"]
    fair_game = series["fair_game"]
    return {
        "Random Walk": {
            "center_panel": "returns",
            "right_panel": "returns^2",
            "p_center": ljung_diagnostic(rw["returns"]),
            "p_right": ljung_diagnostic(rw["returns"] ** 2),
        },
        "Martingale": {
            "center_panel": "returns",
            "right_panel": "returns^2",
            "p_center": ljung_diagnostic(martingale["returns"]),
            "p_right": ljung_diagnostic(martingale["returns"] ** 2),
        },
        "Fair Game": {
            "center_panel": "return before removing mu_t",
            "right_panel": "innovation",
            "p_center": ljung_diagnostic(fair_game["returns"]),
            "p_right": ljung_diagnostic(fair_game["innovation"]),
            "p_innovation2": ljung_diagnostic(fair_game["innovation"] ** 2),
        },
    }


def make_acfs_plot(series):
    rw = series["random_walk"]
    martingale = series["martingale"]
    fair_game = series["fair_game"]

    fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.0))
    lags = 40

    time_rw = np.arange(1, len(rw["returns"]) + 1)
    ax = axes[0, 0]
    ax.plot(time_rw, rw["returns"], color=BLUE, linewidth=0.90, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel A — Random walk", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Return")
    ax.set_xlim(0, len(rw["returns"]))
    draw_manual_acf(axes[0, 1], rw["returns"], BLUE, "Panel B — ACF of returns", lags=lags, ylim=(-0.16, 0.52))
    draw_manual_acf(axes[0, 2], rw["returns"] ** 2, BLUE, "Panel C — ACF of returns²", lags=lags, ylim=(-0.16, 0.52))

    time_m = np.arange(1, len(martingale["returns"]) + 1)
    ax = axes[1, 0]
    ax.plot(time_m, martingale["returns"], color=ORANGE, linewidth=0.95, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel D — Martingale", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Return")
    ax.set_xlim(0, len(martingale["returns"]))
    draw_manual_acf(axes[1, 1], martingale["returns"], ORANGE, "Panel E — ACF of returns", lags=lags, ylim=(-0.16, 0.52))
    draw_manual_acf(axes[1, 2], martingale["returns"] ** 2, ORANGE, "Panel F — ACF of returns²", lags=lags, ylim=(-0.16, 0.62))

    time_fg = np.arange(1, len(fair_game["returns"]) + 1)
    ax = axes[2, 0]
    ax.plot(time_fg, fair_game["returns"], color=GRAY, linewidth=0.92, alpha=0.52, label=r"return $r_t$")
    ax.plot(time_fg, fair_game["mu"], color=DARK_GREEN, linewidth=2.45, linestyle=(0, (8, 4)), alpha=0.96, label=r"expected component $\mu_t$")
    ax.plot(time_fg, fair_game["innovation"], color=GREEN, linewidth=0.88, alpha=0.82, label=r"innovation $\varepsilon_t$")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Panel G — Fair game", fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Return/error")
    ax.set_xlim(0, len(fair_game["returns"]))
    ax.legend(loc="upper left", fontsize=7.7, framealpha=0.90)
    draw_manual_acf(axes[2, 1], fair_game["returns"], GRAY, "Panel H — ACF of the return with $\\mu_t$", lags=lags, ylim=(-0.28, 0.52))
    draw_manual_acf(axes[2, 2], fair_game["innovation"], GREEN, "Panel I — ACF of the innovation $\\varepsilon_t$", lags=lags, ylim=(-0.16, 0.52))

    save_figure(fig, "fama_acf_hierarchy")

    diagnostics = acf_hierarchy_diagnostics(series)
    write_acfs_report(diagnostics)
    return diagnostics


def write_acfs_report(diagnostics):
    lines = [
        "# Diagnostics - ACF in the Fama hierarchy",
        "",
        "| Definition | Center panel | p-value | Right panel | p-value |",
        "|---|---|---:|---|---:|",
    ]
    for name, diag in diagnostics.items():
        lines.append(
            f"| {name} | {diag['center_panel']} | {format_pvalue(diag['p_center'])} | {diag['right_panel']} | {format_pvalue(diag['p_right'])} |"
        )
    lines.extend(
        [
            "",
            "In the Fair Game, the raw return can carry predictable structure because it contains `mu_t`.",
            "The relevant restriction is that the remaining innovation shows no linear dependence.",
        ]
    )
    if "Fair Game" in diagnostics:
        lines.append("")
        lines.append(
            f"Ljung-Box Q(20) of the squared innovation in the Fair Game: {format_pvalue(diagnostics['Fair Game']['p_innovation2'])}."
        )
    (OUT_DIR / "fama_acf_hierarchy_tests.md").write_text("\n".join(lines), encoding="utf-8")
