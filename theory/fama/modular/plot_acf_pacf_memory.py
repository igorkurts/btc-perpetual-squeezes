import numpy as np
from statsmodels.tsa.stattools import acf, pacf

from config import FIG_BASE, ORANGE, OUT_DIR, PURPLE, GREEN
import matplotlib.pyplot as plt


FIG_DIR = FIG_BASE / "memory"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def simulate_ar1(shocks, phi):
    y = np.zeros_like(shocks, dtype=float)
    for t in range(1, len(shocks)):
        y[t] = phi * y[t - 1] + shocks[t]
    return y


def simulate_ma1(shocks, theta):
    y = np.zeros_like(shocks, dtype=float)
    y[0] = shocks[0]
    for t in range(1, len(shocks)):
        y[t] = shocks[t] + theta * shocks[t - 1]
    return y


def sample_acf_pacf(ts, lags):
    ts = np.asarray(ts, dtype=float)
    ts = (ts - np.mean(ts)) / np.std(ts)
    return (
        acf(ts, nlags=lags, fft=False)[1:],
        pacf(ts, nlags=lags, method="ywmle")[1:],
    )


def draw_correlogram(ax, values, color, title, band, lags=12):
    x = np.arange(1, lags + 1)
    ax.axhspan(-band, band, color=color, alpha=0.12, linewidth=0, zorder=0)
    ax.vlines(x, 0, values, color=color, linewidth=1.1, alpha=0.55, zorder=2)
    ax.scatter(x, values, color=color, s=16, alpha=0.88, linewidth=0, zorder=3)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.set_xlim(0.5, lags + 0.5)
    ax.set_ylim(-0.38, 1.02)
    ax.set_xticks([1, 4, 8, 12])


def save_figure(fig):
    for ext, dpi in (("pdf", 300), ("png", 180)):
        fig.savefig(FIG_DIR / f"acf_pacf_memory.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_report(phi, theta, diagnostics):
    lines = [
        "# Diagnostics - ACF/PACF of AR(1), MA(1) and the unit-root process",
        "",
        f"- AR(1): phi = {phi:.2f}. ACF decays; PACF cuts off after lag 1.",
        f"- MA(1): theta = {theta:.2f}. ACF cuts off after lag 1; PACF decays.",
        "- Unit root: sample ACF/PACF in the level, used as a warning of nonstationarity.",
        "- Confidence band: +/- 1.96/sqrt(n), with n = 700.",
        "",
        "| Process | ACF(1) | PACF(1) | Interpretation |",
        "|---|---:|---:|---|",
    ]
    for name, diag in diagnostics.items():
        lines.append(f"| {name} | {diag['acf1']:.3f} | {diag['pacf1']:.3f} | {diag['reading']} |")
    (OUT_DIR / "fama_acf_pacf_memory_tests.md").write_text("\n".join(lines), encoding="utf-8")


def make_acf_pacf_memory_plot():
    lags = 12
    phi = 0.72
    theta = 0.90
    n = 700
    burn = 300
    band = 1.96 / np.sqrt(n)

    rng = np.random.default_rng(20260601)
    ar1 = simulate_ar1(rng.normal(0.0, 1.0, size=n + burn), phi)[burn:]
    ma1 = simulate_ma1(rng.normal(0.0, 1.0, size=n + burn), theta)[burn:]
    unit_root = np.cumsum(rng.normal(0.0, 1.0, size=n))

    ar_acf, ar_pacf = sample_acf_pacf(ar1, lags=lags)
    ma_acf, ma_pacf = sample_acf_pacf(ma1, lags=lags)
    ur_acf, ur_pacf = sample_acf_pacf(unit_root, lags=lags)

    fig, axes = plt.subplots(3, 2, figsize=(11.8, 7.8), sharex=True, sharey=True)

    lines = [
        ("AR(1)", ar_acf, ar_pacf, GREEN, "Panel A — ACF of the AR(1)", "Panel B — PACF of the AR(1)"),
        ("MA(1)", ma_acf, ma_pacf, ORANGE, "Panel C — ACF of the MA(1)", "Panel D — PACF of the MA(1)"),
        ("Unit-root process", ur_acf, ur_pacf, PURPLE, "Panel E — ACF of the unit-root process", "Panel F — PACF of the unit-root process"),
    ]
    for i, (name, acf_vals, pacf_vals, color, acf_title, pacf_title) in enumerate(lines):
        draw_correlogram(axes[i, 0], acf_vals, color, acf_title, band, lags)
        draw_correlogram(axes[i, 1], pacf_vals, color, pacf_title, band, lags)

    fig.subplots_adjust(top=0.94, bottom=0.08, hspace=0.36, wspace=0.14)

    diagnostics = {
        "AR(1)": {"acf1": float(ar_acf[0]), "pacf1": float(ar_pacf[0]), "reading": "ACF decays; PACF cuts off"},
        "MA(1)": {"acf1": float(ma_acf[0]), "pacf1": float(ma_pacf[0]), "reading": "ACF cuts off; PACF decays"},
        "Unit root": {
            "acf1": float(ur_acf[0]),
            "pacf1": float(ur_pacf[0]),
            "reading": "persistence in the level; difference first",
        },
    }
    save_figure(fig)
    write_report(phi, theta, diagnostics)
    return diagnostics


if __name__ == "__main__":
    make_acf_pacf_memory_plot()
