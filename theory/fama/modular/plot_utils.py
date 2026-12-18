import numpy as np
from statsmodels.tsa.stattools import acf


def standardize(ts):
    ts = np.asarray(ts, dtype=float)
    sd = np.std(ts)
    if sd == 0:
        return ts - np.mean(ts)
    return (ts - np.mean(ts)) / sd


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


def draw_impulse(ax, response, color, title, label):
    h = np.arange(len(response))
    ax.plot(h, response, color=color, linewidth=2.7, marker="o", markersize=3.0, label=label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.55)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("Response")
    ax.set_xlim(0, len(response) - 1)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.90)
