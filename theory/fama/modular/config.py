from pathlib import Path
import os
import sys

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


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = OUTPUTS / "foundations" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Figures: outputs/foundations/, organized by section.
FIG_BASE = OUTPUTS / "foundations"
SECTION_BY_FIGURE = {
    "stationarity_acf": "memory",
    "acf_pacf_memory": "memory",
    "fama_pacf_signatures": "memory",
}


def figure_folder(base_name):
    folder = FIG_BASE / SECTION_BY_FIGURE.get(base_name, "fama")
    folder.mkdir(parents=True, exist_ok=True)
    return folder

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
ORANGE = "#ff7f0e"
PURPLE = "#7b3f98"
GRAY = "#444444"
LIGHT_GRAY = "#888888"


def format_pvalue(value):
    if value is None or not np.isfinite(value):
        return "n/a"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def save_figure(fig, base_name):
    folder = figure_folder(base_name)
    for ext, dpi in (("pdf", 300), ("png", 180)):
        fig.savefig(folder / f"{base_name}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
