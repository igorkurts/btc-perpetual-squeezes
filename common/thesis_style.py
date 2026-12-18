# -*- coding: utf-8 -*-
"""Thesis style: `common/figure_style.py` plus a few rcParams.
Serif, seaborn-whitegrid, grid only on y, top/right spines off, PDF 300 dpi + PNG 180 dpi, semantic palette (PALETTE)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from figure_style import apply_style, clean_axis, save_figure, PALETTE  # noqa: F401

def apply_thesis_style():
    apply_style()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": PALETTE["spine"], "axes.grid": True,
                         "axes.grid.axis": "y", "savefig.dpi": 300})
