# -*- coding: utf-8 -*-
"""paths.py — Single source of the project's paths.

Every script resolves data, results and outputs from here. If the layout changes, only this file
changes.

Usage in a script in any folder of the repository::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
    from paths import DATA_BTC, RES_MODEL, OUTPUTS

Rule: scripts READ from data/ and <topic>/results/ and WRITE only to outputs/ (not versioned).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root (common/ sits at the root)
COMMON = ROOT / "common"

# Data (versioned)
DATA = ROOT / "data"
DATA_BTC = DATA / "btc"                             # btc_1h_{TRAIN,TEST}.csv (1 h) and btc_5m_
DATA_SQUEEZES = DATA / "squeezes"                   # 15 news-reported squeezes: metadata/, 1h/, 5m/
DATA_SYNTHETIC = DATA / "synthetic"
DATA_EXTERNAL = DATA / "external"                   # Yahoo Finance, Hyperliquid
DATA_RAW = DATA / "raw"                             # Binance download cache (not versioned)

# Precomputed results, one folder per topic (read by the figure scripts)
RES_ECONOMICS = ROOT / "economics" / "results"
RES_EXPERIMENTS = ROOT / "experiments" / "results"
RES_MODEL = ROOT / "model" / "results"
RES_THEORY = ROOT / "theory" / "results"
REGIME_PROB = RES_MODEL / "smoothed_probabilities.csv"   # 1 h regime probabilities (HMM)

# Everything the scripts write (figures, preview PNGs, tables); not versioned
OUTPUTS = ROOT / "outputs"
OUTPUTS_JSON = OUTPUTS / "json"                     # numbers the figure scripts record

MPL_CACHE = OUTPUTS / ".matplotlib-cache"


def output_dir(sub: str) -> Path:
    """Output folder of a figure, inside outputs/ (created if missing)."""
    p = OUTPUTS / sub
    p.mkdir(parents=True, exist_ok=True)
    return p

