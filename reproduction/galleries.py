#!/usr/bin/env python3
"""Writes the figure gallery into the README of each topic (economics, theory, experiments, model).

Reads `reproduction/figure_manifest.csv` and replaces the block between `<!-- figures:start -->` and `<!-- figures:end -->`
of `<topic>/README.md` with a two-column table: preview (PNG from `<topic>/figures/png/`), title, link to the PDF
and to the script. Run after `reproduce.py --update-figures`:

    python reproduction/galleries.py           # writes
    python reproduction/galleries.py --check   # only checks whether the READMEs are up to date (does not write; exits with an error if not)
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THEMES = ("economics", "theory", "experiments", "model")

TITLES = {
    "introduction/silver_perp_trading_volume.pdf": "Silver: COMEX futures and the on-chain perpetual",
    "economics/continuous_futures.pdf": "Continuous series adjusted for the roll",
    "economics/funding_rate.pdf": "Funding rate: the perpetual and the spot",
    "economics/nearest_contract.pdf": "Nearest maturity and the roll jumps",
    "economics/slippage.pdf": "Slippage: the same order in different books",
    "economics/squeeze_schematic.pdf": "The squeeze, schematically",
    "economics/cme_futures_liquidity_2018.pdf": "CME futures and the 2017 to 2019 cycle",
    "squeezes/squeeze_events_2x2.pdf": "Four news-reported squeezes and the rule's cascades",
    "MLD/wold_state_forecast.pdf": "Wold decomposition: state and forecast",
    "fama/fama_01_random_walk_bowl.pdf": "Fama hierarchy: random walk",
    "fama/fama_02_conditional_martingale.pdf": "Fama hierarchy: martingale",
    "fama/fama_03_fair_game_innovation.pdf": "Fama hierarchy: fair game",
    "fama/fama_acf_hierarchy.pdf": "Fama hierarchy through the ACF",
    "fama/fama_integration_impulse.pdf": "Integration and impulse response",
    "memory/adf_kpss_guide.pdf": "ADF and KPSS tests",
    "memory/stationarity_acf.pdf": "Weak stationarity and the ACF",
    "memory/acf_pacf_memory.pdf": "Finite, geometric and permanent memory",
    "memory/wold_white_noise_acf.pdf": "Wold decomposition: white noise and the ACF",
    "descriptive/oi_decomposition.pdf": "From value to quantity: the deflated OI",
    "descriptive/squeeze_anatomy.pdf": "The signature of the squeeze",
    "descriptive/rule_in_practice.pdf": "The identification rule in practice",
    "descriptive/intensity_5min_catalog.pdf": "Occurrence and intensity at 5 minutes",
    "descriptive/risk_map.pdf": "The risk map",
    "descriptive/granularity.pdf": "The scale of the event: 5 minutes and 1 hour",
    "descriptive/volume_seasonality.pdf": "Calendar and memory",
    "descriptive/funding_window.pdf": "Funding and the direction of the cascade",
    "descriptive/funding_standardization.pdf": "Why standardize the funding",
    "descriptive/funding_white_noise.pdf": "The funding hour by hour",
    "descriptive/funding_rolling_corr.pdf": "The correlation day after day",
    "synthetic/convergence.pdf": "Synthetic: the direction is recovered in the base case",
    "synthetic/regime.pdf": "Synthetic: the intensity reveals the regime",
    "synthetic/direction_reversal.pdf": "Synthetic: the reversal of the direction",
    "model/direction_turning_point.pdf": "The direction, cascade by cascade",
    "model/funding_stationarity_focus.pdf": "The funding around the turning point",
    "model/qq_heatmap.pdf": "The tail of the residual",
    "model/squared_residual_acf.pdf": "The memory of the residual",
    "model/three_state_chain.pdf": "The three-state chain",
    "model/states_in_candles.pdf": "One hour of each state",
    "model/volatile_vs_cascade.pdf": "The volatile state and the cascade",
    "model/alarm.pdf": "The alarm",
    "model/squared_return_acf.pdf": "The memory of the squared return",
    "model/residual_qq_pit.pdf": "The residual of the Gaussian local level",
    "model/vbkalman_t_volatility.pdf": "The Student t corrects the shape",
    "model/linearization_noise.pdf": "The linearization noise",
    "PF/pf_1_initial_cloud.pdf": "Particle filter: the initial cloud",
    "PF/pf_2_weights.pdf": "Particle filter: the weights",
    "PF/pf_3_resampling.pdf": "Particle filter: resampling",
    "PF/pf_4_final_estimate.pdf": "Particle filter: the final estimate",
    "PF/pf_regime_switching.pdf": "Particle filter with regime switching",
    "PF/pf_boat.gif": "Animation: prediction, update and resampling",
    "PF/pf_regime.gif": "Animation: the filter with and without a regime",
    "nuts/nuts_1_cost_of_blindness.pdf": "NUTS: the cost of blindness",
    "nuts/nuts_2_tree_over_time.pdf": "NUTS: the tree over time",
    "nuts/nuts_3_emergency_brake.pdf": "NUTS: the emergency brake",
}


def cell(l: dict, theme: str) -> str:
    f = Path(l["file"]).relative_to(theme)                         # figures/<name>
    preview = f if f.suffix == ".gif" else f.parent / "png" / (f.stem + ".png")
    script = Path(l["script"]).relative_to(theme) if l["script"].startswith(theme + "/") else Path("..") / l["script"]
    ch = "appendix" if l["chapter"].lower().startswith("ap") else f"ch. {l['chapter']}"
    title = TITLES.get(l["figure"], Path(l["figure"]).stem)
    kind = "GIF" if f.suffix == ".gif" else "PDF"
    return (f"**{l['n']}. {title}** ({ch})<br>[![{title}]({preview.as_posix()})]({f.as_posix()})<br>"
            f"[{kind}]({f.as_posix()}) · script [`{script.as_posix()}`]({script.as_posix()})")


def gallery(rows: list[dict], theme: str) -> str:
    cells = [cell(l, theme) for l in rows]
    if len(cells) % 2:
        cells.append(" ")
    body = "\n".join(f"| {a} | {b} |" for a, b in zip(cells[0::2], cells[1::2]))
    return "| | |\n|---|---|\n" + body


def main() -> None:
    check = "--check" in sys.argv
    outdated = []
    with (ROOT / "reproduction" / "figure_manifest.csv").open(encoding="utf-8") as fh:
        man = list(csv.DictReader(fh))
    for theme in THEMES:
        rows = [l for l in man if l["file"].startswith(theme + "/") and l["state"] == "approved"]
        readme = ROOT / theme / "README.md"
        t = readme.read_text(encoding="utf-8")
        new = f"<!-- figures:start -->\n{gallery(rows, theme)}\n<!-- figures:end -->"
        t2, n = re.subn(r"<!-- figures:start -->.*?<!-- figures:end -->", lambda _: new, t, flags=re.S)
        assert n == 1, f"{readme}: markers not found"
        if check:
            ok = t2 == t
            outdated += [] if ok else [str(readme.relative_to(ROOT))]
            print(f"{readme.relative_to(ROOT)}: {len(rows)} figures; gallery {'up to date' if ok else 'OUTDATED'}")
        else:
            readme.write_text(t2, encoding="utf-8")
            print(f"{readme.relative_to(ROOT)}: {len(rows)} figures")
    if outdated:
        sys.exit(f"outdated galleries: {outdated} (run reproduction/galleries.py)")


if __name__ == "__main__":
    main()
