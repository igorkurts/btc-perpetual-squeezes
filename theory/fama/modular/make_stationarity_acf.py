# -*- coding: utf-8 -*-
"""Makes the figure `memory/stationarity_acf` of ch. 3 (assumptions of weak stationarity and the ACF).

Minimal entry point for the function of the original modular pipeline, which made it together with the
others; here only this figure. Output: outputs/foundations/memory/stationarity_acf.pdf.
"""
from series_generators import generate_fama_series
from plot_stationarity_acf import make_stationarity_acf_plot

if __name__ == "__main__":
    make_stationarity_acf_plot(generate_fama_series())
