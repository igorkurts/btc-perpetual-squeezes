# experiments/

The empirical part of chapter 4 that comes before the model: the descriptive analysis of the squeezes with the BTCUSDT data, and the synthetic laboratory, in which the regime and the direction are known. There are 14 figures. The model is in [`model/`](../model/).

| Folder | Contents |
|---|---|
| [`figures/`](figures/) | the 14 approved figures, in PDF; PNG previews in `figures/png/` |
| [`descriptive/`](descriptive/) | OI deflation, anatomy of the squeeze, identification rule, intensity at 5 min, risk map, scale of the event, calendar and memory, funding (standardization, white noise, rolling correlation, accumulation window). `funding_stationarity.py` rebuilds the ADF and KPSS tables of the funding and the simulated critical values (about 13 min) |
| [`synthetic/`](synthetic/) | validation with synthetic data: convergence of the direction, regime from the intensity, and reversal. `canonical_synthetic.py` generates the synthetic dataset with the seeds of the thesis |
| [`results/`](results/) | the precomputed results that the figures read: the catalog of the rule's cascades (`cascade_catalog.csv`), the anchors of the intensity and of the calendar, the deflation table, the stationarity tables of the funding and, in `synthetic/`, the regime detection and the Monte Carlo runs of the synthetic data |

**Before running any script here**, run the data audit ([`reproduction/`](../reproduction/)).

**Conventions.** Contemporaneous alignment (t) in the diagnostics; *z* of the funding always causal (mean and standard deviation over the 720 h up to t−1); intensity in two parts, D_t = 1{drop·V > 0} and ι_t = log(drop·V_t) only when D_t = 1, with drop = max(−Δlog deflated OI, 0) (`common/canonical.py`: `drop_occurrence()` and `intensity()`).

The notebooks [Market and data](../notebooks/01_market_and_data.ipynb), [Theory](../notebooks/02_theory.ipynb), [Results](../notebooks/03_results.ipynb) explain these figures in the order of the thesis.

## Figures

Click a preview to open the PDF. The number is the row in the [manifest](../reproduction/figure_manifest.csv).

<!-- figures:start -->
| | |
|---|---|
| **19. From value to quantity: the deflated OI** (ch. 4)<br>[![From value to quantity: the deflated OI](figures/png/oi_decomposition.png)](figures/oi_decomposition.pdf)<br>[PDF](figures/oi_decomposition.pdf) · script [`descriptive/fig_deflation.py`](descriptive/fig_deflation.py) | **20. The signature of the squeeze** (ch. 4)<br>[![The signature of the squeeze](figures/png/squeeze_anatomy.png)](figures/squeeze_anatomy.pdf)<br>[PDF](figures/squeeze_anatomy.pdf) · script [`descriptive/fig_squeeze_anatomy.py`](descriptive/fig_squeeze_anatomy.py) |
| **21. The identification rule in practice** (ch. 4)<br>[![The identification rule in practice](figures/png/rule_in_practice.png)](figures/rule_in_practice.pdf)<br>[PDF](figures/rule_in_practice.pdf) · script [`descriptive/fig_rule_in_practice.py`](descriptive/fig_rule_in_practice.py) | **22. Occurrence and intensity at 5 minutes** (ch. 4)<br>[![Occurrence and intensity at 5 minutes](figures/png/intensity_5min_catalog.png)](figures/intensity_5min_catalog.pdf)<br>[PDF](figures/intensity_5min_catalog.pdf) · script [`descriptive/fig_intensity_catalog.py`](descriptive/fig_intensity_catalog.py) |
| **23. The risk map** (ch. 4)<br>[![The risk map](figures/png/risk_map.png)](figures/risk_map.pdf)<br>[PDF](figures/risk_map.pdf) · script [`descriptive/fig_risk_map.py`](descriptive/fig_risk_map.py) | **24. The scale of the event: 5 minutes and 1 hour** (ch. 4)<br>[![The scale of the event: 5 minutes and 1 hour](figures/png/granularity.png)](figures/granularity.pdf)<br>[PDF](figures/granularity.pdf) · script [`descriptive/fig_granularity.py`](descriptive/fig_granularity.py) |
| **25. Calendar and memory** (ch. 4)<br>[![Calendar and memory](figures/png/volume_seasonality.png)](figures/volume_seasonality.pdf)<br>[PDF](figures/volume_seasonality.pdf) · script [`descriptive/fig_seasonality.py`](descriptive/fig_seasonality.py) | **26. Funding and the direction of the cascade** (ch. 4)<br>[![Funding and the direction of the cascade](figures/png/funding_window.png)](figures/funding_window.pdf)<br>[PDF](figures/funding_window.pdf) · script [`descriptive/funding_figures_catalog.py`](descriptive/funding_figures_catalog.py) |
| **27. Why standardize the funding** (ch. 4)<br>[![Why standardize the funding](figures/png/funding_standardization.png)](figures/funding_standardization.pdf)<br>[PDF](figures/funding_standardization.pdf) · script [`descriptive/funding_figures.py`](descriptive/funding_figures.py) | **28. The funding hour by hour** (ch. 4)<br>[![The funding hour by hour](figures/png/funding_white_noise.png)](figures/funding_white_noise.pdf)<br>[PDF](figures/funding_white_noise.pdf) · script [`descriptive/funding_figures.py`](descriptive/funding_figures.py) |
| **29. The correlation day after day** (ch. 4)<br>[![The correlation day after day](figures/png/funding_rolling_corr.png)](figures/funding_rolling_corr.pdf)<br>[PDF](figures/funding_rolling_corr.pdf) · script [`descriptive/funding_figures.py`](descriptive/funding_figures.py) | **30. Synthetic: the direction is recovered in the base case** (ch. 4)<br>[![Synthetic: the direction is recovered in the base case](figures/png/convergence.png)](figures/convergence.pdf)<br>[PDF](figures/convergence.pdf) · script [`synthetic/final_figures.py`](synthetic/final_figures.py) |
| **31. Synthetic: the intensity reveals the regime** (ch. 4)<br>[![Synthetic: the intensity reveals the regime](figures/png/regime.png)](figures/regime.pdf)<br>[PDF](figures/regime.pdf) · script [`synthetic/final_figures.py`](synthetic/final_figures.py) | **32. Synthetic: the reversal of the direction** (ch. 4)<br>[![Synthetic: the reversal of the direction](figures/png/direction_reversal.png)](figures/direction_reversal.pdf)<br>[PDF](figures/direction_reversal.pdf) · script [`synthetic/fig_three_phases.py`](synthetic/fig_three_phases.py) |
<!-- figures:end -->
