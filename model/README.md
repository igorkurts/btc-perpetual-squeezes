# model/

The model of the thesis applied to the real BTCUSDT data (chapter 4): the direction of the squeeze from the funding, the residuals of the hourly model, the three-state regime at 5 minutes (calm, intense and volatile) and the stochastic volatility. There are 12 figures.

| Folder | Contents |
|---|---|
| [`figures/`](figures/) | the 12 approved figures, in PDF; PNG previews in `figures/png/` |
| [`direction/`](direction/) | `direction_catalog.py`: the direction (Test A) on the 15 news-reported squeezes, the 12 corrected squeezes and the cascades of the catalog; `funding_stationarity_focus.py`: the funding around the phase turning point of 10 Jul 2025 |
| [`residuals/`](residuals/) | the ACF of the squared residual of the hourly model |
| [`regime/`](regime/) | the three-state chain at 5 min: the volatile state × the cascades and the alarm. `rbpf_shared_hmm3.py` has the shared functions |
| [`volatility/`](volatility/) | ACF of r², PIT of the residual, VB-Kalman-t, linearization noise and `pf_volatility_diagnostics.py`, the volatility particle filter on real data (out-of-sample log-likelihood 18,776.7; φ 0.956; γ 0.079; Ljung-Box of z² 0.501) |
| `fig_direction_residuals_regime.py` | the figures of the direction around the turning point, of the residuals by decile, of the three-state chain and of one hour of each state |
| [`results/`](results/) | the precomputed results that the figures read: the three-state chain (`hmm3_volatile.json`, filtered probabilities in `probabilities_hmm3_volatile_5m.csv.gz`), the direction (`direction_catalog.json`), the tables of the particle filter, the residuals of the local level and of the VB-Kalman-t and the probabilities of the 1 h regime |

**Estimation.** The three-state chain and the cascade catalog are used as precomputed results (the estimation scripts are not in the repository). `direction_catalog.py` and `pf_volatility_diagnostics.py` rebuild their results from start to finish, and the model notebook checks that they are byte-identical to those in `results/`. The figure scripts only read `results/`, with one declared exception: `fig_direction_residuals_regime.py` (figure `qq_heatmap`) re-estimates σε and ση by maximum likelihood on the training sample.

The notebooks [Market and data](../notebooks/01_market_and_data.ipynb), [Theory](../notebooks/02_theory.ipynb), [Results](../notebooks/03_results.ipynb) explain these figures in the order of the thesis.

## Figures

Click a preview to open the PDF. The number is the row in the [manifest](../reproduction/figure_manifest.csv).

<!-- figures:start -->
| | |
|---|---|
| **33. The direction, cascade by cascade** (ch. 4)<br>[![The direction, cascade by cascade](figures/png/direction_turning_point.png)](figures/direction_turning_point.pdf)<br>[PDF](figures/direction_turning_point.pdf) · script [`fig_direction_residuals_regime.py`](fig_direction_residuals_regime.py) | **34. The funding around the turning point** (ch. 4)<br>[![The funding around the turning point](figures/png/funding_stationarity_focus.png)](figures/funding_stationarity_focus.pdf)<br>[PDF](figures/funding_stationarity_focus.pdf) · script [`direction/funding_stationarity_focus.py`](direction/funding_stationarity_focus.py) |
| **35. The tail of the residual** (ch. 4)<br>[![The tail of the residual](figures/png/qq_heatmap.png)](figures/qq_heatmap.pdf)<br>[PDF](figures/qq_heatmap.pdf) · script [`fig_direction_residuals_regime.py`](fig_direction_residuals_regime.py) | **36. The memory of the residual** (ch. 4)<br>[![The memory of the residual](figures/png/squared_residual_acf.png)](figures/squared_residual_acf.pdf)<br>[PDF](figures/squared_residual_acf.pdf) · script [`residuals/direction_residual_diagnostics.py`](residuals/direction_residual_diagnostics.py) |
| **37. The three-state chain** (ch. 4)<br>[![The three-state chain](figures/png/three_state_chain.png)](figures/three_state_chain.pdf)<br>[PDF](figures/three_state_chain.pdf) · script [`fig_direction_residuals_regime.py`](fig_direction_residuals_regime.py) | **38. One hour of each state** (ch. 4)<br>[![One hour of each state](figures/png/states_in_candles.png)](figures/states_in_candles.pdf)<br>[PDF](figures/states_in_candles.pdf) · script [`fig_direction_residuals_regime.py`](fig_direction_residuals_regime.py) |
| **39. The volatile state and the cascade** (ch. 4)<br>[![The volatile state and the cascade](figures/png/volatile_vs_cascade.png)](figures/volatile_vs_cascade.pdf)<br>[PDF](figures/volatile_vs_cascade.pdf) · script [`regime/volatile_vs_cascade.py`](regime/volatile_vs_cascade.py) | **40. The alarm** (ch. 4)<br>[![The alarm](figures/png/alarm.png)](figures/alarm.pdf)<br>[PDF](figures/alarm.pdf) · script [`regime/alarm_example.py`](regime/alarm_example.py) |
| **41. The memory of the squared return** (ch. 4)<br>[![The memory of the squared return](figures/png/squared_return_acf.png)](figures/squared_return_acf.pdf)<br>[PDF](figures/squared_return_acf.pdf) · script [`volatility/squared_return_acf.py`](volatility/squared_return_acf.py) | **42. The residual of the Gaussian local level** (ch. 4)<br>[![The residual of the Gaussian local level](figures/png/residual_qq_pit.png)](figures/residual_qq_pit.pdf)<br>[PDF](figures/residual_qq_pit.pdf) · script [`volatility/residual_qq_pit.py`](volatility/residual_qq_pit.py) |
| **43. The Student t corrects the shape** (ch. 4)<br>[![The Student t corrects the shape](figures/png/vbkalman_t_volatility.png)](figures/vbkalman_t_volatility.pdf)<br>[PDF](figures/vbkalman_t_volatility.pdf) · script [`volatility/vbkalman_t_volatility.py`](volatility/vbkalman_t_volatility.py) | **44. The linearization noise** (ch. 4)<br>[![The linearization noise](figures/png/linearization_noise.png)](figures/linearization_noise.pdf)<br>[PDF](figures/linearization_noise.pdf) · script [`volatility/linearization_noise.py`](volatility/linearization_noise.py) |
<!-- figures:end -->
