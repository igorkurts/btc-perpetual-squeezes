# economics/

The economic part of the thesis (chapters 1 and 2): derivatives, perpetual futures, funding, liquidity and the real squeezes. There are eight figures.

| Folder | Contents |
|---|---|
| [`figures/`](figures/) | the eight approved figures, in PDF; PNG previews in `figures/png/` |
| [`metals/`](metals/) | gold and silver: COMEX futures × on-chain perpetual (Hyperliquid), ch. 1. With `--offline`, it reads `data/external/`; without it, it downloads from Yahoo and Hyperliquid |
| [`derivatives/`](derivatives/) | teaching figures (maturity, roll, funding rate, slippage, squeeze) and the launch of the CME futures in 2017 and 2018 |
| [`squeezes/`](squeezes/) | the real squeezes at 1 h and 5 min (the 2×2 figure of ch. 2, with the rule's cascades). `squeezes_visual_audit.py` has the drawing functions that the 2×2 script uses |
| [`results/`](results/) | `metals_top_perp_volume_events.csv`, the days with the largest volume in the metals perpetuals (recorded output of the metals script) |

The notebooks [Market and data](../notebooks/01_market_and_data.ipynb), [Theory](../notebooks/02_theory.ipynb), [Results](../notebooks/03_results.ipynb) explain these figures in the order of the thesis.

## Figures

Click a preview to open the PDF. The number is the row in the [manifest](../reproduction/figure_manifest.csv).

<!-- figures:start -->
| | |
|---|---|
| **1. Silver: COMEX futures and the on-chain perpetual** (ch. 1)<br>[![Silver: COMEX futures and the on-chain perpetual](figures/png/silver_perp_trading_volume.png)](figures/silver_perp_trading_volume.pdf)<br>[PDF](figures/silver_perp_trading_volume.pdf) · script [`metals/metals_figure.py`](metals/metals_figure.py) | **2. Continuous series adjusted for the roll** (ch. 2)<br>[![Continuous series adjusted for the roll](figures/png/continuous_futures.png)](figures/continuous_futures.pdf)<br>[PDF](figures/continuous_futures.pdf) · script [`derivatives/derivatives_teaching_figures.py`](derivatives/derivatives_teaching_figures.py) |
| **3. Funding rate: the perpetual and the spot** (ch. 2)<br>[![Funding rate: the perpetual and the spot](figures/png/funding_rate.png)](figures/funding_rate.pdf)<br>[PDF](figures/funding_rate.pdf) · script [`derivatives/derivatives_teaching_figures.py`](derivatives/derivatives_teaching_figures.py) | **4. Nearest maturity and the roll jumps** (ch. 2)<br>[![Nearest maturity and the roll jumps](figures/png/nearest_contract.png)](figures/nearest_contract.pdf)<br>[PDF](figures/nearest_contract.pdf) · script [`derivatives/derivatives_teaching_figures.py`](derivatives/derivatives_teaching_figures.py) |
| **5. Slippage: the same order in different books** (ch. 2)<br>[![Slippage: the same order in different books](figures/png/slippage.png)](figures/slippage.pdf)<br>[PDF](figures/slippage.pdf) · script [`derivatives/derivatives_teaching_figures.py`](derivatives/derivatives_teaching_figures.py) | **6. The squeeze, schematically** (ch. 2)<br>[![The squeeze, schematically](figures/png/squeeze_schematic.png)](figures/squeeze_schematic.pdf)<br>[PDF](figures/squeeze_schematic.pdf) · script [`derivatives/derivatives_teaching_figures.py`](derivatives/derivatives_teaching_figures.py) |
| **7. CME futures and the 2017 to 2019 cycle** (ch. 2)<br>[![CME futures and the 2017 to 2019 cycle](figures/png/cme_futures_liquidity_2018.png)](figures/cme_futures_liquidity_2018.pdf)<br>[PDF](figures/cme_futures_liquidity_2018.pdf) · script [`derivatives/cme_futures_liquidity_2018.py`](derivatives/cme_futures_liquidity_2018.py) | **8. Four news-reported squeezes and the rule's cascades** (ch. 2)<br>[![Four news-reported squeezes and the rule's cascades](figures/png/squeeze_events_2x2.png)](figures/squeeze_events_2x2.pdf)<br>[PDF](figures/squeeze_events_2x2.pdf) · script [`squeezes/corrected_squeeze_events.py`](squeezes/corrected_squeeze_events.py) |
<!-- figures:end -->
