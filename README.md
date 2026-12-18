**English** · [Português](https://github.com/igorkurts/dissertacao-squeezes-btc)

# Squeezes in Bitcoin perpetual futures

[![tests](https://github.com/igorkurts/btc-perpetual-squeezes/actions/workflows/tests.yml/badge.svg)](https://github.com/igorkurts/btc-perpetual-squeezes/actions/workflows/tests.yml)

Code, data and figures for a master's thesis in Statistics (IME-USP) on squeezes in the Binance BTCUSDT perpetual future, at 1-hour and 5-minute frequency. This is the version revised after the defense.

**The thesis.** *Dinâmica de squeezes no bitcoin: uma abordagem bayesiana por modelos lineares dinâmicos e filtros de partículas* (Squeeze dynamics in Bitcoin: a Bayesian approach with dynamic linear models and particle filters). Master's thesis by Igor Gusev in the graduate program in Probability and Statistics at the Institute of Mathematics, Statistics and Computer Science (IME) of the University of São Paulo (USP), Brazil, advised by Prof. Maicon Josué Karling and defended on 3 September 2026. The research was funded by CNPq, Brazil's national research council. Full text, in Portuguese with an English abstract: [USP Digital Library of Theses and Dissertations](https://teses.usp.br/teses/disponiveis/45/45133/tde-13112026-125402/pt-br.html).

**The question.** Does a squeeze make Bitcoin returns predictable?

**The answer.** It depends on the channel. The **size** of the move is partly predictable: in a three-state chain on 5-minute candles, the volatile state covers 7.5% of the time and switches on before one in three cascades, although most alarms are false. The **side** of the move cannot be predicted in time: no rule learned on the training sample predicts the direction better than the mean. What separates the two channels is whether the state that drives each one can be observed at the moment of the decision.

[![The signature of a squeeze](experiments/figures/png/squeeze_anatomy.png)](experiments/figures/squeeze_anatomy.pdf)

*Panel (a) is a squeeze: the price falls, contracts close and volume jumps at the same time. Panels (b) to (e) are moves that are not squeezes.*

**Start here:** three notebooks, in the order of the thesis: [Market and data](notebooks/01_market_and_data.ipynb), [Theory](notebooks/02_theory.ipynb), [Results](notebooks/03_results.ipynb). They explain each figure, with short formulas and the thesis tables, and rebuild the figures from the code. To read them in the browser, animations included: [igorkurts.github.io/btc-perpetual-squeezes](https://igorkurts.github.io/btc-perpetual-squeezes/).

**Reproduce in 3 commands** (Python 3.14):

```bash
python3.14 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python reproduction/reproduce.py --output outputs/regenerated
```

The last command rebuilds the 52 figures of the thesis and the 2 animations in about 7 minutes.

## What a squeeze is

A squeeze is a liquidation cascade. The price moves one way, leveraged positions on the other side are forcibly closed, open interest falls, and the forced closing pushes the price further. The thesis identifies these cascades in the data, measures their intensity, tests whether the funding rate tells which side will be liquidated, and models the regime in which cascades happen.

## Main results

- **The cascades.** An identification rule finds 357 cascades in two years: 318 in the training sample and 39 in the test sample, 219 with longs being closed and 138 with shorts. The median cascade lasts 25 minutes and removes 1.7% of the contracts. Of the 15 squeezes reported in the news over the period, 11 match a cascade in the reported direction.
- **Direction.** The relation between funding and the side of the cascade is zero in the training sample and appears in the test sample. The phase that switches this relation on leaves no signal observable in real time, and with what the training sample teaches, the best forecast of the side is the mean. In real time, direction is a fair game.
- **Variance.** Squared returns stay autocorrelated far beyond chance. In the three-state chain, the standard deviation of the 5-minute return is 7.4 basis points in the calm state, 16.5 in the intense state and 42.0 in the volatile state.
- **Synthetic control.** In a simulated world with the same volatility, the filter that knows the phase gets 79.4% of the squeeze hours right, and the filter that ignores it gets 20.6%. The methods recover what was simulated, so a failure on real data points to the data, not to the method.
- **Economic implication.** A typical cascade moves the price 1.5% in 25 minutes. Leaving the market when the volatile state switches on lowers volatility more than leaving at random, but the cost of getting out and back in, for a state that lasts less than two hours, eats the gain.

## A few figures

The three notebooks ([Market and data](notebooks/01_market_and_data.ipynb), [Theory](notebooks/02_theory.ipynb), [Results](notebooks/03_results.ipynb)) go through all 54 figures, each with a line on what it shows. GitHub displays them with the images, and the same pages open in the browser at [igorkurts.github.io/btc-perpetual-squeezes](https://igorkurts.github.io/btc-perpetual-squeezes/).

| | |
|---|---|
| [![Four squeezes reported in the news, with the cascades found by the rule](economics/figures/png/squeeze_events_2x2.png)](economics/figures/squeeze_events_2x2.pdf)<br>*Four squeezes reported in the news, with the cascades found by the rule* | [![The risk map](experiments/figures/png/risk_map.png)](experiments/figures/risk_map.pdf)<br>*The risk map* |
| [![The alarm before a cascade](model/figures/png/alarm.png)](model/figures/alarm.pdf)<br>*The alarm before a cascade* | [![One hour of each state of the chain](model/figures/png/states_in_candles.png)](model/figures/states_in_candles.pdf)<br>*One hour of each state of the chain* |

## Where to start

The thesis and the original repository are in Portuguese; this repository is the English version of the [Portuguese one](https://github.com/igorkurts/dissertacao-squeezes-btc). Only names and texts change: the data, the results and the figures are the same.

| I want to see… | Folder |
|---|---|
| the economics part (ch. 1 and 2: derivatives, funding, CME, real squeezes) | [`economics/`](economics/) |
| the theory part (ch. 3: Fama, Wold, memory, particle filter, NUTS) | [`theory/`](theory/) |
| the descriptive analysis of squeezes and the synthetic lab (ch. 4) | [`experiments/`](experiments/) |
| the model: direction from funding, three-state regime, volatility (ch. 4) | [`model/`](model/) |
| the data and how it was downloaded and corrected | [`data/`](data/) |
| the thesis figure by figure, with formulas and tables | [`notebooks/`](notebooks/) |
| rebuilding the figures or running the tests | [`reproduction/`](reproduction/) |

Each topic folder has the same layout: a `README.md` with a figure gallery (click to open the PDF), a `figures/` folder, a `results/` folder with the precomputed results the figures read, and one code subfolder per subject.

## Structure

```
.
├── economics/      ch. 1 and 2 ─ figures/, results/, metals/, derivatives/, squeezes/
├── theory/         ch. 3, conclusion and appendix ─ figures/, fama/, wold/, memory/, particle_filter/, nuts/
├── experiments/    ch. 4 ─ figures/, results/, descriptive/, synthetic/
├── model/          ch. 4 ─ figures/, results/, direction/, residuals/, regime/, volatility/
│
├── data/           the datasets (btc/, squeezes/, synthetic/, external/...) and download/, which built them
├── reproduction/   reproduce.py, figure_manifest.csv, invariant tests and data audit
├── common/         shared code: paths, canonical variables, figure style
├── notebooks/      01 market and data, 02 theory, 03 results (.ipynb and .html)
└── requirements.txt
```

The 52 figures and 2 animations are listed in [`reproduction/figure_manifest.csv`](reproduction/figure_manifest.csv), one row per figure, with the script that builds it.

## Reproduction

The invariant tests and the data audit, which run before any experiment:

```bash
.venv/bin/python reproduction/test_canonical.py
```

```bash
.venv/bin/python reproduction/data_audit.py
```

Scripts **read** from `data/` and `<topic>/results/` and **write** only to `outputs/`, which is not versioned. Other options, such as rebuilding a single figure, are in [`reproduction/`](reproduction/).

## Data

- **Source.** Candles, volume, funding and open interest of the BTCUSDT perpetual future, from Binance public data ([data.binance.vision](https://data.binance.vision)). The download script is [`data/download/download_btc_monthly.py`](data/download/download_btc_monthly.py). CME and metals data come from Yahoo Finance and Hyperliquid ([`data/external/`](data/external/)).
- **Sample.** Training from 01 Jan 2024 to 30 Jun 2025 and test from 01 Jul 2025 to 31 Dec 2025 16:00 (UTC).
- **Events.** 15 squeezes reported in the news, used as external validation (5 in training and 10 in test; 9 long and 6 short), and the cascade catalog produced by the identification rule.
- **The thesis dataset is the one from 19 Jun 2026**, with two corrections: the open interest alignment in the 5-minute data (16 Oct 2026) and the funding timestamp (03 Nov 2026). A fresh download is **not** the thesis dataset and changes the numbers. Sizes, periods and SHA-256 hashes are in [`data/README.md`](data/README.md).

## Canonical definitions

Defined once in [`common/canonical.py`](common/canonical.py).

| Item | Definition |
|---|---|
| Training and test | split at `2025-07-01`; the first test event is on 10 Jul 2025 |
| Deflated OI | `sum_open_interest_value / close` (contracts, not dollars) |
| Drop occurrence | `D_t = 1{drop_t · V_t > 0}`, with `drop_t = max(−Δlog OI_defl_t, 0)` (drops only, never the absolute value) |
| Intensity | `ι_t = log(drop_t · V_t)`, only on candles with `D_t = 1` |
| Funding | the rate enters on the settlement candle (00:00, 08:00 and 16:00 UTC) |
| Standardized funding | `z_t = (fr_t − μ_t)/σ_t`, with μ_t and σ_t over a **causal** rolling 30-day (720 h) window ending at t−1 |

Conventions: funding exhaustion threshold `|z| ≥ 2`; diagnostics use contemporaneous alignment (t); the predictive step uses information up to t−1 only.

## Citation

Use the metadata in [`CITATION.cff`](CITATION.cff). On GitHub, the "Cite this repository" button produces the reference in BibTeX and APA.

## License

Code is under the MIT license. Content (text, figures and data) is under CC BY-NC-SA 4.0, because the BTCUSDT datasets contain data from [Binance Vision](https://data.binance.vision), provided under that license; non-commercial use only. See [`LICENSE`](LICENSE) and [`LICENSE-CONTENT`](LICENSE-CONTENT). This project is not affiliated with Binance.
