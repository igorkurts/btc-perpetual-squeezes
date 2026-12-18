# data/

The datasets of the thesis and the scripts that built them ([`download/`](download/)). Paths are resolved by `common/paths.py`. No figure script writes here.

## `btc/`: BTCUSDT datasets (perpetual future, Binance)

**Source and license.** Built from [Binance Vision](https://data.binance.vision) data (klines and metrics) and the funding history of the Binance API. The Binance Vision data are provided under CC BY-NC-SA 4.0, and these datasets keep that license (see [`LICENSE-CONTENT`](../LICENSE-CONTENT)): non-commercial use, with credit to Binance Vision. This project is not affiliated with Binance.

**Official dataset: the one of 19 Jun 2026**, with which the thesis was written, with two later corrections: the OI alignment in the 5-minute dataset (16 Oct 2026) and the funding hour in both datasets (03 Nov 2026, section below).

| File | Frequency | Rows | Period | SHA-256 (first digits) |
|---|---|---|---|---|
| `btc_1h_TRAIN.csv` | 1h | 13,113 | 2024-01-01 00:00 to 2025-06-30 23:00 | `646f7a80b01e` (z with fr_t on 03 Nov 2026; before, `d126df1b896a`, with the funding on the hour, and `2c9a934b3253`) |
| `btc_1h_TEST.csv` | 1h | 4,409 | 2025-07-01 00:00 to 2025-12-31 16:00 | `8c4218517eca` (z with fr_t on 03 Nov 2026; before, `e304975d71ec`, with the funding on the hour, and `745a4321640c`) |
| `btc_5m_TRAIN.csv` | 5m | 157,316 | 2024-01-01 00:00 to 2025-06-30 23:55 | `42ebd5ebc088` (z with fr_t on 03 Nov 2026; before, `a25037ea0082`, with the funding on the hour, `eb972d0dab14`, and, before the OI correction of 16 Oct 2026, `202d4c496239`) |
| `btc_5m_TEST.csv` | 5m | 52,885 | 2025-07-01 00:00 to 2025-12-31 16:00 | `82c25e93c192` (z with fr_t on 03 Nov 2026; before, `3c503aaaa617`, with the funding on the hour, `579fc2e18f97`, and, before the OI correction of 16 Oct 2026, `ba98ba52943f`) |
| `clean_data_1h.csv` | 1h | 17,522 | clean TRAIN+TEST panel with the canonical variables | `4a340106daac` (header in English, body identical to `1f2a8db9eb7a` of the Portuguese version; z with fr_t on 03 Nov 2026; before, `d06b26a4854a`, with the funding on the hour, and `2be94905bab8`) |
| `corrected_funding_cycles_20261103.csv` | — | 539 | the funding cycles that were one candle late | `d30095d2cc67` (header in English; the body is identical to that of the Portuguese version, `c64020f941c0`) |

Main columns:

- price: `open`, `high`, `low`, `close`;
- volumes: `volume`, `taker_buy_volume`, `taker_sell_volume`;
- funding and OI: `fundingRate`, `sum_open_interest_value`;
- derived: `target_return` (Δ log of the close, return of the bar itself), `funding_zscore` (causal rolling z over 720 h) and `flow_imbalance`.

The `date` timestamp is the **open** of the bar.

### What the audit of 30 Sep measured in this dataset (1 h)

- **15 gaps in the hourly grid**, all in TRAIN: 8 on 16 Feb 2024, 6 between 10 and 13 Jul 2024 and 1 on 05 Jan 2025. The closest to an event is 421 h away. TEST is contiguous.
- **29 zeroed OI readings** (28 in TRAIN, 1 in TEST). Together with the first difference, they leave 52 hours without the occurrence D_t.
- The canonical panel (`common/canonical.py`) reproduces `clean_data_1h.csv`: the intensity is the log of the raw column `intensity` in the hours with a drop (maximum error 1.6×10⁻¹¹), and `funding_zscore` differs by at most 9×10⁻¹⁶. In `clean_data_1h.csv`, the column `intensity_log` is the old form log(1 + drop·V), retired on 03 Nov 2026.
- The intensity (definition in force since 03 Nov 2026) has two parts: D_t = 1{drop·V > 0} and ι_t = log(drop·V) only when D_t = 1, with drop = max(−Δlog OI_defl, 0). In the 1-hour dataset: 8,532 hours with a drop and 8,938 without (51.0%); zero error against the manual recalculation. The version with the absolute value would mark a drop in the 8,938 hours without one.
- Leakage of `funding_zscore`: perturbing the future funding changes no past value (difference 0). The error of recomputing from scratch is of the order of 10⁻¹³ to 10⁻¹².

### The funding hour (correction of 03 Nov 2026)

In 539 of the 8 h cycles, the new rate entered one candle after the settlement: at 01:00, 09:00 and 17:00 UTC in the 1-hour dataset, and at 00:05, 08:05 and 16:05 in the 5-minute one. They are the same cycles in both datasets (275 in TRAIN and 264 in TEST). The cause is the timestamp of the Binance API, which sometimes comes a few milliseconds after the full hour; the `resample().ffill()` of the preparation pushed the change to the next candle.

Convention: the funding is available at the hour in which it is settled, so the change goes back to the settlement candle (00:00, 08:00 and 16:00 UTC). `data/download/fix_funding_hour.py` makes the correction:

- it changes the rate in the 539 candles and, with it, `funding_prev`, `funding_mean`, `funding_std` and `funding_zscore`; the other columns stay byte-identical;
- in this correction, the definition of z did not change (720 h window, with `funding_prev` = rate of the previous hour, as in ch. 4); the next section replaces the numerator;
- the mean and the standard deviation of the window are corrected by difference over the stored values, which preserves the original window. In the 1-hour dataset the window was computed before the TRAIN/TEST split, on a grid that still had 7 hours with zeroed OI (July 2024 and 05 Jan 2025); with this grid, the stored mean is reproduced to within 10⁻¹⁹;
- it updates the copies of these columns in `clean_data_1h.csv` and in the squeeze windows.

Limits measured by the script: until 30 Jan 2024 the window includes December 2023, which is not in the dataset; in the 5-minute dataset, the original grid of the window cannot be recovered candle by candle, and the maximum effect of this on the 5-minute z is 0.0014 (no figure uses this z). After the correction, every change of `fundingRate` falls at 00:00, 08:00 or 16:00 UTC (test `test_funding_changes_at_settlement`). The preparation (`prepare_btc_data.py`) rounds the timestamp to the minute, so that a new download already comes out right. The previous copies go to `data/_pre_funding_20261103/`, outside git.

### The funding z with the hour's own rate (03 Nov 2026)

Second change of the same date: if the rate is known at the settlement hour, z does not need to use the rate of the previous hour. The definition becomes

    z_t = (fr_t − μ_t) / σ_t,   μ_t and σ_t = mean and standard deviation of fr over the 720 h ending at t−1

z remains causal: the mean and the standard deviation use only the past, and fr_t is known at the open of candle t. `data/download/funding_z_current_rate.py` makes the change:

- only the `funding_zscore` column changes; `fundingRate`, `funding_prev`, `funding_mean` and `funding_std` stay as they are;
- the new z minus the old one is (fr_t − fr_{t−1})/σ_t, which is nonzero only in the candles in which the rate changes. These are 1,701 rows in each dataset (the 1,700 changes and the first row), all at 00:00, 08:00 or 16:00 UTC; in the others the value stays byte-identical. The median jump is 0.69 standard deviations; the largest, 10.5, on 12 Nov 2024 at 00:00;
- in the 5-minute dataset, `funding_mean` and `funding_std` are stored with 16 digits, and recomputing the whole z from them would be off by up to 6×10⁻¹²; there, only the difference is added to the stored z;
- it updates the copies of `funding_zscore` in `clean_data_1h.csv` and in the squeeze windows.

`prepare_btc_data.py` and `canonical.funding_zscore_causal` use the same formula. The test `test_z_funding_current_rate` checks the definition in both datasets. In the audit, the leakage test compares the hours before the perturbation: with fr_t, perturbing hour t changes z_t, and that is contemporaneous, not leakage. The previous copies go to `data/_pre_funding_z_20261103/`, outside git.

### The download of 30 Sep 2026

`data/download/download_btc_monthly.py` downloads again from `data.binance.vision` and **overwrites** `data/btc/`. The result **is not the thesis dataset**: the download of 30 Sep gave a TRAIN with 13,112 h and a TEST up to 23:00 (4,416 h), and it changes the numbers (for example, the log-likelihood of the particle filter goes from 18,776.7 to 18,812.4). To replicate the thesis, do not run the download; use the files in this folder.

## `squeezes/`: the 15 events

| Split | Long | Short | Total |
|---|---|---|---|
| TRAIN | 4 | 1 | 5 |
| TEST | 5 | 5 | 10 |

Files:

- `metadata/squeeze_events.csv`: date, type (`long`/`short`), split and window of each event.
- `metadata/squeeze_events_audited_detail.csv` and `metadata/squeeze_coverage_summary.csv`: audit and coverage of the events.
- `1h/` and `5m/`: windows of each event, with one CSV per event in `by_event/` and one consolidated file per split.

They are those of 19 Jun; in the 1-hour and 5-minute windows, the funding columns (`fundingRate`, `funding_prev`, `funding_mean`, `funding_std`, `funding_zscore`, `funding_bp`) were updated with the correction of 03 Nov 2026. The metadata do not change.

## `synthetic/`: canonical synthetic series

Used by the chapter on limits (`experiments/synthetic/`). The seeds are locked in `experiments/synthetic/canonical_synthetic.py`.

- `synthetic_data_final.csv`
- `data_break_reversal.csv`
- `data_break_vanish.csv`

## `external/`

- `yahoo/`: BTC spot and CME futures (2017–2019), used by `economics/derivatives/cme_futures_liquidity_2018.py`. **Not in the repository**: the Yahoo Finance series are not redistributed here; the script downloads them on the first run and keeps a local cache in this folder (ignored by git). The data are historical, but Yahoo may revise them, so the figure can differ slightly from the approved one.
- `metals/`: Hyperliquid perps (24 May 2026), used by `economics/metals/metals_figure.py` with `--offline`. The metals futures series from Yahoo (`metals_futures_yahoo.csv`) is not in the repository either: the script downloads it when the cache is missing.

## `raw/` (not versioned)

Cache of the ZIPs downloaded from `data.binance.vision`, of the funding API responses and of the download manifests. It exists only if the download is run.

## `corrected_squeezes/`, `corrected_squeezes_inputs/` and `funding_inputs/`: the corrected squeezes and the catalog

- `corrected_squeezes/`: the 12 squeezes corrected from the 15 news reports (`corrected_squeeze_events.csv`) and the excluded news reports.
- `corrected_squeezes_inputs/`: the same squeezes in the format that the original thesis scripts read (metadata and 1-hour windows).
- `funding_inputs/`: the cascade catalog (and variants) in the event format read by `funding_figures.py`.

The 5-minute dataset was corrected on 16 Oct 2026: row T now carries the OI of instant T+5, the same as that of the `close`
(`data/download/fix_5m_alignment.py`). The 1-hour dataset did not change. The copies from before the corrections (16 Oct and 03 Nov 2026) are not part of the repository.
