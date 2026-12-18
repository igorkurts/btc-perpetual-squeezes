# data/download/

Scripts that download the public Binance data and build the BTCUSDT datasets (perpetual future) at 1 h and 5 min.

> **Warning.** The thesis dataset is the one of **19 Jun 2026**, which is already in `data/btc/` (SHA-256 in `data/README.md`). A new download does **not** reproduce the thesis: the one of 30 Sep 2026 came out with one hour fewer in TRAIN and seven more in TEST, and changed the log-likelihood of the particle filter from 18,776.7 to 18,812.4. Use these scripts to study the sensitivity to the data, not to regenerate the figures.

| Script | What it does |
|---|---|
| `download_btc_monthly.py` | Downloads the monthly candles (`data.binance.vision`), the daily open interest metrics and the funding (public Binance API), keeps the raw cache in `data/raw/` (outside git) and calls the preparation script. **Overwrites `data/btc/`.** |
| `prepare_btc_data.py` | Joins candles, open interest and funding into the datasets `btc_1h_{TRAIN,TEST}.csv` (1 h) and `btc_5m_{TRAIN,TEST}.csv` (5 min), with the return, the funding z (causal 720 h window) and the order flow. |
| `fix_funding_hour.py` | Puts the funding rate change in the settlement candle (00:00, 08:00 and 16:00 UTC) in both datasets (correction of 03 Nov 2026): 539 cycles entered one candle later, because of the millisecond timestamp of the API. Adjusts `funding_prev`, the mean, the standard deviation and the z of the 720 h window by difference, preserving the original window, and updates the copies in `clean_data_1h.csv` and in the squeeze windows. Keeps the originals in `data/_pre_funding_20261103/`. Idempotent. Not needed in a new download: the preparation already rounds the timestamp. |
| `funding_z_current_rate.py` | Replaces the numerator of the funding z with the hour's own rate, z_t = (fr_t − μ_t)/σ_t, with μ_t and σ_t over the 720 h up to t−1 (change of 03 Nov 2026). Only the `funding_zscore` column changes, in the 1,701 candles in which the rate changes, in both datasets and in the copies. Originals in `data/_pre_funding_z_20261103/`. Idempotent; `--dry-run` only measures. |
| `fix_5m_alignment.py` | Corrects the open interest alignment in the 5-minute dataset (correction of 16 Oct 2026): row T now carries the OI of instant T+5, the same as that of the `close`. The 1-hour dataset does not change. Keeps the originals as `*_pre_alignment_20261016.csv`. |

Order:

```bash
.venv/bin/python data/download/download_btc_monthly.py
```

```bash
.venv/bin/python data/download/fix_5m_alignment.py data/btc
```

External data (Yahoo Finance and Hyperliquid, ch. 1 and 2) are in `data/external/`. The `economics/` scripts download them themselves when run without `--offline`; the manifest uses the stored copy.

After any download, run the audit before any figure:

```bash
.venv/bin/python reproduction/data_audit.py
```
