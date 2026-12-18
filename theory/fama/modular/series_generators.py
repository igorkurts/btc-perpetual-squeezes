import numpy as np

from diagnostics import random_walk_diagnostics


def score_bowl_with_breakout(prices):
    left = np.max(prices[:, 30:75], axis=1)
    bottom = np.min(prices[:, 95:165], axis=1)
    bottom_idx = 95 + np.argmin(prices[:, 95:165], axis=1)
    right = np.max(prices[:, 190:235], axis=1)
    handle_bottom = np.min(prices[:, 230:265], axis=1)
    breakout = np.percentile(prices[:, 275:315], 90, axis=1)
    close = prices[:, -1]

    resistance = np.maximum(left, right)
    depth = (resistance - bottom) / resistance
    rim_symmetry = np.abs(left - right) / resistance
    right_recovery = right / resistance
    handle_pullback = (resistance - handle_bottom) / resistance
    breakout_rel = (breakout - resistance) / resistance
    close_rel = (close - resistance) / resistance

    score = (
        5.0 * depth
        - 9.0 * np.abs(depth - 0.25)
        - 7.0 * rim_symmetry
        + 2.0 * right_recovery
        - 8.0 * np.abs(handle_pullback - 0.07)
        + 8.0 * breakout_rel
        + 2.0 * close_rel
    )

    score = np.where((depth > 0.16) & (depth < 0.38), score, score - 4.0)
    score = np.where(rim_symmetry < 0.08, score, score - 3.0)
    score = np.where((handle_pullback > 0.025) & (handle_pullback < 0.16), score, score - 3.0)
    score = np.where(breakout_rel > 0.14, score, score - 5.0)
    score = np.where(close_rel > 0.10, score, score - 3.0)
    score = np.where((bottom_idx >= 115) & (bottom_idx <= 155), score, score - 2.0)
    return score


def select_bowl_random_walk(
    seed=20260602,
    n=320,
    sigma=0.016,
    n_simulations=450000,
    batch=5000,
):
    rng = np.random.default_rng(seed)
    best = None
    top_records = []

    for _ in range(n_simulations // batch):
        returns = rng.normal(0.0, sigma, size=(batch, n))
        log_prices = np.cumsum(np.column_stack([np.zeros(batch), returns]), axis=1)
        prices = 100 * np.exp(log_prices)
        scores = score_bowl_with_breakout(prices)

        for idx in np.argpartition(scores, -12)[-12:]:
            r = returns[idx].copy()
            lp = log_prices[idx].copy()
            diag = random_walk_diagnostics(r, lp)
            passes = (
                diag["ljung_box_ret_lag20_p"] > 0.05
                and diag["ljung_box_ret2_lag20_p"] > 0.05
                and diag["arch_lm_lag10_p"] > 0.05
                and diag["adf_log_price_p"] > 0.05
                and diag["adf_returns_p"] < 0.05
            )
            record = (float(scores[idx]), r, lp, prices[idx].copy(), diag, passes)
            top_records.append(record)
            if passes and (best is None or record[0] > best[0]):
                best = record

    if best is None:
        best = max(top_records, key=lambda item: item[0])

    score, returns, log_prices, prices, diagnostics, passes = best
    return {
        "score": score,
        "returns": returns,
        "log_prices": log_prices,
        "prices": prices,
        "diagnostics": diagnostics,
        "passes_filters": passes,
        "seed": seed,
        "n_simulations": n_simulations,
        "sigma": sigma,
    }


def simulate_volatility_martingale(seed=1000, n=260):
    rng = np.random.default_rng(seed)
    time = np.arange(n)
    sigma = np.full(n, 0.006)
    sigma += 0.018 * np.exp(-0.5 * ((time - 78) / 14) ** 2)
    sigma += 0.022 * np.exp(-0.5 * ((time - 176) / 18) ** 2)
    sigma += 0.014 * np.exp(-0.5 * ((time - 222) / 10) ** 2)

    returns = sigma * rng.normal(0.0, 1.0, size=n)
    returns = np.clip(returns, -0.11, 0.11)
    prices = 100 * np.cumprod(1 + returns)
    prices = np.r_[100.0, prices]
    log_prices = np.log(prices)
    return {
        "returns": returns,
        "prices": prices,
        "log_prices": log_prices,
        "sigma": sigma,
        "seed": seed,
    }


def simulate_fair_game(seed=473, n=280):
    rng = np.random.default_rng(seed)
    time = np.arange(n)
    mu = -0.0075 + 0.000070 * time + 0.0018 * np.sin(2 * np.pi * (time - 18) / 118)
    sigma = np.full(n, 0.0065)
    sigma += 0.015 * np.exp(-0.5 * ((time - 74) / 13) ** 2)
    sigma += 0.019 * np.exp(-0.5 * ((time - 188) / 17) ** 2)
    sigma += 0.012 * np.exp(-0.5 * ((time - 232) / 11) ** 2)

    innovation = sigma * rng.normal(0.0, 1.0, size=n)
    innovation = np.clip(innovation, -0.09, 0.09)
    returns = mu + innovation

    realized_price = 100 * np.cumprod(1 + returns)
    expected_price = 100 * np.cumprod(1 + mu)
    realized_price = np.r_[100.0, realized_price]
    expected_price = np.r_[100.0, expected_price]

    return {
        "time": time,
        "returns": returns,
        "mu": mu,
        "innovation": innovation,
        "sigma": sigma,
        "realized_price": realized_price,
        "expected_price": expected_price,
        "seed": seed,
    }


def simulate_i2(seed=4242, n=280, sigma=0.018):
    rng = np.random.default_rng(seed)
    shock = rng.normal(0.0, sigma, size=n)
    first_difference = np.cumsum(shock)
    ts = np.cumsum(first_difference)
    ts = 100 + 30 * (ts - np.mean(ts)) / np.std(ts)
    return {
        "series": ts,
        "d1": np.diff(ts),
        "d2": np.diff(np.diff(ts)),
        "shocks": shock,
        "seed": seed,
    }


def generate_fama_series():
    return {
        "random_walk": select_bowl_random_walk(),
        "martingale": simulate_volatility_martingale(),
        "fair_game": simulate_fair_game(),
        "i2": simulate_i2(),
    }
