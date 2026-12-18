import warnings

import numpy as np
from scipy.stats import pearsonr, ttest_1samp
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, adfuller, kpss


def random_walk_diagnostics(returns, log_price):
    lb_ret_10 = acorr_ljungbox(returns, lags=[10], return_df=True)
    lb_ret_20 = acorr_ljungbox(returns, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(returns**2, lags=[20], return_df=True)
    arch_lm = het_arch(returns, nlags=10)
    adf_price = adfuller(log_price, regression="c", autolag="AIC")
    adf_ret = adfuller(returns, regression="c", autolag="AIC")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            kpss_price = kpss(log_price, regression="c", nlags="auto")
        except Exception:
            kpss_price = (np.nan, np.nan)

    return {
        "ljung_box_ret_lag10_p": float(lb_ret_10["lb_pvalue"].iloc[-1]),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "adf_log_price_p": float(adf_price[1]),
        "adf_returns_p": float(adf_ret[1]),
        "kpss_log_price_p": float(kpss_price[1]),
    }


def martingale_diagnostics(returns):
    lb_ret_20 = acorr_ljungbox(returns, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(returns**2, lags=[20], return_df=True)
    arch_lm = het_arch(returns, nlags=10)
    return {
        "mean_return": float(np.mean(returns)),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
    }


def fair_game_diagnostics(result):
    innovation = result["innovation"]
    mu = result["mu"]
    sigma = result["sigma"]
    mean_test = ttest_1samp(innovation, 0.0)
    lb_innov = acorr_ljungbox(innovation, lags=[20], return_df=True)
    lb_innov2 = acorr_ljungbox(innovation**2, lags=[20], return_df=True)
    arch_lm = het_arch(innovation, nlags=10)
    corr_mu = pearsonr(innovation, mu)
    corr_sigma = pearsonr(innovation, sigma)
    corr_abs_sigma = pearsonr(np.abs(innovation), sigma)
    return {
        "mean_innovation": float(np.mean(innovation)),
        "zero_mean_test_p": float(mean_test.pvalue),
        "ljung_box_innov_lag20_p": float(lb_innov["lb_pvalue"].iloc[-1]),
        "ljung_box_innov2_lag20_p": float(lb_innov2["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "corr_innov_mu": float(corr_mu.statistic),
        "corr_innov_mu_p": float(corr_mu.pvalue),
        "corr_innov_sigma": float(corr_sigma.statistic),
        "corr_innov_sigma_p": float(corr_sigma.pvalue),
        "corr_abs_innov_sigma": float(corr_abs_sigma.statistic),
        "corr_abs_innov_sigma_p": float(corr_abs_sigma.pvalue),
    }


def ljung_diagnostic(series, lag=20):
    ts = np.asarray(series, dtype=float)
    result = acorr_ljungbox(ts, lags=[lag], return_df=True)
    return float(result["lb_pvalue"].iloc[-1])


def acf_diagnostic(series, lags=40):
    ts = np.asarray(series, dtype=float)
    values = acf(ts, nlags=lags, fft=False)
    return {
        "acf": values,
        "max_abs": float(np.max(np.abs(values[1:]))),
        "ljung_p": ljung_diagnostic(ts, lag=20),
    }


def integration_diagnostic(ts):
    ts = np.asarray(ts, dtype=float)
    d1 = np.diff(ts)
    d2 = np.diff(d1)
    return {
        "adf_level_p": float(adfuller(ts, regression="c", autolag="AIC")[1]),
        "adf_d1_p": float(adfuller(d1, regression="c", autolag="AIC")[1]),
        "adf_d2_p": float(adfuller(d2, regression="c", autolag="AIC")[1]),
    }
