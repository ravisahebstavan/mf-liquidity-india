"""
Roll (1984) Serial Covariance Effective Bid-Ask Spread Estimator.

Reference:
Roll, R. (1984). A simple implicit measure of the effective bid-ask spread in
an efficient market. The Journal of Finance, 39(4), 1127-1139.

Mathematical Model:
Under market efficiency, consecutive price changes exhibit negative autocovariance
due to bid-ask bounce:
Cov(Delta P_t, Delta P_{t-1}) = - (S / 2)^2
S = 2 * sqrt( max(0, -Cov(Delta P_t, Delta P_{t-1})) )
"""
import numpy as np
import pandas as pd
from typing import Union

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorator(f):
            return f
        return decorator

@njit(fastmath=True, cache=True)
def _roll_serial_covariance_kernel(price_diff_f64: np.ndarray) -> float:
    """
    Compute sample first-order autocovariance of price innovations.
    Bypasses GIL for bare-metal execution speed.
    """
    n = len(price_diff_f64)
    if n < 3:
        return 0.0
        
    mean_val = 0.0
    valid_count = 0
    for i in range(n):
        if not np.isnan(price_diff_f64[i]):
            mean_val += price_diff_f64[i]
            valid_count += 1
            
    if valid_count < 3:
        return 0.0
        
    mean_val /= valid_count
    cov_sum = 0.0
    pairs = 0
    for t in range(1, n):
        d0 = price_diff_f64[t]
        d1 = price_diff_f64[t - 1]
        if not (np.isnan(d0) or np.isnan(d1)):
            cov_sum += (d0 - mean_val) * (d1 - mean_val)
            pairs += 1
            
    if pairs < 2:
        return 0.0
    return cov_sum / pairs

@njit(fastmath=True, cache=True)
def _roll_rolling_spread_kernel(prices_f64: np.ndarray, window: int = 21) -> np.ndarray:
    """
    Rolling window execution of Roll's effective spread.
    """
    n = len(prices_f64)
    spread_arr = np.zeros(n, dtype=np.float64)
    if n < window:
        return spread_arr
        
    diffs = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if prices_f64[i - 1] > 0.0:
            diffs[i] = (prices_f64[i] - prices_f64[i - 1]) / prices_f64[i - 1]
            
    for t in range(window, n):
        sub_diff = diffs[t - window + 1:t + 1]
        gamma_0 = _roll_serial_covariance_kernel(sub_diff)
        if gamma_0 < 0.0:
            spread_arr[t] = 2.0 * np.sqrt(-gamma_0)
        else:
            spread_arr[t] = 0.0
            
    for t in range(window):
        spread_arr[t] = spread_arr[window]
    return spread_arr

def rolls_effective_spread(
    prices: Union[pd.DataFrame, pd.Series],
    price_col: str = "Close",
    window: int = 21
) -> pd.Series:
    """
    Calculate Roll (1984) effective bid-ask spread time series.

    Parameters
    ----------
    prices : pd.DataFrame or pd.Series
        Asset close price time series.
    price_col : str
        Target column identifier if DataFrame is passed.
    window : int
        Rolling estimation window in trading days (default: 21).

    Returns
    -------
    pd.Series
        Effective percentage bid-ask spread bounded at zero lower bound.
    """
    if isinstance(prices, pd.DataFrame):
        p_vec = prices[price_col].values.astype(np.float64)
        idx = prices.index
    else:
        p_vec = prices.values.astype(np.float64)
        idx = prices.index
        
    spread_f64 = _roll_rolling_spread_kernel(p_vec, window)
    return pd.Series(spread_f64, index=idx, name="roll_effective_spread")
