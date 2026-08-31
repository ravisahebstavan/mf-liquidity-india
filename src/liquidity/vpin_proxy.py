"""
Volume-Synchronized Probability of Informed Trading (VPIN) Daily Microstructure Proxy.

Reference:
Easley, D., Lopez de Prado, M. M., & O'Hara, M. (2012). Flow toxicity and liquidity
in a high-frequency world. The Review of Financial Studies, 25(5), 1457-1493.

Mathematical Formulation:
Daily order flow imbalance is partitioned via standard normal CDF return weights:
V_t^B = V_t * Phi(R_t / sigma_t)
V_t^S = V_t * (1 - Phi(R_t / sigma_t))
VPIN_t = Sum(|V_t^B - V_t^S|) / (N * Volume_Bar)
"""
import numpy as np
import pandas as pd
from typing import Optional
from scipy.stats import norm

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
def _fast_erf(x: float) -> float:
    """Fast approximation of error function for normal CDF."""
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    sign = 1.0 if x >= 0 else -1.0
    x_abs = abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + p * x_abs)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-x_abs * x_abs)
    return 0.5 * (1.0 + sign * y)

@njit(fastmath=True, cache=True)
def _vpin_rolling_kernel(returns_f64: np.ndarray, volume_f64: np.ndarray, window: int = 21) -> np.ndarray:
    n = len(returns_f64)
    vpin_arr = np.zeros(n, dtype=np.float64)
    if n < window:
        return vpin_arr
        
    for t in range(window, n):
        sub_ret = returns_f64[t - window + 1:t + 1]
        sub_vol = volume_f64[t - window + 1:t + 1]
        
        # Volatility estimation
        mean_ret = np.mean(sub_ret)
        sigma = np.std(sub_ret)
        if sigma < 1e-8:
            sigma = 1e-4
            
        imbalance_sum = 0.0
        total_vol = 0.0
        for i in range(window):
            z = (sub_ret[i] - mean_ret) / sigma
            phi = _fast_erf(z)
            v_b = sub_vol[i] * phi
            v_s = sub_vol[i] * (1.0 - phi)
            imbalance_sum += abs(v_b - v_s)
            total_vol += sub_vol[i]
            
        if total_vol > 0.0:
            vpin_arr[t] = imbalance_sum / total_vol
        else:
            vpin_arr[t] = 0.0
            
    for t in range(window):
        vpin_arr[t] = vpin_arr[window]
    return vpin_arr

def vpin_informed_trading_proxy(
    prices: pd.DataFrame,
    price_col: str = "Close",
    vol_col: str = "Volume",
    window: int = 21
) -> pd.Series:
    """
    Compute daily VPIN informed trading flow toxicity index.

    Parameters
    ----------
    prices : pd.DataFrame
        Asset price and volume historical data.
    price_col : str
        Close price column name.
    vol_col : str
        Volume column name.
    window : int
        Rolling toxicity calculation horizon (default: 21 days).

    Returns
    -------
    pd.Series
        VPIN index bounded in [0, 1].
    """
    df = prices[[price_col, vol_col]].dropna()
    p = df[price_col].values.astype(np.float64)
    v = df[vol_col].values.astype(np.float64)
    
    n = len(p)
    ret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if p[i - 1] > 0.0:
            ret[i] = (p[i] - p[i - 1]) / p[i - 1]
            
    vpin_f64 = _vpin_rolling_kernel(ret, v, window)
    return pd.Series(vpin_f64, index=df.index, name="vpin_toxicity_index")
