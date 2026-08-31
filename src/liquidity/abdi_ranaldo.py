"""
Abdi-Ranaldo (2017) Close-High-Low (CHL) Effective Bid-Ask Spread Estimator.

Reference:
Abdi, F., & Ranaldo, A. (2017). A simple estimation of bid-ask spreads from daily
high, low, and close prices. The Review of Financial Studies, 30(12), 4437-4480.

Mathematical Formulation:
Let c_t = ln(Close_t), h_t = ln(High_t), l_t = ln(Low_t).
Mid-range: eta_t = (h_t + l_t) / 2
Spread estimator: S_t = 2 * sqrt( max(0, (c_t - eta_t)(c_t - eta_{t+1})) )
"""
import numpy as np
import pandas as pd
from typing import Optional

try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def jit(*args, **kwargs):
        def decorator(f):
            return f
        return decorator

@jit(nopython=True, fastmath=True)
def _abdi_ranaldo_kernel(close_arr: np.ndarray, high_arr: np.ndarray, low_arr: np.ndarray) -> np.ndarray:
    n = len(close_arr)
    spreads = np.zeros(n, dtype=np.float64)
    if n < 2:
        return spreads
        
    c = np.log(close_arr)
    h = np.log(high_arr)
    l = np.log(low_arr)
    eta = (h + l) / 2.0
    
    for t in range(n - 1):
        diff_t = c[t] - eta[t]
        diff_next = c[t] - eta[t + 1]
        prod = diff_t * diff_next
        if prod > 0.0:
            spreads[t] = 2.0 * np.sqrt(prod)
        else:
            spreads[t] = 0.0
            
    spreads[n - 1] = spreads[n - 2]
    return spreads

def abdi_ranaldo_spread(prices: pd.DataFrame, close_col: str = "Close", high_col: str = "High", low_col: str = "Low") -> pd.Series:
    """
    Compute daily Abdi-Ranaldo (2017) effective spread.

    Parameters
    ----------
    prices : pd.DataFrame
        OHLCV price series containing close, high, and low price vectors.

    Returns
    -------
    pd.Series
        Daily effective percentage bid-ask spread.
    """
    df = prices[[close_col, high_col, low_col]].dropna()
    c = df[close_col].values.astype(np.float64)
    h = df[high_col].values.astype(np.float64)
    l = df[low_col].values.astype(np.float64)
    
    spread_values = _abdi_ranaldo_kernel(c, h, l)
    return pd.Series(spread_values, index=df.index, name="abdi_ranaldo_spread")

def abdi_ranaldo_monthly(spread_daily: pd.Series) -> pd.Series:
    """Resample daily Abdi-Ranaldo spreads to monthly frequency via arithmetic mean."""
    return spread_daily.resample("ME").mean()
