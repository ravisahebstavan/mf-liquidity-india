"""
Abdi and Ranaldo (2017, Review of Financial Studies) Close-High-Low Spread Estimator.

Recovers effective bid-ask spread using close, high, and low price series,
correcting for intraday price drift and remaining robust during less-liquid regimes.
"""
import numpy as np
import pandas as pd
from typing import Dict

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
def _abdi_ranaldo_kernel(h_arr: np.ndarray, l_arr: np.ndarray, c_arr: np.ndarray) -> np.ndarray:
    n = len(c_arr)
    spread = np.zeros(n, dtype=np.float64)
    
    for t in range(n - 1):
        # Midpoint of high and low log prices
        m_t = (h_arr[t] + l_arr[t]) / 2.0
        m_next = (h_arr[t + 1] + l_arr[t + 1]) / 2.0
        c_t = c_arr[t]
        
        # Abdi-Ranaldo (2017) 2-day cross-product
        prod = (c_t - m_t) * (c_t - m_next)
        if prod > 0.0:
            spread[t] = 2.0 * np.sqrt(prod)
        else:
            spread[t] = 0.0
            
    spread[n - 1] = spread[n - 2]
    return spread

def abdi_ranaldo_spread(
    prices: pd.DataFrame,
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close"
) -> pd.Series:
    """
    Compute daily Abdi-Ranaldo (2017) effective bid-ask spread.
    
    Parameters:
    -----------
    prices : pd.DataFrame
        OHLC dataset containing High, Low, and Close price series.
        
    Returns:
    --------
    pd.Series
        Daily effective spread estimates clipped at zero.
    """
    df = prices[[high_col, low_col, close_col]].dropna()
    h = np.log(df[high_col].values.astype(np.float64))
    l = np.log(df[low_col].values.astype(np.float64))
    c = np.log(df[close_col].values.astype(np.float64))
    
    spread_arr = _abdi_ranaldo_kernel(h, l, c)
    return pd.Series(spread_arr, index=df.index, name="abdi_ranaldo_spread")

def abdi_ranaldo_monthly(spread_daily: pd.Series) -> pd.Series:
    """Aggregate daily Abdi-Ranaldo spreads to monthly frequency."""
    return spread_daily.resample("ME").mean()
