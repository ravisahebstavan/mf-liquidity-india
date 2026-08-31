"""
Corwin and Schultz (2012) High-Low Bid-Ask Spread Estimator.

Recovers effective bid-ask spread from high and low price variance over 2-day windows.
"""
import numpy as np
import pandas as pd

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
def _corwin_schultz_kernel(high_arr: np.ndarray, low_arr: np.ndarray) -> np.ndarray:
    n = len(high_arr)
    spread = np.zeros(n, dtype=np.float64)
    k = 3.0 - 2.0 * np.sqrt(2.0)
    
    for t in range(n - 1):
        h1, l1 = high_arr[t], low_arr[t]
        h2, l2 = high_arr[t + 1], low_arr[t + 1]
        
        if h1 <= l1 or h2 <= l2:
            spread[t] = 0.0
            continue
            
        beta = (np.log(h1 / l1)) ** 2 + (np.log(h2 / l2)) ** 2
        h_max = max(h1, h2)
        l_min = min(l1, l2)
        gamma = (np.log(h_max / l_min)) ** 2
        
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        if alpha > 0.0:
            exp_a = np.exp(alpha)
            spread[t] = 2.0 * (exp_a - 1.0) / (1.0 + exp_a)
        else:
            spread[t] = 0.0
            
    spread[n - 1] = spread[n - 2]
    return spread

def corwin_schultz_spread(prices: pd.DataFrame, high_col: str = "High", low_col: str = "Low") -> pd.Series:
    """
    Compute daily Corwin-Schultz (2012) effective bid-ask spread.

    Parameters
    ----------
    prices : pd.DataFrame
        OHLCV dataset containing high and low price series.

    Returns
    -------
    pd.Series
        Daily effective spread estimates clipped at zero lower bound.
    """
    df = prices[[high_col, low_col]].dropna()
    h = df[high_col].values.astype(np.float64)
    l = df[low_col].values.astype(np.float64)
    
    spread_arr = _corwin_schultz_kernel(h, l)
    return pd.Series(spread_arr, index=df.index, name="corwin_schultz_spread")

def corwin_schultz_monthly(spread_daily: pd.Series) -> pd.Series:
    """Aggregate daily Corwin-Schultz spreads to monthly frequency."""
    return spread_daily.resample("ME").mean()
