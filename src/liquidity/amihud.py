"""
Amihud (2002) Microstructure Illiquidity Ratio.

Measures the absolute price impact per unit of local currency trading volume:
ILIQ_{i,t} = |R_{i,t}| / (Price_{i,t} * Volume_{i,t})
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
def _amihud_kernel(returns: np.ndarray, dollar_volume: np.ndarray) -> np.ndarray:
    n = len(returns)
    illiq = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if dollar_volume[i] > 0.0 and not np.isnan(returns[i]):
            illiq[i] = np.abs(returns[i]) / dollar_volume[i]
        else:
            illiq[i] = np.nan
    return illiq

def amihud_illiquidity(prices: pd.DataFrame, price_col: str = "Close", vol_col: str = "Volume") -> pd.Series:
    """
    Compute daily Amihud (2002) illiquidity ratio.

    Parameters
    ----------
    prices : pd.DataFrame
        Asset price panel with price and share volume.

    Returns
    -------
    pd.Series
        Daily illiquidity ratios.
    """
    df = prices[[price_col, vol_col]].dropna()
    p = df[price_col].values.astype(np.float64)
    v = df[vol_col].values.astype(np.float64)
    
    ret = np.empty_like(p)
    ret[0] = np.nan
    ret[1:] = (p[1:] - p[:-1]) / p[:-1]
    
    dv = p * v
    illiq_arr = _amihud_kernel(ret, dv)
    return pd.Series(illiq_arr, index=df.index, name="amihud_illiq").dropna()

def amihud_monthly(illiq_daily: pd.Series) -> pd.Series:
    """Aggregate daily Amihud illiquidity to monthly arithmetic mean."""
    return illiq_daily.resample("ME").mean()
