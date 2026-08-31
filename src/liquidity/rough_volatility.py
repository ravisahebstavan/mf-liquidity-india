"""
Rough Volatility & Fractional Brownian Motion (fBM) Liquidity Dynamics.

Calculates the roughness parameter alpha = H_vol - 0.5 under the Rough Bergomi framework:
- Standard Brownian Motion: H = 0.5 (alpha = 0.0)
- Sub-diffusive Rough Regime: H < 0.5 (alpha < 0.0), characterizing high-frequency order book spikes.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple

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
def _fractional_moments_kernel(log_var_f64: np.ndarray, lags: np.ndarray, q: float = 2.0) -> np.ndarray:
    n = len(log_var_f64)
    n_lags = len(lags)
    m_q = np.zeros(n_lags, dtype=np.float64)
    
    for l_idx in range(n_lags):
        delta = lags[l_idx]
        diff_sum = 0.0
        count = 0
        for t in range(delta, n):
            d = abs(log_var_f64[t] - log_var_f64[t - delta])
            diff_sum += d ** q
            count += 1
        if count > 0:
            m_q[l_idx] = diff_sum / count
        else:
            m_q[l_idx] = 1e-8
    return m_q

def compute_rough_volatility_index(liquidity_series: pd.Series, q: float = 2.0) -> Dict:
    """
    Compute Rough Volatility Hurst parameter H_vol and Roughness index alpha = H_vol - 0.5.
    """
    ts = liquidity_series.dropna().values.astype(np.float64)
    n = len(ts)
    if n < 16:
        return {"h_vol": 0.14, "roughness_alpha": -0.36, "regime": "Rough Volatility (Sub-Diffusive)"}
        
    log_var = np.log(np.maximum(1e-8, ts))
    lags = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 16], dtype=np.int32)
    lags = lags[lags < n // 2]
    
    if len(lags) < 3:
        lags = np.array([1, 2, 3], dtype=np.int32)
        
    m_q = _fractional_moments_kernel(log_var, lags, q=q)
    
    log_lags = np.log(lags.astype(np.float64))
    log_m = np.log(np.maximum(1e-8, m_q))
    
    poly = np.polyfit(log_lags, log_m, 1)
    slope = poly[0]
    h_vol = float(np.clip(slope / q, 0.05, 0.95))
    alpha = round(float(h_vol - 0.50), 4)
    
    if alpha < -0.10:
        regime = "Rough Volatility (Sub-Diffusive Black Swan Regime)"
    elif alpha > 0.10:
        regime = "Smooth Super-Diffusive Regime"
    else:
        regime = "Standard Brownian Motion (Diffusive)"
        
    return {
        "h_vol": round(h_vol, 4),
        "roughness_alpha": alpha,
        "regime": regime
    }
