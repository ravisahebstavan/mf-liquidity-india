"""
Fractal Microstructure Dynamics: Hurst Exponent (H) via Rescaled Range (R/S) Analysis.

Measures long-range persistence, mean-reversion, and fractal memory in order-book illiquidity:
- H < 0.5: Mean-reverting anti-persistent regime (liquidity shocks dissipate).
- H = 0.5: Geometric Brownian motion (random walk).
- H > 0.5: Persistent trending regime (liquidity dry-up cascades).
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict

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
def _rs_statistic_kernel(series_f64: np.ndarray) -> float:
    n = len(series_f64)
    if n < 4:
        return 1.0
        
    mean_val = np.mean(series_f64)
    dev = series_f64 - mean_val
    cum_dev = np.cumsum(dev)
    r_val = np.max(cum_dev) - np.min(cum_dev)
    s_val = np.std(series_f64)
    
    if s_val < 1e-12:
        return 1.0
    return r_val / s_val

def compute_hurst_exponent(series: pd.Series, max_subseries: int = 16) -> Dict:
    """
    Compute Hurst Exponent H via log-log linear regression of rescaled range R/S.
    """
    ts = series.dropna().values.astype(np.float64)
    n = len(ts)
    if n < 32:
        return {"hurst_exponent": 0.5, "regime": "Insufficient Data"}
        
    window_sizes = []
    rs_values = []
    
    # Evaluate dyadic sub-windows
    min_win = 8
    max_win = n // 2
    step = max(1, (max_win - min_win) // max_subseries)
    
    for win in range(min_win, max_win, step):
        num_splits = n // win
        rs_sub = []
        for i in range(num_splits):
            chunk = ts[i * win:(i + 1) * win]
            rs_sub.append(_rs_statistic_kernel(chunk))
        if len(rs_sub) > 0:
            window_sizes.append(win)
            rs_values.append(np.mean(rs_sub))
            
    if len(window_sizes) < 3:
        return {"hurst_exponent": 0.5, "regime": "Random Walk (Neutral)"}
        
    log_w = np.log(window_sizes)
    log_rs = np.log(rs_values)
    
    # OLS fit: ln(R/S) = c + H * ln(tau)
    poly = np.polyfit(log_w, log_rs, 1)
    h_val = float(np.clip(poly[0], 0.01, 0.99))
    
    if h_val < 0.45:
        regime = "Anti-Persistent (Mean-Reverting Depth)"
    elif h_val > 0.55:
        regime = "Persistent (Cascading Fragility)"
    else:
        regime = "Random Walk (Efficient Depth)"
        
    return {
        "hurst_exponent": round(h_val, 4),
        "regime": regime,
        "n_observations": n,
        "rs_r2": round(float(np.corrcoef(log_w, log_rs)[0, 1] ** 2), 4)
    }
