"""
Almgren-Chriss (2000) Institutional Execution Slippage & Market Impact Framework.

Translates econometric footprint elasticity (beta) into basis-point execution slippage
for block trades, incorporating institutional depth expansion.
"""
import numpy as np
from typing import Dict

# Empirical Calibration Benchmarks
BASE_IMPACT_GAMMA = 18.5       # Baseline market impact scale (bps) for 10% ADV participation
IMPACT_EXPONENT_DELTA = 0.50   # Square-root law of market impact
BASELINE_FOOTPRINT_MEAN = 14.5  # Large-cap cross-sectional average footprint (%)
ELASTICITY_BETA = -0.1899      # Two-way clustered footprint elasticity

# Typical Daily Average Volume (ADV in ₹ Crore) for Large-Cap Universe
ANCHOR_ADV_CR = {
    "RELIANCE": 1850.0,
    "TCS": 1200.0,
    "HDFCBANK": 2100.0,
    "INFY": 1150.0,
    "ICICIBANK": 1450.0,
    "SBIN": 1300.0,
    "BHARTIARTL": 950.0,
    "ITC": 850.0,
    "LT": 780.0,
    "KOTAKBANK": 720.0
}

def calculate_execution_slippage(
    ticker: str,
    trade_size_cr: float,
    footprint_pct: float = 16.5,
    participation_rate: float = 0.10
) -> Dict:
    """
    Compute estimated institutional block trade execution slippage.

    Parameters
    ----------
    ticker : str
        Asset ticker symbol (e.g., 'RELIANCE', 'TCS').
    trade_size_cr : float
        Notional block trade size in ₹ Crore.
    footprint_pct : float
        Current Domestic Mutual Fund Ownership Footprint (X%).
    participation_rate : float
        Target execution participation rate of daily volume (default 10%).

    Returns
    -------
    dict
        Detailed execution cost decomposition in basis points and ₹ Lakhs.
    """
    clean_sym = ticker.replace(".NS", "")
    adv_cr = ANCHOR_ADV_CR.get(clean_sym, 1000.0)
    
    # 1. Unadjusted Baseline Almgren-Chriss Slippage: Cost = Gamma * (Size / ADV)^Delta
    size_to_adv = trade_size_cr / adv_cr
    baseline_slippage_bps = BASE_IMPACT_GAMMA * (size_to_adv ** IMPACT_EXPONENT_DELTA)
    
    # 2. Footprint-Dampened Impact Cost:
    # Impact_Cost = Baseline * exp(beta * (X - X_bar))
    delta_x = footprint_pct - BASELINE_FOOTPRINT_MEAN
    deepening_factor = np.exp(ELASTICITY_BETA * (delta_x / 10.0))
    adjusted_slippage_bps = baseline_slippage_bps * deepening_factor
    
    # 3. Financial Cost in ₹ Lakhs
    trade_size_lakhs = trade_size_cr * 100.0
    baseline_cost_lakhs = trade_size_lakhs * (baseline_slippage_bps / 10000.0)
    adjusted_cost_lakhs = trade_size_lakhs * (adjusted_slippage_bps / 10000.0)
    savings_lakhs = baseline_cost_lakhs - adjusted_cost_lakhs
    
    # Execution Duration: Days required at target participation rate
    execution_days = trade_size_cr / (adv_cr * participation_rate)
    
    return {
        "ticker": clean_sym,
        "trade_size_cr": trade_size_cr,
        "adv_cr": adv_cr,
        "footprint_pct": footprint_pct,
        "baseline_slippage_bps": round(float(baseline_slippage_bps), 2),
        "adjusted_slippage_bps": round(float(adjusted_slippage_bps), 2),
        "slippage_compression_pct": round(float((1.0 - deepening_factor) * 100.0), 2),
        "estimated_execution_cost_lakhs": round(float(adjusted_cost_lakhs), 2),
        "institutional_depth_savings_lakhs": round(float(savings_lakhs), 2),
        "execution_duration_days": round(float(execution_days), 1)
    }

if __name__ == "__main__":
    res = calculate_execution_slippage("RELIANCE", 100.0, footprint_pct=16.8)
    print("Reliance Execution Slippage:", res)
