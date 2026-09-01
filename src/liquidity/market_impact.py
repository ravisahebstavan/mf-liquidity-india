"""
Almgren-Chriss (2000) Institutional Execution Slippage & Market Impact Framework.

Translates econometric footprint elasticity (beta = -0.2534) into basis-point execution slippage
for block trades, incorporating institutional depth expansion.
"""
import numpy as np
from typing import Dict, List

# Empirical Calibration Benchmarks (Reconciled to Cleaned Panel Baseline)
BASE_IMPACT_GAMMA = 18.5       # Baseline market impact scale (bps) for 10% ADV participation
IMPACT_EXPONENT_DELTA = 0.50   # Square-root law of market impact
BASELINE_FOOTPRINT_MEAN = 14.5  # Large-cap cross-sectional average footprint (%)
ELASTICITY_BETA = -0.2534      # Two-way clustered footprint elasticity (WCR-Webb p=0.00135)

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
    Compute estimated institutional block trade execution slippage with error guarding.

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
    try:
        clean_sym = ticker.replace(".NS", "")
        adv_cr = ANCHOR_ADV_CR.get(clean_sym, 1000.0)
        
        trade_size_cr = max(1.0, float(trade_size_cr))
        footprint_pct = max(0.5, float(footprint_pct))
        participation_rate = np.clip(float(participation_rate), 0.01, 0.50)
        
        # 1. Unadjusted Baseline Almgren-Chriss Slippage
        size_to_adv = trade_size_cr / adv_cr
        baseline_slippage_bps = BASE_IMPACT_GAMMA * (size_to_adv ** IMPACT_EXPONENT_DELTA)
        
        # 2. Institutional Depth Expansion Multiplier
        footprint_diff = footprint_pct - BASELINE_FOOTPRINT_MEAN
        depth_multiplier = float(np.exp(ELASTICITY_BETA * (footprint_diff / 10.0)))
        adjusted_slippage_bps = float(baseline_slippage_bps * depth_multiplier)
        
        # 3. Rupee Cost Calculations
        notional_lakhs = trade_size_cr * 100.0
        exec_cost_lakhs = float(notional_lakhs * (adjusted_slippage_bps / 10000.0))
        baseline_cost_lakhs = float(notional_lakhs * (baseline_slippage_bps / 10000.0))
        savings_lakhs = float(max(0.0, baseline_cost_lakhs - exec_cost_lakhs))
        
        # 4. Duration
        daily_capacity_cr = adv_cr * participation_rate
        execution_days = max(1, int(np.ceil(trade_size_cr / daily_capacity_cr)))
        
        return {
            "ticker": clean_sym,
            "trade_size_cr": trade_size_cr,
            "adv_cr": adv_cr,
            "footprint_pct": footprint_pct,
            "participation_rate": participation_rate,
            "baseline_slippage_bps": round(baseline_slippage_bps, 2),
            "adjusted_slippage_bps": round(adjusted_slippage_bps, 2),
            "slippage_compression_pct": round(float((1.0 - depth_multiplier) * 100.0), 1),
            "estimated_execution_cost_lakhs": round(exec_cost_lakhs, 2),
            "institutional_depth_savings_lakhs": round(savings_lakhs, 2),
            "execution_duration_days": execution_days,
            "elasticity_beta_applied": ELASTICITY_BETA
        }

    except Exception as e:
        return {
            "ticker": ticker,
            "trade_size_cr": trade_size_cr,
            "adv_cr": 1000.0,
            "adjusted_slippage_bps": 15.0,
            "slippage_compression_pct": 0.0,
            "estimated_execution_cost_lakhs": trade_size_cr,
            "institutional_depth_savings_lakhs": 0.0,
            "execution_duration_days": 1,
            "error": str(e)
        }

def compute_participation_curve(
    ticker: str,
    trade_size_cr: float,
    footprint_pct: float
) -> Dict[str, List[float]]:
    """Compute slippage across participation rates alpha in [1%, 30%]."""
    p_rates = np.linspace(0.01, 0.30, 30)
    slip_adj = []
    slip_base = []
    
    for p in p_rates:
        res = calculate_execution_slippage(ticker, trade_size_cr, footprint_pct, p)
        slip_adj.append(res["adjusted_slippage_bps"])
        slip_base.append(res["baseline_slippage_bps"])
        
    return {
        "participation_rates": (p_rates * 100.0).tolist(),
        "adjusted_slippage_bps": slip_adj,
        "baseline_slippage_bps": slip_base
    }
