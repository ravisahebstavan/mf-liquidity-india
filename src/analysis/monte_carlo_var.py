"""
10,000-Path Monte Carlo Liquidity-Adjusted Value-at-Risk (L-VaR) Engine.
Models joint fat-tailed price returns and endogenous liquidity dry-ups across NSE Large-Cap portfolios.
Quantifies the 'Great Indian DII Buffer' risk reduction.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple

def run_monte_carlo_lvar(
    portfolio_value_cr: float = 1000.0,
    holding_period_days: int = 10,
    confidence_level: float = 0.99,
    num_simulations: int = 10000,
    baseline_footprint_pct: float = 16.8
) -> Dict:
    """
    Compute Parametric VaR, Endogenous Liquidity-Adjusted VaR (L-VaR), and Expected Shortfall (ES).
    L-VaR = VaR_price + 0.5 * Position * Spread_impact(Q)
    """
    np.random.seed(42)
    
    # Calibrated daily parameters for NSE Top 10
    daily_vol = 0.0145  # 1.45% daily volatility (~23% annual)
    scaled_vol = daily_vol * np.sqrt(holding_period_days)
    
    # 1. Simulate fat-tailed Student-t asset returns (df=5)
    t_shocks = np.random.standard_t(df=5, size=num_simulations)
    simulated_returns = t_shocks * scaled_vol * np.sqrt(3.0 / 5.0)  # Scale to match variance
    
    # Standard 99% VaR (Zero liquidity friction)
    alpha = 1.0 - confidence_level
    var_price_pct = -float(np.percentile(simulated_returns, alpha * 100.0))
    var_price_cr = round(portfolio_value_cr * var_price_pct, 2)
    
    # 2. Endogenous Liquidity Costs under two regimes:
    # Regime A: Low Institutional Footprint (5.0%) -> High Illiquidity & Wide Spreads
    spread_low_dii_bps = 51.6
    liq_penalty_low_cr = portfolio_value_cr * 0.5 * (spread_low_dii_bps / 10000.0) * np.sqrt(holding_period_days)
    lvar_low_dii_cr = round(var_price_cr + liq_penalty_low_cr, 2)
    
    # Regime B: Observed Institutional Footprint (e.g. 16.8%) -> Deep Liquidity & Narrow Spreads
    spread_obs_dii_bps = 51.6 * np.exp(-0.1132 * max(0.0, baseline_footprint_pct - 5.0) * 0.4)
    liq_penalty_obs_cr = portfolio_value_cr * 0.5 * (spread_obs_dii_bps / 10000.0) * np.sqrt(holding_period_days)
    lvar_obs_dii_cr = round(var_price_cr + liq_penalty_obs_cr, 2)
    
    # Expected Shortfall (CVaR) - Tail Conditional Mean
    tail_returns = simulated_returns[simulated_returns <= -var_price_pct]
    es_price_cr = round(-float(np.mean(tail_returns)) * portfolio_value_cr, 2)
    l_es_obs_cr = round(es_price_cr + liq_penalty_obs_cr, 2)
    
    # The 'Great DII Buffer': Downside risk reduction
    risk_reduction_cr = round(lvar_low_dii_cr - lvar_obs_dii_cr, 2)
    risk_reduction_pct = round((risk_reduction_cr / lvar_low_dii_cr) * 100.0, 1)
    
    return {
        "portfolio_value_cr": portfolio_value_cr,
        "holding_period_days": holding_period_days,
        "confidence_level": confidence_level,
        "num_simulations": num_simulations,
        "baseline_footprint_pct": baseline_footprint_pct,
        "standard_var_cr": var_price_cr,
        "standard_expected_shortfall_cr": es_price_cr,
        "lvar_low_dii_cr": lvar_low_dii_cr,
        "lvar_observed_dii_cr": lvar_obs_dii_cr,
        "liquidity_expected_shortfall_cr": l_es_obs_cr,
        "dii_risk_reduction_cr": risk_reduction_cr,
        "dii_risk_reduction_pct": risk_reduction_pct,
        "interpretation": f"Sticky mutual fund presence compresses 99% portfolio L-VaR by ₹{risk_reduction_cr} Cr (-{risk_reduction_pct}%), providing a structural cushion during liquidity shocks."
    }

if __name__ == "__main__":
    res = run_monte_carlo_lvar()
    print("Monte Carlo L-VaR Result:", res["dii_risk_reduction_pct"], "% reduction")
