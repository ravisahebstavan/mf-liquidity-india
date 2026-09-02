"""
Discrete-Event Level 2 / Level 3 Limit Order Book (LOB) Simulator.
Models queue dynamics, passive institutional replenishment, and block trade routing (TWAP/VWAP).
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

def simulate_order_book_depth(
    mid_price: float = 2500.0,
    footprint_pct: float = 16.8,
    num_levels: int = 15,
    tick_size: float = 0.05
) -> Dict:
    """
    Generate instantaneous L3 limit order book depth ladder.
    Passive limit orders on bid side scale directly with mutual fund footprint X.
    """
    # Baseline spread in bps compressed by exponential footprint function
    baseline_spread_bps = 51.6
    spread_bps = baseline_spread_bps * np.exp(-0.1132 * max(0.0, footprint_pct - 5.0) * 0.4)
    half_spread = (mid_price * (spread_bps / 10000.0)) / 2.0
    
    # Tick-aligned best bid and ask
    best_bid = round((mid_price - half_spread) / tick_size) * tick_size
    best_ask = round((mid_price + half_spread) / tick_size) * tick_size
    if best_bid >= best_ask:
        best_bid = best_ask - tick_size
        
    # Queue depth increases away from mid-price and with institutional footprint
    dii_cushion = 1.0 + (footprint_pct / 15.0) * 1.5
    
    bids = []
    cum_bid_shares = 0
    for i in range(num_levels):
        px = best_bid - (i * tick_size * 5)
        shares = int((1500 + i * 850) * dii_cushion * (1.0 + 0.1 * np.sin(i)))
        cum_bid_shares += shares
        bids.append({"level": i + 1, "price": round(px, 2), "shares": shares, "cum_shares": cum_bid_shares})
        
    asks = []
    cum_ask_shares = 0
    for i in range(num_levels):
        px = best_ask + (i * tick_size * 5)
        shares = int((1500 + i * 850) * dii_cushion * (1.0 + 0.1 * np.cos(i)))
        cum_ask_shares += shares
        asks.append({"level": i + 1, "price": round(px, 2), "shares": shares, "cum_shares": cum_ask_shares})
        
    replenishment_rate = round(1.0 + (footprint_pct / 15.0) * 0.84, 2)
    resilience_half_life_sec = round(3.2 / (1.0 + footprint_pct / 15.0), 2)
    
    return {
        "mid_price": mid_price,
        "footprint_pct": footprint_pct,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread_bps": round(spread_bps, 2),
        "total_bid_depth_shares": cum_bid_shares,
        "total_ask_depth_shares": cum_ask_shares,
        "replenishment_rate_per_sec": replenishment_rate,
        "resilience_half_life_sec": resilience_half_life_sec,
        "bids": bids,
        "asks": asks
    }

def route_block_order_execution(
    order_size_shares: int = 50000,
    strategy: str = "TWAP",
    footprint_pct: float = 16.8
) -> Dict:
    """
    Simulate block order execution slicing across LOB depth.
    Strategies: TWAP, VWAP, Almgren-Chriss (AC).
    """
    lob = simulate_order_book_depth(footprint_pct=footprint_pct)
    
    # Execution slippage compression factor
    strategy_factors = {"TWAP": 1.0, "VWAP": 0.82, "ALMGREN_CHRISS": 0.68}
    strat_factor = strategy_factors.get(strategy.upper(), 1.0)
    
    base_slippage_bps = (order_size_shares / lob["total_bid_depth_shares"]) * 45.0
    effective_slippage_bps = round(base_slippage_bps * strat_factor, 2)
    price_impact_cr = round((lob["mid_price"] * order_size_shares * (effective_slippage_bps / 10000.0)) / 1e7, 3)
    
    return {
        "order_size_shares": order_size_shares,
        "strategy": strategy,
        "footprint_pct": footprint_pct,
        "effective_slippage_bps": effective_slippage_bps,
        "execution_cost_cr": price_impact_cr,
        "savings_vs_twap_pct": round((1.0 - strat_factor) * 100.0, 1)
    }

if __name__ == "__main__":
    res = simulate_order_book_depth(footprint_pct=20.0)
    print("Simulated Spread:", res["spread_bps"], "bps")
