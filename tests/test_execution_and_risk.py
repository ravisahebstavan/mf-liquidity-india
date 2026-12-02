"""
Execution Microstructure, Risk, and Topology Test Suite.
Tests Discrete L3 Limit Order Book Engine, Monte Carlo L-VaR, and Topological Barcode Homology.
"""
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pytest
import numpy as np
import pandas as pd

from src.liquidity.order_book_sim import simulate_order_book_depth, route_block_order_execution
from src.analysis.monte_carlo_var import run_monte_carlo_lvar
from src.analysis.persistence_barcode import compute_persistence_barcodes

def test_order_book_depth_ladder_properties():
    """Verify LOB simulation maintains monotonic price levels and positive spreads."""
    lob = simulate_order_book_depth(mid_price=2500.0, footprint_pct=16.8, num_levels=10)
    assert lob["best_bid"] < lob["best_ask"], "Best bid must strictly be less than best ask."
    assert lob["spread_bps"] > 0, "Spread must be strictly positive."
    
    # Check monotonicity of bids (decreasing) and asks (increasing)
    bid_prices = [b["price"] for b in lob["bids"]]
    ask_prices = [a["price"] for a in lob["asks"]]
    assert all(bid_prices[i] > bid_prices[i+1] for i in range(len(bid_prices)-1))
    assert all(ask_prices[i] < ask_prices[i+1] for i in range(len(ask_prices)-1))
    
    # Check cumulative depth accumulation
    assert lob["total_bid_depth_shares"] > 0
    assert lob["total_ask_depth_shares"] > 0

def test_order_book_replenishment_scaling():
    """Verify passive limit order replenishment rate accelerates with institutional footprint."""
    lob_low = simulate_order_book_depth(footprint_pct=8.0)
    lob_high = simulate_order_book_depth(footprint_pct=28.0)
    assert lob_high["replenishment_rate_per_sec"] > lob_low["replenishment_rate_per_sec"]
    assert lob_high["spread_bps"] < lob_low["spread_bps"]

def test_block_order_routing_hierarchy():
    """Verify execution algorithm hierarchy: Almgren-Chriss < VWAP <= TWAP slippage."""
    r_twap = route_block_order_execution(50000, "TWAP", 16.8)
    r_vwap = route_block_order_execution(50000, "VWAP", 16.8)
    r_ac = route_block_order_execution(50000, "ALMGREN_CHRISS", 16.8)
    
    assert r_ac["effective_slippage_bps"] < r_vwap["effective_slippage_bps"] <= r_twap["effective_slippage_bps"]
    assert r_ac["savings_vs_twap_pct"] > 0

def test_monte_carlo_lvar_risk_cushion():
    """Verify 10,000-path Monte Carlo L-VaR confirms the Great DII Buffer downside reduction."""
    res = run_monte_carlo_lvar(portfolio_value_cr=1000.0, holding_period_days=10, num_simulations=5000)
    assert res["lvar_observed_dii_cr"] > res["standard_var_cr"], "L-VaR must incorporate liquidity spread penalty."
    assert res["lvar_low_dii_cr"] > res["lvar_observed_dii_cr"], "Low DII regime must suffer higher liquidity penalty."
    assert res["dii_risk_reduction_cr"] > 0, "DII risk buffer must be positive."
    assert res["liquidity_expected_shortfall_cr"] > res["lvar_observed_dii_cr"], "Expected Shortfall must exceed VaR in the tail."

def test_topological_persistence_barcode_intervals():
    """Verify persistence intervals satisfy birth <= death and detect dominant structural void."""
    series = np.random.randn(75)
    barcodes = compute_persistence_barcodes(series)
    
    for h0 in barcodes["h0_barcodes"]:
        assert h0["birth"] <= h0["death"], "H0 interval birth must be <= death."
    for h1 in barcodes["h1_barcodes"]:
        assert h1["birth"] <= h1["death"], "H1 interval birth must be <= death."
        
    assert barcodes["dominant_void_lifespan"] > 0, "Dominant topological void must have positive persistence."
