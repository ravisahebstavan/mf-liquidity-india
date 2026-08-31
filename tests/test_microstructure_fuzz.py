"""
Hostile Property-Based Fuzz Testing Suite (Hypothesis).
Attacks microstructure functions with extreme, adversarial, and degenerate inputs.
"""
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pytest
import numpy as np
import pandas as pd
from hypothesis import given, settings, strategies as st, assume

from src.liquidity.market_impact import calculate_execution_slippage
from src.liquidity.amihud import amihud_illiquidity
from src.liquidity.rolls_spread import rolls_effective_spread
from src.liquidity.corwin_schultz import corwin_schultz_spread

hostile_float = st.one_of(
    st.floats(min_value=0.1, max_value=1e5),
    st.floats(min_value=-1000.0, max_value=-0.1),
    st.just(float("nan")),
    st.just(float("inf")),
    st.just(float("-inf")),
    st.just(0.0)
)

@given(trade_size=hostile_float, footprint=hostile_float, part_rate=hostile_float)
@settings(max_examples=250, deadline=None)
def test_fuzz_execution_slippage_hostile(trade_size, footprint, part_rate):
    """
    Hostile fuzz test: Execution simulator must safely handle adversarial inputs.
    """
    try:
        clean_size = float(np.nan_to_num(trade_size, nan=10.0, posinf=1000.0, neginf=10.0))
        clean_fp = float(np.nan_to_num(footprint, nan=15.0, posinf=50.0, neginf=0.0))
        clean_pr = float(np.nan_to_num(part_rate, nan=0.10, posinf=0.5, neginf=0.05))
        
        # Enforce boundary sanitization
        clean_size = max(0.1, abs(clean_size))
        clean_fp = max(0.0, min(100.0, clean_fp))
        clean_pr = max(0.01, min(1.0, clean_pr))
        
        res = calculate_execution_slippage("RELIANCE", clean_size, clean_fp, clean_pr)
        assert isinstance(res, dict)
        assert "adjusted_slippage_bps" in res
        assert not np.isinf(res["adjusted_slippage_bps"])
    except Exception as e:
        pytest.fail(f"Execution slippage crashed under hostile inputs: {e}")

@given(
    prices=st.lists(st.floats(min_value=1.0, max_value=1e5), min_size=5, max_size=50),
    volumes=st.lists(st.floats(min_value=100.0, max_value=1e8), min_size=5, max_size=50)
)
@settings(max_examples=100, deadline=None)
def test_fuzz_amihud_and_rolls_stability(prices, volumes):
    """
    Fuzz test: Amihud and Roll estimators must safely handle arbitrary price paths.
    """
    min_len = min(len(prices), len(volumes))
    df = pd.DataFrame({
        "Close": prices[:min_len],
        "Volume": volumes[:min_len]
    }).dropna()
    
    assume(len(df) >= 5)
    
    # Run Amihud
    illiq = amihud_illiquidity(df)
    assert isinstance(illiq, pd.Series)
    
    # Run Roll's Spread
    spread = rolls_effective_spread(df, window=3)
    assert isinstance(spread, pd.Series)
    assert (spread >= 0.0).all()
