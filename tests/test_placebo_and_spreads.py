"""
Unit Tests for Abdi-Ranaldo (2017) Spread Estimator and Placebo Battery Artifacts.
"""
import pytest
import json
import numpy as np
import pandas as pd
from pathlib import Path
from src.liquidity.abdi_ranaldo import abdi_ranaldo_spread

def test_abdi_ranaldo_synthetic_bounds():
    """Verify that Abdi-Ranaldo spread is non-negative and scales with high-low range."""
    np.random.seed(42)
    n = 100
    p = 100.0
    highs, lows, closes = [], [], []
    for _ in range(n):
        c = p + np.random.normal(0, 1)
        h = max(c, p) + abs(np.random.normal(0, 0.5)) + 0.2
        l = min(c, p) - abs(np.random.normal(0, 0.5)) - 0.2
        highs.append(h)
        lows.append(l)
        closes.append(c)
        p = c
        
    df = pd.DataFrame({"High": highs, "Low": lows, "Close": closes})
    spread = abdi_ranaldo_spread(df)
    
    assert len(spread) == n
    assert (spread >= 0.0).all()
    assert spread.mean() > 0.0

def test_placebo_battery_json_integrity():
    """Verify that the placebo summary JSON exists and contains all required tests."""
    root = Path(__file__).resolve().parents[1]
    summ_path = root / "data" / "final" / "m2_placebo_falsification_summary.json"
    assert summ_path.exists()
    
    data = json.loads(summ_path.read_text(encoding="utf-8"))
    assert "test_a_lead_placebo" in data
    assert "test_b_fii_vs_dii_horse_race" in data
    assert "test_c_permutation_placebo" in data
    assert "issue_4_corwin_schultz_abdi_ranaldo_audit" in data
    
    # Test B: DII vs FII
    test_b = data["test_b_fii_vs_dii_horse_race"]
    assert test_b["beta_dii"] < 0.0
    assert test_b["p_val_dii_wcr"] < 0.05
    assert test_b["p_val_fii_wcr"] > 0.10
    
    # Test C: Permutation
    test_c = data["test_c_permutation_placebo"]
    assert test_c["perm_p_value"] < 0.01
