"""
Super Saiyan Blue (SSB) Verification Suite.
Tests 20-Ticker Panel Balance, Cont Multi-Level OFI, Jaisson-Rosenbaum Hawkes-to-Rough Scaling, and Athey-Wager Causal Forest.
"""
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pytest
import numpy as np
import pandas as pd

from src.liquidity.multilevel_ofi import simulate_multilevel_order_book_ofi
from src.liquidity.rough_hawkes_bridge import simulate_hawkes_to_rough_convergence
from src.analysis.causal_forest import run_causal_forest_heterogeneity

def test_20_ticker_panel_balance_and_integrity():
    """Verify 20-ticker panel has exactly 1,500 observations across 10 large-caps and 10 mid-caps."""
    p_path = repo_root / "data" / "final" / "m2_monthly_panel_20stocks.parquet"
    assert p_path.exists(), "20-ticker parquet panel must exist on disk."
    df = pd.read_parquet(p_path)
    
    assert len(df) == 1500, f"Expected 1,500 rows, got {len(df)}"
    assert df["ticker"].nunique() == 20, f"Expected 20 tickers, got {df['ticker'].nunique()}"
    assert df["date"].nunique() == 75, f"Expected 75 months, got {df['date'].nunique()}"
    assert df.isnull().sum().sum() == 0, "Panel must not contain null values."
    
    # Check segments
    assert (df["segment"] == "LARGECAP").sum() == 750
    assert (df["segment"] == "MIDCAP").sum() == 750

def test_multilevel_ofi_pca_properties():
    """Verify Cont et al. (2023) Multi-Level OFI leading eigenvalue and R2 explanatory gain."""
    ofi_res = simulate_multilevel_order_book_ofi(num_steps=300, num_levels=5, random_state=42)
    
    assert ofi_res["leading_eigenvalue_pct"] >= 75.0, "Leading principal component must explain > 75% of multi-queue variance."
    assert ofi_res["r2_integrated_multi_level"] >= ofi_res["r2_level_1_top_of_book"], "Integrated OFI must explain equal or more price variance than top-of-book."
    assert len(ofi_res["weights_table"]) == 5

def test_hawkes_to_rough_volatility_scaling_limit():
    """Verify Jaisson-Rosenbaum (2016) asymptotic limit yields rough volatility (H = alpha - 1/2 << 1/2)."""
    hr_res = simulate_hawkes_to_rough_convergence(alpha=0.55, num_grid=150, random_state=42)
    
    assert hr_res["theoretical_hurst_H"] == pytest.approx(0.05, abs=1e-3)
    assert hr_res["is_rough"], "Scaled Hawkes process must exhibit rough volatility (H < 0.20)."
    assert len(hr_res["trajectory"]) == 150

def test_causal_forest_heterogeneity_spread():
    """Verify Athey-Wager Causal Forest estimates negative ATE and confirms mid-cap elasticity amplification."""
    cf_res = run_causal_forest_heterogeneity(n_estimators=60, random_state=42)
    
    assert cf_res["ate_overall"] < 0, "Overall ATE elasticity must be negative."
    assert cf_res["tau_midcap"] < cf_res["tau_largecap"], "Mid-cap elasticity must be more negative than large-cap."
    assert cf_res["heterogeneity_ratio"] >= 1.3, "Mid-cap elasticity amplification must exceed 1.3x."
    assert len(cf_res["subgroups"]) == 5
