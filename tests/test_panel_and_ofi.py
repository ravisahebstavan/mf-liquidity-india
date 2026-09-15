"""
High-Frequency Microstructure and Rough Physics Verification Suite.
Tests Real 10-Stock Panel Balance, Cont Multi-Level OFI, and Jaisson-Rosenbaum Rough Scaling.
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

def test_10_ticker_panel_balance_and_integrity():
    """Verify real 10-ticker panel has exactly 750 observations across 10 authentic large-caps."""
    p_path = repo_root / "data" / "final" / "m2_monthly_panel.parquet"
    assert p_path.exists(), "10-ticker parquet panel must exist on disk."
    df = pd.read_parquet(p_path)
    
    assert len(df) == 750, f"Expected 750 rows, got {len(df)}"
    assert df["ticker"].nunique() == 10, f"Expected 10 tickers, got {df['ticker'].nunique()}"
    assert df["date"].nunique() == 75, f"Expected 75 months, got {df['date'].nunique()}"
    
    # Core regression variables must be 100% complete with 0 nulls
    core_cols = ["ticker", "date", "log_amihud", "mutual_funds_pct", "quarter_ref", "filing_deadline"]
    assert df[core_cols].isnull().sum().sum() == 0, "Core panel variables must not contain null values."

def test_multilevel_ofi_pca_properties():
    """Verify Cont et al. (2023) Multi-Level OFI leading eigenvalue and R2 explanatory gain."""
    ofi_res = simulate_multilevel_order_book_ofi(num_steps=300, num_levels=5, random_state=42)
    
    assert ofi_res["leading_eigenvalue_pct"] >= 75.0, "Leading principal component must explain > 75% of multi-queue variance."
    assert ofi_res["r2_integrated_multi_level"] >= ofi_res["r2_level_1_top_of_book"], "Integrated OFI must explain equal or more price variance than top-of-book."
    assert len(ofi_res["weights_table"]) == 5

def test_hawkes_to_rough_volatility_scaling_limit():
    """Verify Jaisson-Rosenbaum (2016) asymptotic limit yields rough volatility (H = alpha - 0.50)."""
    hr_res = simulate_hawkes_to_rough_convergence(alpha=0.55, num_grid=150, random_state=42)
    
    assert hr_res["theoretical_hurst_H"] == pytest.approx(0.05, abs=1e-3)
    assert hr_res["is_rough"], "Scaled Hawkes process must exhibit rough volatility (H < 0.20)."
    assert len(hr_res["trajectory"]) == 150
