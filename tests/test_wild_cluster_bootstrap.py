"""
Unit & Integration Tests for Restricted Wild Cluster Bootstrap (WCR-Webb).
"""
import pytest
import numpy as np
import pandas as pd
from src.analysis.wild_cluster_bootstrap import run_wild_cluster_bootstrap_wcr, WEBB_WEIGHTS

def test_webb_weights_moments():
    """Verify that the 6-point Webb weights satisfy E[w]=0, E[w^2]=1."""
    assert len(WEBB_WEIGHTS) == 6
    assert np.isclose(np.mean(WEBB_WEIGHTS), 0.0)
    assert np.isclose(np.mean(WEBB_WEIGHTS ** 2), 1.0)

def test_wcr_bootstrap_synthetic_null():
    """Verify size properties of WCR under a true synthetic null (beta = 0)."""
    np.random.seed(123)
    G = 10
    T = 50
    records = []
    for g in range(G):
        c_effect = np.random.normal(0, 1)
        for t in range(T):
            x = np.random.normal(15, 3)
            # y independent of x (beta = 0)
            y = c_effect + np.random.normal(0, 1)
            records.append({"ticker": f"STK_{g}", "log_illiq": y, "footprint": x, "flow": np.random.normal(0, 1)})
            
    df_synth = pd.DataFrame(records)
    res = run_wild_cluster_bootstrap_wcr(df_synth, "log_illiq", "footprint", ["flow"], B=999, random_seed=42)
    
    assert res["num_clusters_G"] == 10
    assert res["replications_B"] == 999
    # Under true null, p-value should not falsely reject at 0.01
    assert res["p_value_wcr_webb"] > 0.01

def test_wcr_bootstrap_real_panel():
    """Verify WCR execution on real panel dataset."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    df_panel = pd.read_parquet(root / "data" / "final" / "m2_monthly_panel.parquet")
    
    res = run_wild_cluster_bootstrap_wcr(
        df=df_panel,
        dep_var="log_amihud",
        target_var="mutual_funds_pct",
        control_vars=["delta_flow_k_cr"],
        cluster_col="ticker",
        B=1999,
        random_seed=42
    )
    
    assert res["num_clusters_G"] == 10
    assert res["beta_1"] < -0.20
    assert res["p_value_wcr_webb"] < 0.05
