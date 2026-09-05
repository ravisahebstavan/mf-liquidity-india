"""
Ultimate Quantitative Apex Physics Test Suite.
Tests Bouchaud Propagator Impact, Chernozhukov DML, Fredholm Optimal Execution, and MODWT Wavelets.
"""
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pytest
import numpy as np
import pandas as pd

from src.liquidity.propagator_kernel import compute_propagator_kernel, simulate_transient_price_impact
from src.analysis.double_machine_learning import run_double_machine_learning
from src.liquidity.optimal_propagator_execution import solve_fredholm_optimal_execution
from src.analysis.wavelet_multiscale import compute_modwt_wavelet_decomposition

def test_bouchaud_propagator_decay_properties():
    """Verify Bouchaud kernel is monotonically decreasing and generates post-trade relaxation."""
    t_grid = np.linspace(0.0, 10.0, 50)
    g_vals = compute_propagator_kernel(t_grid, gamma=0.5, tau=1.0)
    
    # Kernel monotonicity
    assert all(g_vals[i] >= g_vals[i+1] for i in range(len(g_vals)-1)), "Propagator kernel must be monotonically decreasing."
    assert g_vals[0] > 0, "Propagator initial amplitude must be positive."
    
    # Transient execution simulation
    sim = simulate_transient_price_impact(execution_horizon=10.0, gamma=0.5, schedule="TWAP")
    assert sim["peak_impact_bps"] > sim["relaxed_impact_bps"], "Post-execution impact must decay."
    assert sim["decay_pct"] > 0, "Decay percentage must be strictly positive."

def test_double_machine_learning_orthogonality():
    """Verify Chernozhukov DML estimates robust negative causal elasticity after non-linear cross-fitting."""
    dml_res = run_double_machine_learning(n_splits=3, random_state=101)
    assert dml_res["theta_causal_elasticity"] < 0, "Causal elasticity theta must be negative."
    assert dml_res["t_statistic"] < -2.0, "t-statistic must indicate statistical significance."
    assert dml_res["ci_95_lower"] <= dml_res["theta_causal_elasticity"] <= dml_res["ci_95_upper"]
    assert dml_res["is_statistically_significant"]

def test_fredholm_optimal_execution_regularity():
    """Verify Fredholm integral optimal execution minimizes trading impact costs vs linear TWAP."""
    exec_res = solve_fredholm_optimal_execution(total_shares=50000.0, horizon_sec=1800.0, gamma=0.5)
    assert exec_res["cost_optimal_lakhs"] <= exec_res["cost_twap_lakhs"], "Optimal execution cost must not exceed TWAP."
    assert exec_res["savings_vs_twap_pct"] >= 0, "Cost savings vs TWAP must be non-negative."
    
    # Inventory boundary conditions
    profile = exec_res["profile"]
    assert profile[0]["remaining_inventory_shares"] > 0
    assert profile[-1]["remaining_inventory_shares"] == pytest.approx(0.0, abs=100.0)

def test_modwt_wavelet_energy_conservation():
    """Verify MODWT multi-scale decomposition satisfies energy conservation across frequency bands."""
    series = np.sin(np.linspace(0, 10, 80)) + np.random.normal(0, 0.2, 80)
    w_res = compute_modwt_wavelet_decomposition(series, num_levels=3)
    
    assert w_res["total_variance"] > 0
    assert w_res["is_energy_conserved"], "MODWT wavelet variance must conserve total series energy."
    assert len(w_res["table"]) == 4, "Must decompose across 4 dyadic scale bands (D1, D2, D3, S3)."
