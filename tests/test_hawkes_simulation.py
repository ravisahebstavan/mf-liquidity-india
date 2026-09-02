"""
Omni-Zeno Singularity Test Suite.
Tests Bivariate Hawkes Ogata Thinning Simulation and Bartik Rotemberg Weight Diagnostics.
"""
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pytest
import numpy as np
import pandas as pd

from src.liquidity.hawkes_simulator import simulate_ogata_hawkes
from src.analysis.rotemberg_diagnostics import compute_rotemberg_weights, ANCHORS

def test_hawkes_ogata_thinning_properties():
    """Verify Ogata thinning produces strictly ordered timestamps and subcritical stability."""
    res = simulate_ogata_hawkes(t_max=35.0, seed=123)
    assert res["is_subcritical"], "Hawkes branching ratio must be subcritical (rho < 1.0)."
    assert res["spectral_radius"] < 1.0, f"Expected rho < 1.0, got {res['spectral_radius']}"
    
    # Check monotonicity of timestamps
    dii_events = res["events_dii"]
    mm_events = res["events_mm"]
    if len(dii_events) > 1:
        assert all(dii_events[i] < dii_events[i+1] for i in range(len(dii_events)-1))
    if len(mm_events) > 1:
        assert all(mm_events[i] < mm_events[i+1] for i in range(len(mm_events)-1))
        
    # Check that intensities are strictly positive
    for point in res["trajectory"]:
        assert point["intensity_dii"] > 0
        assert point["intensity_mm"] > 0
        assert point["total_intensity"] == pytest.approx(point["intensity_dii"] + point["intensity_mm"], rel=1e-2)

def test_rotemberg_weights_partition_of_unity():
    """Verify Rotemberg weights form an exact partition of unity (sum = 1.0) and all weights > 0."""
    rotem = compute_rotemberg_weights(beta_2sls=-0.2408)
    assert rotem["sum_rotemberg_weights"] == pytest.approx(1.0, abs=1e-4)
    
    weights = rotem["weights"]
    assert len(weights) == len(ANCHORS)
    for sym, w in weights.items():
        assert 0.0 < w < 1.0, f"Weight for {sym} ({w}) must be strictly between 0 and 1."
        
    # Check that top driver is RELIANCE and accounts for ~25% of identification
    assert rotem["top_instrument_driver"] == "RELIANCE"
    assert 20.0 < rotem["top_driver_weight_pct"] < 30.0

def test_rotemberg_weighted_beta_recovery():
    """Verify that the Rotemberg-weighted average beta recovers the overall 2SLS estimate."""
    rotem = compute_rotemberg_weights(beta_2sls=-0.2408)
    table = pd.DataFrame(rotem["table"])
    weighted_sum = (table["rotemberg_weight"] * table["stock_beta_2sls"]).sum()
    assert weighted_sum == pytest.approx(-0.2408, abs=0.03)
