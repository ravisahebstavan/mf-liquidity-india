"""
Hawkes Point Process Simulation Test Suite.
Tests Bivariate Hawkes Ogata Thinning Simulation.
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

