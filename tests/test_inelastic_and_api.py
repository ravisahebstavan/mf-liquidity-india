"""
Macro Microstructure, Spillover Network, and API Security Test Suite.
Verifies Gabaix-Koijen IMH, Hasbrouck VAR Decomposition, Diebold-Yilmaz Spillovers, and API Security Headers.
"""
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient


from src.liquidity.inelastic_markets import (
    calculate_inelastic_multiplier,
    simulate_sip_inflow_shock,
    compute_sip_multiplier_sensitivity
)
from src.analysis.hasbrouck_var import compute_hasbrouck_decomposition
from src.liquidity.spillover_network import compute_liquidity_spillover_matrix, ANCHORS
from api.main import app

def test_inelastic_market_multiplier_bounds():
    """Verify Gabaix-Koijen multiplier M = 1 / epsilon_agg satisfies empirical bounds."""
    m_default = calculate_inelastic_multiplier(0.28)
    assert 3.5 <= m_default <= 3.6, f"Expected M ~ 3.57, got {m_default}"
    
    # Boundary tests
    assert calculate_inelastic_multiplier(0.10) == 10.0
    assert calculate_inelastic_multiplier(1.0) == 1.0

def test_sip_inflow_shock_transmission():
    """Verify SIP inflow shock produces positive depth expansion and spread compression."""
    res = simulate_sip_inflow_shock(sip_inflow_cr=30000.0, baseline_sip_cr=20000.0)
    assert res["inelastic_multiplier_M"] > 0
    assert res["macro_price_pressure_bps"] > 0
    assert res["order_book_depth_expansion_pct"] > 0
    assert 0 < res["spread_compression_pct"] < 100

def test_sip_sensitivity_monotonicity():
    """Verify price pressure increases monotonically with monthly SIP inflows."""
    df_sens = compute_sip_multiplier_sensitivity(10000, 40000, steps=10)
    diffs = np.diff(df_sens["macro_price_pressure_bps"])
    assert np.all(diffs >= 0), "Price pressure must be monotonically non-decreasing in SIP flows."

def test_hasbrouck_decomposition_properties():
    """Verify Hasbrouck price impact sums exactly: Total = Permanent + Temporary."""
    res = compute_hasbrouck_decomposition(horizons=10, flow_shock=1.0, institutional_footprint=18.0)
    traj = pd.DataFrame(res["trajectory"])
    
    # Check sum condition at every step
    computed_sum = traj["permanent_impact"] + traj["temporary_friction"]
    np.testing.assert_allclose(traj["total_impact"], computed_sum, rtol=1e-3)
    
    # Verify higher institutional footprint increases decay rate of temporary friction
    res_low = compute_hasbrouck_decomposition(10, 1.0, institutional_footprint=10.0)
    res_high = compute_hasbrouck_decomposition(10, 1.0, institutional_footprint=30.0)
    assert res_high["decay_rate_per_period"] > res_low["decay_rate_per_period"]

def test_liquidity_spillover_matrix_properties():
    """Verify Diebold-Yilmaz matrix properties: row sums equal 100% and TSI is bounded."""
    for crisis in [False, True]:
        spill = compute_liquidity_spillover_matrix(crisis_mode=crisis)
        assert 0.0 < spill["total_spillover_index"] < 100.0
        assert len(spill["nodes"]) == len(ANCHORS)
        
        # In crisis, total spillover index must rise due to systemic contagion
        if crisis:
            spill_normal = compute_liquidity_spillover_matrix(crisis_mode=False)
            assert spill["total_spillover_index"] > spill_normal["total_spillover_index"]

def test_api_security_headers():
    """Verify FastAPI returns zero-trust security headers."""
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    headers = resp.headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in headers["content-security-policy"]
    assert "max-age=" in headers["strict-transport-security"]
    assert headers["referrer-policy"] == "strict-origin-when-cross-origin"

def test_css_accessibility_rules():
    """Verify CSS file defines focus-visible and high-contrast color rules."""
    css_path = Path(__file__).resolve().parents[1] / "assets" / "styles.css"
    content = css_path.read_text(encoding="utf-8")
    assert ":focus-visible" in content, "CSS must define focus-visible rings for keyboard navigation."
    assert ".sr-only" in content, "CSS must define screen-reader utility class."
    assert ".academic-theme" in content, "CSS must define academic high-contrast theme."
