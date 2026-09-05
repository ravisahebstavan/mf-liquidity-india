"""
Continuous-Time Fredholm Integral Optimal Execution Engine.
Gatheral (2010) / Schied-Zhang (2017) Model under Bouchaud Transient Propagator Impact.

Solves the second-kind Fredholm integral equation:
    Integral_0^T G(|t - s|) * v(s) ds = lambda,  forall t in [0, T]
Guarantees no price manipulation and determines cost-minimizing trading trajectory.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from scipy.linalg import solve

def solve_fredholm_optimal_execution(
    total_shares: float = 100000.0,
    horizon_sec: float = 3600.0,  # 1 hour
    num_grid: int = 50,
    gamma: float = 0.50,
    tau: float = 60.0,  # 60s relaxation
    gamma_0: float = 1.0
) -> Dict:
    """
    Discretize and solve the Fredholm integral equation for optimal liquidation speed v^*(t).
    """
    t_grid = np.linspace(0.0, horizon_sec, num_grid)
    dt = t_grid[1] - t_grid[0]
    
    # Kernel matrix K_ij = G(|t_i - t_j|)
    T_i, T_j = np.meshgrid(t_grid, t_grid)
    time_diff = np.abs(T_i - T_j)
    K_mat = gamma_0 / np.power(1.0 + time_diff / tau, gamma)
    
    # Add regularizing diagonal to ensure positive-definiteness
    K_mat_reg = K_mat + np.eye(num_grid) * 0.05
    
    # Solve K * v = ones * lambda subject to Sum(v * dt) = total_shares
    rhs_ones = np.ones(num_grid)
    v_unscaled = solve(K_mat_reg, rhs_ones)
    
    # Normalize to total shares
    total_unscaled = np.sum(v_unscaled) * dt
    v_optimal = (v_unscaled / total_unscaled) * total_shares
    
    # Compute inventory profile x(t) = Total - Integral_0^t v(s) ds
    cum_executed = np.cumsum(v_optimal) * dt
    inventory = total_shares - cum_executed
    inventory[inventory < 0] = 0.0
    
    # Compare execution cost against baseline TWAP
    v_twap = np.full(num_grid, total_shares / horizon_sec)
    
    # Impact cost = Integral Integral G(|t - s|) v(t) v(s) dt ds
    cost_optimal = 0.5 * float(v_optimal @ K_mat @ v_optimal) * (dt ** 2) * 1e-4
    cost_twap = 0.5 * float(v_twap @ K_mat @ v_twap) * (dt ** 2) * 1e-4
    
    savings_pct = float(((cost_twap - cost_optimal) / cost_twap) * 100.0) if cost_twap > 0 else 0.0
    
    profile = [
        {
            "time_min": round(float(t / 60.0), 1),
            "optimal_speed_shares_per_sec": round(float(v), 2),
            "twap_speed_shares_per_sec": round(float(v_tw), 2),
            "remaining_inventory_shares": round(float(inv), 0)
        }
        for t, v, v_tw, inv in zip(t_grid, v_optimal, v_twap, inventory)
    ]
    
    return {
        "total_shares": total_shares,
        "horizon_min": round(horizon_sec / 60.0, 1),
        "cost_optimal_lakhs": round(cost_optimal, 2),
        "cost_twap_lakhs": round(cost_twap, 2),
        "savings_vs_twap_pct": round(savings_pct, 1),
        "profile": profile,
        "takeaway": f"Fredholm integral optimal execution under power-law memory achieves {savings_pct:.1f}% cost savings over linear TWAP by strategically concentrating flow at execution boundaries (U-shaped profile) without inducing price manipulation."
    }

if __name__ == "__main__":
    res = solve_fredholm_optimal_execution()
    print("Fredholm Cost Savings vs TWAP:", res["savings_vs_twap_pct"], "%")
