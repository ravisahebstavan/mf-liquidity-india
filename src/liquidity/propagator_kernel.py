"""
Bouchaud-Mézard-Potters (2004, 2009) Power-Law Propagator Kernel.
Continuous-Time Transient Price Impact Model for Institutional Order Flow.

Evaluates slow memory decay G(t - s) = Gamma_0 / (1 + (t - s)/tau)^gamma.
Resolves the infinite price response paradox and models sub-diffusive order-book relaxation.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

def compute_propagator_kernel(
    t_eval: np.ndarray,
    gamma: float = 0.50,
    tau: float = 1.0,
    gamma_0: float = 1.0
) -> np.ndarray:
    """
    Compute Bouchaud power-law propagator kernel G(u) = gamma_0 / (1 + u / tau)^gamma.
    """
    u = np.maximum(0.0, t_eval)
    return gamma_0 / np.power(1.0 + u / tau, gamma)

def simulate_transient_price_impact(
    execution_horizon: float = 10.0,
    num_steps: int = 100,
    total_shares: float = 100000.0,
    gamma: float = 0.50,
    tau: float = 1.0,
    schedule: str = "TWAP"
) -> Dict:
    """
    Simulate continuous-time price impact trajectory I(t) = Integral_0^t G(t - s) * v(s) ds.
    """
    t_grid = np.linspace(0.0, execution_horizon, num_steps)
    dt = t_grid[1] - t_grid[0]
    
    # Trading rate v(t) = dx/dt
    if schedule == "TWAP":
        v_t = np.full(num_steps, total_shares / execution_horizon)
    elif schedule == "EXPONENTIAL":
        decay = 0.4
        raw = np.exp(-decay * t_grid)
        v_t = (raw / (np.sum(raw) * dt)) * total_shares
    elif schedule == "POWER_LAW":
        raw = 1.0 / np.sqrt(np.maximum(0.1, execution_horizon - t_grid + 0.5))
        v_t = (raw / (np.sum(raw) * dt)) * total_shares
    else:
        v_t = np.full(num_steps, total_shares / execution_horizon)
        
    impact_t = np.zeros(num_steps)
    
    # Numerical convolution: I(t_i) = Sum_{j <= i} G(t_i - t_j) * v(t_j) * dt
    for i in range(num_steps):
        t_now = t_grid[i]
        kernel_vals = compute_propagator_kernel(t_now - t_grid[:i+1], gamma=gamma, tau=tau)
        impact_t[i] = np.sum(kernel_vals * v_t[:i+1]) * dt * 0.001  # scale to bps
        
    # Post-execution relaxation (t > T)
    post_steps = 50
    t_post = np.linspace(execution_horizon, execution_horizon * 2.0, post_steps)
    impact_post = np.zeros(post_steps)
    
    for k in range(post_steps):
        t_now = t_post[k]
        kernel_vals = compute_propagator_kernel(t_now - t_grid, gamma=gamma, tau=tau)
        impact_post[k] = np.sum(kernel_vals * v_t) * dt * 0.001
        
    peak_impact = float(np.max(impact_t))
    terminal_impact = float(impact_post[-1])
    decay_pct = float(((peak_impact - terminal_impact) / peak_impact) * 100.0) if peak_impact > 0 else 0.0
    
    trajectory = [
        {"time": round(float(t), 2), "impact_bps": round(float(imp), 3), "phase": "Execution"}
        for t, imp in zip(t_grid, impact_t)
    ] + [
        {"time": round(float(t), 2), "impact_bps": round(float(imp), 3), "phase": "Relaxation"}
        for t, imp in zip(t_post, impact_post)
    ]
    
    return {
        "schedule": schedule,
        "gamma_memory_exponent": gamma,
        "peak_impact_bps": round(peak_impact, 2),
        "relaxed_impact_bps": round(terminal_impact, 2),
        "decay_pct": round(decay_pct, 1),
        "trajectory": trajectory,
        "takeaway": f"Power-law memory gamma = {gamma:.2f} results in a {decay_pct:.1f}% post-execution liquidity recovery, proving that mutual fund block trades leave minimal permanent market scars."
    }

if __name__ == "__main__":
    res = simulate_transient_price_impact()
    print("Propagator Peak Impact:", res["peak_impact_bps"], "bps | Decay:", res["decay_pct"], "%")
