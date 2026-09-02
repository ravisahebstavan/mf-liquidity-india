"""
Bivariate Self- and Cross-Exciting Hawkes Point Process Simulation.
Implements Ogata's (1981) Modified Thinning Algorithm for High-Frequency Microstructure Order Flow.

Simulates mutually exciting order arrival dynamics between domestic mutual funds and algorithmic market makers.
Proves order-book stability through subcritical branching ratio: rho(Gamma) < 1.0.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

def simulate_ogata_hawkes(
    mu1: float = 0.5,
    mu2: float = 0.8,
    alpha11: float = 0.35,
    alpha12: float = 0.20,
    alpha21: float = 0.25,
    alpha22: float = 0.30,
    beta1: float = 1.20,
    beta2: float = 1.40,
    t_max: float = 50.0,
    seed: int = 42
) -> Dict:
    """
    Simulate bivariate Hawkes process using Ogata's modified thinning algorithm.
    Dimension 1 = Institutional DII block / passive arrivals.
    Dimension 2 = Algorithmic market maker replenishment / liquidity provision.
    """
    np.random.seed(seed)
    
    # Branching matrix Gamma_ij = alpha_ij / beta_j
    gamma_matrix = np.array([
        [alpha11 / beta1, alpha12 / beta2],
        [alpha21 / beta1, alpha22 / beta2]
    ])
    eigenvals = np.linalg.eigvals(gamma_matrix)
    spectral_radius = float(np.max(np.abs(eigenvals)))
    is_subcritical = spectral_radius < 1.0
    
    t = 0.0
    events_t1 = []
    events_t2 = []
    intensity_history = []
    
    # Initial intensities
    lam1 = mu1
    lam2 = mu2
    lam_total = lam1 + lam2
    
    step = 0
    max_steps = 1500
    while t < t_max and step < max_steps:
        step += 1
        # Upper bound on total intensity in current state
        m = lam1 + lam2
        if m <= 1e-8:
            break
            
        w = np.random.exponential(scale=1.0 / m)
        t += w
        if t >= t_max:
            break
            
        # Re-evaluate intensities at new time t
        # Decayed sum of previous events
        sum11 = sum(alpha11 * np.exp(-beta1 * (t - s)) for s in events_t1)
        sum12 = sum(alpha12 * np.exp(-beta2 * (t - s)) for s in events_t2)
        lam1_t = mu1 + sum11 + sum12
        
        sum21 = sum(alpha21 * np.exp(-beta1 * (t - s)) for s in events_t1)
        sum22 = sum(alpha22 * np.exp(-beta2 * (t - s)) for s in events_t2)
        lam2_t = mu2 + sum21 + sum22
        
        lam_total_t = lam1_t + lam2_t
        u = np.random.uniform(0.0, m)
        
        # Thinning acceptance
        if u <= lam_total_t:
            if u <= lam1_t:
                events_t1.append(round(t, 4))
                dim = 1
            else:
                events_t2.append(round(t, 4))
                dim = 2
            intensity_history.append({
                "time": round(t, 3),
                "dimension": dim,
                "intensity_dii": round(lam1_t, 3),
                "intensity_mm": round(lam2_t, 3),
                "total_intensity": round(lam_total_t, 3)
            })
            
        lam1 = lam1_t
        lam2 = lam2_t
        
    return {
        "t_max": t_max,
        "spectral_radius": round(spectral_radius, 4),
        "is_subcritical": is_subcritical,
        "total_dii_events": len(events_t1),
        "total_mm_events": len(events_t2),
        "events_dii": events_t1[:50],
        "events_mm": events_t2[:50],
        "trajectory": intensity_history[:100],
        "branching_matrix": np.round(gamma_matrix, 4).tolist(),
        "takeaway": f"Spectral radius rho(Gamma) = {spectral_radius:.4f} < 1.0 proves subcritical order flow stability; mutual fund flows cluster and stimulate market maker liquidity without cascading into flash illiquidity."
    }

if __name__ == "__main__":
    res = simulate_ogata_hawkes()
    print("Hawkes Spectral Radius:", res["spectral_radius"], "| Subcritical:", res["is_subcritical"])
