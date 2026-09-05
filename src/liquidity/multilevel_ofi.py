"""
Cont-Cucuringu-Zhang (2023, Quantitative Finance) Multi-Level Integrated Order Flow Imbalance (ML-OFI).
Aggregates Level-1 through Level-5 order queue imbalances via principal eigenvector projection.

Formulation:
    OFI_t = (OFI_t^(1), ..., OFI_t^(5))^T
    OFI_t^I = w_1^T OFI_t / ||w_1||_1
where w_1 is the leading eigenvector of the multi-level covariance matrix.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.decomposition import PCA

def simulate_multilevel_order_book_ofi(
    num_steps: int = 500,
    num_levels: int = 5,
    random_state: int = 42
) -> Dict:
    """
    Simulate Level 1-5 order book depth dynamics and compute Multi-Level Integrated OFI.
    """
    np.random.seed(random_state)
    
    # Common order flow factor + level-specific idiosyncratic noise
    common_factor = np.random.normal(0, 1.0, num_steps)
    
    ofi_levels = np.zeros((num_steps, num_levels))
    level_weights_decay = np.exp(-0.35 * np.arange(num_levels))
    
    for k in range(num_levels):
        decay = level_weights_decay[k]
        noise = np.random.normal(0, 0.4, num_steps)
        ofi_levels[:, k] = decay * common_factor + noise
        
    # Apply PCA to extract leading eigenvector w_1
    pca = PCA(n_components=num_levels)
    pca.fit(ofi_levels)
    
    w1_raw = pca.components_[0]
    # Ensure positive orientation
    if np.sum(w1_raw) < 0:
        w1_raw = -w1_raw
    w1_normalized = w1_raw / np.sum(np.abs(w1_raw))
    
    explained_var_ratio = float(pca.explained_variance_ratio_[0]) * 100.0
    
    # Integrated OFI series: OFI^I = Sum_k w_k * OFI^(k)
    integrated_ofi = ofi_levels @ w1_normalized
    
    # Price impact regression: Delta P = lambda * OFI^I + eps
    true_lambda = 0.42 # bps per unit OFI
    price_changes = true_lambda * integrated_ofi + np.random.normal(0, 0.25, num_steps)
    
    # R^2 of Level-1 vs Integrated OFI
    r2_l1 = float(np.corrcoef(ofi_levels[:, 0], price_changes)[0, 1] ** 2)
    r2_integrated = float(np.corrcoef(integrated_ofi, price_changes)[0, 1] ** 2)
    
    weights_table = [
        {"level": f"Level {k+1}", "pca_weight": round(float(w1_normalized[k]), 4), "variance_share_pct": round(float(pca.explained_variance_ratio_[k] * 100), 1)}
        for k in range(num_levels)
    ]
    
    return {
        "num_levels": num_levels,
        "leading_eigenvalue_pct": round(explained_var_ratio, 1),
        "r2_level_1_top_of_book": round(r2_l1, 4),
        "r2_integrated_multi_level": round(r2_integrated, 4),
        "r2_explanatory_gain_pct": round(((r2_integrated - r2_l1) / r2_l1) * 100, 1),
        "weights_table": weights_table,
        "takeaway": f"Cont et al. (2023) Multi-Level Integrated OFI explains {explained_var_ratio:.1f}% of multi-queue variance and improves price impact explanatory power by +{((r2_integrated - r2_l1) / r2_l1) * 100:.1f}% (R^2 = {r2_integrated:.3f} vs {r2_l1:.3f} for top-of-book)."
    }

if __name__ == "__main__":
    res = simulate_multilevel_order_book_ofi()
    print("Multi-Level OFI Explained Variance:", res["leading_eigenvalue_pct"], "% | R2 Gain:", res["r2_explanatory_gain_pct"], "%")
