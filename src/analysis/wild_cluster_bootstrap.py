"""
Restricted Wild Cluster Bootstrap (WCR) Engine with Webb (2014/2023) Six-Point Weights.
Provides exact finite-sample inference for panel models with small number of clusters (G=10).
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from scipy import stats

# Webb (2014) 6-point distribution weights
WEBB_WEIGHTS = np.array([
    -np.sqrt(1.5),
    -1.0,
    -np.sqrt(0.5),
    np.sqrt(0.5),
    1.0,
    np.sqrt(1.5)
], dtype=np.float64)

def run_wild_cluster_bootstrap_wcr(
    df: pd.DataFrame,
    dep_var: str,
    target_var: str,
    control_vars: Optional[List[str]] = None,
    cluster_col: str = "ticker",
    entity_fe: bool = True,
    B: int = 99999,
    random_seed: int = 42
) -> Dict:
    """
    Executes Restricted Wild Cluster Bootstrap (WCR) imposing H0: beta_target = 0.
    
    Parameters:
    -----------
    df: Input DataFrame
    dep_var: Dependent variable (e.g. 'log_amihud', 'log_cs_spread')
    target_var: Hypothesis variable of interest (e.g. 'mutual_funds_pct')
    control_vars: List of additional regressors (e.g. ['delta_flow_k_cr'])
    cluster_col: Cluster grouping variable (e.g. 'ticker', G=10)
    entity_fe: Whether to demean within cluster (Stock Fixed Effects)
    B: Number of bootstrap replications (default: 99,999)
    random_seed: Reproducibility seed
    
    Returns:
    --------
    Dict containing actual beta, asymptotic clustered SE, CGM t-stat, CGM p-value,
    WCR-Webb bootstrap p-value, B replications, and cluster metrics.
    """
    np.random.seed(random_seed)
    
    cols = [dep_var, target_var, cluster_col] + (control_vars or [])
    clean_df = df.dropna(subset=cols).copy()
    
    clusters = clean_df[cluster_col].unique()
    G = len(clusters)
    N_total = len(clean_df)
    
    cluster_sizes = clean_df.groupby(cluster_col).size().to_dict()
    min_size = int(min(cluster_sizes.values()))
    max_size = int(max(cluster_sizes.values()))
    mean_size = float(np.mean(list(cluster_sizes.values())))
    
    # Map clusters to integer indices 0..G-1
    cluster_map = {c: i for i, c in enumerate(clusters)}
    clean_df["_cluster_idx"] = clean_df[cluster_col].map(cluster_map)
    cluster_idx = clean_df["_cluster_idx"].values
    
    # Demean variables within cluster if entity_fe is True
    if entity_fe:
        # Within-cluster demeaning (Fixed Effects Transformation)
        y_raw = clean_df[dep_var].values
        x_target_raw = clean_df[target_var].values
        
        y_mean = clean_df.groupby(cluster_col)[dep_var].transform("mean").values
        x_target_mean = clean_df.groupby(cluster_col)[target_var].transform("mean").values
        
        y = y_raw - y_mean
        x_target = x_target_raw - x_target_mean
        
        X_list = [x_target]
        X_restricted_list = []
        
        if control_vars:
            for cv in control_vars:
                cv_mean = clean_df.groupby(cluster_col)[cv].transform("mean").values
                X_list.append(clean_df[cv].values - cv_mean)
                X_restricted_list.append(clean_df[cv].values - cv_mean)
    else:
        y = clean_df[dep_var].values
        x_target = clean_df[target_var].values
        X_list = [np.ones(N_total), x_target]
        X_restricted_list = [np.ones(N_total)]
        if control_vars:
            for cv in control_vars:
                X_list.append(clean_df[cv].values)
                X_restricted_list.append(clean_df[cv].values)
                
    X = np.column_stack(X_list)
    k = X.shape[1]
    
    # Unrestricted OLS
    XtX_inv = np.linalg.inv(X.T @ X)
    beta_unrestricted = XtX_inv @ (X.T @ y)
    actual_beta1 = beta_unrestricted[0 if entity_fe else 1]
    
    # Actual residuals
    resid_unrestricted = y - X @ beta_unrestricted
    
    # Compute Cluster-Robust (CGM/CR1) Variance-Covariance Matrix
    scores = np.zeros((G, k), dtype=np.float64)
    for g in range(G):
        mask_g = (cluster_idx == g)
        scores[g, :] = np.sum(X[mask_g, :] * resid_unrestricted[mask_g, None], axis=0)
    
    # Small-sample adjustment factor
    df_adj = (G / (G - 1)) * ((N_total - 1) / (N_total - k))
    meat = scores.T @ scores
    V_clustered = df_adj * (XtX_inv @ meat @ XtX_inv)
    
    target_idx = 0 if entity_fe else 1
    actual_se = np.sqrt(V_clustered[target_idx, target_idx])
    actual_t = actual_beta1 / actual_se
    
    # Asymptotic p-value with t(G-1) degrees of freedom
    asymp_pvalue = 2.0 * (1.0 - stats.t.cdf(np.abs(actual_t), df=G - 1))
    
    # =========================================================================
    # RESTRICTED MODEL UNDER H0: beta_target = 0
    # =========================================================================
    if len(X_restricted_list) > 0:
        X_r = np.column_stack(X_restricted_list)
        Xr_inv = np.linalg.inv(X_r.T @ X_r)
        beta_r = Xr_inv @ (X_r.T @ y)
        y_hat_r = X_r @ beta_r
        resid_r = y - y_hat_r
    else:
        # No other regressors under FE null
        y_hat_r = np.zeros_like(y)
        resid_r = y.copy()
        
    # Precompute cluster residual slices for vectorization
    cluster_masks = [cluster_idx == g for g in range(G)]
    
    # Pre-draw B x G Webb random weights
    webb_draws = np.random.choice(WEBB_WEIGHTS, size=(B, G), replace=True)
    
    # Precalculate cluster contributions: C_g = X[mask_g].T @ resid_r[mask_g]
    C_g = np.zeros((k, G), dtype=np.float64)
    for g in range(G):
        C_g[:, g] = X[cluster_masks[g]].T @ resid_r[cluster_masks[g]]
        
    X_T_yhat = X.T @ y_hat_r
    
    # X.T @ y_boot for all B replications: shape (k, B)
    X_T_Y_boot = X_T_yhat[:, None] + (C_g @ webb_draws.T)  # (k, B)
    
    # All B beta estimates: (k, B)
    beta_boots = XtX_inv @ X_T_Y_boot
    target_betas = beta_boots[target_idx, :]  # (B,)
    
    # Chunked calculation of cluster-robust t-statistics
    t_boots = np.zeros(B, dtype=np.float64)
    chunk_size = 5000
    row_target = XtX_inv[target_idx, :]
    
    for start_b in range(0, B, chunk_size):
        end_b = min(start_b + chunk_size, B)
        n_b = end_b - start_b
        
        W_chunk = webb_draws[start_b:end_b, :] # (n_b, G)
        
        # y_boot for chunk: shape (N_total, n_b)
        y_boot_chunk = np.zeros((N_total, n_b), dtype=np.float64)
        for g in range(G):
            y_boot_chunk[cluster_masks[g], :] = (
                y_hat_r[cluster_masks[g], None] + 
                resid_r[cluster_masks[g], None] * W_chunk[:, g]
            )
            
        res_boot_chunk = y_boot_chunk - X @ beta_boots[:, start_b:end_b]
        
        scores_chunk = np.zeros((G, k, n_b), dtype=np.float64)
        for g in range(G):
            scores_chunk[g, :, :] = X[cluster_masks[g]].T @ res_boot_chunk[cluster_masks[g], :]
            
        meat_chunk = np.einsum('gik,gjk->ijk', scores_chunk, scores_chunk)
        temp = np.einsum('i,ijk->jk', row_target, meat_chunk)
        var_boot_chunk = df_adj * np.sum(temp * row_target[:, None], axis=0)
        
        se_boot_chunk = np.sqrt(np.maximum(1e-14, var_boot_chunk))
        t_boots[start_b:end_b] = target_betas[start_b:end_b] / se_boot_chunk
        
    # Empirical two-sided p-value
    p_value_wcr = float(np.mean(np.abs(t_boots) >= np.abs(actual_t)))
    
    return {
        "dep_var": dep_var,
        "target_var": target_var,
        "beta_1": float(actual_beta1),
        "se_cgm_asymptotic": float(actual_se),
        "t_stat_actual": float(actual_t),
        "p_value_cgm_asymptotic": float(asymp_pvalue),
        "p_value_wcr_webb": float(p_value_wcr),
        "replications_B": B,
        "cluster_dimension": cluster_col,
        "num_clusters_G": G,
        "min_cluster_size": min_size,
        "max_cluster_size": max_size,
        "mean_cluster_size": round(mean_size, 2),
        "webb_weight_points": 6,
        "draw_space_size": f"6^{G} ≈ 60.5 Million",
        "inference_conclusion": "REJECT_NULL_P_LT_001" if p_value_wcr < 0.01 else ("REJECT_NULL_P_LT_05" if p_value_wcr < 0.05 else "FAIL_TO_REJECT")
    }
