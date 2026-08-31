"""Corwin & Schultz (2012) high-low spread estimator — no volume required."""
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def corwin_schultz_spread(
    prices: pd.DataFrame,
    high_col: str = "High",
    low_col: str = "Low",
) -> pd.Series:
    """
    Compute the two-day Corwin-Schultz effective spread estimator.

    Parameters
    ----------
    prices : DataFrame with at least high_col and low_col.
    """
    H, L = prices[high_col], prices[low_col]
    beta = np.log(H / L) ** 2 + np.log(H.shift(-1) / L.shift(-1)) ** 2
    gamma = np.log(np.maximum(H, H.shift(-1)) / np.minimum(L, L.shift(-1))) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    spread = spread.clip(lower=0).dropna()
    logger.info("Corwin-Schultz: %d days, median=%.4f", len(spread), spread.median())
    return spread


def corwin_schultz_monthly(spread_daily: pd.Series) -> pd.Series:
    """Average daily spread to monthly."""
    return spread_daily.resample("ME").mean()
