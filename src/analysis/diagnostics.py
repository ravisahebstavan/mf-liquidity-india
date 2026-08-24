"""Distribution diagnostics — shape, tails, negative frequency."""
import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_diagnostics(df: pd.DataFrame, percentiles: list = None) -> dict:
    """
    Compute distribution statistics for net equity flows.

    Returns dict with: mean, std, skewness, kurtosis, pct_negative,
    and a percentile table as a DataFrame.
    """
    if percentiles is None:
        percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]

    f = df["net_equity_flow"].dropna()

    result = {
        "mean": f.mean(),
        "std": f.std(),
        "skewness": stats.skew(f),
        "kurtosis": stats.kurtosis(f),
        "pct_negative": (f < 0).mean() * 100,
        "min": f.min(),
        "max": f.max(),
        "median": f.median(),
    }

    pct_table = pd.DataFrame({
        "percentile": percentiles,
        "flow_cr": [np.percentile(f, p) for p in percentiles],
    })

    logger.info("Mean=%.0f, Median=%.0f, Skew=%.3f, PctNeg=%.1f%%",
                result["mean"], result["median"], result["skewness"],
                result["pct_negative"])

    return result, pct_table
