"""
Ownership concentration — HHI and top-N share of DII holders.
"""
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def compute_concentration(
    holdings: pd.DataFrame,
    value_col: str = "aum_cr",
) -> pd.DataFrame:
    """
    Compute HHI and top-N concentration.

    Parameters
    ----------
    holdings : DataFrame with [dii_name, date, value_col]

    Returns
    -------
    DataFrame with [date, hhi, top3_share, top5_share, top10_share, n_holders]
    """
    # TODO: implement
    # For each date: HHI = sum(share_i^2), top_N = sum of top N shares
    raise NotImplementedError("Concentration requires DII-level holding data")
