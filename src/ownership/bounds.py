"""
Ownership bounds — maximum plausible DII ownership given free float.

For each stock: max_DII_own = free_float_pct - institutional_non_DII_pct
DIIs cannot own more than what is available after FIIs, mutual funds
classified as FII, and other institutional holders.
"""
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def compute_ownership_bounds(
    free_float: pd.DataFrame,
    shareholding: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute upper and lower bounds on DII ownership.

    Parameters
    ----------
    free_float : DataFrame with [symbol, date, free_float_pct]
    shareholding : DataFrame with [symbol, date, category, pct]

    Returns
    -------
    DataFrame with [symbol, date, dii_upper_bound, dii_lower_bound]
    """
    # TODO: implement
    # dii_upper = free_float - fii_pct - other_inst_pct
    # dii_lower = 0 (floor)
    raise NotImplementedError("Ownership bounds requires shareholding pattern data")
