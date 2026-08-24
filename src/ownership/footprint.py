"""
DII ownership footprint — aggregate DII AUM as % of total free-float market cap.

This is the key linking variable: if DIIs own 15% of free float and
monthly equity inflows are ₹40K cr, the footprint ratio tells you
how much of the free float turns over each month.
"""
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def compute_dii_footprint(
    dii_aum: pd.DataFrame,
    free_float_mcap: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute DII footprint ratio.

    Parameters
    ----------
    dii_aum : DataFrame with [date, total_dii_equity_aum_cr]
    free_float_mcap : DataFrame with [date, total_free_float_mcap_cr]

    Returns
    -------
    DataFrame with [date, dii_aum_cr, ff_mcap_cr, footprint_pct]
    """
    # TODO: implement
    # footprint = (dii_aum / ff_mcap) * 100
    raise NotImplementedError("Footprint requires DII AUM and free-float mcap data")
