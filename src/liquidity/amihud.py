"""Amihud (2002) illiquidity measure: |return| / dollar_volume."""
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def amihud_illiquidity(
    prices: pd.DataFrame,
    price_col: str = "Close",
    vol_col: str = "Volume",
) -> pd.Series:
    """
    Compute daily Amihud ratio.

    Parameters
    ----------
    prices : DataFrame with at least price_col and vol_col.
    """
    ret = prices[price_col].pct_change()
    dv = prices[price_col] * prices[vol_col]
    illiq = (ret.abs() / dv.replace(0, np.nan)).dropna()
    logger.info("Amihud: %d days, median=%.2e", len(illiq), illiq.median())
    return illiq


def amihud_monthly(illiq_daily: pd.Series) -> pd.Series:
    """Average daily Amihud to monthly."""
    return illiq_daily.resample("ME").mean()
