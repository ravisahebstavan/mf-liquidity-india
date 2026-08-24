"""Level analysis — current levels and long differences."""
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def compute_levels(df: pd.DataFrame, lags: list = [12, 24, 36, 48, 60]) -> pd.DataFrame:
    """
    Compute flow levels, moving averages, and long differences.

    Parameters
    ----------
    df : DataFrame with [date, net_equity_flow], sorted ascending.

    Returns
    -------
    DataFrame with added columns: flow_3ma, flow_12ma, diff_12m, diff_24m, ...
    """
    df = df.sort_values("date").reset_index(drop=True)
    df["flow_3ma"] = df["net_equity_flow"].rolling(3).mean()
    df["flow_12ma"] = df["net_equity_flow"].rolling(12).mean()

    series = df.set_index("date")["net_equity_flow"]
    for lag in lags:
        col = f"diff_{lag}m"
        df[col] = series.diff(lag).values

    return df


def format_levels(df: pd.DataFrame) -> str:
    """Return a formatted string of the latest levels and long diffs."""
    latest = df.iloc[-1]
    lines = [
        f"Latest month: {pd.Timestamp(latest['date']).strftime('%Y-%m')}",
        f"  Monthly flow : {latest['net_equity_flow']:>12,.0f} cr",
        f"  3-month avg  : {latest['flow_3ma']:>12,.0f} cr",
        f"  12-month avg : {latest['flow_12ma']:>12,.0f} cr",
        f"  All-time min : {df['net_equity_flow'].min():>12,.0f} cr "
        f"({df.loc[df['net_equity_flow'].idxmin(), 'date'].strftime('%Y-%m')})",
        f"  All-time max : {df['net_equity_flow'].max():>12,.0f} cr "
        f"({df.loc[df['net_equity_flow'].idxmax(), 'date'].strftime('%Y-%m')})",
        f"  Median       : {df['net_equity_flow'].median():>12,.0f} cr",
        "",
        "Long differences:",
    ]

    for lag in [12, 24, 36, 48, 60]:
        col = f"diff_{lag}m"
        val = latest[col]
        base_val = df["net_equity_flow"].iloc[-lag]
        pct = (val / abs(base_val)) * 100 if base_val != 0 else np.nan
        lines.append(f"  {lag}m diff: {val:>+12,.0f} cr  ({pct:>+7.1f}% vs {lag}m ago)")

    return "\n".join(lines)
