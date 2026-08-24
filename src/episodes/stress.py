"""
Stress episode construction from AMFI flow data.

Policy: rolling(window=W, min_periods=W) — gap months yield NaN,
NaN is never classified as stress.
"""
import numpy as np
import pandas as pd

from config.settings import EPISODE_WINDOW, EPISODE_PERCENTILE
from src.utils.logging import get_logger

logger = get_logger(__name__)


def construct_episodes(
    df: pd.DataFrame,
    window: int = EPISODE_WINDOW,
    percentile: int = EPISODE_PERCENTILE,
) -> pd.DataFrame:
    """
    Add stress flags and spell IDs to a flow DataFrame.

    Parameters
    ----------
    df : DataFrame with columns [date, net_equity_flow]

    Returns
    -------
    DataFrame with columns [ym, net_equity_flow, roll, S, spell_id]
    """
    df = df.copy()
    df["ym"] = pd.to_datetime(df["date"]).dt.to_period("M")
    df = df.drop_duplicates(subset="ym").set_index("ym").sort_index()

    # Reindex to contiguous months — gaps become explicit NaN
    full_idx = pd.period_range(df.index.min(), df.index.max(), freq="M")
    full = df.reindex(full_idx)

    # Rolling sum — min_periods=window means gaps yield NaN
    full["roll"] = full["net_equity_flow"].rolling(window, min_periods=window).sum()

    # Threshold on available (non-NaN) windows only
    valid = full["roll"].dropna()
    thresh = valid.quantile(percentile / 100.0)
    logger.info("Rolling-%d threshold (P%d): %.0f cr", window, percentile, float(thresh))

    # Explicit NaN policy
    full["S"] = np.where(
        full["roll"].isna(), np.nan,
        np.where(full["roll"] < thresh, 1.0, 0.0),
    )

    # Spell detection
    full["spell_id"] = np.nan
    sid, in_spell = 0, False
    for idx in full.index:
        if full.loc[idx, "S"] == 1.0:
            if not in_spell:
                sid += 1
                in_spell = True
            full.loc[idx, "spell_id"] = sid
        else:
            in_spell = False

    result = full.reset_index()
    result.rename(columns={"index": "ym"}, inplace=True)

    n_stress = (result["S"] == 1.0).sum()
    n_nan = result["S"].isna().sum()
    logger.info("Stress months: %d, Spells: %d, NaN months: %d", n_stress, sid, n_nan)
    return result


def spell_summary(episodes_df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-spell summary: start, end, duration, trough."""
    stress = episodes_df[episodes_df["S"] == 1.0]
    if stress.empty:
        return pd.DataFrame(columns=["spell_id", "start", "end", "months", "trough_flow"])

    def _agg(g):
        trough_idx = g["net_equity_flow"].idxmin()
        return pd.Series({
            "start": g["ym"].min(),
            "end": g["ym"].max(),
            "months": len(g),
            "trough_flow": g.loc[trough_idx, "net_equity_flow"],
            "trough_month": g.loc[trough_idx, "ym"],
        })

    return (
        stress.groupby("spell_id")
        .apply(_agg, include_groups=False)
        .reset_index()
    )


def sensitivity_grid(
    df: pd.DataFrame,
    windows: list = [2, 3, 6, 12],
    percentiles: list = [5, 10, 15, 20],
) -> pd.DataFrame:
    """Sweep window x percentile, report spell counts."""
    df = df.copy()
    df["ym"] = pd.to_datetime(df["date"]).dt.to_period("M")
    amfi = df.drop_duplicates(subset="ym").set_index("ym").sort_index()
    full = amfi.reindex(pd.period_range(amfi.index.min(), amfi.index.max(), freq="M"))

    rows = []
    for w in windows:
        roll = full["net_equity_flow"].rolling(w, min_periods=w).sum()
        row = {"window": w}
        for p in percentiles:
            t = roll.dropna().quantile(p / 100.0)
            s = np.where(roll.isna(), np.nan, np.where(roll < t, 1.0, 0.0))
            # Count spells
            sid, ins = 0, False
            for v in s:
                if v == 1.0:
                    if not ins:
                        sid += 1
                        ins = True
                else:
                    ins = False
            row[f"P{p}"] = sid
        rows.append(row)
    return pd.DataFrame(rows)
