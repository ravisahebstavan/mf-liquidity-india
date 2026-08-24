"""Exhibit generation — tables and plots for the final report."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.utils.logging import get_logger

logger = get_logger(__name__)


def exhibit_flow_timeseries(
    df: pd.DataFrame,
    episodes_df: pd.DataFrame = None,
    save_path: str = None,
) -> plt.Figure:
    """
    Time-series plot of net equity flows with optional stress shading.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(df["date"], df["net_equity_flow"], width=25, color="steelblue", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.5)

    if episodes_df is not None:
        stress = episodes_df[episodes_df["S"] == 1.0]
        if not stress.empty:
            start = stress["ym"].min().start_time
            end = stress["ym"].max().end_time
            ax.axvspan(start, end, alpha=0.15, color="red", label="Stress episode")
            ax.legend()

    ax.set_ylabel("Net Equity Flow (Rs. crore)")
    ax.set_title("AMFI Monthly Net Equity Flows")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        logger.info("Saved plot to %s", save_path)
    return fig


def exhibit_spell_table(spells: pd.DataFrame) -> str:
    """Formatted spell summary table as string."""
    if spells.empty:
        return "No stress episodes detected."
    lines = ["Spell | Start      | End        | Months | Trough (cr) | Trough Month"]
    lines.append("-" * 70)
    for _, row in spells.iterrows():
        lines.append(
            f"  {int(row['spell_id']):>2}  | {row['start']} | {row['end']} | "
            f"{int(row['months']):>6} | {row['trough_flow']:>11,.0f} | {row['trough_month']}"
        )
    return "\n".join(lines)
