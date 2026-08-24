"""Sensitivity analysis — robustness of spell count to parameter choices."""
import pandas as pd
from src.episodes.stress import sensitivity_grid as _grid
from src.utils.logging import get_logger

logger = get_logger(__name__)


def sensitivity_table(df: pd.DataFrame, **kwargs) -> str:
    """
    Format the sensitivity grid as a readable table string.
    Delegates to episodes.stress.sensitivity_grid.
    """
    grid = _grid(df, **kwargs)
    lines = []
    header = f"{'Window':>6}  " + "  ".join(f"{'P'+str(c):>6}" for c in grid.columns[1:])
    lines.append(header)
    lines.append("-" * len(header))
    for _, row in grid.iterrows():
        vals = "  ".join(f"{int(row[c]):>6}" for c in grid.columns[1:])
        lines.append(f"{int(row['window']):>6}  {vals}")
    return "\n".join(lines)
