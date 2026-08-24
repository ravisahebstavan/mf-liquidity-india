import gc
import pandas as pd

def shrink_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to smallest safe dtype."""
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    return df

def free():
    gc.collect()
