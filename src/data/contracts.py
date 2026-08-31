"""
Pandera Data Contract & Microstructure Schema Validation Engine.
Guarantees schema integrity, non-null bounds, and economic sanity checks across all pipeline stages.
"""
import pandera as pa
from pandera.typing import Series, DataFrame
import pandas as pd

class PriceDataSchema(pa.DataFrameModel):
    """OHLCV Price Panel Schema."""
    Date: Series[pd.Timestamp] = pa.Field(coerce=True)
    Open: Series[float] = pa.Field(ge=0.0)
    High: Series[float] = pa.Field(ge=0.0)
    Low: Series[float] = pa.Field(ge=0.0)
    Close: Series[float] = pa.Field(ge=0.0)
    Volume: Series[float] = pa.Field(ge=0.0)

    class Config:
        strict = False
        coerce = True

class ShareholdingSchema(pa.DataFrameModel):
    """SEBI Shareholding Pattern Disclosure Schema (0 to 100% bounds)."""
    date: Series[pd.Timestamp] = pa.Field(coerce=True)
    mutual_funds_pct: Series[float] = pa.Field(ge=0.0, le=100.0)
    dii_total_pct: Series[float] = pa.Field(ge=0.0, le=100.0)

    class Config:
        strict = False
        coerce = True

class MonthlyPanelSchema(pa.DataFrameModel):
    """Final Monthly Econometric Panel Schema."""
    date: Series[pd.Timestamp] = pa.Field(coerce=True)
    ticker: Series[str] = pa.Field()
    amihud_illiq: Series[float] = pa.Field(ge=0.0, nullable=True)
    corwin_schultz_spread: Series[float] = pa.Field(ge=0.0, nullable=True)
    log_amihud: Series[float] = pa.Field(nullable=True)
    log_cs_spread: Series[float] = pa.Field(nullable=True)
    mutual_funds_pct: Series[float] = pa.Field(ge=0.0, le=100.0)
    dii_total_pct: Series[float] = pa.Field(ge=0.0, le=100.0)

    class Config:
        strict = False
        coerce = True

def validate_monthly_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Validate monthly econometric panel against MonthlyPanelSchema."""
    return MonthlyPanelSchema.validate(df)

def validate_shareholding_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw shareholding pattern against ShareholdingSchema."""
    return ShareholdingSchema.validate(df)

def validate_prices_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw price OHLCV data against PriceDataSchema."""
    return PriceDataSchema.validate(df)
