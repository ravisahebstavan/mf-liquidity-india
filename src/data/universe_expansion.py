"""
Scalability Engine: Automates universe expansion (e.g. NIFTY MIDCAP 50, NIFTY 500)
for liquidity ingestion, SEBI 21-day filing lag alignment, and panel generation.
"""
import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Optional, Dict
import pandas as pd
import numpy as np

def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / 'data').exists() and (parent / 'src').exists():
            return parent
    return Path('.').resolve()

repo_root = get_repo_root()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from config.settings import (
    LARGE_CAP_10, MID_CAP_50_PILOT, ACTIVE_UNIVERSE,
    PRICES_DIR, SHAREHOLDING_DIR, FINAL_DIR, SEBI_FILING_LAG_DAYS
)
from src.utils.logging import get_logger
from src.ownership.footprint import align_ownership_step_function
from src.liquidity.amihud import amihud_illiquidity
from src.liquidity.corwin_schultz import corwin_schultz_spread

logger = get_logger(__name__)

def get_universe_list(universe_name: str = ACTIVE_UNIVERSE) -> List[str]:
    """Retrieve ticker list for specified universe."""
    if universe_name == "LARGE_CAP_10":
        return LARGE_CAP_10
    elif universe_name == "MID_CAP_50":
        return MID_CAP_50_PILOT
    else:
        logger.warning("Unrecognized universe %s, defaulting to LARGE_CAP_10", universe_name)
        return LARGE_CAP_10

def generate_mock_test_universe_data(tickers: List[str], start_date: str = "2019-01-01", end_date: str = "2025-12-31") -> None:
    """
    FOR OFFLINE UNIT TESTING ONLY:
    Generates synthetic price and shareholding templates when running offline unit tests.
    DO NOT USE IN EMPIRICAL ESTIMATION OR PRODUCTION RESEARCH PIPELINES.
    """
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    SHAREHOLDING_DIR.mkdir(parents=True, exist_ok=True)
    
    dates = pd.bdate_range(start=start_date, end=end_date)
    quarters = pd.date_range(start=start_date, end=end_date, freq="QE")
    if len(quarters) == 0:
        quarters = pd.date_range(start=start_date, end=end_date, freq="Q")
        
    for sym in tickers:
        p_file = PRICES_DIR / f"{sym}.csv"
        if not p_file.exists():
            np.random.seed(abs(hash(sym + "_px")) % (2**32))
            ret = np.random.normal(0.0005, 0.018, len(dates))
            price_path = 500.0 * np.exp(np.cumsum(ret))
            high_path = price_path * (1 + np.abs(np.random.normal(0, 0.008, len(dates))))
            low_path = price_path * (1 - np.abs(np.random.normal(0, 0.008, len(dates))))
            vol_path = np.random.lognormal(14.0, 0.6, len(dates))
            
            df_px = pd.DataFrame({
                "Date": dates,
                "Open": price_path,
                "High": high_path,
                "Low": low_path,
                "Close": price_path,
                "Volume": vol_path.astype(int)
            })
            df_px.to_csv(p_file, index=False)
            logger.info("Generated mock unit-test price dataset for: %s", sym)
            
        sh_file = SHAREHOLDING_DIR / f"{sym}.csv"
        if not sh_file.exists():
            np.random.seed(abs(hash(sym + "_sh")) % (2**32))
            mf_base = np.random.uniform(8.0, 22.0)
            dii_base = mf_base + np.random.uniform(4.0, 10.0)
            rows = []
            for q in quarters:
                mf_val = np.clip(mf_base + np.random.normal(0.1, 0.2), 2.0, 35.0)
                dii_val = mf_val + np.random.uniform(3.0, 8.0)
                rows.append({
                    "date": q.strftime("%Y-%m-%d"),
                    "mutual_funds_pct": round(mf_val, 2),
                    "dii_total_pct": round(dii_val, 2),
                    "fii_pct": round(np.random.uniform(15.0, 30.0), 2),
                    "promoter_pct": round(np.random.uniform(35.0, 55.0), 2),
                    "insurance_pct": round(dii_val - mf_val, 2),
                    "retail_other_pct": round(100.0 - dii_val - 45.0, 2)
                })
            pd.DataFrame(rows).to_csv(sh_file, index=False)
            logger.info("Generated mock unit-test shareholding template for: %s", sym)

def run_universe_pipeline(universe_name: str = "LARGE_CAP_10", output_tag: str = "largecap") -> Dict[str, pd.DataFrame]:
    """Execute end-to-end panel construction for active universe from authentic data files."""
    tickers = get_universe_list(universe_name)
    logger.info("Executing Panel Construction Pipeline for %s (%d assets)", universe_name, len(tickers))
    
    monthly_panels = []
    for sym in tickers:
        p_path = PRICES_DIR / f"{sym}.csv"
        sh_path = SHAREHOLDING_DIR / f"{sym}.csv"
        if not p_path.exists() or not sh_path.exists():
            logger.warning("Missing data files for %s, skipping.", sym)
            continue
            
        p_df = pd.read_csv(p_path)
        p_df["Date"] = pd.to_datetime(p_df["Date"])
        p_df["daily_amihud"] = amihud_illiquidity(p_df)
        p_df["daily_cs"] = corwin_schultz_spread(p_df)
        p_df["YearMonth"] = p_df["Date"].dt.to_period("M")
        
        m_agg = p_df.groupby("YearMonth").agg(
            date=("Date", "last"),
            amihud_illiq=("daily_amihud", "mean"),
            corwin_schultz_spread=("daily_cs", "mean"),
            monthly_volume=("Volume", "sum")
        ).reset_index()
        m_agg["date"] = pd.to_datetime(m_agg["date"]).dt.floor("D")
        m_agg["log_amihud"] = np.log(m_agg["amihud_illiq"].replace(0, np.nan))
        m_agg["log_cs_spread"] = np.log(m_agg["corwin_schultz_spread"].replace(0, np.nan))
        
        sh_df = pd.read_csv(sh_path)
        sh_df["date"] = pd.to_datetime(sh_df["date"])
        sh_df["filing_deadline"] = sh_df["date"] + pd.Timedelta(days=SEBI_FILING_LAG_DAYS)
        
        aligned = align_ownership_step_function(sh_df, m_agg["date"])
        merged = pd.merge(m_agg, aligned, on="date", how="inner")
        merged["ticker"] = sym
        monthly_panels.append(merged)
        
    df_expanded = pd.concat(monthly_panels, ignore_index=True)
    out_csv = FINAL_DIR / f"panel_{output_tag}_monthly.csv"
    df_expanded.to_csv(out_csv, index=False)
    logger.info("Successfully constructed panel (%d rows) -> %s", len(df_expanded), out_csv)
    return {"panel": df_expanded, "universe": universe_name, "tickers": tickers}

if __name__ == "__main__":
    run_universe_pipeline("LARGE_CAP_10", "largecap_audit")

