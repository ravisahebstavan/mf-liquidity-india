from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
"""
AMFI monthly equity flow data — download, parse, persist.

Date comes from FILENAME, never from workbook content.
Format auto-detected: PK header -> openpyxl, OLE2 header -> xlrd.
Net equity flow = "Sub Total - II" row, column 6 (Growth/Equity schemes).
"""
from pathlib import Path
from datetime import datetime

import pandas as pd
import requests

from config.settings import (
    RAW_DIR, INTERIM_DIR, FINAL_DIR,
    AMFI_URL_PATTERN, MONTH_ABBR, COVERAGE_START, MAX_REAL_MONTH,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


def download_raw(year: int, month: int, overwrite: bool = False) -> Path | None:
    """Download one AMFI monthly report. Returns path or None on 404."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"{year:04d}-{month:02d}.xls"
    fpath = RAW_DIR / fname

    if fpath.exists() and not overwrite:
        logger.debug("Exists: %s", fname)
        return fpath

    mmm = MONTH_ABBR[month - 1]
    url = AMFI_URL_PATTERN.format(mmm=mmm, yyyy=f"{year:04d}")
    logger.info("Downloading %s", url)
    r = requests.get(url, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    fpath.write_bytes(r.content)
    logger.info("Saved %s (%d bytes)", fname, len(r.content))
    return fpath


def _detect_engine(fpath: Path) -> str:
    """PK header -> openpyxl, OLE2 header -> xlrd."""
    with open(fpath, "rb") as f:
        magic = f.read(4)
    if magic[:2] == b'PK':
        return "openpyxl"
    return "xlrd"


def extract_net_equity_flow(fpath: Path) -> float:
    """
    Parse net equity flow from one AMFI workbook.
    Finds 'Sub Total - II' (Growth/Equity schemes) row, column 6.
    """
    engine = _detect_engine(fpath)
    df = pd.read_excel(fpath, sheet_name=0, header=None, engine=engine)

    for _, row in df.iterrows():
        label = str(row[1]) if pd.notna(row[1]) else ""
        if "sub total" in label.lower() and "- ii" in label.lower():
            return float(row[6])

    raise ValueError(f"No 'Sub Total - II' in {fpath.name}")


def build_final(
    start_year: int = 2019, start_month: int = 5,
    end_year: int = 2026, end_month: int = 6,
    overwrite: bool = False,
) -> Path:
    """
    Download all months -> extract flow -> save to data/final/.
    Date from filename. Truncates at MAX_REAL_MONTH.
    """
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    out = FINAL_DIR / "amfi_equity_flows.csv"

    if out.exists() and not overwrite:
        logger.info("Final already exists: %s", out)
        return out

    rows = []
    for year in range(start_year, end_year + 1):
        m_start = start_month if year == start_year else 1
        m_end = end_month if year == end_year else 12
        for month in range(m_start, m_end + 1):
            fpath = download_raw(year, month)
            if fpath is None:
                logger.warning("404: %04d-%02d", year, month)
                continue
            try:
                flow = extract_net_equity_flow(fpath)
                ym = f"{year:04d}-{month:02d}-01"
                rows.append({
                    "date": ym,
                    "net_equity_flow": flow,
                    "source_file": fpath.name,
                })
            except ValueError as e:
                logger.warning("Extract failed %04d-%02d: %s", year, month, e)

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Truncate future-month placeholder data
    cutoff = pd.Timestamp(MAX_REAL_MONTH + "-01")
    before = len(df)
    df = df[df["date"] <= cutoff].copy()
    if len(df) < before:
        logger.info("Truncated %d future months (cutoff %s)", before - len(df), cutoff.date())

    # Save clean version (no provenance)
    df[["date", "net_equity_flow"]].to_csv(out, index=False)
    logger.info("Wrote %d rows to %s", len(df), out)
    return out


def load_final() -> pd.DataFrame:
    """Load the frozen final CSV."""
    path = FINAL_DIR / "amfi_equity_flows.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run build_final() first.")
    return pd.read_csv(path, parse_dates=["date"])
