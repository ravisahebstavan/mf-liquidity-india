import os
from pathlib import Path
import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "amfi"
SHAREHOLDING_DIR = DATA_DIR / "raw" / "shareholding"
PRICES_DIR = DATA_DIR / "raw" / "prices"
INTERIM_DIR = DATA_DIR / "interim"
FINAL_DIR = DATA_DIR / "final"
REPORTS_DIR = PROJECT_ROOT / "reports"
EXHIBITS_DIR = REPORTS_DIR / "exhibits"
PAPER_DIR = REPORTS_DIR / "paper"

START_DATE = datetime.date(2019, 1, 1)
END_DATE = datetime.date(2025, 12, 31)

AMFI_URL_PATTERN = "https://portal.amfiindia.com/spages/am{mmm}{yyyy}repo.xls"
MONTH_ABBR = ['jan','feb','mar','apr','may','jun',
              'jul','aug','sep','oct','nov','dec']
COVERAGE_START = "2019-05"
MAX_REAL_MONTH = "2025-07"

EPISODE_WINDOW = 3
EPISODE_PERCENTILE = 10

# Universe Configuration
LARGE_CAP_10 = [
    "LT", "TCS", "KOTAKBANK", "INFY", "HDFCBANK",
    "BHARTIARTL", "RELIANCE", "ICICIBANK", "ITC", "SBIN"
]

MID_CAP_50_PILOT = [
    "FEDERALBNK", "VOLTAS", "ASHOKLEY", "ASTRAL", "POLYCAB",
    "COFORGE", "PERSISTENT", "IDFCFIRSTB", "JUBLFOOD", "MPHASIS"
]

ACTIVE_UNIVERSE = "LARGE_CAP_10"  # Options: 'LARGE_CAP_10' | 'MID_CAP_50'

SEBI_FILING_LAG_DAYS = 21
HP_LAMBDA_MONTHLY = 129600
