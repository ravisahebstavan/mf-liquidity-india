import os
from pathlib import Path
import datetime

PROJECT_ROOT = Path(os.getcwd())
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "amfi"
SHAREHOLDING_DIR = DATA_DIR / "raw" / "shareholding"
INTERIM_DIR = DATA_DIR / "interim"
FINAL_DIR = DATA_DIR / "final"

START_DATE = datetime.date(2013, 4, 1)
END_DATE = datetime.date(2023, 3, 31)
date = datetime.date

AMFI_URL_PATTERN = "https://portal.amfiindia.com/spages/am{mmm}{yyyy}repo.xls"
MONTH_ABBR = ['jan','feb','mar','apr','may','jun',
              'jul','aug','sep','oct','nov','dec']
COVERAGE_START = "2019-05"
MAX_REAL_MONTH = "2025-07"

EPISODE_WINDOW = 3
EPISODE_PERCENTILE = 10

INDEX = 'NIFTY500'

MAX_RAM_MB = 4096
NEVER_WRITE_DISK = True

NSE_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
    'Referer': 'https://www.nseindia.com/',
}
