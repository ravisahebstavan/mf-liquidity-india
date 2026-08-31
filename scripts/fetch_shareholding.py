"""
Fetch quarterly shareholding-pattern data for the M1 pilot UNIVERSE.

IMPORTANT — this is untested. It was written in an environment with zero
network access (every request from that sandbox to NSE, Screener, BSE,
even google.com, was blocked at the network layer), so nothing here has
been run against the live sites. Run it in Colab (or anywhere with normal
internet access), not in that sandbox.

It is written to fail loudly rather than silently: every request prints
its HTTP status and the raw response is saved to
data/raw/shareholding/_debug/ regardless of whether parsing succeeds, so
if a source is blocking or has changed shape, that's visible immediately
instead of producing an empty or wrong CSV.

Strategy, in order:
  1. NSE's corporate-shareholding API, with a session primed by visiting
     the homepage first. NSE's own m1_nse_blocker_report.json documents a
     prior attempt failing with "requires browser-like session with JS
     cookies" -- that smells like a request made without first visiting
     nseindia.com to pick up session cookies, which is what this does
     differently. It may still fail; NSE is known to be aggressive about
     blocking scripted access even with cookies.
  2. Screener.in's public company page as a fallback / cross-check. No
     login required for the visible history. Gives DII% (Mutual Funds
     blended with insurers/banks/FIs), not MF-specific -- useful as the
     fast proxy discussed with the user, not the precise final number.

Output: one CSV per ticker in data/raw/shareholding/{TICKER}.csv with
columns [date, mutual_funds_pct, dii_total_pct, source]. Either value
column may be all-NaN for a given ticker if that source didn't come
through -- check the printed summary at the end.
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

from config.settings import SHAREHOLDING_DIR, NSE_HEADERS
from src.utils.logging import get_logger

logger = get_logger(__name__)

try:
    import lxml  # noqa: F401 -- pd.read_html needs an HTML parser backend
except ImportError:
    raise ImportError(
        "pd.read_html (used for the Screener fallback) needs lxml. "
        "Usually preinstalled in Colab; if not, run `pip install lxml` first."
    )

UNIVERSE = [
    "LT", "TCS", "KOTAKBANK", "INFY", "HDFCBANK",
    "BHARTIARTL", "RELIANCE", "ICICIBANK", "ITC", "SBIN",
]

DEBUG_DIR = SHAREHOLDING_DIR / "_debug"


def nse_session() -> requests.Session:
    """
    Prime a session by visiting the NSE homepage first. NSE's API 403s
    most requests that don't carry cookies from a prior page visit --
    this is the step a naive `requests.get(api_url)` skips.
    """
    s = requests.Session()
    s.headers.update(NSE_HEADERS)
    home = s.get("https://www.nseindia.com", timeout=15)
    logger.info("Session priming: GET / -> %d", home.status_code)
    time.sleep(1)
    return s


def fetch_nse_shareholding(symbol: str, session: requests.Session) -> dict | None:
    """
    Attempt NSE's shareholding endpoint for one symbol. Saves the raw
    response to DEBUG_DIR regardless of outcome -- inspect it if the
    parse below doesn't find what it expects; NSE's exact JSON shape
    could not be verified from the sandbox this was written in.
    """
    url = f"https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol={symbol}"
    r = session.get(url, timeout=15)
    logger.info("[%s] NSE GET %s -> %d", symbol, url, r.status_code)

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    debug_path = DEBUG_DIR / f"nse_{symbol}.raw.txt"
    debug_path.write_text(r.text[:20000], encoding="utf-8")

    if r.status_code != 200:
        logger.warning("[%s] NSE non-200, first 200 chars: %r", symbol, r.text[:200])
        return None
    try:
        return r.json()
    except ValueError:
        logger.warning("[%s] NSE response wasn't JSON, first 200 chars: %r", symbol, r.text[:200])
        return None


def parse_nse_shareholding(symbol: str, payload) -> pd.DataFrame | None:
    """
    Best-effort parse of the NSE response into [date, mutual_funds_pct].
    This is the part most likely to need adjustment once you can see a
    real payload -- the field names below are a guess. If this returns
    None, open data/raw/shareholding/_debug/nse_{symbol}.raw.txt and
    send me its structure so I can fix the parser against the real shape.
    """
    if not payload:
        return None
    records = payload if isinstance(payload, list) else payload.get("data", [])
    if not records:
        return None

    rows = []
    for rec in records:
        date_val = rec.get("date") or rec.get("quarter") or rec.get("period")
        mf_val = rec.get("mutualFund") or rec.get("mutual_fund_pct") or rec.get("Mutual_Fund")
        if date_val is not None and mf_val is not None:
            rows.append({"date": date_val, "mutual_funds_pct": mf_val})

    if not rows:
        logger.warning("[%s] NSE payload had no recognizable date/MF fields", symbol)
        return None

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["mutual_funds_pct"] = pd.to_numeric(
        df["mutual_funds_pct"].astype(str).str.replace("%", ""), errors="coerce"
    )
    return df.dropna(subset=["date"])


def fetch_screener_shareholding(symbol: str) -> pd.DataFrame | None:
    """
    Fallback: Screener.in's public company page. No login needed for the
    visible history. Returns a wide table (rows=category, cols=quarter)
    if found, transposed to long format with a 'DIIs' row mapped to
    dii_total_pct. This does not separate Mutual Funds from other DIIs.
    """
    url = f"https://www.screener.in/company/{symbol}/"
    headers = {"User-Agent": NSE_HEADERS["User-Agent"]}
    r = requests.get(url, headers=headers, timeout=15)
    logger.info("[%s] Screener GET %s -> %d", symbol, url, r.status_code)

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    (DEBUG_DIR / f"screener_{symbol}.raw.html").write_text(r.text, encoding="utf-8")

    if r.status_code != 200:
        logger.warning("[%s] Screener non-200", symbol)
        return None

    try:
        tables = pd.read_html(r.text, match="DIIs")
    except ValueError:
        logger.warning("[%s] No table containing 'DIIs' found on the page", symbol)
        return None
    if not tables:
        return None

    wide = tables[0].set_index(tables[0].columns[0])
    dii_row = wide.loc[[i for i in wide.index if "DII" in str(i)]]
    if dii_row.empty:
        return None
    dii_row = dii_row.iloc[0]

    long_df = dii_row.reset_index()
    long_df.columns = ["quarter_label", "dii_total_pct"]
    long_df["date"] = pd.to_datetime(long_df["quarter_label"], format="%b %Y", errors="coerce")
    long_df["dii_total_pct"] = pd.to_numeric(
        long_df["dii_total_pct"].astype(str).str.replace("%", ""), errors="coerce"
    )
    return long_df.dropna(subset=["date"])[["date", "dii_total_pct"]]


def fetch_ticker(ticker: str, session: requests.Session) -> pd.DataFrame:
    nse_payload = fetch_nse_shareholding(ticker, session)
    nse_df = parse_nse_shareholding(ticker, nse_payload)
    time.sleep(2)  # be polite between requests -- avoid tripping rate limits

    screener_df = fetch_screener_shareholding(ticker)
    time.sleep(1)

    frames = []
    if nse_df is not None and not nse_df.empty:
        nse_df["source"] = "nse"
        frames.append(nse_df)
    if screener_df is not None and not screener_df.empty:
        screener_df["source"] = "screener"
        frames.append(screener_df)

    if not frames:
        logger.warning("[%s] Neither source produced data -- check %s", ticker, DEBUG_DIR)
        return pd.DataFrame(columns=["date", "mutual_funds_pct", "dii_total_pct", "source"])

    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on="date", how="outer", suffixes=("", "_dup"))
    for col in ["mutual_funds_pct", "dii_total_pct"]:
        if col not in merged.columns:
            merged[col] = pd.NA

    return merged[["date", "mutual_funds_pct", "dii_total_pct"]].sort_values("date")


def main():
    SHAREHOLDING_DIR.mkdir(parents=True, exist_ok=True)
    session = nse_session()

    summary = []
    for ticker in UNIVERSE:
        logger.info("=== %s ===", ticker)
        df = fetch_ticker(ticker, session)
        out_path = SHAREHOLDING_DIR / f"{ticker}.csv"
        df.to_csv(out_path, index=False)
        summary.append({
            "ticker": ticker,
            "rows": len(df),
            "has_mf_pct": df["mutual_funds_pct"].notna().any() if len(df) else False,
            "has_dii_pct": df["dii_total_pct"].notna().any() if len(df) else False,
        })

    print("\nSummary:")
    print("-" * 65)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nRaw responses saved to {DEBUG_DIR} for anything that needs re-parsing.")


if __name__ == "__main__":
    main()
