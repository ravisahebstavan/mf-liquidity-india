"""
Fetch quarterly shareholding-pattern data for the M1 pilot UNIVERSE.

Standalone: no repo imports, so it runs either as
`python scripts/fetch_shareholding.py` or pasted straight into a Colab cell.

READ THIS FIRST -- this is untested against the live sites. It was written
in a sandbox with no network access at all (NSE, Screener, BSE, AMFI and
even google.com are blocked at the proxy), so the request handling is
best-effort and the NSE JSON field names are a guess. It is deliberately
written to fail loudly: every request logs its HTTP status, and every raw
response is written to data/raw/shareholding/_debug/ whether parsing works
or not. If a source returns something unexpected, that file tells us the
real shape and the parser gets fixed against it -- rather than quietly
emitting an empty or wrong CSV.

Start with TICKER_LIMIT = 2 to see whether the sources respond at all
before running all ten.

Strategy, in order:
  1. NSE's corporate-shareholding API, with a session primed by visiting
     the homepage first for cookies. data/final/m1_nse_blocker_report.json
     records an earlier attempt failing with "requires browser-like session
     with JS cookies", which is what a request without that priming step
     looks like. It may still fail -- NSE blocks scripted access hard.
  2. Screener.in's public company page as fallback. No login needed for the
     visible history. Yields DII% -- mutual funds blended with insurers,
     banks and other domestic institutions -- so it is the fast proxy, not
     the MF-specific number the research framework actually calls for.

Output: data/raw/shareholding/{TICKER}.csv with columns
[date, mutual_funds_pct, dii_total_pct]. Either column may be empty for a
ticker if that source didn't come through -- read the summary table at the
end.
"""
import time
from pathlib import Path

import pandas as pd
import requests

try:
    import lxml  # noqa: F401 -- pd.read_html needs an HTML parser backend
except ImportError:
    raise ImportError(
        "pd.read_html (Screener fallback) needs lxml. "
        "Usually preinstalled in Colab; otherwise run `pip install lxml`."
    )

UNIVERSE = [
    "LT", "TCS", "KOTAKBANK", "INFY", "HDFCBANK",
    "BHARTIARTL", "RELIANCE", "ICICIBANK", "ITC", "SBIN",
]

# Set to 2 for a first run to check the sources respond; None to do all ten.
TICKER_LIMIT = 2

OUT_DIR = Path("data/raw/shareholding")
DEBUG_DIR = OUT_DIR / "_debug"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def log(msg):
    print(f"  {msg}", flush=True)


def save_debug(name, text):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    (DEBUG_DIR / name).write_text(text[:200000], encoding="utf-8")


def nse_session():
    """
    NSE 403s API calls that arrive without cookies from a prior page visit,
    so hit the homepage first and keep the session.
    """
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        home = s.get("https://www.nseindia.com", timeout=20)
        log(f"session priming: GET nseindia.com -> {home.status_code}")
    except requests.RequestException as e:
        log(f"session priming failed: {e}")
    time.sleep(1)
    return s


def fetch_nse(symbol, session):
    """Returns parsed JSON, or None. Always saves the raw response."""
    url = (
        "https://www.nseindia.com/api/corporate-share-holdings-master"
        f"?index=equities&symbol={symbol}"
    )
    try:
        r = session.get(url, timeout=20)
    except requests.RequestException as e:
        log(f"[{symbol}] NSE request error: {e}")
        return None

    log(f"[{symbol}] NSE -> {r.status_code}")
    save_debug(f"nse_{symbol}.raw.txt", r.text)

    if r.status_code != 200:
        log(f"[{symbol}] NSE body starts: {r.text[:150]!r}")
        return None
    try:
        payload = r.json()
    except ValueError:
        log(f"[{symbol}] NSE returned non-JSON: {r.text[:150]!r}")
        return None

    # Print the shape so the schema is knowable after one run
    if isinstance(payload, dict):
        log(f"[{symbol}] NSE JSON top-level keys: {list(payload.keys())[:12]}")
    elif isinstance(payload, list) and payload:
        log(f"[{symbol}] NSE JSON list[0] keys: {list(payload[0].keys())[:12]}")
    return payload


def parse_nse(symbol, payload):
    """
    Best-effort parse into [date, mutual_funds_pct]. The field names below
    are guesses -- if this returns None, the logged keys above and the
    saved _debug/nse_{symbol}.raw.txt give the real shape to fix against.
    """
    if not payload:
        return None
    records = payload if isinstance(payload, list) else payload.get("data", [])
    if not records or not isinstance(records, list):
        return None

    date_keys = ("date", "quarter", "period", "asOnDate", "submissionDate")
    mf_keys = ("mutualFund", "mutual_fund_pct", "Mutual_Fund", "mf", "mutualFunds")

    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        d = next((rec[k] for k in date_keys if k in rec), None)
        mf = next((rec[k] for k in mf_keys if k in rec), None)
        if d is not None and mf is not None:
            rows.append({"date": d, "mutual_funds_pct": mf})

    if not rows:
        log(f"[{symbol}] NSE payload had no recognizable date/MF fields")
        return None

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["mutual_funds_pct"] = pd.to_numeric(
        df["mutual_funds_pct"].astype(str).str.replace("%", "", regex=False),
        errors="coerce",
    )
    return df.dropna(subset=["date"]).sort_values("date")


def fetch_screener(symbol):
    """
    Screener.in public page -> [date, dii_total_pct]. Tries the plain and
    consolidated URLs. Returns None if neither yields a DII table.
    """
    for suffix in ("", "consolidated/"):
        url = f"https://www.screener.in/company/{symbol}/{suffix}"
        try:
            r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=20)
        except requests.RequestException as e:
            log(f"[{symbol}] Screener request error: {e}")
            continue

        log(f"[{symbol}] Screener {url} -> {r.status_code}")
        save_debug(f"screener_{symbol}{'_cons' if suffix else ''}.raw.html", r.text)
        if r.status_code != 200:
            continue

        try:
            tables = pd.read_html(r.text, match="DII")
        except ValueError:
            log(f"[{symbol}] no table matching 'DII' on {url}")
            continue
        if not tables:
            continue

        wide = tables[0]
        wide = wide.set_index(wide.columns[0])
        dii_rows = [i for i in wide.index if "DII" in str(i).upper()]
        if not dii_rows:
            continue

        series = wide.loc[dii_rows[0]]
        out = series.reset_index()
        out.columns = ["quarter_label", "dii_total_pct"]
        out["date"] = pd.to_datetime(out["quarter_label"], format="%b %Y", errors="coerce")
        out["dii_total_pct"] = pd.to_numeric(
            out["dii_total_pct"].astype(str).str.replace("%", "", regex=False),
            errors="coerce",
        )
        out = out.dropna(subset=["date"])[["date", "dii_total_pct"]]
        if not out.empty:
            return out.sort_values("date")
    return None


def fetch_ticker(symbol, session):
    nse_df = parse_nse(symbol, fetch_nse(symbol, session))
    time.sleep(2)  # be polite; avoid tripping rate limits
    screener_df = fetch_screener(symbol)
    time.sleep(1)

    if nse_df is None and screener_df is None:
        log(f"[{symbol}] neither source produced data -- see {DEBUG_DIR}")
        return pd.DataFrame(columns=["date", "mutual_funds_pct", "dii_total_pct"])

    if nse_df is None:
        merged = screener_df.copy()
        merged["mutual_funds_pct"] = pd.NA
    elif screener_df is None:
        merged = nse_df.copy()
        merged["dii_total_pct"] = pd.NA
    else:
        merged = nse_df.merge(screener_df, on="date", how="outer")

    return merged[["date", "mutual_funds_pct", "dii_total_pct"]].sort_values("date")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tickers = UNIVERSE[:TICKER_LIMIT] if TICKER_LIMIT else UNIVERSE
    print(f"Fetching {len(tickers)} of {len(UNIVERSE)} tickers -> {OUT_DIR}/\n")

    session = nse_session()
    summary = []
    for symbol in tickers:
        print(f"=== {symbol} ===", flush=True)
        df = fetch_ticker(symbol, session)
        df.to_csv(OUT_DIR / f"{symbol}.csv", index=False)
        summary.append({
            "ticker": symbol,
            "rows": len(df),
            "mf_pct": bool(len(df) and df["mutual_funds_pct"].notna().any()),
            "dii_pct": bool(len(df) and df["dii_total_pct"].notna().any()),
        })

    print("\nSummary")
    print("-" * 65)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nRaw responses: {DEBUG_DIR}")
    if TICKER_LIMIT:
        print(f"Only {TICKER_LIMIT} tickers run. Set TICKER_LIMIT = None for all {len(UNIVERSE)}.")


if __name__ == "__main__":
    main()
