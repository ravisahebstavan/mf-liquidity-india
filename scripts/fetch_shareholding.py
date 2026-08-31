from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
"""
Fetch quarterly mutual-fund shareholding for the M1 pilot UNIVERSE.

Standalone: no repo imports, so it runs either as
`python scripts/fetch_shareholding.py` or pasted straight into a Colab cell.

HOW THE NSE SOURCE ACTUALLY WORKS (established by probing the live API):

  1. /api/corporate-share-holdings-master?symbol=X returns a filing INDEX,
     not holdings. Its only shareholding numbers are a top-level
     promoter/public split; there is no mutual-fund field. What it does
     carry per quarter is an `xbrl` URL.
  2. Each XBRL filing covers ONE quarter and tags facts dimensionally: the
     fact elements are generic (NumberOfShares,
     ShareholdingAsAPercentageOfTotalNumberOfShares...) and carry a
     contextRef; the *context* declares the MutualFundsOrUTIMember. So the
     parse is: build context id -> members, keep contexts with the MF
     member, then take facts pointing at them.
  3. UNITS ARE FRACTIONS, NOT PERCENT, despite the tag name. Larsen &
     Toubro 2026-06-30 reports 274,024,354 MF shares and
     ShareholdingAsAPercentageOfTotalNumberOfShares = 0.201; L&T has
     ~1.37bn shares outstanding, so 0.201 is 20.1% expressed as a
     fraction. Taken literally it is wrong by 100x. This script stores the
     raw value, the share count, and the implied total, so the scale is
     checkable rather than assumed -- see the coverage report at the end.

COVERAGE (the binding constraint on what M2 can claim):
  NSE's index reaches back to 2021-09 only (21 quarters for LT).
  Screener's page shows ~12 quarters, from 2023-09.
  M1's liquidity panel is 2019-05..2025-07.
  So no ownership source reaches COVID, and M2 Stage 1 is necessarily a
  post-2021, single-regime analysis.

Screener remains as a secondary DII% series -- mutual funds blended with
insurers, banks and other domestic institutions. Useful only to sanity
check the MF numbers, not as the footprint variable itself.

Output: data/raw/shareholding/{TICKER}.csv with
[date, mf_pct, mf_shares, mf_holders, insurance_pct, implied_total_shares,
 dii_total_pct_screener].
Raw responses and every XBRL land in data/raw/shareholding/_debug/ and are
reused on re-runs, so an interrupted run resumes instead of restarting.
"""
import io
import json
import time
import xml.etree.ElementTree as ET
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

# Start at 2 to confirm the sources behave, then set to None for all ten.
TICKER_LIMIT = 2

OUT_DIR = Path("data/raw/shareholding")
DEBUG_DIR = OUT_DIR / "_debug"
XBRL_DIR = DEBUG_DIR / "xbrl"

REQUEST_PAUSE = 1.0  # seconds between requests -- ~210 XBRL fetches for 10 tickers

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

localname = lambda tag: tag.split("}")[-1]


def log(msg):
    print(f"  {msg}", flush=True)


def save_debug(name, text):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    (DEBUG_DIR / name).write_text(text[:200000], encoding="utf-8")


def nse_session():
    """Prime a session on the homepage; NSE 403s API calls without cookies."""
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        home = s.get("https://www.nseindia.com", timeout=20)
        log(f"session priming: GET nseindia.com -> {home.status_code}")
    except requests.RequestException as e:
        log(f"session priming failed: {e}")
    time.sleep(REQUEST_PAUSE)
    return s


def fetch_index(symbol, session):
    """The filing index: one record per quarter, each with an `xbrl` URL."""
    url = (
        "https://www.nseindia.com/api/corporate-share-holdings-master"
        f"?index=equities&symbol={symbol}"
    )
    try:
        r = session.get(url, timeout=20)
    except requests.RequestException as e:
        log(f"[{symbol}] index request error: {e}")
        return []

    log(f"[{symbol}] index -> {r.status_code}")
    save_debug(f"nse_{symbol}.raw.txt", r.text)
    if r.status_code != 200:
        return []
    try:
        payload = r.json()
    except ValueError:
        log(f"[{symbol}] index returned non-JSON")
        return []

    records = payload if isinstance(payload, list) else payload.get("data", [])
    records = [r_ for r_ in records if isinstance(r_, dict) and r_.get("xbrl")]

    # Quarters can appear twice when a filing is revised (LT has both
    # 28-SEP-2023 and 30-SEP-2023). Keep the latest submission per quarter.
    by_quarter = {}
    for rec in records:
        d = pd.to_datetime(rec.get("date"), errors="coerce", dayfirst=True)
        if pd.isna(d):
            continue
        key = (d.year, d.quarter)
        sub = pd.to_datetime(rec.get("submissionDate"), errors="coerce", dayfirst=True)
        prev = by_quarter.get(key)
        if prev is None or (sub is not pd.NaT and sub > prev[0]):
            by_quarter[key] = (sub, d, rec)

    out = [(d, rec) for _, (_, d, rec) in sorted(by_quarter.items())]
    log(f"[{symbol}] {len(out)} quarters after dedup "
        f"({out[0][0].date()} .. {out[-1][0].date()})" if out else f"[{symbol}] no quarters")
    return out


def fetch_xbrl(symbol, quarter_date, url, session):
    """Download one quarter's XBRL, cached on disk so re-runs resume."""
    XBRL_DIR.mkdir(parents=True, exist_ok=True)
    cache = XBRL_DIR / f"{symbol}_{quarter_date.date()}.xml"
    if cache.exists():
        return cache.read_bytes()
    try:
        r = session.get(url, timeout=45)
    except requests.RequestException as e:
        log(f"[{symbol}] {quarter_date.date()} xbrl error: {e}")
        return None
    if r.status_code != 200:
        log(f"[{symbol}] {quarter_date.date()} xbrl -> {r.status_code}")
        return None
    cache.write_bytes(r.content)
    time.sleep(REQUEST_PAUSE)
    return r.content


def parse_xbrl(raw):
    """
    Pull the mutual-fund (and insurance, for cross-checking) figures out of
    one quarterly filing.

    Facts are generic and carry a contextRef; the context declares the
    dimension member. So: contexts -> members, then facts by contextRef.
    """
    try:
        root = ET.fromstring(raw)  # nosec B314
    except ET.ParseError:
        return None

    contexts = {}
    for el in root.iter():
        if localname(el.tag) != "context":
            continue
        members = [(x.text or "").strip() for x in el.iter()
                   if localname(x.tag) == "explicitMember"]
        instant = next(((x.text or "").strip() for x in el.iter()
                        if localname(x.tag) == "instant"), None)
        contexts[el.get("id")] = (instant, members)

    def ctx_ids(needle):
        return {cid for cid, (_, mems) in contexts.items()
                if any(needle in m for m in mems)}

    mf_ids = ctx_ids("MutualFundsOrUTI")
    ins_ids = ctx_ids("InsuranceCompanies")
    if not mf_ids:
        return None

    def facts_for(ids):
        out = {}
        for el in root.iter():
            if el.get("contextRef") in ids:
                out[localname(el.tag)] = (el.text or "").strip()
        return out

    mf = facts_for(mf_ids)
    ins = facts_for(ins_ids)

    def num(d, key):
        try:
            return float(d[key])
        except (KeyError, TypeError, ValueError):
            return None

    shares = num(mf, "NumberOfShares")
    raw_pct = num(mf, "ShareholdingAsAPercentageOfTotalNumberOfShares")
    instant = next((contexts[c][0] for c in mf_ids if contexts[c][0]), None)

    # The tag says "percentage" but the value is a fraction (verified against
    # L&T: 274,024,354 shares / 0.201 => ~1.36bn, its actual share count).
    # Store the implied total so that reading stays falsifiable per row.
    implied_total = (shares / raw_pct) if (shares and raw_pct) else None

    return {
        "date": pd.to_datetime(instant, errors="coerce"),
        "mf_pct": raw_pct * 100 if raw_pct is not None else None,
        "mf_shares": shares,
        "mf_holders": num(mf, "NumberOfShareholders"),
        "insurance_pct": (num(ins, "ShareholdingAsAPercentageOfTotalNumberOfShares") or 0) * 100
                          if ins else None,
        "implied_total_shares": implied_total,
    }


def fetch_screener(symbol):
    """Secondary DII% series -- sanity check only, not the footprint variable."""
    for suffix in ("", "consolidated/"):
        url = f"https://www.screener.in/company/{symbol}/{suffix}"
        try:
            r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=20)
        except requests.RequestException as e:
            log(f"[{symbol}] screener error: {e}")
            continue
        log(f"[{symbol}] screener {url} -> {r.status_code}")
        save_debug(f"screener_{symbol}{'_cons' if suffix else ''}.raw.html", r.text)
        if r.status_code != 200:
            continue
        try:
            tables = pd.read_html(io.StringIO(r.text), match="DII")
        except ValueError:
            continue
        if not tables:
            continue
        wide = tables[0]
        wide = wide.set_index(wide.columns[0])
        rows = [i for i in wide.index if "DII" in str(i).upper()]
        if not rows:
            continue
        out = wide.loc[rows[0]].reset_index()
        out.columns = ["quarter_label", "dii_total_pct_screener"]
        out["date"] = pd.to_datetime(out["quarter_label"], format="%b %Y", errors="coerce")
        out["dii_total_pct_screener"] = pd.to_numeric(
            out["dii_total_pct_screener"].astype(str).str.replace("%", "", regex=False),
            errors="coerce")
        out = out.dropna(subset=["date"])[["date", "dii_total_pct_screener"]]
        if not out.empty:
            return out.sort_values("date")
    return None


def fetch_ticker(symbol, session):
    quarters = fetch_index(symbol, session)
    rows = []
    for qdate, rec in quarters:
        raw = fetch_xbrl(symbol, qdate, rec["xbrl"], session)
        if raw is None:
            continue
        parsed = parse_xbrl(raw)
        if parsed is None:
            log(f"[{symbol}] {qdate.date()}: no MF context in filing")
            continue
        if pd.isna(parsed["date"]):
            parsed["date"] = qdate
        rows.append(parsed)
    log(f"[{symbol}] parsed {len(rows)}/{len(quarters)} quarters")

    mf_df = pd.DataFrame(rows).sort_values("date") if rows else pd.DataFrame(
        columns=["date", "mf_pct", "mf_shares", "mf_holders",
                 "insurance_pct", "implied_total_shares"])

    screener_df = fetch_screener(symbol)
    if screener_df is not None and not mf_df.empty:
        # Quarter-end dates differ slightly between sources; align on period.
        mf_df["_q"] = mf_df["date"].dt.to_period("Q")
        screener_df["_q"] = screener_df["date"].dt.to_period("Q")
        mf_df = mf_df.merge(screener_df.drop(columns="date"), on="_q", how="left").drop(columns="_q")
    elif screener_df is not None:
        mf_df = screener_df
    return mf_df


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
        has_mf = "mf_pct" in df and df["mf_pct"].notna().any()
        summary.append({
            "ticker": symbol,
            "quarters": len(df),
            "from": str(df["date"].min().date()) if len(df) else "-",
            "to": str(df["date"].max().date()) if len(df) else "-",
            "mf_pct_range": (f"{df['mf_pct'].min():.2f}-{df['mf_pct'].max():.2f}"
                             if has_mf else "-"),
        })

    print("\nSummary")
    print("-" * 72)
    print(pd.DataFrame(summary).to_string(index=False))
    print(
        "\nSanity check: mf_pct should look like a real ownership stake (a few "
        "percent to ~30), and implied_total_shares should be stable across "
        "quarters and match the company's actual share count. If mf_pct comes "
        "out ~100x too small, the fraction-vs-percent assumption has flipped."
    )
    if TICKER_LIMIT:
        print(f"Only {TICKER_LIMIT} tickers run. Set TICKER_LIMIT = None for all {len(UNIVERSE)}.")


if __name__ == "__main__":
    main()
