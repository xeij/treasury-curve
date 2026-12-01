"""Download daily Treasury security prices from TreasuryDirect FedInvest.

Saves each business day's raw CSV to data/raw/fedinvest/YYYY-MM-DD.csv, unchanged.
Columns (no header row): cusip, security_type, rate, maturity_date, call_date, buy, sell, end_of_day.
An empty file means FedInvest returned no prices for that date (holiday or before history starts).
Re-running skips dates already on disk.

    python scripts/fetch_fedinvest.py --start 2024-01-01 --end 2024-12-31
"""

import argparse
import datetime as dt
import http.cookiejar
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.treasurydirect.gov/GA-FI/FedInvest"
CSRF = re.compile(r'name="_csrf" value="([^"]+)"')
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "fedinvest"


def fetch_day(day: dt.date) -> bytes:
    # FedInvest is a session-based form: get a CSRF token, pick the date, then request the CSV export.
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]

    def call(path, data=None):
        body = urllib.parse.urlencode(data).encode() if data else None
        with opener.open(f"{BASE}/{path}", body, timeout=60) as r:
            return r.headers.get_content_type(), r.read()

    _, form = call("selectSecurityPriceDate")
    token = CSRF.search(form.decode("latin-1")).group(1)
    _, detail = call("selectSecurityPriceDate",
                     {"priceDate": day.isoformat(), "submit": "Show Prices", "_csrf": token})
    html = detail.decode("latin-1")
    token = CSRF.search(html, html.index('id="CSVFormat"')).group(1)
    ctype, csv = call("securityPriceDetail", {
        "priceDateDay": day.day, "priceDateMonth": day.month, "priceDateYear": day.year,
        "fileType": "csv", "csv": "CSV FORMAT", "_csrf": token,
    })
    if ctype != "application/csv":
        raise RuntimeError(f"{day}: expected CSV, got {ctype} (FedInvest error page)")
    return csv


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=dt.date.fromisoformat, required=True)
    p.add_argument("--end", type=dt.date.fromisoformat, default=dt.date.today())
    p.add_argument("--delay", type=float, default=1.0, help="seconds between days (be polite)")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    day = args.start
    while day <= args.end:
        out = OUT_DIR / f"{day.isoformat()}.csv"
        if day.weekday() < 5 and not out.exists():
            for attempt in range(5):
                try:
                    csv = fetch_day(day)
                    out.write_bytes(csv)
                    print(f"{day}  {len(csv.splitlines())} securities", flush=True)
                    break
                except (OSError, RuntimeError) as e:  # urllib errors are OSErrors
                    print(f"{day}  attempt {attempt + 1} failed: {e}", flush=True)
                    time.sleep(10 * 2**attempt)
            time.sleep(args.delay)
        day += dt.timedelta(days=1)


if __name__ == "__main__":
    main()
