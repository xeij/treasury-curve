"""Download every Treasury auction since 1979 from the Fiscal Data API to data/raw/auctions.csv.

Auction records supply what FedInvest price files lack: coupon, dated date, first coupon date,
original issue date, and the auction's own price/yield pair (used to validate the bond math).
"""

import csv
import json
import urllib.request
from pathlib import Path

URL = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/"
       "auctions_query?page[size]=10000&page[number]={page}&sort=auction_date")
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "auctions.csv"


def main():
    rows, page = [], 1
    while True:
        with urllib.request.urlopen(URL.format(page=page), timeout=120) as r:
            body = json.load(r)
        rows += body["data"]
        if page >= body["meta"]["total-pages"]:
            break
        page += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} auctions -> {OUT}")


if __name__ == "__main__":
    main()
