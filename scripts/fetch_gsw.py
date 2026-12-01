"""Download the Federal Reserve's Gurkaynak-Sack-Wright zero curve (feds200628.csv) to data/raw/gsw.csv."""

import urllib.request
from pathlib import Path

URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "gsw.csv"

if __name__ == "__main__":
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        OUT.write_bytes(r.read())
    print(f"saved {OUT}")
