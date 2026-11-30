"""Load FedInvest prices and Treasury auction records into one panel of nominal notes and bonds."""

from pathlib import Path

import numpy as np
import pandas as pd

FEDINVEST_COLUMNS = ["cusip", "security_type", "rate", "maturity", "call_date", "buy", "sell", "eod"]


def data_dir() -> Path:
    """The repo's data/ directory, found by walking up from the working directory."""
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "data" / "raw").is_dir():
            return p / "data"
    raise FileNotFoundError("no data/raw directory above the working directory; run scripts/fetch_*.py first")


def load_prices() -> pd.DataFrame:
    """Every FedInvest end-of-day price as (date, cusip, rate, eod), cached to data/processed/prices.parquet."""
    raw = data_dir() / "raw" / "fedinvest"
    cache = data_dir() / "processed" / "prices.parquet"
    files = sorted(f for f in raw.glob("*.csv") if f.stat().st_size > 0)
    if cache.exists() and cache.stat().st_mtime > max(f.stat().st_mtime for f in files):
        return pd.read_parquet(cache)
    frames = []
    for f in files:
        df = pd.read_csv(f, header=None, names=FEDINVEST_COLUMNS, dtype={"cusip": str})
        df.insert(0, "date", pd.Timestamp(f.stem))
        frames.append(df[["date", "cusip", "security_type", "rate", "eod"]])
    prices = pd.concat(frames, ignore_index=True)
    cache.parent.mkdir(exist_ok=True)
    prices.to_parquet(cache)
    return prices


def security_master() -> pd.DataFrame:
    """One row per nominal fixed-coupon note or bond CUSIP, from Treasury's auction records.

    on_the_run_from/to and first_off_from/to are the dates a security is the newest, or second-newest,
    original issue of its tenor (e.g. the 10-year).
    """
    a = pd.read_csv(data_dir() / "raw" / "auctions.csv", dtype=str)
    a = a[a.security_type.isin(["Note", "Bond"])]
    for c in ["issue_date", "maturity_date"]:
        a[c] = pd.to_datetime(a[c])
    a["coupon"] = a.int_rate.astype(float) / 100

    first = a.sort_values("issue_date").groupby("cusip").first()
    orig = a[a.reopening == "No"].set_index("cusip")
    m = pd.DataFrame({
        "kind": first.security_type,
        "coupon": first.coupon,
        "maturity": first.maturity_date,
        "original_issue": orig.issue_date.reindex(first.index),
        "term": orig.original_security_term.reindex(first.index),
        "tips": first.inflation_index_security == "Yes",
        "frn": first.floating_rate == "Yes",
        "callable": first.callable == "Yes",
    })
    m = m[~m.tips & ~m.frn & ~m.callable & m.original_issue.notna()].drop(columns=["tips", "frn", "callable"])

    # Tenor in whole years: odd original terms like "29-Year 9-Month" belong to the 30-year cycle.
    ym = m.term.str.extract(r"(\d+)-Year(?: (\d+)-Month)?").astype(float).fillna(0)
    m["tenor"] = (ym[0] + ym[1] / 12).round().astype(int)

    # Successive original issues of the same tenor define each one's on-the-run and first-off-the-run window.
    m = m.sort_values("original_issue")
    nxt = m.groupby("tenor").original_issue.shift(-1)
    m["on_the_run_from"], m["on_the_run_to"] = m.original_issue, nxt
    m["first_off_from"], m["first_off_to"] = nxt, m.groupby("tenor").original_issue.shift(-2)
    return m


def panel() -> pd.DataFrame:
    """Daily prices of nominal notes and bonds joined to the security master.

    settle is the next weekday (T+1); exchange holidays are ignored, which shifts accrued interest by
    a day's coupon on the few dates that precede a holiday.
    """
    prices = load_prices()
    m = security_master()
    p = prices.merge(m, left_on="cusip", right_index=True, how="inner")
    p = p[p.eod > 0].copy()
    p["settle"] = pd.to_datetime(np.busday_offset(p.date.values.astype("datetime64[D]"), 1, roll="forward"))
    p = p[p.settle < p.maturity]
    p["years"] = (p.maturity - p.settle).dt.days / 365.25

    def within(lo, hi):
        return (p.date >= p[lo]) & (p[hi].isna() | (p.date < p[hi]))

    p["on_the_run"] = within("on_the_run_from", "on_the_run_to")
    p["first_off"] = within("first_off_from", "first_off_to")
    keep = ["date", "settle", "cusip", "kind", "tenor", "coupon", "maturity", "years", "eod", "on_the_run", "first_off",
            "original_issue"]
    return p[keep].sort_values(["date", "maturity"]).reset_index(drop=True)


def day_numbers(s) -> np.ndarray:
    """Dates as integer days since 1970-01-01, the form the C++ functions take."""
    return pd.to_datetime(s).values.astype("datetime64[D]").astype("int64")
