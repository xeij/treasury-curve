# %% [markdown]
# # 02 · Bond math
#
# Turning a quoted price into a yield needs four conventions. This notebook states each one, shows the C++
# implementation (`src/bond.cpp`) doing it, and checks it against the only ground truth Treasury publishes:
# the price it set at each auction for the yield it awarded.
#
# **1. Cash flows.** A note or bond pays half its annual coupon every six months, counting back from maturity,
# and 100 at maturity. A security maturing on the last day of a month pays on month-ends (Feb 28/29, Aug 31).
#
# **2. Accrued interest.** The buyer pays the seller the coupon earned since the last payment, prorated by actual
# days over actual days in the period (ACT/ACT). Quoted prices are *clean* (excluding accrued interest); the cash
# paid is the *dirty* price, clean + accrued.
#
# **3. Settlement.** Trades settle one business day after the trade date (T+1). Accrued interest and discounting
# run from the settlement date.
#
# **4. Yield.** The yield $y$ is the single semiannual rate that discounts the remaining cash flows to the dirty
# price. With $w$ the fraction of the current coupon period left until the next payment and $n$ payments
# remaining,
#
# $$P_{\text{dirty}} = \sum_{k=0}^{n-1} \frac{CF_k}{(1 + y/2)^{k + w}}.$$
#
# This is the market's *street convention*. Inverting it for $y$ uses Newton's method with the analytic
# derivative, which also gives modified duration: $D = -\frac{1}{P}\frac{dP}{dy}$.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tsy
from tsy import data

plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
day = lambda s: int(np.datetime64(s, "D").astype("int64"))
as_date = lambda n: np.datetime64(int(n), "D")

# %% [markdown]
# ## A worked example
#
# The 4.25% note maturing 2028-07-31, settling on 2027-03-10. It matures on a month-end, so it pays on
# January 31 and July 31.

# %%
coupon, maturity, settle = 0.0425, day("2028-07-31"), day("2027-03-10")
print("remaining coupon dates:", [str(as_date(d)) for d in tsy.coupon_dates(coupon, maturity, settle)])
ai = tsy.accrued_interest(coupon, maturity, settle)
print(f"accrued interest: 2.125 x 38/181 days = {ai:.6f} per 100")
y = tsy.yield_from_price(coupon, maturity, settle, 100.0)
print(f"at a clean price of 100: yield {y:.6%}, modified duration {tsy.modified_duration(coupon, maturity, settle, y):.4f}")

# %% [markdown]
# An independent pure-Python version of the same conventions agrees with the C++ to machine precision across
# random bonds, settlement dates and yields.

# %%
import calendar
from datetime import date, timedelta

def add_months(d, k):
    y, m = divmod(d.month - 1 + k, 12)
    y, m = d.year + y, m + 1
    last = calendar.monthrange(y, m)[1]
    month_end = d.day == calendar.monthrange(d.year, d.month)[1]
    return date(y, m, last if month_end or d.day > last else d.day)

def py_period(maturity, settle):
    """(previous coupon, next coupon, coupons remaining) around settle."""
    k = 0
    while add_months(maturity, -6 * (k + 1)) > settle:
        k += 1
    nxt, prev = add_months(maturity, -6 * k), add_months(maturity, -6 * (k + 1))
    return prev, nxt, k + 1

def py_dirty_price(coupon, maturity, settle, y):
    prev, nxt, n = py_period(maturity, settle)
    w = (nxt - settle).days / (nxt - prev).days
    cf = np.full(n, 50 * coupon)
    cf[-1] += 100
    return np.sum(cf / (1 + y / 2) ** (np.arange(n) + w))

num = lambda d: (d - date(1970, 1, 1)).days
rng = np.random.default_rng(0)
diffs = []
for _ in range(2000):
    mat = add_months(date(2030, 5, 15), int(rng.integers(0, 300)))
    if rng.random() < 0.5:
        mat = add_months(date(mat.year, mat.month, 1), 1) - timedelta(days=1)  # month-end maturity
    s = date(2026, 1, 1) + timedelta(days=int(rng.integers(0, 365 * 3)))
    c, yy = rng.uniform(0, 0.08), rng.uniform(0.001, 0.09)
    cpp = tsy.clean_price(c, num(mat), num(s), yy) + tsy.accrued_interest(c, num(mat), num(s))
    diffs.append(abs(cpp - py_dirty_price(c, mat, s, yy)))
print(f"max |C++ - Python| dirty price over 2,000 random bonds: {max(diffs):.2e}")

# %% [markdown]
# ## Validation against Treasury auctions
#
# For every note and bond auction, Treasury publishes the awarded yield and the price per 100 implied by it,
# rounded to six decimals. Repricing each auction from its yield is an exact test of the conventions.

# %%
a = pd.read_csv(data.data_dir() / "raw" / "auctions.csv", dtype=str)
a = a[a.security_type.isin(["Note", "Bond"]) & (a.inflation_index_security != "Yes") & (a.floating_rate != "Yes")
      & a.high_yield.notna() & a.price_per100.notna() & (a.first_int_period == "Normal") & (a.auction_date >= "2008")]
cpn, yld = a.int_rate.astype(float).to_numpy() / 100, a.high_yield.astype(float).to_numpy() / 100
mat, iss = data.day_numbers(a.maturity_date), data.day_numbers(a.issue_date)
a["err_street"] = tsy.clean_price(cpn, mat, iss, yld) - a.price_per100.astype(float)
a["mid_period"] = a.issue_date != a.dated_date  # reopenings and late-settling new issues

summary = a.groupby("mid_period").err_street.agg(
    auctions="size", within_half_a_millionth=lambda e: (e.abs() <= 5e-7).mean(), max_abs_error=lambda e: e.abs().max())
summary.index = ["settles on a coupon date", "settles mid-period"]
print(summary.to_string())

# %% [markdown]
# Auctions that settle on a coupon date reprice exactly. Auctions that settle mid-period, mostly reopenings, come
# out a few thousandths of a point too high, and the error grows with maturity and with days into the period.
#
# The reason is a convention difference. Treasury's auction regulation (31 CFR 356, Appendix B) discounts the
# fractional first period with simple interest, $1 + w \cdot y/2$, while street convention compounds,
# $(1 + y/2)^w$. For $0 < w < 1$ the simple-interest factor is larger, so the auction price is lower. When
# $w = 1$ the two agree, which is why coupon-date settlements match exactly. Applying the auction formula
# closes the gap:

# %%
def auction_price(c, maturity, settle, y):
    """31 CFR 356 Appendix B: compound over whole periods, simple interest over the fractional one."""
    prev, nxt, n = py_period(maturity, settle)
    w = (nxt - settle).days / (nxt - prev).days
    cf = np.full(n, 50 * c)
    cf[-1] += 100
    at_next = np.sum(cf / (1 + y / 2) ** np.arange(n))  # value at the next coupon date
    return at_next / (1 + w * y / 2) - 50 * c * (1 - w)

to_date = lambda col: [d.date() for d in pd.to_datetime(col)]
a["err_auction"] = [auction_price(c, m, s, y) for c, m, s, y in zip(cpn, to_date(a.maturity_date), to_date(a.issue_date), yld)]
a["err_auction"] -= a.price_per100.astype(float)
summary = a.groupby("mid_period")[["err_street", "err_auction"]].agg(lambda e: e.abs().max())
summary.index = ["settles on a coupon date", "settles mid-period"]
summary.columns = ["street convention", "auction formula"]
print("largest absolute pricing error, per 100 face:")
print(summary.to_string(float_format="{:.1e}".format))

# %% [markdown]
# With the auction formula, every note and bond auction since 2008 reprices to within $10^{-6}$ per 100, the
# size of Treasury's own rounding.
#
# The library keeps street convention, because FedInvest prices are market-style marks and every yield in this
# study is compared with another yield computed the same way. The auction formula is only needed to reproduce
# Treasury's own auction prices.
#
# ## Speed
#
# The yield solve runs once per bond per day, about 1.3 million times for the full history, and again for every
# curve-implied price. The C++ functions are vectorised over numpy arrays.

# %%
panel = data.panel()
panel = panel[panel.date >= "2008-06-01"]
c, m, s, px = (panel.coupon.to_numpy(), data.day_numbers(panel.maturity), data.day_numbers(panel.settle),
               panel.eod.to_numpy())
t0 = time.perf_counter()
y_all = tsy.yield_from_price(c, m, s, px)
t_cpp = time.perf_counter() - t0

from scipy.optimize import brentq
n = 2000
t0 = time.perf_counter()
for i in range(n):
    mi, si = as_date(m[i]).astype(object), as_date(s[i]).astype(object)
    brentq(lambda yy: py_dirty_price(c[i], mi, si, yy) - px[i] - tsy.accrued_interest(c[i], m[i], s[i]), -0.05, 0.5)
t_py = (time.perf_counter() - t0) / n * len(panel)
print(f"{len(panel):,} yields: C++ {t_cpp:.2f} s; scipy brentq on the Python formula would take ~{t_py:.0f} s "
      f"({t_py / t_cpp:.0f}x slower)")
