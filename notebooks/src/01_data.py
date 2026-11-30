# %% [markdown]
# # 01 · Data
#
# The study uses two free sources published by the U.S. Treasury:
#
# * **FedInvest prices** (TreasuryDirect). One end-of-day price for every marketable Treasury security, every
#   business day. Treasury publishes them to value federal trust-fund holdings, so they are *evaluated* prices:
#   a consistent daily mark, not a record of trades.
# * **Auction records** (Fiscal Data API). Every auction since 1979: coupon, maturity, tenor, issue date,
#   and whether the auction created a new security or reopened an existing one.
#
# FedInvest supplies prices. The auction records supply the contract terms needed to turn a price into a yield,
# and the issuance history needed to tell which bonds are on-the-run.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsy import data

plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
prices = data.load_prices()
auctions = pd.read_csv(data.data_dir() / "raw" / "auctions.csv", dtype=str)
master = data.security_master()
panel = data.panel()
print(f"{len(prices):,} price rows, {prices.date.nunique():,} dates, {prices.cusip.nunique():,} securities")

# %% [markdown]
# ## Coverage
#
# FedInvest's archive begins in 2007, but before June 2008 only month-end dates are populated. Everything after
# this notebook uses the daily history from June 2008 onward.

# %%
dates = prices.drop_duplicates("date").date
print(dates.groupby(dates.dt.year).size().rename("dates with prices").to_frame().T.to_string())

# %% [markdown]
# FedInvest files before 2009 leave the security type and maturity blank, so every CUSIP is classified with
# the auction records instead. Bills dominate by count; the curve is fitted to the nominal notes and bonds.

# %%
a = auctions.sort_values("auction_date").groupby("cusip").first()
category = np.select(
    [a.inflation_index_security == "Yes", a.floating_rate == "Yes", a.security_type == "Bill"],
    ["TIPS", "FRN", "Bill"], default=a.security_type)
prices["category"] = prices.cusip.map(pd.Series(category, index=a.index)).fillna("Not in auction records")

daily = prices[prices.date >= "2008-06-01"]
counts = daily.groupby(["date", "category"]).size().unstack(fill_value=0)
monthly = counts.resample("ME").mean()
monthly[["Note", "Bond", "Bill", "TIPS", "FRN", "Not in auction records"]].plot.area(linewidth=0, alpha=0.85)
plt.title("Securities priced per day")
plt.ylabel("count")
plt.xlabel("")
plt.legend(loc="upper left", ncol=3, frameon=False)
plt.show()

# %% [markdown]
# Securities missing from the auction records were issued before the dataset starts in October 1979 (mostly
# old 30-year bonds). They have no reliable contract terms, so they are dropped. Callable bonds, TIPS and
# floating-rate notes are also excluded: their prices depend on an option, inflation, or a floating index,
# not just on the nominal discount curve.

# %%
missing = daily[daily.category == "Not in auction records"]
print(f"{missing.cusip.nunique()} CUSIPs not in auction records; last priced {missing.date.max().date()}")

# %% [markdown]
# ## Do the two sources agree?
#
# FedInvest's early files report a coupon of 0 for every security (the field was blank). Where it does report
# a coupon, it should match the auction record exactly.

# %%
check = daily.merge(master[["coupon"]], left_on="cusip", right_index=True)
blank = check.rate == 0
print(f"coupon blank on {blank.mean():.1%} of note/bond rows, last on {check.loc[blank, 'date'].max().date()}")
agree = np.isclose(check.rate[~blank], check.coupon[~blank], atol=1e-9)
print(f"where reported, coupon agrees with the auction record on {agree.mean():.4%} of {(~blank).sum():,} rows")

# %% [markdown]
# ## Prices are rounded to 1/32
#
# Treasury notes and bonds trade in 32nds of a point, and FedInvest publishes every note and bond price on
# that grid. Rounding a price to the nearest 1/32 adds an error that is roughly uniform on ±1/64. In yield
# terms that error is the price error divided by dollar duration, so it is large for short bonds and tiny for
# long ones. This noise floor matters twice later: it limits how well a curve can fit the short end, and
# because rounding errors partly undo themselves as prices drift, it can masquerade as mean reversion.

# %%
p = panel[panel.date >= "2008-06-01"].copy()
on_grid = np.isclose((p.eod * 32) % 1, 0, atol=1e-6) | np.isclose((p.eod * 32) % 1, 1, atol=1e-6)
print(f"{on_grid.mean():.2%} of note/bond prices are exact multiples of 1/32")

# Rounding noise in yield (bp): uniform(+-1/64) has standard deviation (1/32)/sqrt(12); divide by price x duration.
import tsy
latest = p[p.date == p.date.max()]
day = data.day_numbers(latest.settle.iloc[:1])[0]
y = tsy.yield_from_price(latest.coupon.to_numpy(), data.day_numbers(latest.maturity), day, latest.eod.to_numpy())
dur = tsy.modified_duration(latest.coupon.to_numpy(), data.day_numbers(latest.maturity), day, y)
noise_bp = (1 / 32) / np.sqrt(12) / (latest.eod.to_numpy() * dur) * 1e4
plt.scatter(latest.years, noise_bp, s=8)
plt.yscale("log")
plt.title(f"Yield noise from 1/32 price rounding, {latest.date.iloc[0].date()}")
plt.xlabel("years to maturity")
plt.ylabel("std. dev. (bp, log scale)")
plt.show()

# %% [markdown]
# The same rounding explains most "unchanged" prices: a short bond's price often moves less than 1/32 in a day,
# so the published price does not change. The share of unchanged prices falls steeply with maturity, which is
# what rounding predicts and not what stale marking would produce.

# %%
p = p.sort_values(["cusip", "date"])
p["unchanged"] = p.groupby("cusip").eod.diff().eq(0)
bucket = pd.cut(p.years, [0, 1, 2, 5, 10, 20, 31], labels=["<1y", "1-2y", "2-5y", "5-10y", "10-20y", "20-30y"])
print((p.groupby(bucket, observed=True).unchanged.mean() * 100).round(1)
      .rename("% of bond-days with an unchanged price").to_frame().T.to_string())

# %% [markdown]
# ## On-the-run issues
#
# Each tenor (2, 3, 5, 7, 10, 20 and 30 years) has one *on-the-run* security: the newest issue. It is the most
# traded and usually trades at a premium. A security is on-the-run from its original issue date until the next
# new issue of the same tenor, then *first off-the-run* until the one after that. Reopenings do not reset the
# clock. The curve is fitted without these issues so that their liquidity premium does not distort it.

# %%
latest = panel[panel.date == panel.date.max()]
print(f"On-the-run issues on {latest.date.iloc[0].date()}:")
print(latest.loc[latest.on_the_run, ["cusip", "tenor", "coupon", "maturity"]].sort_values("tenor").to_string(index=False))

# %% [markdown]
# ## The fitting universe
#
# Nominal fixed-coupon notes and bonds, more than one year to maturity, excluding on-the-run and first
# off-the-run issues.

# %%
universe = panel[(panel.date >= "2008-06-01") & (panel.years > 1) & ~panel.on_the_run & ~panel.first_off]
per_day = universe.groupby("date").size()
per_day.plot(lw=0.8, color="C0")
plt.title("Bonds in the fitting universe per day")
plt.ylabel("count")
plt.xlabel("")
plt.show()
print(f"median {per_day.median():.0f} bonds per day, range {per_day.min()} to {per_day.max()}")
