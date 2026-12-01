# %% [markdown]
# # 04 · Rich and cheap bonds
#
# Notebook 03 left one number per bond per day: its **residual**, the bond's yield minus the yield the fitted
# curve implies for it, in basis points. A positive residual means the bond is *cheap* (it yields more than the
# curve says it should); a negative residual means it is *rich*.
#
# Relative-value desks trade these residuals: buy cheap bonds, sell rich ones, hedge the curve, and wait for the
# gap to close. This notebook asks four questions:
#
# 1. How large is the market-wide mispricing, and when does it spike?
# 2. Do the most liquid bonds (on-the-run issues) trade rich, and by how much?
# 3. Do residuals mean-revert, and how fast?
# 4. Would a simple rich/cheap strategy have made money after transaction costs?

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

import tsy
from tsy import data

plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
curves = pd.read_parquet(data.data_dir() / "processed" / "curves.parquet")
res = pd.read_parquet(data.data_dir() / "processed" / "residuals.parquet")
res = res[res.years > 1]
res["duration"] = tsy.modified_duration(res.coupon.to_numpy(), data.day_numbers(res.maturity),
                                        data.day_numbers(res.settle), res.yield_obs.to_numpy())
dates = pd.DatetimeIndex(sorted(res.date.unique()))
print(f"{len(dates):,} days, {res.cusip.nunique():,} bonds, {len(res):,} bond-days")

# %% [markdown]
# ## 1. Market-wide mispricing
#
# The daily fitting error (RMSE across bonds) measures how far prices stray from a smooth curve on that day.
# Hu, Pan and Wang (2013) showed that this "noise" rises when arbitrage capital is scarce: dealers and hedge
# funds that normally trade bonds back to the curve cannot. It is a measure of market stress that comes from
# the Treasury market itself.

# %%
events = {"Lehman": "2008-09-15", "Taper tantrum": "2013-06-19", "Covid": "2020-03-16",
          "SVB": "2023-03-10"}
ax = curves.rmse_bp.plot(lw=0.5, alpha=0.6, label="daily")
curves.rmse_bp.rolling(21).median().plot(ax=ax, lw=1.5, color="k", label="1-month median")
for name, d in events.items():
    ax.axvline(pd.Timestamp(d), color="C3", lw=0.8, ls="--")
    ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.92, " " + name, color="C3", fontsize=8)
plt.title("Treasury market noise: curve-fitting error across bonds")
plt.ylabel("bp")
plt.xlabel("")
plt.legend(frameon=False, loc="center right")
plt.savefig("../docs/market_noise.png", dpi=150, bbox_inches="tight")
plt.show()
yearly = curves.rmse_bp.groupby(curves.index.year).median()
print(yearly.round(1).rename("median daily RMSE (bp)").to_frame().T.to_string())

# %% [markdown]
# Three episodes stand out: late 2008 (the worst days, around 20 bp, are in December 2008), the March 2020
# "dash for cash" (the weekly median roughly tripled), and 2022–2024, after the fastest rate increases in four
# decades left bonds issued at near-zero coupons trading far below par next to new high-coupon issues. In the
# 10–20 year range, how far a bond trades below par lines up closely with how cheap it is to the curve. Most of
# those bonds are low-coupon 20-year issues from 2020–21, though, so this cannot be separated from the
# well-known cheapness of the 20-year sector.

# %%
print(curves.rmse_bp["2020-02-15":"2020-04-30"].resample("W").median().round(1).rename("weekly median (bp)")
      .to_frame().T.to_string())
fitted = res[res.in_fit].assign(discount=lambda d: 100 - d.eod)
mid = fitted[(fitted.years > 10) & (fitted.years <= 20)]
corr = mid.groupby(mid.date.dt.year).apply(lambda g: g.discount.corr(g.resid_bp))
print(corr.loc[2015:].round(2).rename("10-20y: corr(discount to par, residual)").to_frame().T.to_string())

# %% [markdown]
# ## 2. The on-the-run premium
#
# The newest issue of each tenor is the most liquid bond in its maturity range, and investors pay for that
# liquidity with a lower yield. The curve is fitted without these issues, so their residuals measure the premium
# directly.

# %%
otr = res[res.on_the_run]
premium = otr.groupby("tenor").resid_bp.agg(["mean", "median", "std", "count"])
premium.columns = ["mean residual (bp)", "median", "std", "bond-days"]
print(premium.round(2).to_string())

ten = otr[otr.tenor == 10].groupby("date").resid_bp.mean()
ten.rolling(21).mean().plot(lw=1)
plt.axhline(0, color="k", lw=0.8)
plt.title("On-the-run 10-year note: yield relative to the curve (1-month average)")
plt.ylabel("bp (negative = rich)")
plt.xlabel("")
plt.show()

# %% [markdown]
# ## 3. Do residuals mean-revert?
#
# For bonds in the fitting universe, regress the residual $h$ trading days later on today's residual. A slope of
# 1 means the gap persists; a slope of 0 means it disappears completely within $h$ days.
#
# Two effects compete. Genuine mispricing should decay slowly, over weeks. Measurement noise, including the
# 1/32 price rounding from notebook 01, is independent from one day to the next, so it disappears immediately
# and shows up as fast "reversion" that cannot be traded. Comparing short and long bonds separates them: rounding
# noise is about 0.5 bp for a 2-year but under 0.1 bp for a 20-year.

# %%
fit_bonds = res[res.in_fit]
R = fit_bonds.pivot(index="date", columns="cusip", values="resid_bp")
Y = fit_bonds.pivot(index="date", columns="cusip", values="years")
buckets = {"1-2y": (1, 2), "2-5y": (2, 5), "5-10y": (5, 10), "10-20y": (10, 20), "20-30y": (20, 31)}

rows = []
for name, (lo, hi) in buckets.items():
    mask = (Y >= lo) & (Y < hi)
    x0 = R.where(mask)
    row = {"bucket": name, "residual std (bp)": np.nanstd(x0.to_numpy())}
    for h in [1, 5, 20, 60]:
        x, y = x0.to_numpy()[:-h].ravel(), R.shift(-h).where(mask).to_numpy()[:-h].ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        row[f"slope, h={h}"] = np.polyfit(x[ok], y[ok], 1)[0]
    rows.append(row)
persistence = pd.DataFrame(rows).set_index("bucket")
persistence["half-life (days)"] = -np.log(2) / np.log(persistence["slope, h=20"]) * 20
print(persistence.round(2).to_string())

# %% [markdown]
# ## 4. A rich/cheap strategy
#
# **Rules.** Every Wednesday, within each maturity bucket (2–5, 5–10, 10–20 and 20–30 years), rank fitted
# bonds by their signal. Buy the cheapest fifth and sell the richest fifth, with equal DV01 (dollar value of a
# basis point) on every bond, so each bucket is duration-neutral and the overall curve exposure is hedged.
# Positions are opened at the **next day's** close, not at the close that produced the signal. This one-day lag
# matters: if the residual is partly noise, trading at the same price that created the signal books that noise
# as profit. Positions are held for 5 trading days, then the book is rebuilt.
#
# **P&L.** Because the curve is refitted every day, a bond's residual change is its return relative to the
# curve. A long position earns $-\Delta e$ basis points of yield per unit of DV01 and a short earns $+\Delta e$.
# P&L is reported in basis points of yield per unit of DV01 per leg, which converts to dollars by multiplying
# by the DV01 deployed. Carry and roll-down differences between long and short bonds are not included.
#
# **Costs.** FedInvest has no bid-ask spread, so costs are assumed. Off-the-run notes and bonds trade on the
# order of 1/32 of a point wide (wider for long bonds and in stress, narrower for recent issues), so each trade
# pays half of that, 1/64 of a point, converted to yield by each bond's dollar duration. Robustness below varies
# the spread from 1/128 to 1/16. Every position is assumed to be closed and reopened at each rebalance, which
# overstates turnover. Financing (repo) costs are ignored.
#
# **Signals.** Two variants, both chosen before looking at results: (a) the raw residual, and (b) the residual
# minus the bond's own 60-day average, which ignores bonds that are persistently cheap or rich for structural
# reasons (such as the 20-year sector since its 2020 relaunch).

# %%
D = res[res.in_fit].pivot(index="date", columns="cusip", values="duration")
P = res[res.in_fit].pivot(index="date", columns="cusip", values="eod")
half_spread_bp = (1 / 64) / (P * D) * 1e4  # cost of one trade, in bp of yield

signals = {"raw residual": R, "residual vs own 60-day mean": R - R.rolling(60, min_periods=40).mean()}
trade_buckets = {k: v for k, v in buckets.items() if k != "1-2y"}


def backtest(signal, hold=5, lag=1, cost_scale=1.0):
    """Rebuilds the book every `hold` trading days (starting on a Wednesday) and holds it `hold` days."""
    first = next(i for i, d in enumerate(dates) if d.weekday() == 2)
    out = []
    for i in range(first, len(dates) - lag - hold, hold):
        e, x = i + lag, i + lag + hold
        gross, cost, n = 0.0, 0.0, 0
        for lo, hi in trade_buckets.values():
            s = signal.iloc[i]
            s = s[(Y.iloc[i] >= lo) & (Y.iloc[i] < hi)].dropna()
            if len(s) < 10:
                continue
            k = len(s) // 5
            longs, shorts = s.nlargest(k).index, s.nsmallest(k).index
            de = R.iloc[x] - R.iloc[e]
            gross += -de[longs].mean() + de[shorts].mean()
            c = half_spread_bp.iloc[e]
            cost += 2 * cost_scale * (c[longs].mean() + c[shorts].mean())  # in and out
            n += 1
        if n:
            out.append({"date": dates[i], "gross": gross / n, "net": (gross - cost) / n})
    return pd.DataFrame(out).set_index("date")


def summarise(pnl, per_year=252 / 5):
    rows = {}
    for col in ["gross", "net"]:
        s = pnl[col].dropna()
        if len(s) < 10:
            continue
        nw = sm.OLS(s.to_numpy(), np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        rows[col] = {"mean (bp/period)": s.mean(), "annual Sharpe": s.mean() / s.std() * np.sqrt(per_year),
                     "t-stat (Newey-West)": nw.tvalues[0], "hit rate": (s > 0).mean(), "periods": len(s)}
    return pd.DataFrame(rows).T.reindex(["gross", "net"])


results = {name: backtest(sig) for name, sig in signals.items()}
for name, pnl in results.items():
    print(f"\n{name}")
    print(summarise(pnl).round(2).to_string())

# %%
fig, ax = plt.subplots()
for name, pnl in results.items():
    pnl.net.cumsum().plot(ax=ax, lw=1, label=f"{name}, net")
    pnl.gross.cumsum().plot(ax=ax, lw=0.8, ls="--", label=f"{name}, gross")
plt.title("Cumulative P&L (bp of yield per unit of DV01, averaged across buckets)")
plt.ylabel("bp")
plt.xlabel("")
plt.legend(frameon=False)
plt.show()

# %% [markdown]
# ### Robustness
#
# **The one-day lag.** Trading at the signal's own close, which is impossible in practice, shows how much of the
# apparent edge is measurement noise reverting.
#
# **Costs.** The same strategy with spreads of 1/128 (on-the-run-like) and 1/16 (stressed).
#
# **Sub-periods.** Crisis-era and calm-era results separately.

# %%
best = max(results, key=lambda k: results[k].net.mean())
sig = signals[best]
same_day = backtest(sig, lag=0)
print(f"signal: {best}")
print(pd.DataFrame({"next-day entry": summarise(results[best]).loc["gross"],
                    "same-day entry (not tradable)": summarise(same_day).loc["gross"]}).T.round(2).to_string())

cost_grid = pd.DataFrame({f"spread 1/{int(64 / s / 1)}": summarise(backtest(sig, cost_scale=s)).loc["net"]
                          for s in [0.5, 1.0, 2.0]}).T
cost_grid.index = ["spread 1/128", "spread 1/32", "spread 1/16"]
print(cost_grid.round(2).to_string())

# %% [markdown]
# **Holding period.** Outside the shortest bucket, the half-lives in section 3 are 1.5 to 7 months, far longer than a week, so most of each
# week's cost buys very little convergence. This variant was added *after* seeing the weekly results, so it is
# one more test on the same data and its t-statistic should be read with that in mind: the book is rebuilt every
# 20 trading days instead of every 5.

# %%
monthly = {name: backtest(sig_, hold=20) for name, sig_ in signals.items()}
for name, pnl_ in monthly.items():
    print(f"\n{name}, 20-day hold")
    print(summarise(pnl_, per_year=252 / 20).round(2).to_string())

pnl = results[best]
periods = {"2008-06 to 2009-12": ("2008-06", "2009-12"), "2010 to 2019": ("2010", "2019"),
           "2020": ("2020", "2020"), "2021 to 2026": ("2021", "2026")}
rows = {}
for k, (a, b) in periods.items():
    t = summarise(pnl.loc[a:b])
    rows[k] = {"gross (bp/week)": t.loc["gross", "mean (bp/period)"], "gross Sharpe": t.loc["gross", "annual Sharpe"],
               "net (bp/week)": t.loc["net", "mean (bp/period)"], "net t-stat": t.loc["net", "t-stat (Newey-West)"]}
print(pd.DataFrame(rows).T.round(2).to_string())

# %% [markdown]
# ## Conclusions
#
# * **Mispricing is small and episodic.** On a typical day bonds sit within about 2 bp of a smooth curve. The
#   dispersion reached about 20 bp in December 2008, roughly tripled in the March 2020 dash for cash, and stayed
#   elevated through 2022–2024.
# * **Liquidity is priced.** On-the-run issues yield less than the curve: about 6 bp on average for the 10-year,
#   1–2 bp for the 2- to 5-year. The 20-year bond is the exception and trades cheap.
# * **Residuals persist for months.** Half-lives run from about 1.5 months (2–5 years) to about 7 months
#   (10–20 years). The faster apparent reversion of short bonds is partly 1/32 rounding noise: their
#   one-day persistence is 0.83, against 0.99 for bonds over 5 years.
# * **The rich/cheap signal is real but too small to trade at these assumptions.** Buying cheap and selling rich
#   earns about 0.26 bp of yield per week per unit of DV01 before costs (t = 7.3), but a round trip at a 1/32
#   spread costs about 1 bp. The strategy loses money even at 1/128 spreads with weekly turnover, and roughly
#   breaks even with monthly turnover. The gross edge was largest in 2008–09 (about 1 bp a week) and has shrunk
#   to about 0.14 bp since 2021.
# * **Timing discipline matters.** Trading at the same close that produced the signal would have overstated the
#   gross edge by about 55%, which is measurement noise rather than tradable convergence.
#
# Turning this into a strategy would need executable bid-ask quotes, repo financing costs (some bonds are
# expensive to borrow, which is often *why* they are rich), and a rule that trades only when a residual is
# larger than the cost of trading it.
