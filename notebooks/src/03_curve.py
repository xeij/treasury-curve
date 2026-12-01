# %% [markdown]
# # 03 · Fitting the curve
#
# A yield curve turns hundreds of bond prices into one smooth function: the zero rate $z(t)$ at which a cash
# flow $t$ years away is discounted, $DF(t) = e^{-z(t)\,t}$. Every bond is then a bundle of cash flows, and its
# model price is $\sum_j CF_j \, DF(t_j)$.
#
# The functional form is Nelson-Siegel-Svensson (NSS), the one the Federal Reserve uses for its published curve
# (Gurkaynak, Sack and Wright, 2007):
#
# $$z(t) = \beta_0 + \beta_1 \frac{1-e^{-t/\tau_1}}{t/\tau_1}
#        + \beta_2 \left(\frac{1-e^{-t/\tau_1}}{t/\tau_1} - e^{-t/\tau_1}\right)
#        + \beta_3 \left(\frac{1-e^{-t/\tau_2}}{t/\tau_2} - e^{-t/\tau_2}\right)$$
#
# $\beta_0$ is the long-run level, $\beta_1$ the slope, and $\beta_2$, $\beta_3$ two humps whose positions are set
# by $\tau_1$ and $\tau_2$.
#
# **Objective.** Minimise the sum of squared pricing errors, each divided by the bond's dollar duration. A price
# error divided by dollar duration is approximately a yield error, so every bond counts in basis points rather
# than in dollars, and long bonds do not dominate just because their prices are more sensitive.
#
# **Solver (`src/curve.cpp`).** Fixing $\tau_1, \tau_2$ makes prices nearly linear in the four betas, so they are
# solved in a few damped Gauss-Newton steps. The taus are found by a 12×12 log-grid search followed by shrinking
# pattern searches from the four best grid points. The error surface in the taus has several local minima, and a
# single local search from the best grid point lands in the wrong one even on noise-free synthetic data (see the
# unit test `fit_nss recovers a known curve`).
#
# **Universe.** Nominal notes and bonds with more than a year left, excluding on-the-run and first off-the-run
# issues. Each day is fitted twice: bonds more than 6 robust standard deviations (and 5 bp) from the median
# residual are dropped after the first pass.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tsy
from tsy import curves, data

plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
panel = data.panel()
panel = panel[panel.date >= "2008-06-01"]

# %% [markdown]
# ## The NSS building blocks

# %%
t = np.linspace(0.05, 30, 300)
for name, p in [("slope (β1)", [0, 1, 0, 0, 2, 10]), ("hump 1 (β2, τ1 = 2)", [0, 0, 1, 0, 2, 10]),
                ("hump 2 (β3, τ2 = 10)", [0, 0, 0, 1, 2, 10])]:
    plt.plot(t, tsy.nss_zero(p, t), label=name)
plt.axhline(1, color="gray", lw=0.8, label="level (β0)")
plt.title("NSS factor loadings")
plt.xlabel("maturity (years)")
plt.legend(frameon=False)
plt.show()

# %% [markdown]
# ## One day
#
# The most recent date. Dots are bond yields and black dashes are the yields the fitted curve implies for those
# same bonds. The grey line is the curve expressed as **par yields**, the coupon a new bond of each maturity would
# need to price at 100: $\text{par}(T) = 2\,\frac{1 - DF(T)}{\sum_{k} DF(t_k)}$ for semiannual coupons.
#
# Beyond 15 years the bonds sit above the par line while their residuals are near zero. That is the *coupon
# effect*, not a fitting error: most long bonds outstanding in 2026 were issued with low coupons in 2020–21 and
# trade at a discount, and a discount bond's yield is pulled toward the zero rate at its maturity, which here is
# above the par yield.

# %%
day = panel[panel.date == panel.date.max()]
curve, bonds = curves.fit_day(day)
print({k: round(v, 4) if isinstance(v, float) else v for k, v in curve.items()})

params = [curve[k] for k in ["b0", "b1", "b2", "b3", "tau1", "tau2"]]
t = np.arange(1, 61) / 2
df = np.exp(-tsy.nss_zero(params, t) * t)
par = 2 * (1 - df) / np.cumsum(df)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
b = bonds[bonds.years > 0.5].sort_values("years")
excluded = ~b.in_fit & ~b.on_the_run
ax1.plot(t[t >= 1], par[t >= 1] * 100, color="0.6", lw=1.2, label="fitted curve as par yields")
ax1.scatter(b.years[b.in_fit], b.yield_obs[b.in_fit] * 100, s=10, label="fitted bonds")
model_yield = b.yield_obs - b.resid_bp / 1e4
ax1.scatter(b.years[b.years > 1], model_yield[b.years > 1] * 100, marker="_", s=40, color="k", lw=1,
            label="curve-implied yield of each bond")
ax1.scatter(b.years[b.on_the_run], b.yield_obs[b.on_the_run] * 100, s=60, marker="*", label="on-the-run")
ax1.scatter(b.years[excluded], b.yield_obs[excluded] * 100, s=12, marker="x", label="excluded")
ax1.set_ylabel("yield (%)")
ax1.set_title(f"Treasury yields and fitted curve, {b.date.iloc[0].date()} (RMSE {curve['rmse_bp']:.2f} bp)")
ax1.legend(frameon=False)
r = b[b.years > 1]
ax2.scatter(r.years[r.in_fit], r.resid_bp[r.in_fit], s=8, label="fitted")
ax2.scatter(r.years[r.on_the_run], r.resid_bp[r.on_the_run], s=50, marker="*", color="C1", label="on-the-run")
ax2.scatter(r.years[~r.in_fit & ~r.on_the_run], r.resid_bp[~r.in_fit & ~r.on_the_run], s=12, marker="x",
            color="C2", label="excluded")
ax2.axhline(0, color="k", lw=0.8)
ax2.set_ylabel("residual (bp)\n+ = cheap")
ax2.set_xlabel("years to maturity")
fig.savefig("../docs/fit_example.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Every day since June 2008
#
# The C++ fit releases Python's global interpreter lock, so days are fitted in parallel threads.

# %%
t0 = time.perf_counter()
history, residuals = curves.fit_history(panel)
print(f"{len(history):,} days fitted in {time.perf_counter() - t0:.0f} s")
out = data.data_dir() / "processed"
history.to_parquet(out / "curves.parquet")
residuals.to_parquet(out / "residuals.parquet")

# %%
history.rmse_bp.plot(lw=0.6)
history.rmse_bp.rolling(63).median().plot(lw=1.5, color="k", label="3-month median")
plt.title("Fit error per day (duration-weighted RMSE)")
plt.ylabel("bp")
plt.xlabel("")
plt.legend(frameon=False)
plt.show()
print(history.rmse_bp.describe(percentiles=[0.5, 0.9, 0.99]).round(2).to_string())

# %% [markdown]
# ## Comparison with the Federal Reserve's curve
#
# The Fed publishes daily NSS zero yields (the GSW dataset). They are fitted to a different price source, with a
# slightly different universe, so the two curves should agree closely but not exactly. Both are continuously
# compounded zero yields.

# %%
gsw = pd.read_csv(data.data_dir() / "raw" / "gsw.csv", skiprows=9, index_col="Date", parse_dates=True)
mats = [2, 5, 10, 20, 30]
ours = curves.zero_curve(history, mats)
theirs = gsw[[f"SVENY{m:02d}" for m in mats]].set_axis(ours.columns, axis=1)
common = ours.index.intersection(theirs.dropna().index)
diff = (ours.loc[common] - theirs.loc[common]) * 100
stats = pd.DataFrame({
    "mean (bp)": diff.mean(), "std (bp)": diff.std(), "median |diff| (bp)": diff.abs().median(),
    "corr. of daily changes": [ours.loc[common, c].diff().corr(theirs.loc[common, c].diff()) for c in ours.columns],
})
print(f"{len(common):,} common days")
print(stats.round(2).to_string())

# %%
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax1.plot(ours.loc[common, "10y"], lw=0.8, label="this fit")
ax1.plot(theirs.loc[common, "10y"], lw=0.8, label="Federal Reserve (GSW)")
ax1.set_ylabel("10-year zero yield (%)")
ax1.legend(frameon=False)
ax2.plot(diff["10y"], lw=0.6)
ax2.axhline(0, color="k", lw=0.8)
ax2.set_ylabel("difference (bp)")
plt.show()

# %% [markdown]
# ## A caution on the parameters
#
# The curve is well determined; the six parameters are not. Different combinations of betas and taus trace
# almost the same curve over 1–30 years, so individual parameters jump around from day to day even when the
# fitted yields barely move. The Fed's own published betas show the same behaviour. Only fitted yields and prices
# are used downstream.

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
history[["tau1", "tau2"]].plot(ax=ax[0], lw=0.5, logy=True, title="decay parameters (years)")
ours["10y"].diff().abs().rolling(21).mean().mul(100).plot(ax=ax[1], lw=0.8, title="|daily change| in 10y zero yield (bp)")
for a in ax:
    a.set_xlabel("")
plt.tight_layout()
plt.show()
