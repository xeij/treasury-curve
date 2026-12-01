# treasury-curve

A U.S. Treasury yield-curve library with a C++20 core and Python bindings, plus a study of how individual Treasury notes and bonds trade rich or cheap to that curve. It fits the curve to every outstanding note and bond each day from June 2008 to November 2026, using Treasury's own daily prices, and asks whether the deviations are large, persistent, and tradable.

![Treasury market noise, 2008–2026](docs/market_noise.png)

*Dispersion of bond yields around the fitted curve, a measure of stress in the Treasury market (Hu, Pan and Wang, 2013). It peaks at about 20 bp in December 2008, triples during the March 2020 dash for cash, and stays elevated through 2022–2024.*

Stack: C++20, pybind11, CMake, Catch2; Python with numpy, pandas, statsmodels; GitHub Actions with sanitizers.

## Findings

**Mispricing is small, episodic, and priced for liquidity.** On a typical day bonds sit within 1.9 bp (median RMSE) of a smooth curve. On-the-run issues yield less than the curve, by about 6 bp on average for the 10-year and 1–2 bp for the 2- to 5-year, while the 20-year bond trades cheap. ([notebook 04](notebooks/04_relative_value.ipynb))

**Rich/cheap residuals persist for months.** The half-life of a bond's deviation from the curve runs from about 1.5 months (2–5 year bonds) to about 7 months (10–20 years).

**The signal is real but smaller than the cost of trading it.** Each week, within maturity buckets, the backtest buys the cheapest fifth of bonds and sells the richest fifth, DV01-neutral, entering a day after the signal. This earns 0.26 bp of yield per unit of DV01 per week before costs (Sharpe 1.85, Newey-West t = 7.3, 901 weeks). A round trip at a 1/32 bid-ask spread costs about 1 bp, so the strategy loses money with weekly turnover even at 1/128 spreads, and roughly breaks even with monthly turnover. The gross edge was about 1 bp a week in 2008–09 and has shrunk to 0.14 bp since 2021.

**Entering at the signal's own close overstates the edge by about 55%.** Part of every residual is measurement noise that reverses the next day. A backtest that trades at the same price that produced the signal books that reversal as profit.

**The data has a resolution limit.** FedInvest publishes 99.85% of note and bond prices on a 1/32 grid. The rounding is worth about 0.5 bp of yield (one standard deviation) on a 2-year note but 0.06 bp on a 30-year bond. This explains why short bonds appear to mean-revert faster (one-day persistence 0.83 for 1–2 year bonds against 0.99 for bonds over 5 years), and why the curve is fitted only to bonds with more than a year left. ([notebook 01](notebooks/01_data.ipynb))

**The bond math reproduces Treasury's own auction prices.** All 709 note and bond auctions since 2008 that settled on a coupon date reprice from their awarded yields to within 5×10⁻⁷ per 100. The 690 auctions that settled mid-period were off by up to 0.008. The cause is that Treasury's auction regulation (31 CFR 356, Appendix B) discounts the fractional first period with simple interest, while market convention compounds. Implementing the regulation's formula brings all of them within 10⁻⁶. ([notebook 02](notebooks/02_bond_math.ipynb))

**The fitted curve matches the Federal Reserve's.** Over 4,619 common days, the 2-, 5- and 10-year zero yields differ from the Fed's published Gurkaynak-Sack-Wright curve by a median of 0.6–1.1 bp, with a correlation of 0.99 or higher in daily changes. The two curves use different price sources and universes, so they are not expected to agree exactly. Agreement is weaker at 30 years (median 3.8 bp), where the curve is extrapolated from fewer bonds. ([notebook 03](notebooks/03_curve.ipynb))

## How it works

**Bond math (`src/bond.cpp`).** Coupon schedules use `std::chrono` calendar types, with the month-end rule. Accrued interest is ACT/ACT. Price and yield follow street convention, and the yield solver is Newton's method with the analytic derivative, falling back to bisection. Across the full panel (1.34 million bond-days) it runs in 1.6 s, 125 times faster than the same formula solved in Python with scipy.

**Curve fitting (`src/curve.cpp`).** A Nelson-Siegel-Svensson zero curve is fitted by minimising squared price errors divided by dollar duration, which approximates yield errors. The fit uses nominal notes and bonds with more than a year to maturity, excluding on-the-run and first off-the-run issues, and refits once after dropping outliers. The design choice is the split between parameters:

- For fixed decay parameters τ₁ and τ₂, prices are nearly linear in the four level, slope and curvature coefficients. Those are solved with damped Gauss-Newton on a 4×4 system.
- The τs are found by a log-grid search followed by shrinking pattern searches from the four best grid points. A single local search from the best grid point lands in the wrong local minimum even on noise-free synthetic prices, which a unit test catches.
- The fit releases Python's global interpreter lock, so days are fitted in parallel threads. All 4,626 days take about 10 minutes on a laptop.

**Data pipeline (`python/tsy/data.py`).** TreasuryDirect FedInvest prices are joined by CUSIP to Treasury's auction records. The auction records supply coupons and maturities (FedInvest's 2008 files leave them blank) and the issuance history used to flag each tenor's on-the-run and first off-the-run issue.

## Notebooks

1. [Data](notebooks/01_data.ipynb): sources, coverage, joining prices to contract terms, price rounding, on-the-run identification.
2. [Bond math](notebooks/02_bond_math.ipynb): conventions, an independent Python check, validation against Treasury auctions, speed.
3. [Fitting the curve](notebooks/03_curve.ipynb): the NSS model, daily fits for 2008–2026, comparison with the Federal Reserve's curve.
4. [Rich and cheap bonds](notebooks/04_relative_value.ipynb): market noise, the on-the-run premium, persistence, and a backtest with robustness checks.

## Data

| Source | Content | Used for |
|---|---|---|
| [TreasuryDirect FedInvest](https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate) | End-of-day evaluated price of every marketable Treasury, daily from June 2008 | Prices |
| [Fiscal Data auctions](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/) | Every auction since 1979 | Coupons, maturities, on-the-run history, validation |
| [Federal Reserve GSW curve](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv) | Daily NSS zero curve | Benchmark for the fit |

The data is not redistributed. The downloaders in `scripts/` rebuild `data/raw/`. FedInvest has no bulk download, so fetching every day one at a time takes a few hours.

## Limitations

- FedInvest prices are Treasury's evaluated marks, not executable quotes. Transaction costs in the backtest are assumed, not observed, and repo financing is ignored. Bonds that are expensive to borrow tend to be the rich ones, so ignoring repo overstates the short side.
- The backtest P&L is the change in each bond's residual. It excludes carry and roll-down differences between the long and short legs.
- Settlement is taken as the next weekday, ignoring exchange holidays.
- TIPS, floating-rate notes, callable bonds, and bonds issued before October 1979 are excluded.
- The six NSS parameters are poorly identified individually (the Federal Reserve's published ones jump around too). Only fitted yields and prices are used.

## Building

Requires a C++20 compiler (tested with Apple Clang 21 and GCC on Ubuntu), CMake 3.24+ and Python 3.10+.

```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
pip install ".[dev,research]" && pytest tests
python scripts/fetch_auctions.py && python scripts/fetch_gsw.py && python scripts/fetch_fedinvest.py --start 2008-06-01
```
