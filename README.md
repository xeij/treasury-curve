# treasury-curve

A U.S. Treasury yield-curve library and a study of rich/cheap pricing in the Treasury market. A C++20 core prices every outstanding note and bond from Treasury's own daily price file, fits a Nelson-Siegel-Svensson curve to them each day from June 2008 to November 2026, and measures how far each bond trades from that curve.

**Status:** the bond math, curve fitting, data pipeline and notebooks 01–02 are complete. The curve-fitting and relative-value notebooks (03–04) are in progress.

Stack: C++20, pybind11, Python (numpy, pandas), Catch2, GitHub Actions.

## What it does

- **Bond math (`src/bond.cpp`).** Coupon schedules with the month-end rule, ACT/ACT accrued interest, and street-convention price↔yield and duration. The yield solver handles the full 18-year panel (about 1.3 million bond-days) in under 2 seconds, roughly 130 times faster than the same formula solved in Python with scipy.
- **Curve fitting (`src/curve.cpp`).** A Nelson-Siegel-Svensson zero curve fitted to duration-weighted price errors, the method the Federal Reserve uses for its published curve. For fixed decay parameters the problem is nearly linear in the four level/slope/curvature coefficients, so those are solved by damped Gauss-Newton. The two decay parameters are found by a log-grid search followed by pattern searches from the best several grid points, because the error surface has multiple local minima.
- **Data pipeline (`python/tsy/data.py`).** Joins TreasuryDirect FedInvest daily prices to Treasury's auction records by CUSIP. The auction records provide coupons, maturities, and the issuance history used to flag on-the-run and first off-the-run issues.

## Findings so far

**The bond math reproduces Treasury's auction prices exactly.** Every note and bond auction since 2008 settling on a coupon date reprices from its awarded yield to within 5×10⁻⁷ per 100. Auctions settling mid-period are off by up to 0.008, because Treasury's auction regulation (31 CFR 356, Appendix B) discounts the fractional first period with simple interest, while street convention compounds. Implementing the regulation's formula closes the gap to under 10⁻⁶ for all 1,399 auctions ([notebook 02](notebooks/02_bond_math.ipynb)).

**FedInvest prices are rounded to 1/32 of a point.** 99.8% of note and bond prices sit exactly on the 1/32 grid. In yield terms the rounding noise is about 0.5 bp (standard deviation) for a 2-year note but 0.06 bp for a 30-year bond, and half of all daily prices for bonds under one year to maturity do not change from one day to the next. This sets a noise floor for curve fitting at the short end, and it can create spurious mean reversion in rich/cheap residuals, which the relative-value study has to control for ([notebook 01](notebooks/01_data.ipynb)).

## Notebooks

1. [Data](notebooks/01_data.ipynb): sources, coverage, joining prices to contract terms, price rounding, on-the-run identification.
2. [Bond math](notebooks/02_bond_math.ipynb): conventions, validation against Treasury auctions, speed.

## Data

- **Prices:** [TreasuryDirect FedInvest](https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate), Treasury's daily end-of-day evaluated price for every marketable security. Daily history starts in June 2008 (month-ends only before that).
- **Contract terms:** [Fiscal Data auctions dataset](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/), every auction since 1979.

The data is not redistributed. `scripts/fetch_fedinvest.py` and `scripts/fetch_auctions.py` download it into `data/raw/`.

## Limitations

- FedInvest prices are Treasury's evaluated marks, not executable quotes, and carry no bid-ask spread.
- Settlement is taken as the next weekday; exchange holidays are ignored.
- Bonds in their final coupon period are yielded with compound interest, where the street quotes simple interest. They are excluded from the curve fit, which uses only bonds with more than a year to maturity.
- TIPS, floating-rate notes, callable bonds, and securities issued before October 1979 are excluded.

## Building

Requires a C++20 compiler, CMake 3.24+ and Python 3.10+.

```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
pip install ".[dev,research]" && pytest tests
```
