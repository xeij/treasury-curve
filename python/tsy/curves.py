"""Fit a curve every day and measure each bond's rich/cheap residual against it."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import _tsy
from .data import day_numbers

# Securities the curve is fitted to, following Gurkaynak, Sack and Wright (2007): nominal notes and bonds
# with more than 1 year left, excluding the on-the-run and first off-the-run issues, whose liquidity
# premium would pull the curve away from the rest of the market.
MIN_YEARS = 1.0


def fit_day(day: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Fits one date. Returns the curve and the day's rows with model price and yield residual (bp).

    Two passes: fit, drop outliers (residual more than 6 robust standard deviations and 5 bp from the
    median), refit. Residuals are reported for every bond, fitted or not. Positive = cheap (yield above curve).
    """
    settle = int(day_numbers(day.settle.iloc[:1])[0])
    cpn = day.coupon.to_numpy()
    mat = day_numbers(day.maturity)
    px = day.eod.to_numpy()
    y_obs = _tsy.yield_from_price(cpn, mat, settle, px)

    use = ((day.years > MIN_YEARS) & ~day.on_the_run & ~day.first_off).to_numpy().copy()
    for _ in range(2):
        fit = _tsy.fit_nss(cpn[use], mat[use], px[use], settle)
        model = _tsy.nss_price(fit["params"], cpn, mat, settle)
        resid = (y_obs - _tsy.yield_from_price(cpn, mat, settle, model)) * 1e4
        r = resid[use]
        med, mad = np.median(r), 1.4826 * np.median(np.abs(r - np.median(r)))
        outlier = np.abs(resid - med) > np.maximum(6 * mad, 5.0)
        if not (use & outlier).any():
            break
        use &= ~outlier

    out = day.assign(model=model, yield_obs=y_obs, resid_bp=resid, in_fit=use)
    curve = {"date": day.date.iloc[0], "rmse_bp": fit["rmse_bp"], "n_fit": int(use.sum()), "n_out": int((~use).sum()),
             **dict(zip(["b0", "b1", "b2", "b3", "tau1", "tau2"], fit["params"]))}
    return curve, out


def fit_history(panel: pd.DataFrame, workers: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fits every date in the panel in parallel (the C++ fit releases the GIL)."""
    days = [d for _, d in panel.groupby("date") if ((d.years > MIN_YEARS) & ~d.on_the_run & ~d.first_off).sum() >= 20]
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(fit_day, days))
    curves = pd.DataFrame([c for c, _ in results]).set_index("date")
    bonds = pd.concat([b for _, b in results], ignore_index=True)
    return curves, bonds


def zero_curve(curves: pd.DataFrame, maturities=(1, 2, 3, 5, 7, 10, 20, 30)) -> pd.DataFrame:
    """Continuously compounded zero yields (percent) at fixed maturities for each fitted date."""
    t = np.asarray(maturities, dtype=float)
    p = curves[["b0", "b1", "b2", "b3", "tau1", "tau2"]].to_numpy()
    z = np.array([_tsy.nss_zero(list(row), t) for row in p]) * 100
    return pd.DataFrame(z, index=curves.index, columns=[f"{m}y" for m in maturities])
