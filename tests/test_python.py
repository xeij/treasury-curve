import numpy as np

import tsy


def day(s):
    return np.datetime64(s, "D").astype("int64")


def test_vectorized_price_yield_round_trip():
    coupon = np.array([0.0475, 0.0425])
    maturity = np.array([day("2055-05-15"), day("2028-07-31")])
    settle = day("2025-05-15")
    yields = np.array([0.04819, 0.04315])
    prices = tsy.clean_price(coupon, maturity, settle, yields)
    assert abs(prices[0] - 98.911312) < 5e-7  # Treasury's auction price for this 30-year
    np.testing.assert_allclose(tsy.yield_from_price(coupon, maturity, settle, prices), yields, atol=1e-12)


def test_fit_nss_reprices_its_own_curve():
    settle = day("2026-06-01")
    maturity = settle + np.arange(1, 41) * 270
    coupon = np.full(40, 0.03)
    true = [0.045, -0.02, 0.01, -0.015, 1.5, 9.0]
    # Price bonds off the true curve by discounting their cash flows.
    clean = []
    for c, m in zip(coupon, maturity):
        dates = np.array(tsy.coupon_dates(c, int(m), int(settle)))
        t = (dates - settle) / 365.25
        flows = np.full(len(dates), 50 * c)
        flows[-1] += 100
        dirty = np.sum(flows * np.exp(-tsy.nss_zero(true, t) * t))
        clean.append(dirty - tsy.accrued_interest(c, int(m), int(settle)))
    fit = tsy.fit_nss(coupon, maturity, clean, int(settle))
    assert fit["rmse_bp"] < 0.01
    np.testing.assert_allclose(fit["model_clean"], clean, atol=1e-4)  # 1e-4 per 100 is ~0.01 bp
