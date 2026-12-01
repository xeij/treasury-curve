#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "tsy/bond.hpp"
#include "tsy/curve.hpp"

using Catch::Matchers::WithinAbs;
using namespace std::chrono;
using tsy::Bond;
using tsy::Date;

static Date d(int y, unsigned m, unsigned dd) { return sys_days{year{y} / month{m} / day{dd}}; }

TEST_CASE("coupon dates step back six months, keeping month-end maturities on month-ends") {
  CHECK(tsy::coupon_date(d(2021, 8, 15), 1) == d(2021, 2, 15));
  CHECK(tsy::coupon_date(d(2028, 2, 29), 1) == d(2027, 8, 31));
  CHECK(tsy::coupon_date(d(2028, 2, 29), 2) == d(2027, 2, 28));
  CHECK(tsy::coupon_date(d(2027, 8, 31), 1) == d(2027, 2, 28));
}

TEST_CASE("coupon period brackets settlement; a coupon date belongs to the next period") {
  const Bond b{0.02125, d(2021, 8, 15)};
  auto p = tsy::coupon_period(b, d(2011, 9, 15));
  CHECK(p.prev == d(2011, 8, 15));
  CHECK(p.next == d(2012, 2, 15));
  CHECK(p.remaining == 20);
  p = tsy::coupon_period(b, d(2012, 2, 15));
  CHECK(p.prev == d(2012, 2, 15));
  CHECK(p.remaining == 19);
}

TEST_CASE("accrued interest is ACT/ACT within the coupon period") {
  const Bond b{0.02125, d(2021, 8, 15)};
  // 31 of 184 days into the Aug-15 to Feb-15 period.
  CHECK_THAT(tsy::accrued_interest(b, d(2011, 9, 15)), WithinAbs(1.0625 * 31.0 / 184.0, 1e-12));
  CHECK(tsy::accrued_interest(b, d(2012, 2, 15)) == 0.0);
}

// Reference values are Treasury's own auction results (price per 100 at the high yield) for new issues
// settling on a coupon date, from the Fiscal Data auctions dataset; Treasury rounds to 6 decimals.
// Reopenings settle mid-period, where Treasury's auction formula discounts the fractional period with
// simple interest and street convention compounds, so they differ by design (see notebook 02).
TEST_CASE("prices match Treasury new-issue auction results") {
  CHECK_THAT(tsy::clean_price({0.0475, d(2055, 5, 15)}, d(2025, 5, 15), 0.04819), WithinAbs(98.911312, 5e-7));
  CHECK_THAT(tsy::clean_price({0.0425, d(2028, 7, 31)}, d(2026, 7, 31), 0.04315), WithinAbs(99.876720, 5e-7));
}

TEST_CASE("yield_from_price inverts clean_price") {
  const Bond b{0.045, d(2034, 11, 15)};
  const Date s = d(2026, 3, 3);
  for (double y : {0.001, 0.03, 0.045, 0.08}) CHECK_THAT(tsy::yield_from_price(b, s, tsy::clean_price(b, s, y)), WithinAbs(y, 1e-12));
}

TEST_CASE("yield_from_price handles extreme prices and rejects impossible ones") {
  const Bond b{0.02, d(2027, 2, 15)};
  const Date s = d(2026, 12, 1);
  for (double y : {-0.5, 1.5, 6.0}) CHECK_THAT(tsy::yield_from_price(b, s, tsy::clean_price(b, s, y)), WithinAbs(y, 1e-10));
  CHECK_THROWS_AS(tsy::yield_from_price(b, s, 1000.0), std::domain_error);
}

TEST_CASE("modified duration matches a finite difference") {
  const Bond b{0.03, d(2045, 5, 15)};
  const Date s = d(2026, 1, 20);
  const double y = 0.047, h = 1e-6;
  const double dirty_up = tsy::clean_price(b, s, y + h), dirty_dn = tsy::clean_price(b, s, y - h);
  const double dirty = tsy::clean_price(b, s, y) + tsy::accrued_interest(b, s);
  CHECK_THAT(tsy::modified_duration(b, s, y), WithinAbs(-(dirty_up - dirty_dn) / (2 * h) / dirty, 1e-6));
}

TEST_CASE("fit_nss recovers a known curve from bonds priced on it") {
  const tsy::NSS truth{0.045, -0.02, 0.01, -0.015, 1.5, 9.0};
  const Date s = d(2026, 6, 1);
  std::vector<Bond> bonds;
  std::vector<double> prices;
  for (int k = 1; k <= 60; ++k) {
    const Bond b{0.01 + 0.0005 * (k % 9), d(2026, 6, 15) + days{int(182.6 * k)}};
    bonds.push_back(b);
    prices.push_back(truth.price(b, s));
  }
  const auto fit = tsy::fit_nss(bonds, prices, s);
  CHECK(fit.rmse_bp < 0.01);
  for (double t : {0.5, 2.0, 5.0, 10.0, 20.0, 29.0}) CHECK_THAT(fit.curve.zero(t), WithinAbs(truth.zero(t), 1e-6));
}
