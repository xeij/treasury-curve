#pragma once

#include <chrono>
#include <vector>

namespace tsy {

using Date = std::chrono::sys_days;

// Fixed-coupon U.S. Treasury note or bond, paid semiannually.
// coupon is the annual rate as a decimal (0.02125 = 2.125%). Prices are per 100 face.
struct Bond {
  double coupon;
  Date maturity;
};

struct Cashflow {
  Date date;
  double amount;
};

// The coupon period containing settle: prev <= settle < next. remaining counts coupons from next to maturity.
struct CouponPeriod {
  Date prev;
  Date next;
  int remaining;
};

// k-th coupon date counting back from maturity (k = 0 is maturity). Month-end maturities pay on month-ends.
Date coupon_date(Date maturity, int k);
CouponPeriod coupon_period(const Bond& b, Date settle);
std::vector<Cashflow> cashflows(const Bond& b, Date settle);

// ACT/ACT accrued interest: half the coupon times the fraction of the period elapsed.
double accrued_interest(const Bond& b, Date settle);

// Street convention (31 CFR 356 Appendix B): semiannual compounding, fractional first period.
double clean_price(const Bond& b, Date settle, double yield);
double yield_from_price(const Bond& b, Date settle, double clean);
double modified_duration(const Bond& b, Date settle, double yield);

}  // namespace tsy
