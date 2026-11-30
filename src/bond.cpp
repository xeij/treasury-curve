#include "tsy/bond.hpp"

#include <cmath>
#include <stdexcept>

namespace tsy {

using namespace std::chrono;

Date coupon_date(Date maturity, int k) {
  const year_month_day m{maturity};
  const year_month ym = m.year() / m.month() - months{6 * k};
  const bool month_end = m == year_month_day{year_month_day_last{m.year(), month_day_last{m.month()}}};
  const year_month_day d = ym / m.day();
  if (month_end || !d.ok()) return sys_days{ym / last};
  return sys_days{d};
}

CouponPeriod coupon_period(const Bond& b, Date settle) {
  if (settle >= b.maturity) throw std::invalid_argument("settle must be before maturity");
  int k = 0;
  while (coupon_date(b.maturity, k + 1) > settle) ++k;
  return {coupon_date(b.maturity, k + 1), coupon_date(b.maturity, k), k + 1};
}

std::vector<Cashflow> cashflows(const Bond& b, Date settle) {
  const auto p = coupon_period(b, settle);
  std::vector<Cashflow> out;
  out.reserve(p.remaining);
  for (int k = p.remaining - 1; k >= 0; --k) out.push_back({coupon_date(b.maturity, k), 50.0 * b.coupon});
  out.back().amount += 100.0;
  return out;
}

double accrued_interest(const Bond& b, Date settle) {
  const auto p = coupon_period(b, settle);
  return 50.0 * b.coupon * double((settle - p.prev).count()) / double((p.next - p.prev).count());
}

namespace {

// Dirty price and its derivative in yield. w is the fraction of the current period left until next coupon.
// ponytail: compound yield even in the final coupon period, where street convention switches to simple
// interest; the curve universe excludes bonds that close to maturity.
struct PriceDeriv {
  double dirty, ddy;
};

PriceDeriv dirty_price(const Bond& b, Date settle, double y) {
  const auto p = coupon_period(b, settle);
  const double w = double((p.next - settle).count()) / double((p.next - p.prev).count());
  const double v = 1.0 / (1.0 + y / 2.0);
  PriceDeriv r{0.0, 0.0};
  for (int k = 0; k < p.remaining; ++k) {
    const double cf = 50.0 * b.coupon + (k == p.remaining - 1 ? 100.0 : 0.0);
    const double e = k + w;
    const double pv = cf * std::pow(v, e);
    r.dirty += pv;
    r.ddy -= pv * e * v / 2.0;
  }
  return r;
}

}  // namespace

double clean_price(const Bond& b, Date settle, double yield) {
  return dirty_price(b, settle, yield).dirty - accrued_interest(b, settle);
}

double yield_from_price(const Bond& b, Date settle, double clean) {
  const double target = clean + accrued_interest(b, settle);
  double y = b.coupon > 0.0 ? b.coupon : 0.03;
  for (int i = 0; i < 100; ++i) {
    const auto [p, d] = dirty_price(b, settle, y);
    const double step = (p - target) / d;
    y -= step;
    if (std::abs(step) < 1e-13) return y;
  }
  throw std::runtime_error("yield_from_price did not converge");
}

double modified_duration(const Bond& b, Date settle, double yield) {
  const auto [p, d] = dirty_price(b, settle, yield);
  return -d / p;
}

}  // namespace tsy
