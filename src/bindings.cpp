// Python bindings. Dates cross the boundary as integer days since 1970-01-01, which is what
// numpy datetime64[D].astype("int64") produces, so whole columns convert without a Python loop.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <stdexcept>

#include "tsy/bond.hpp"
#include "tsy/curve.hpp"

namespace py = pybind11;
using tsy::Bond;
using tsy::Date;

namespace {

Date day(long long n) { return Date{std::chrono::days{n}}; }
long long day_number(Date d) { return d.time_since_epoch().count(); }

}  // namespace

PYBIND11_MODULE(_tsy, m) {
  m.doc() = "U.S. Treasury bond math and Nelson-Siegel-Svensson curve fitting (C++ core)";

  m.def("accrued_interest", py::vectorize([](double coupon, long long maturity, long long settle) {
          return tsy::accrued_interest(Bond{coupon, day(maturity)}, day(settle));
        }),
        py::arg("coupon"), py::arg("maturity"), py::arg("settle"));

  m.def("clean_price", py::vectorize([](double coupon, long long maturity, long long settle, double yield) {
          return tsy::clean_price(Bond{coupon, day(maturity)}, day(settle), yield);
        }),
        py::arg("coupon"), py::arg("maturity"), py::arg("settle"), py::arg("yield_"));

  // NaN for a price no yield can produce, so one bad row does not abort a whole array.
  m.def("yield_from_price", py::vectorize([](double coupon, long long maturity, long long settle, double clean) {
          try {
            return tsy::yield_from_price(Bond{coupon, day(maturity)}, day(settle), clean);
          } catch (const std::domain_error&) {
            return std::numeric_limits<double>::quiet_NaN();
          }
        }),
        py::arg("coupon"), py::arg("maturity"), py::arg("settle"), py::arg("clean"));

  m.def("modified_duration", py::vectorize([](double coupon, long long maturity, long long settle, double yield) {
          return tsy::modified_duration(Bond{coupon, day(maturity)}, day(settle), yield);
        }),
        py::arg("coupon"), py::arg("maturity"), py::arg("settle"), py::arg("yield_"));

  m.def(
      "coupon_dates",
      [](double coupon, long long maturity, long long settle) {
        std::vector<long long> out;
        for (const auto& cf : tsy::cashflows(Bond{coupon, day(maturity)}, day(settle))) out.push_back(day_number(cf.date));
        return out;
      },
      py::arg("coupon"), py::arg("maturity"), py::arg("settle"), "Remaining coupon dates as day numbers.");

  m.def(
      "fit_nss",
      [](const std::vector<double>& coupon, const std::vector<long long>& maturity, const std::vector<double>& clean,
         long long settle) {
        std::vector<Bond> bonds;
        for (size_t i = 0; i < coupon.size(); ++i) bonds.push_back({coupon[i], day(maturity[i])});
        tsy::Fit f;
        {
          py::gil_scoped_release unlocked;  // lets Python threads fit different days in parallel
          f = tsy::fit_nss(bonds, clean, day(settle));
        }
        const auto& c = f.curve;
        py::dict out;
        out["params"] = std::vector<double>{c.b0, c.b1, c.b2, c.b3, c.tau1, c.tau2};
        out["rmse_bp"] = f.rmse_bp;
        out["model_clean"] = f.model_clean;
        return out;
      },
      py::arg("coupon"), py::arg("maturity"), py::arg("clean"), py::arg("settle"),
      "Fit NSS to clean prices. Returns params [b0, b1, b2, b3, tau1, tau2], rmse_bp, model_clean.");

  m.def(
      "nss_zero",
      [](const std::vector<double>& p, py::array_t<double> t) {
        const tsy::NSS c{p.at(0), p.at(1), p.at(2), p.at(3), p.at(4), p.at(5)};
        return py::vectorize([&c](double x) { return c.zero(x); })(t);
      },
      py::arg("params"), py::arg("t"), "Continuously compounded zero rate at maturities t (years).");

  m.def(
      "nss_price",
      [](const std::vector<double>& p, py::array_t<double> coupon, py::array_t<long long> maturity, long long settle) {
        const tsy::NSS c{p.at(0), p.at(1), p.at(2), p.at(3), p.at(4), p.at(5)};
        const Date s = day(settle);
        return py::vectorize([&](double cpn, long long mat) { return c.price(Bond{cpn, day(mat)}, s); })(coupon, maturity);
      },
      py::arg("params"), py::arg("coupon"), py::arg("maturity"), py::arg("settle"),
      "Clean prices of bonds discounted on the NSS curve.");
}
