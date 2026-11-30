#pragma once

#include <array>
#include <vector>

#include "tsy/bond.hpp"

namespace tsy {

// Nelson-Siegel-Svensson zero curve, continuously compounded, as in Gurkaynak-Sack-Wright (2007).
// t is in years (ACT/365.25 from settlement).
struct NSS {
  double b0, b1, b2, b3, tau1, tau2;
  double zero(double t) const;
  double discount(double t) const;
  double price(const Bond& b, Date settle) const;  // clean price implied by the curve
};

struct Fit {
  NSS curve;
  double rmse_bp;                   // root-mean-square duration-weighted pricing error, in yield bp
  std::vector<double> model_clean;  // curve-implied clean price per input bond
};

// Fits NSS to observed clean prices, minimising price errors divided by dollar duration (~ yield errors).
// Taus are searched on a log grid that is then zoomed in five times around the best point; for each tau pair the betas are solved by
// damped Gauss-Newton, which converges in a few steps because prices are near-linear in the betas.
Fit fit_nss(const std::vector<Bond>& bonds, const std::vector<double>& clean, Date settle);

}  // namespace tsy
