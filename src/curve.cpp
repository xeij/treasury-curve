#include "tsy/curve.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tsy {

namespace {

double year_frac(Date from, Date to) { return double((to - from).count()) / 365.25; }

// Factor loadings of the three non-level NSS terms at maturity t.
std::array<double, 3> loadings(double t, double tau1, double tau2) {
  const double x1 = t / tau1, x2 = t / tau2;
  const double e1 = std::exp(-x1), e2 = std::exp(-x2);
  const double f1 = (1.0 - e1) / x1, f2 = (1.0 - e2) / x2;
  return {f1, f1 - e1, f2 - e2};
}

struct Flow {
  double t, amount;
};

struct Obs {
  std::vector<Flow> flows;
  double dirty;  // observed
  double scale;  // 1 / dollar duration: turns a price error into an approximate yield error
};

// Solves the 4x4 system A x = b by Gaussian elimination with partial pivoting. A and b are overwritten.
bool solve4(std::array<std::array<double, 4>, 4>& A, std::array<double, 4>& b, std::array<double, 4>& x) {
  for (int c = 0; c < 4; ++c) {
    int p = c;
    for (int r = c + 1; r < 4; ++r)
      if (std::abs(A[r][c]) > std::abs(A[p][c])) p = r;
    if (std::abs(A[p][c]) < 1e-300) return false;
    std::swap(A[c], A[p]);
    std::swap(b[c], b[p]);
    for (int r = c + 1; r < 4; ++r) {
      const double f = A[r][c] / A[c][c];
      for (int k = c; k < 4; ++k) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  for (int c = 3; c >= 0; --c) {
    double s = b[c];
    for (int k = c + 1; k < 4; ++k) s -= A[c][k] * x[k];
    x[c] = s / A[c][c];
  }
  return true;
}

// Model dirty prices and the sum of squared scaled errors for given betas, with loadings precomputed.
struct Eval {
  double sse;
  std::vector<double> dirty;
};

Eval evaluate(const std::vector<Obs>& obs, const std::vector<std::vector<std::array<double, 3>>>& L,
              const std::array<double, 4>& b) {
  Eval e{0.0, std::vector<double>(obs.size())};
  for (size_t i = 0; i < obs.size(); ++i) {
    double p = 0.0;
    for (size_t j = 0; j < obs[i].flows.size(); ++j) {
      const auto& l = L[i][j];
      const double z = b[0] + b[1] * l[0] + b[2] * l[1] + b[3] * l[2];
      p += obs[i].flows[j].amount * std::exp(-z * obs[i].flows[j].t);
    }
    e.dirty[i] = p;
    const double r = (p - obs[i].dirty) * obs[i].scale;
    e.sse += r * r;
  }
  return e;
}

// Levenberg-Marquardt over the betas at fixed taus. Returns the sum of squared errors; updates b in place.
double fit_betas(const std::vector<Obs>& obs, double tau1, double tau2, std::array<double, 4>& b) {
  std::vector<std::vector<std::array<double, 3>>> L(obs.size());
  for (size_t i = 0; i < obs.size(); ++i)
    for (const auto& f : obs[i].flows) L[i].push_back(loadings(f.t, tau1, tau2));

  Eval cur = evaluate(obs, L, b);
  double lambda = 1e-3;
  for (int iter = 0; iter < 50; ++iter) {
    std::array<std::array<double, 4>, 4> JtJ{};
    std::array<double, 4> Jtr{};
    for (size_t i = 0; i < obs.size(); ++i) {
      std::array<double, 4> g{};
      for (size_t j = 0; j < obs[i].flows.size(); ++j) {
        const auto& l = L[i][j];
        const auto& f = obs[i].flows[j];
        const double z = b[0] + b[1] * l[0] + b[2] * l[1] + b[3] * l[2];
        const double dpdz = -f.amount * f.t * std::exp(-z * f.t);
        g[0] += dpdz;
        g[1] += dpdz * l[0];
        g[2] += dpdz * l[1];
        g[3] += dpdz * l[2];
      }
      const double r = (cur.dirty[i] - obs[i].dirty) * obs[i].scale;
      for (int a = 0; a < 4; ++a) {
        g[a] *= obs[i].scale;
        Jtr[a] += g[a] * r;
      }
      for (int a = 0; a < 4; ++a)
        for (int c = 0; c < 4; ++c) JtJ[a][c] += g[a] * g[c];
    }
    bool improved = false;
    for (int tries = 0; tries < 10 && !improved; ++tries) {
      auto A = JtJ;
      std::array<double, 4> rhs, step{};
      for (int a = 0; a < 4; ++a) {
        A[a][a] *= 1.0 + lambda;
        rhs[a] = -Jtr[a];
      }
      if (!solve4(A, rhs, step)) {
        lambda *= 10.0;
        continue;
      }
      std::array<double, 4> trial{b[0] + step[0], b[1] + step[1], b[2] + step[2], b[3] + step[3]};
      Eval e = evaluate(obs, L, trial);
      if (e.sse < cur.sse) {
        const double gain = cur.sse - e.sse;
        b = trial;
        cur = std::move(e);
        lambda = std::max(lambda / 10.0, 1e-12);
        improved = true;
        if (gain < 1e-16 * (1.0 + cur.sse)) return cur.sse;
      } else {
        lambda *= 10.0;
      }
    }
    if (!improved) break;
  }
  return cur.sse;
}

}  // namespace

double NSS::zero(double t) const {
  const auto l = loadings(t, tau1, tau2);
  return b0 + b1 * l[0] + b2 * l[1] + b3 * l[2];
}

double NSS::discount(double t) const { return std::exp(-zero(t) * t); }

double NSS::price(const Bond& b, Date settle) const {
  double dirty = 0.0;
  for (const auto& cf : cashflows(b, settle)) dirty += cf.amount * discount(year_frac(settle, cf.date));
  return dirty - accrued_interest(b, settle);
}

Fit fit_nss(const std::vector<Bond>& bonds, const std::vector<double>& clean, Date settle) {
  if (bonds.size() != clean.size() || bonds.size() < 6) throw std::invalid_argument("need >= 6 bonds with prices");

  std::vector<Obs> obs;
  obs.reserve(bonds.size());
  for (size_t i = 0; i < bonds.size(); ++i) {
    Obs o;
    for (const auto& cf : cashflows(bonds[i], settle)) o.flows.push_back({year_frac(settle, cf.date), cf.amount});
    o.dirty = clean[i] + accrued_interest(bonds[i], settle);
    const double y = yield_from_price(bonds[i], settle, clean[i]);
    o.scale = 1.0 / (o.dirty * modified_duration(bonds[i], settle, y));
    obs.push_back(std::move(o));
  }

  // The error surface in (tau1, tau2) has several local minima, so: coarse log grid, then a shrinking
  // pattern search started from each of the best few grid points.
  // ponytail: tau2 >= 1.2 * tau1 keeps the two curvature terms apart; no other constraints on the betas.
  struct Cand {
    double sse;
    NSS c;
  };
  const double inf = std::numeric_limits<double>::infinity();
  auto solve = [&](double t1, double t2, const NSS& warm) -> Cand {
    if (t2 < 1.2 * t1) return {inf, warm};
    std::array<double, 4> b{warm.b0, warm.b1, warm.b2, warm.b3};
    const double sse = fit_betas(obs, t1, t2, b);
    return {sse, {b[0], b[1], b[2], b[3], t1, t2}};
  };

  std::vector<Cand> grid;
  NSS warm{0.04, 0.0, 0.0, 0.0, 1.0, 10.0};
  constexpr int n = 12;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const Cand c = solve(0.2 * std::pow(8.0 / 0.2, i / double(n - 1)), 0.5 * std::pow(30.0 / 0.5, j / double(n - 1)), warm);
      if (c.sse < inf) grid.push_back(c), warm = c.c;
    }
  std::sort(grid.begin(), grid.end(), [](const Cand& a, const Cand& b) { return a.sse < b.sse; });

  Cand best{inf, warm};
  for (size_t s = 0; s < std::min<size_t>(4, grid.size()); ++s) {
    Cand cur = grid[s];
    for (double width : {0.3, 0.08, 0.02, 0.005, 0.0012}) {
      for (int moves = 0; moves < 10; ++moves) {
        Cand next = cur;
        for (int i = -2; i <= 2; ++i)
          for (int j = -2; j <= 2; ++j) {
            if (i == 0 && j == 0) continue;
            const Cand c = solve(cur.c.tau1 * std::exp(width * i / 2.0), cur.c.tau2 * std::exp(width * j / 2.0), cur.c);
            if (c.sse < next.sse) next = c;
          }
        if (next.sse >= cur.sse) break;
        cur = next;
      }
    }
    if (cur.sse < best.sse) best = cur;
  }

  Fit fit{best.c, std::sqrt(best.sse / double(obs.size())) * 1e4, {}};
  fit.model_clean.reserve(bonds.size());
  for (const auto& b : bonds) fit.model_clean.push_back(best.c.price(b, settle));
  return fit;
}

}  // namespace tsy
