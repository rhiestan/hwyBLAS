// Results of the reference LAPACK 3.12.1 on fixed small inputs, and a few
// properties that the residual tests of the other files do not see.
//
// Each case calls a routine on a deterministic input (a linear congruential
// generator, so that every platform gets the same matrices) and returns the
// numbers that characterize its outputs: INFO, ranks, eigenvalues, condition
// numbers, scale factors, and eigenvectors or matrices (the latter as sums
// weighted by fixed vectors, to keep the table short). The table
// reference_values.inc holds what the reference LAPACK returns on the same
// inputs; the test compares with a tolerance, the same one on every platform
// (the library's results differ from the reference's in the last bits when
// the kernels round differently).
//
// The cases cover what the residual tests cannot judge: the choice of the
// scale factors of xGGBAL, the condition estimates (xPORFS's FERR, the
// SEP and S of xTRSEN and xTRSNA, the PL, PR and DIF of xTGSEN), the
// generalized singular value decomposition (xGGSVD3, xGGSVP3) and the
// eigenvalues and vectors from MRRR and bisection (xSTEMR, xSTEVX), which
// have no test of their own.
//
// Regenerating the table: compile this file with HWYBLAS_RECORD_REFERENCE
// and link it with the reference LAPACK (see tests/lapack/
// compare_reference.sh for building it) instead of hwyBLAS; it prints the
// table.
//
//   clang++ -DHWYBLAS_RECORD_REFERENCE -Iinclude -Itests \
//       tests/lapack/reference_values_test.cc liblapack.lib
//
// Copyright (c) 2026, Roman Hiestand. BSD 3-Clause License.
#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "hwyblas/lapack.h"

#ifndef HWYBLAS_RECORD_REFERENCE
#include "gtest/gtest.h"
#include "lapack/lapack_test_util.h"
#endif

namespace hwyblas_test {
namespace {

using I = hwyblas_int;

#ifdef HWYBLAS_RECORD_REFERENCE
// The reference routines take the lengths of their CHARACTER arguments as
// hidden trailing arguments, which hwyBLAS's declarations leave out. All
// arguments here are pointers, so passing more of them is harmless.
template <typename F, typename... A>
void Invoke(F f, A... a) {
  reinterpret_cast<void (*)(...)>(f)(a..., size_t{1}, size_t{1}, size_t{1},
                                     size_t{1});
}
#else
template <typename F, typename... A>
void Invoke(F f, A... a) {
  f(a...);
}
#endif

// Calls the single or double precision routine of T.
#define RV_CALL(T, NAME, ...)                 \
  do {                                        \
    if constexpr (std::is_same_v<T, float>) { \
      Invoke(s##NAME##_, __VA_ARGS__);        \
    } else {                                  \
      Invoke(d##NAME##_, __VA_ARGS__);        \
    }                                         \
  } while (0)

// Uniform numbers in [-1, 1) that every platform computes alike.
class Lcg {
 public:
  explicit Lcg(uint64_t seed) : s_(seed * 2862933555777941757ull + 3037ull) {}
  double Next() {
    s_ = s_ * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<double>(s_ >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  }

 private:
  uint64_t s_;
};

template <typename T>
std::vector<T> RandomMatrix(Lcg& g, I m, I n) {
  std::vector<T> a(static_cast<size_t>(m) * n);
  for (T& x : a) x = static_cast<T>(g.Next());
  return a;
}

// The numbers of a case, each with the tolerance of its comparison: the
// difference must not exceed rel * |expected| + abs.
struct Values {
  std::vector<double> v, rel, abs;
  void Add(double x, double r, double a) {
    v.push_back(x);
    rel.push_back(r);
    abs.push_back(a);
  }
  void AddInt(I x) { Add(static_cast<double>(x), 0, 0.25); }
  template <typename T>
  void AddArray(const T* p, size_t n, double r = -1, double a = -1) {
    if (r < 0) r = std::is_same_v<T, float> ? 2e-3 : 1e-8;
    if (a < 0) a = std::is_same_v<T, float> ? 2e-3 : 1e-9;
    for (size_t i = 0; i < n; ++i) Add(static_cast<double>(p[i]), r, a);
  }
  // The columns of the m x n matrix z (leading dimension ld), as the sums
  // over fixed weights (two sets, so that no error cancels).
  template <typename T>
  void AddColumns(const T* z, I ld, I m, I n, double r = -1, double a = -1) {
    for (I j = 0; j < n; ++j) {
      double s1 = 0, s2 = 0;
      for (I i = 0; i < m; ++i) {
        const double x = z[i + static_cast<size_t>(j) * ld];
        s1 += x * (((i * 37) % 11) - 5) / 5.0;
        s2 += x * (((i * 53) % 13) - 6) / 6.0;
      }
      if (r < 0) r = std::is_same_v<T, float> ? 2e-3 : 1e-8;
      if (a < 0) a = std::is_same_v<T, float> ? 2e-3 : 1e-9;
      Add(s1, r, a);
      Add(s2, r, a);
    }
  }
};

template <typename T>
constexpr bool kSingle = std::is_same_v<T, float>;

// The tolerances of the tridiagonal eigenvalue routines, which use no BLAS
// and compute the same on all platforms (to the libm functions).
template <typename T>
constexpr double kTr = kSingle<T> ? 2e-6 : 1e-10;
template <typename T>
constexpr double kTa = kSingle<T> ? 2e-6 : 1e-12;

// ---------------------------------------------------------------------------
// xGGBAL: the scale factors of the balancing of a matrix pair.

template <typename T>
Values GgbalCase(char job, I n = 6, uint64_t seed = 1, double spread = 1) {
  Lcg g(seed);
  std::vector<T> a(n * n), b(n * n);
  for (I j = 0; j < n; ++j) {
    for (I i = 0; i < n; ++i) {
      a[i + j * n] =
          static_cast<T>(g.Next() * std::pow(10.0, spread * (i - j)));
      b[i + j * n] =
          static_cast<T>(g.Next() * std::pow(10.0, 0.5 * spread * (j - i)));
    }
  }
  if (job == 'B') {
    // Rows that permute to the bottom.
    for (I j = 0; j < 3; ++j) {
      a[4 + j * n] = b[4 + j * n] = 0;
    }
  }
  std::vector<T> lscale(n), rscale(n), work(6 * n);
  I ilo = 0, ihi = 0, info = 0;
  const char jobs[2] = {job, 0};
  RV_CALL(T, ggbal, jobs, &n, a.data(), &n, b.data(), &n, &ilo, &ihi,
          lscale.data(), rscale.data(), work.data(), &info);
  Values out;
  out.AddInt(info);
  out.AddInt(ilo);
  out.AddInt(ihi);
  out.AddArray(lscale.data(), n);
  out.AddArray(rscale.data(), n);
  out.AddArray(a.data(), a.size());
  out.AddArray(b.data(), b.size());
  return out;
}

// ---------------------------------------------------------------------------
// xGGSVD3 and xGGSVP3: the generalized singular value decomposition of an
// m x n and a p x n matrix.

template <typename T>
Values Ggsvd3Case(I m, I n, I p, uint64_t seed) {
  Lcg g(seed);
  std::vector<T> a = RandomMatrix<T>(g, m, n), b = RandomMatrix<T>(g, p, n);

  std::vector<T> alpha(n), beta(n), u(m * m), v(p * p), q(n * n);
  std::vector<I> iwork(n);
  I k = 0, l = 0, info = 0, lwork = -1;
  T query = 0;
  RV_CALL(T, ggsvd3, "U", "V", "Q", &m, &n, &p, &k, &l, a.data(), &m, b.data(),
          &p, alpha.data(), beta.data(), u.data(), &m, v.data(), &p, q.data(),
          &n, &query, &lwork, iwork.data(), &info);
  lwork = static_cast<I>(query);
  std::vector<T> work(lwork);
  RV_CALL(T, ggsvd3, "U", "V", "Q", &m, &n, &p, &k, &l, a.data(), &m, b.data(),
          &p, alpha.data(), beta.data(), u.data(), &m, v.data(), &p, q.data(),
          &n, work.data(), &lwork, iwork.data(), &info);
  Values out;
  out.AddInt(info);
  out.AddInt(k);
  out.AddInt(l);
  out.AddArray(alpha.data(), n);
  out.AddArray(beta.data(), n);
  out.AddArray(a.data(), a.size());
  out.AddArray(b.data(), b.size());
  out.AddColumns(u.data(), m, m, m);
  out.AddColumns(v.data(), p, p, p);
  out.AddColumns(q.data(), n, n, n);
  return out;
}

template <typename T>
Values Ggsvp3Case(I m, I p, I n, uint64_t seed) {
  Lcg g(seed);
  std::vector<T> a = RandomMatrix<T>(g, m, n), b = RandomMatrix<T>(g, p, n);
  std::vector<T> u(m * m), v(p * p), q(n * n), tau(n);
  std::vector<I> iwork(n);
  const T tola = kSingle<T> ? 1e-5f : 1e-12, tolb = tola;
  I k = 0, l = 0, info = 0, lwork = -1;
  T query = 0;
  RV_CALL(T, ggsvp3, "U", "V", "Q", &m, &p, &n, a.data(), &m, b.data(), &p,
          &tola, &tolb, &k, &l, u.data(), &m, v.data(), &p, q.data(), &n,
          iwork.data(), tau.data(), &query, &lwork, &info);
  lwork = static_cast<I>(query);
  std::vector<T> work(lwork);
  RV_CALL(T, ggsvp3, "U", "V", "Q", &m, &p, &n, a.data(), &m, b.data(), &p,
          &tola, &tolb, &k, &l, u.data(), &m, v.data(), &p, q.data(), &n,
          iwork.data(), tau.data(), work.data(), &lwork, &info);
  Values out;
  out.AddInt(info);
  out.AddInt(k);
  out.AddInt(l);
  out.AddArray(a.data(), a.size());
  out.AddArray(b.data(), b.size());
  out.AddColumns(u.data(), m, m, m);
  out.AddColumns(v.data(), p, p, p);
  out.AddColumns(q.data(), n, n, n);
  return out;
}

// ---------------------------------------------------------------------------
// Symmetric tridiagonal eigenvalue problems: xSTEMR (MRRR, with dqds for the
// eigenvalues) and xSTEVX (bisection and inverse iteration).

// The tridiagonal matrix of the given kind: 0 random, 1 Wilkinson's W+,
// 2 the second difference (2, -1), 3 graded, 4 random with tiny off-diagonals,
// 5 and 6 glued copies of W21+ and of the second difference.
template <typename T>
void Tridiagonal(int kind, I n, std::vector<T>& d, std::vector<T>& e,
                 uint64_t seed = 0) {
  Lcg g(100 + kind + 1000 * seed);
  d.assign(n, 0);
  e.assign(n, 0);
  for (I i = 0; i < n; ++i) {
    switch (kind) {
      case 0:
        d[i] = static_cast<T>(g.Next());
        e[i] = static_cast<T>(g.Next());
        break;
      case 1:
        d[i] = static_cast<T>(std::abs((n - 1) / 2.0 - i));
        e[i] = 1;
        break;
      case 2:
        d[i] = 2;
        e[i] = -1;
        break;
      case 3:
        d[i] = static_cast<T>(g.Next() * std::pow(10.0, -i / 4.0));
        e[i] = static_cast<T>(g.Next() * std::pow(10.0, -i / 4.0 - 0.5));
        break;
      case 4:
        d[i] = static_cast<T>(g.Next());
        e[i] = (i % 7 == 6) ? static_cast<T>(1e-14 * g.Next())
                            : static_cast<T>(g.Next());
        break;
      case 5:  // glued W21+
        d[i] = static_cast<T>(std::abs(10.0 - i % 21));
        e[i] = i % 21 == 20 ? static_cast<T>(1e-12) : T(1);
        break;
      case 6:  // glued second differences
        d[i] = 2;
        e[i] = i % 12 == 11 ? static_cast<T>(1e-11) : T(-1);
        break;
    }
  }
}

template <typename T>
Values StemrCase(int kind, I n, char jobz, char range, bool full = false,
                 uint64_t seed = 0) {
  std::vector<T> d, e;
  Tridiagonal<T>(kind, n, d, e, seed);
  const I il = full ? 1 : 3, iu = full ? n : n - 2;
  const T vl = -0.5f, vu = 0.7f;
  I m = 0, nzc = n, tryrac = 1, info = 0;
  std::vector<T> w(n), z(static_cast<size_t>(n) * n), work(18 * n);
  std::vector<I> isuppz(2 * n), iwork(10 * n);
  I lwork = 18 * n, liwork = 10 * n;
  const char jz[2] = {jobz, 0}, rg[2] = {range, 0};
  RV_CALL(T, stemr, jz, rg, &n, d.data(), e.data(), &vl, &vu, &il, &iu, &m,
          w.data(), z.data(), &n, &nzc, isuppz.data(), &tryrac, work.data(),
          &lwork, iwork.data(), &liwork, &info);
  Values out;
  out.AddInt(info);
  out.AddInt(m);
  out.AddArray(w.data(), m, kTr<T>, kTa<T>);
  if (jobz == 'V') out.AddColumns(z.data(), n, n, m, kTr<T>, kTa<T>);
  return out;
}

template <typename T>
Values StevxCase(int kind, I n, char range, bool full = false,
                 uint64_t seed = 0) {
  std::vector<T> d, e;
  Tridiagonal<T>(kind, n, d, e, seed);
  const I il = full ? 1 : 3, iu = full ? n : n - 2;
  const T vl = -0.5f, vu = 0.7f, abstol = 0;
  I m = 0, info = 0;
  std::vector<T> w(n), z(static_cast<size_t>(n) * n), work(5 * n);
  std::vector<I> iwork(5 * n), ifail(n);
  const char rg[2] = {range, 0};
  RV_CALL(T, stevx, "V", rg, &n, d.data(), e.data(), &vl, &vu, &il, &iu,
          &abstol, &m, w.data(), z.data(), &n, work.data(), iwork.data(),
          ifail.data(), &info);
  Values out;
  out.AddInt(info);
  out.AddInt(m);
  out.AddArray(w.data(), m, kTr<T>, kTa<T>);
  out.AddColumns(z.data(), n, n, m, kTr<T>, kTa<T>);
  return out;
}

template <typename T>
Values SyevxCase(I n, char range, bool full) {
  Lcg g(31);
  std::vector<T> a = RandomMatrix<T>(g, n, n), w(n),
                 z(static_cast<size_t>(n) * n);
  const I il = full ? 1 : 2, iu = full ? n : n - 1;
  const T vl = -0.5f, vu = 0.5f, abstol = 0;
  I m = 0, info = 0, lwork = -1;
  T query = 0;
  std::vector<I> iwork(5 * n), ifail(n);
  const char rg[2] = {range, 0};
  RV_CALL(T, syevx, "V", rg, "L", &n, a.data(), &n, &vl, &vu, &il, &iu, &abstol,
          &m, w.data(), z.data(), &n, &query, &lwork, iwork.data(),
          ifail.data(), &info);
  lwork = static_cast<I>(query);
  std::vector<T> work(lwork);
  RV_CALL(T, syevx, "V", rg, "L", &n, a.data(), &n, &vl, &vu, &il, &iu, &abstol,
          &m, w.data(), z.data(), &n, work.data(), &lwork, iwork.data(),
          ifail.data(), &info);
  Values out;
  out.AddInt(info);
  out.AddInt(m);
  out.AddArray(w.data(), m);
  out.AddColumns(z.data(), n, n, m);
  return out;
}

// ---------------------------------------------------------------------------
// xPOSVX: the error bounds of a solution with several right-hand sides.

template <typename T>
Values PosvxCase(char uplo) {
  const I n = 6, nrhs = 3;
  Lcg g(7);
  std::vector<T> gm = RandomMatrix<T>(g, n, n), a(n * n);
  for (I j = 0; j < n; ++j) {
    for (I i = 0; i < n; ++i) {
      double s = i == j ? 0.01 : 0;
      for (I k = 0; k < n; ++k) s += gm[k + i * n] * gm[k + j * n];
      a[i + j * n] = static_cast<T>(s);
    }
  }
  std::vector<T> b = RandomMatrix<T>(g, n, nrhs), x(n * nrhs), af(n * n);
  std::vector<T> s(n), ferr(nrhs), berr(nrhs), work(3 * n);
  std::vector<I> iwork(n);
  char equed = 'N';
  T rcond = 0;
  I info = 0;
  const char up[2] = {uplo, 0};
  RV_CALL(T, posvx, "N", up, &n, &nrhs, a.data(), &n, af.data(), &n, &equed,
          s.data(), b.data(), &n, x.data(), &n, &rcond, ferr.data(),
          berr.data(), work.data(), iwork.data(), &info);
  Values out;
  out.AddInt(info);
  out.AddArray(&rcond, 1, 1e-3, 0);
  out.AddArray(x.data(), x.size());
  // The bounds move with the rounding of the residuals: to a factor of 2.
  out.AddArray(ferr.data(), nrhs, 0.5, 1e-30);
  return out;
}

// ---------------------------------------------------------------------------
// The condition numbers of eigenvalues and invariant subspaces (xGEEVX with
// xTRSNA, xTRSEN) and of the generalized ones (xGGES with xTGSEN).

template <typename T>
Values GeevxCase(I n, uint64_t seed) {
  Lcg g(seed);
  std::vector<T> a = RandomMatrix<T>(g, n, n), wr(n), wi(n), vl(n * n),
                 vr(n * n), scale(n), rconde(n), rcondv(n);
  I ilo = 0, ihi = 0, info = 0, lwork = -1;
  T abnrm = 0, query = 0;
  std::vector<I> iwork(2 * n);
  RV_CALL(T, geevx, "B", "V", "V", "B", &n, a.data(), &n, wr.data(), wi.data(),
          vl.data(), &n, vr.data(), &n, &ilo, &ihi, scale.data(), &abnrm,
          rconde.data(), rcondv.data(), &query, &lwork, iwork.data(), &info);
  lwork = static_cast<I>(query);
  std::vector<T> work(lwork);
  RV_CALL(T, geevx, "B", "V", "V", "B", &n, a.data(), &n, wr.data(), wi.data(),
          vl.data(), &n, vr.data(), &n, &ilo, &ihi, scale.data(), &abnrm,
          rconde.data(), rcondv.data(), work.data(), &lwork, iwork.data(),
          &info);
  Values out;
  out.AddInt(info);
  out.AddArray(wr.data(), n);
  out.AddArray(wi.data(), n);
  out.AddArray(rconde.data(), n, 1e-6, 0);
  // RCONDV is an estimate (xLACN2), whose course changes with the rounding
  // of the platform: within a factor of 3 of the reference's.
  out.AddArray(rcondv.data(), n, 2.0, 0);
  return out;
}

// xTRSNA's SEP of an upper quasi-triangular matrix with the diagonal blocks
// of the given sizes (1 or 2).
template <typename T>
Values TrsnaCase(const std::vector<int>& blocks, uint64_t seed) {
  I n = 0;
  for (int b : blocks) n += b;
  Lcg g(seed);
  std::vector<T> t(n * n, T(0)), vl(1), vr(1), sep(n), work(n * (n + 6));
  for (I j = 0; j < n; ++j) {
    for (I i = 0; i < j; ++i) t[i + j * n] = static_cast<T>(g.Next());
  }
  I at = 0;
  for (int b : blocks) {
    if (b == 1) {
      t[at + at * n] = static_cast<T>(at + 1);
    } else {
      const T center = static_cast<T>(at + 1.5);
      t[at + at * n] = t[(at + 1) + (at + 1) * n] = center;
      t[at + (at + 1) * n] = T(1.5);
      t[(at + 1) + at * n] = T(-0.6);
    }
    at += b;
  }
  const I one = 1, ldwork = n;
  I m = 0, info = -1;
  std::vector<T> s(n);
  std::vector<I> iwork(2 * n + 2), select(n, 1);
  RV_CALL(T, trsna, "V", "A", select.data(), &n, t.data(), &n, vl.data(), &one,
          vr.data(), &one, s.data(), sep.data(), &n, &m, work.data(), &ldwork,
          iwork.data(), &info);
  Values out;
  out.AddInt(info);
  out.AddInt(m);
  out.AddArray(sep.data(), n, 1e-5, 0);
  return out;
}

template <typename T>
Values TrsenCase(I n, uint64_t seed) {
  Lcg g(seed);
  std::vector<T> a = RandomMatrix<T>(g, n, n), wr(n), wi(n), vs(n * n);
  I sdim = 0, info = 0, lwork = -1;
  T query = 0;
  std::vector<I> bwork(n);
  RV_CALL(T, gees, "V", "N", nullptr, &n, a.data(), &n, &sdim, wr.data(),
          wi.data(), vs.data(), &n, &query, &lwork, bwork.data(), &info);
  lwork = static_cast<I>(query);
  std::vector<T> work(lwork);
  RV_CALL(T, gees, "V", "N", nullptr, &n, a.data(), &n, &sdim, wr.data(),
          wi.data(), vs.data(), &n, work.data(), &lwork, bwork.data(), &info);
  std::vector<I> select(n, 0);
  bool take = true;
  for (I i = 0; i < n; ++i) {
    const bool pair = wi[i] != 0;
    select[i] = take;
    if (pair) select[++i] = take;
    take = !take;
  }
  I m = 0, liwork = -1, iquery = 0, info2 = 0;
  T s = 0, sep = 0;
  lwork = -1;
  RV_CALL(T, trsen, "B", "V", select.data(), &n, a.data(), &n, vs.data(), &n,
          wr.data(), wi.data(), &m, &s, &sep, &query, &lwork, &iquery, &liwork,
          &info2);
  lwork = static_cast<I>(query);
  liwork = iquery;
  work.assign(lwork, 0);
  std::vector<I> iwork(liwork);
  RV_CALL(T, trsen, "B", "V", select.data(), &n, a.data(), &n, vs.data(), &n,
          wr.data(), wi.data(), &m, &s, &sep, work.data(), &lwork, iwork.data(),
          &liwork, &info2);
  Values out;
  out.AddInt(info);
  out.AddInt(info2);
  out.AddInt(m);
  out.AddArray(&s, 1, 1e-6, 0);
  out.AddArray(&sep, 1, 2.0, 0);  // an estimate, as RCONDV of xGEEVX
  out.AddArray(wr.data(), n);
  out.AddArray(wi.data(), n);
  return out;
}

template <typename T>
Values TgsenCase(I n, I ijob, uint64_t seed) {
  Lcg g(seed);
  std::vector<T> a = RandomMatrix<T>(g, n, n), b = RandomMatrix<T>(g, n, n);
  std::vector<T> ar(n), ai(n), be(n), q(n * n), z(n * n);
  I sdim = 0, info = 0, lwork = -1;
  T query = 0;
  std::vector<I> bwork(n);
  RV_CALL(T, gges, "V", "V", "N", nullptr, &n, a.data(), &n, b.data(), &n,
          &sdim, ar.data(), ai.data(), be.data(), q.data(), &n, z.data(), &n,
          &query, &lwork, bwork.data(), &info);
  lwork = static_cast<I>(query);
  std::vector<T> work(lwork);
  RV_CALL(T, gges, "V", "V", "N", nullptr, &n, a.data(), &n, b.data(), &n,
          &sdim, ar.data(), ai.data(), be.data(), q.data(), &n, z.data(), &n,
          work.data(), &lwork, bwork.data(), &info);
  std::vector<I> select(n, 0);
  bool take = true;
  for (I i = 0; i < n; ++i) {
    const bool pair = ai[i] != 0;
    select[i] = take;
    if (pair) select[++i] = take;
    take = !take;
  }
  const I yes = 1;
  I m = 0, info2 = 0, liwork = -1, iquery = 0;
  T pl = 0, pr = 0, dif[2] = {0, 0};
  lwork = -1;
  RV_CALL(T, tgsen, &ijob, &yes, &yes, select.data(), &n, a.data(), &n,
          b.data(), &n, ar.data(), ai.data(), be.data(), q.data(), &n, z.data(),
          &n, &m, &pl, &pr, dif, &query, &lwork, &iquery, &liwork, &info2);
  lwork = static_cast<I>(query);
  liwork = iquery;
  work.assign(lwork, 0);
  std::vector<I> iwork(liwork);
  RV_CALL(T, tgsen, &ijob, &yes, &yes, select.data(), &n, a.data(), &n,
          b.data(), &n, ar.data(), ai.data(), be.data(), q.data(), &n, z.data(),
          &n, &m, &pl, &pr, dif, work.data(), &lwork, iwork.data(), &liwork,
          &info2);
  // DIF is an estimate for IJOB = 3 and 5, as RCONDV of xGEEVX.
  const double r = ijob == 5 ? 2.0 : 1e-6;
  Values out;
  out.AddInt(info);
  out.AddInt(info2);
  out.AddInt(m);
  out.AddArray(&pl, 1, 1e-6, 0);
  out.AddArray(&pr, 1, 1e-6, 0);
  out.AddArray(dif, 2, r, 0);
  out.AddArray(ar.data(), n);
  out.AddArray(ai.data(), n);
  out.AddArray(be.data(), n);
  return out;
}

// ---------------------------------------------------------------------------
// xGEES and xGGES: the workspace. The routines take a callback, so the table
// of argument_validation_test.cc leaves them out. A case records the optimal
// workspace of a query (with and without sorting), the smallest LWORK that
// the routine accepts and the INFO for one less.

// Calls the single or double precision complex routine of R.
#define RV_CALLC(R, NAME, ...)                \
  do {                                        \
    if constexpr (std::is_same_v<R, float>) { \
      Invoke(c##NAME##_, __VA_ARGS__);        \
    } else {                                  \
      Invoke(z##NAME##_, __VA_ARGS__);        \
    }                                         \
  } while (0)

// Runs call(lwork, work, info) for the query and the sizes up to the
// optimal one, and records what the routine does.
template <typename R, typename Call>
Values WorkspaceValues(Call call) {
#ifndef HWYBLAS_RECORD_REFERENCE
  // The sizes below the minimum are rejected, which xerbla_ would report.
  struct Quiet {
    Quiet() : previous(hwyblas_set_error_handler(+[](const char*, I) {})) {}
    ~Quiet() { hwyblas_set_error_handler(previous); }
    hwyblas_error_handler previous;
  } quiet;
#endif
  I info = 0, lwork = -1;
  R query[2] = {0, 0};
  call('N', lwork, query, &info);
  Values out;
  out.AddInt(info);
  out.AddInt(static_cast<I>(query[0]));
  R query_sorted[2] = {0, 0};
  call('S', lwork, query_sorted, &info);
  out.AddInt(static_cast<I>(query_sorted[0]));
  const I optimal = static_cast<I>(query[0]);
  std::vector<R> work(2 * static_cast<size_t>(optimal) + 16);
  I smallest = 0, below = 0;
  for (I lw = 0; lw <= optimal; ++lw) {
    call('N', lw, work.data(), &info);
    if (info >= 0) {
      smallest = lw;
      break;
    }
    below = info;
  }
  out.AddInt(smallest);
  out.AddInt(below);
  return out;
}

template <typename R, bool Cplx>
Values GeesWorkspaceCase(I n, char jobvs) {
  const I ld = std::max<I>(n, 1);
  const size_t kc = Cplx ? 2 : 1, nn = static_cast<size_t>(ld) * ld * kc;
  Lcg g(static_cast<uint64_t>(n) * 7 + 3);
  std::vector<R> a0(nn), vs(nn), w(2 * static_cast<size_t>(ld)), wi(ld),
      rwork(ld);
  for (R& x : a0) x = static_cast<R>(g.Next());
  std::vector<I> bwork(ld);
  const char jv[2] = {jobvs, 0};
  auto call = [&](char sort, I lwork, R* work, I* info) {
    std::vector<R> a = a0;
    I sdim = 0;
    const char so[2] = {sort, 0};
    if constexpr (Cplx) {
      RV_CALLC(R, gees, jv, so, nullptr, &n, a.data(), &ld, &sdim, w.data(),
               vs.data(), &ld, work, &lwork, rwork.data(), bwork.data(), info);
    } else {
      RV_CALL(R, gees, jv, so, nullptr, &n, a.data(), &ld, &sdim, w.data(),
              wi.data(), vs.data(), &ld, work, &lwork, bwork.data(), info);
    }
  };
  return WorkspaceValues<R>(call);
}

template <typename R, bool Cplx>
Values GgesWorkspaceCase(I n, char jobvsl, char jobvsr) {
  const I ld = std::max<I>(n, 1);
  const size_t kc = Cplx ? 2 : 1, nn = static_cast<size_t>(ld) * ld * kc;
  Lcg g(static_cast<uint64_t>(n) * 11 + 5);
  std::vector<R> a0(nn), b0(nn), vsl(nn), vsr(nn);
  std::vector<R> alpha(2 * static_cast<size_t>(ld)), alphai(ld),
      beta(2 * static_cast<size_t>(ld)), rwork(8 * static_cast<size_t>(ld));
  for (R& x : a0) x = static_cast<R>(g.Next());
  for (R& x : b0) x = static_cast<R>(g.Next());
  std::vector<I> bwork(ld);
  const char jl[2] = {jobvsl, 0}, jr[2] = {jobvsr, 0};
  auto call = [&](char sort, I lwork, R* work, I* info) {
    std::vector<R> a = a0, b = b0;
    I sdim = 0;
    const char so[2] = {sort, 0};
    if constexpr (Cplx) {
      RV_CALLC(R, gges, jl, jr, so, nullptr, &n, a.data(), &ld, b.data(), &ld,
               &sdim, alpha.data(), beta.data(), vsl.data(), &ld, vsr.data(),
               &ld, work, &lwork, rwork.data(), bwork.data(), info);
    } else {
      RV_CALL(R, gges, jl, jr, so, nullptr, &n, a.data(), &ld, b.data(), &ld,
              &sdim, alpha.data(), alphai.data(), beta.data(), vsl.data(), &ld,
              vsr.data(), &ld, work, &lwork, bwork.data(), info);
    }
  };
  return WorkspaceValues<R>(call);
}

// ---------------------------------------------------------------------------

struct Case {
  std::string name;
  std::function<Values()> run;
};

#define RV_CASE(NAME, EXPR)                \
  Case {                                   \
    NAME, +[]() -> Values { return EXPR; } \
  }

std::vector<Case> Cases() {
  std::vector<Case> c;
  c.push_back(RV_CASE("ggbal_d_S", GgbalCase<double>('S')));
  c.push_back(RV_CASE("ggbal_d_B", GgbalCase<double>('B')));
  c.push_back(RV_CASE("ggbal_s_S", GgbalCase<float>('S')));
  c.push_back(RV_CASE("ggbal_d_S_8_4_2", GgbalCase<double>('S', 8, 4, 2)));
  c.push_back(RV_CASE("ggbal_d_S_7_8_2", GgbalCase<double>('S', 7, 8, 2)));
  c.push_back(RV_CASE("ggsvd3_d_3_5_3", Ggsvd3Case<double>(3, 5, 3, 1)));
  c.push_back(RV_CASE("ggsvd3_d_5_4_4", Ggsvd3Case<double>(5, 4, 4, 2)));
  c.push_back(RV_CASE("ggsvd3_d_4_6_5", Ggsvd3Case<double>(4, 6, 5, 3)));
  c.push_back(RV_CASE("ggsvd3_s_3_5_3", Ggsvd3Case<float>(3, 5, 3, 4)));
  c.push_back(RV_CASE("ggsvp3_d_4_3_5", Ggsvp3Case<double>(4, 3, 5, 5)));
  c.push_back(RV_CASE("ggsvp3_d_6_4_5", Ggsvp3Case<double>(6, 4, 5, 6)));
  c.push_back(RV_CASE("ggsvp3_s_4_3_5", Ggsvp3Case<float>(4, 3, 5, 7)));
  c.push_back(RV_CASE("stemr_d_0_40", StemrCase<double>(0, 40, 'V', 'A')));
  c.push_back(RV_CASE("stemr_d_1_21", StemrCase<double>(1, 21, 'V', 'A')));
  c.push_back(RV_CASE("stemr_d_2_30", StemrCase<double>(2, 30, 'V', 'A')));
  c.push_back(RV_CASE("stemr_d_3_30", StemrCase<double>(3, 30, 'V', 'A')));
  c.push_back(RV_CASE("stemr_d_4_40", StemrCase<double>(4, 40, 'V', 'A')));
  c.push_back(RV_CASE("stemr_d_5_42", StemrCase<double>(5, 42, 'V', 'A')));
  c.push_back(RV_CASE("stemr_d_6_36", StemrCase<double>(6, 36, 'V', 'A')));
  c.push_back(RV_CASE("stemr_d_0_40_I", StemrCase<double>(0, 40, 'V', 'I')));
  c.push_back(RV_CASE("stemr_d_0_40_V", StemrCase<double>(0, 40, 'V', 'V')));
  c.push_back(RV_CASE("stemr_d_0_40_N", StemrCase<double>(0, 40, 'N', 'A')));
  c.push_back(RV_CASE("stemr_s_0_40", StemrCase<float>(0, 40, 'V', 'A')));
  c.push_back(RV_CASE("stemr_s_0_40_N", StemrCase<float>(0, 40, 'N', 'A')));
  c.push_back(RV_CASE("stemr_s_1_21", StemrCase<float>(1, 21, 'V', 'A')));
  c.push_back(RV_CASE("stemr_s_3_30", StemrCase<float>(3, 30, 'V', 'A')));
  c.push_back(RV_CASE("stevx_d_0_30_A", StevxCase<double>(0, 30, 'A')));
  c.push_back(RV_CASE("stevx_d_0_30_I", StevxCase<double>(0, 30, 'I')));
  c.push_back(RV_CASE("stevx_d_0_30_V", StevxCase<double>(0, 30, 'V')));
  c.push_back(
      RV_CASE("stevx_d_0_20_full", StevxCase<double>(0, 20, 'I', true)));
  c.push_back(RV_CASE("stevx_d_1_21_A", StevxCase<double>(1, 21, 'A')));
  c.push_back(RV_CASE("stevx_d_3_30_A", StevxCase<double>(3, 30, 'A')));
  c.push_back(RV_CASE("stevx_d_4_40_A", StevxCase<double>(4, 40, 'A')));
  c.push_back(RV_CASE("stevx_d_5_42_A", StevxCase<double>(5, 42, 'A')));
  c.push_back(RV_CASE("stevx_s_0_30_A", StevxCase<float>(0, 30, 'A')));
  c.push_back(RV_CASE("stevx_s_0_30_I", StevxCase<float>(0, 30, 'I')));
  c.push_back(RV_CASE("stevx_s_0_30_V", StevxCase<float>(0, 30, 'V')));
  c.push_back(RV_CASE("stevx_s_0_20_full", StevxCase<float>(0, 20, 'I', true)));
  c.push_back(RV_CASE("stevx_s_1_21_A", StevxCase<float>(1, 21, 'A')));
  c.push_back(RV_CASE("syevx_d_12_I_full", SyevxCase<double>(12, 'I', true)));
  c.push_back(RV_CASE("posvx_d_U", PosvxCase<double>('U')));
  c.push_back(RV_CASE("posvx_d_L", PosvxCase<double>('L')));
  c.push_back(RV_CASE("posvx_s_U", PosvxCase<float>('U')));
  c.push_back(RV_CASE("trsna_d_2_1_2", TrsnaCase<double>({2, 1, 2}, 1)));
  c.push_back(RV_CASE("trsna_d_1_2_1_1", TrsnaCase<double>({1, 2, 1, 1}, 2)));
  c.push_back(RV_CASE("trsna_d_1_1_2_1", TrsnaCase<double>({1, 1, 2, 1}, 3)));
  c.push_back(RV_CASE("trsna_d_2_2_1", TrsnaCase<double>({2, 2, 1}, 4)));
  c.push_back(RV_CASE("trsna_d_1_2_2_1", TrsnaCase<double>({1, 2, 2, 1}, 5)));
  c.push_back(
      RV_CASE("trsna_d_1_1_1_2_1", TrsnaCase<double>({1, 1, 1, 2, 1}, 6)));
  c.push_back(RV_CASE("trsna_s_1_2_1_1", TrsnaCase<float>({1, 2, 1, 1}, 7)));
  c.push_back(RV_CASE("geevx_d_10", GeevxCase<double>(10, 1)));
  c.push_back(RV_CASE("geevx_d_12", GeevxCase<double>(12, 2)));
  c.push_back(RV_CASE("trsen_d_10", TrsenCase<double>(10, 5)));
  c.push_back(RV_CASE("trsen_d_12", TrsenCase<double>(12, 6)));
  c.push_back(RV_CASE("tgsen_d_8_1", TgsenCase<double>(8, 1, 9)));
  c.push_back(RV_CASE("tgsen_d_8_4", TgsenCase<double>(8, 4, 10)));
  c.push_back(RV_CASE("tgsen_d_8_5", TgsenCase<double>(8, 5, 11)));
  c.push_back(RV_CASE("tgsen_d_10_2", TgsenCase<double>(10, 2, 12)));
  // The workspace of xGEES and xGGES (complex: one array of 2 reals each).
  for (I n : {0, 1, 2, 5, 12, 40}) {
    for (char j : {'N', 'V'}) {
      const std::string t = "_" + std::to_string(n) + "_" + j;
      c.push_back({"gees_ws_d" + t,
                   [=] { return GeesWorkspaceCase<double, false>(n, j); }});
      c.push_back({"gees_ws_z" + t,
                   [=] { return GeesWorkspaceCase<double, true>(n, j); }});
      if (n == 2 || n == 12) {
        c.push_back({"gees_ws_s" + t,
                     [=] { return GeesWorkspaceCase<float, false>(n, j); }});
        c.push_back({"gees_ws_c" + t,
                     [=] { return GeesWorkspaceCase<float, true>(n, j); }});
      }
      const char k = j == 'V' ? 'N' : 'V';
      c.push_back({"gges_ws_d" + t,
                   [=] { return GgesWorkspaceCase<double, false>(n, j, j); }});
      c.push_back({"gges_ws_z" + t,
                   [=] { return GgesWorkspaceCase<double, true>(n, j, j); }});
      c.push_back({"gges_ws_dm" + t,
                   [=] { return GgesWorkspaceCase<double, false>(n, j, k); }});
      if (n == 2 || n == 12) {
        c.push_back({"gges_ws_s" + t,
                     [=] { return GgesWorkspaceCase<float, false>(n, j, j); }});
        c.push_back({"gges_ws_c" + t,
                     [=] { return GgesWorkspaceCase<float, true>(n, j, j); }});
      }
    }
  }
  return c;
}

}  // namespace
}  // namespace hwyblas_test

#ifdef HWYBLAS_RECORD_REFERENCE

int main(int argc, char** argv) {
  // The reference prints its error messages to stdout, so the table goes to
  // the file named by the argument.
  std::FILE* f = argc > 1 ? std::fopen(argv[1], "w") : stdout;
  for (const auto& c : hwyblas_test::Cases()) {
    const auto v = c.run();
    std::fprintf(f, "{\"%s\", {", c.name.c_str());
    for (size_t i = 0; i < v.v.size(); ++i) {
      std::fprintf(f, "%s%.17g", i ? ", " : "", v.v[i]);
    }
    std::fprintf(f, "}},\n");
  }
  if (f != stdout) std::fclose(f);
  return 0;
}

#else

namespace hwyblas_test {
namespace {

struct Expected {
  const char* name;
  std::vector<double> v;
};

const std::vector<Expected>& Table() {
  static const std::vector<Expected> table = {
#include "lapack/reference_values.inc"
  };
  return table;
}

TEST(ReferenceValues, Cases) {
  for (const Case& c : Cases()) {
    SCOPED_TRACE(c.name);
    const Expected* expected = nullptr;
    for (const Expected& e : Table()) {
      if (std::string(e.name) == c.name) expected = &e;
    }
    ASSERT_NE(expected, nullptr) << "no recorded values";
    const Values got = c.run();
    ASSERT_EQ(got.v.size(), expected->v.size());
    int bad = 0;
    for (size_t i = 0; i < got.v.size() && bad < 5; ++i) {
      const double x = got.v[i], e = expected->v[i];
      if (std::abs(x - e) <= got.rel[i] * std::abs(e) + got.abs[i]) continue;
      ++bad;
      ADD_FAILURE() << "value " << i << " is " << x << ", the reference's is "
                    << e;
    }
  }
}

// ---------------------------------------------------------------------------
// Properties of routines whose results the recorded values cannot judge.

// The largest absolute value of x.
template <typename T>
double MaxAbs(const std::vector<T>& x) {
  double m = 0;
  for (T v : x) m = std::max(m, std::abs(static_cast<double>(v)));
  return m;
}

template <typename T>
class ReferencePropertiesTest : public ::testing::Test {};
using RealTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(ReferencePropertiesTest, RealTypes);

// xGESVX of an empty matrix reports a reciprocal pivot growth of 1.
TYPED_TEST(ReferencePropertiesTest, GesvxEmpty) {
  using T = TypeParam;
  const I n = 0, nrhs = 1, ld = 1;
  for (const char* fact : {"N", "E"}) {
    for (const char* trans : {"N", "T"}) {
      T a = 0, af = 0, r = 0, c = 0, b = 0, x = 0, rcond = 7, ferr = 0,
        berr = 0;
      std::vector<T> work(4, T(-1));
      I ipiv = 0, iwork = 0, info = -1;
      char equed = 'N';
      RV_CALL(T, gesvx, fact, trans, &n, &nrhs, &a, &ld, &af, &ld, &ipiv,
              &equed, &r, &c, &b, &ld, &x, &ld, &rcond, &ferr, &berr,
              work.data(), &iwork, &info);
      EXPECT_EQ(info, 0) << fact << trans;
      EXPECT_EQ(work[0], T(1)) << fact << trans;
    }
  }
}

// xLALN2 of a complex 2 x 2 system with a matrix below SMIN perturbs it to
// SMIN * I: X = B / SMIN.
TYPED_TEST(ReferencePropertiesTest, Laln2SmallMatrix) {
  using T = TypeParam;
  const I ltrans = 0, na = 2, nw = 2, ld = 2;
  const T smin = 1e-3f, ca = 1, d1 = 1, d2 = 1, wr = 0, wi = 1e-9f;
  const T a[4] = {1e-6f, 0, 2e-6f, -1e-6f};
  const T b[4] = {0.5f, 0.25f, -0.125f, 0.0625f};
  T x[4] = {0, 0, 0, 0}, scale = 0, xnorm = 0;
  I info = -1;
  RV_CALL(T, laln2, &ltrans, &na, &nw, &smin, &ca, a, &ld, &d1, &d2, b, &ld,
          &wr, &wi, x, &ld, &scale, &xnorm, &info);
  EXPECT_EQ(info, 1);
  EXPECT_EQ(scale, T(1));
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(x[i], b[i] / smin, 1e-5 * std::abs(b[i] / smin)) << i;
  }
  EXPECT_NEAR(xnorm, 0.625f / smin, 1e-5 * 0.625f / smin);
}

// xLAQTR solves op(T) x = scale c and op(T + i B) (p + i q) = scale (c + i d)
// with a quasi-triangular T.
TYPED_TEST(ReferencePropertiesTest, LaqtrResidual) {
  using T = TypeParam;
  const double eps = std::numeric_limits<T>::epsilon();
  for (bool lreal : {true, false}) {
    for (bool ltran : {false, true}) {
      // (The layout of B in the transposed complex system is not the
      // documented one for op = T, so only the other three are checked.)
      if (!lreal && ltran) continue;
      // T has 2 x 2 blocks at 2:3 and (real case) 5:6; a complex system needs
      // a 1 x 1 first block.
      const I n = lreal ? 6 : 5;
      Lcg g(lreal * 2 + ltran + 40);
      std::vector<T> t(n * n, T(0));
      for (I j = 0; j < n; ++j) {
        for (I i = 0; i <= j; ++i) {
          t[i + j * n] = static_cast<T>(g.Next());
        }
        t[j + j * n] += T(2);
      }
      auto block = [&](I i) {  // the 2 x 2 block at i, i + 1 (0-based)
        t[i + i * n] = T(1.5);
        t[(i + 1) + (i + 1) * n] = T(1.5);
        t[i + (i + 1) * n] = T(1);
        t[(i + 1) + i * n] = T(-0.8);
      };
      block(1);
      if (lreal) block(4);
      std::vector<T> bv(n), x(2 * n), c;
      for (T& v : bv) v = static_cast<T>(g.Next());
      for (T& v : x) v = static_cast<T>(g.Next());
      c = x;
      const T w = T(0.7);
      T scale = 0;
      std::vector<T> work(n + 1);
      I info = -1;
      const I il = ltran, ir = lreal;
      RV_CALL(T, laqtr, &il, &ir, &n, t.data(), &n, bv.data(), &w, &scale,
              x.data(), work.data(), &info);
      // B: the first row b(1:n), w on the diagonal from the second row.
      std::vector<double> bm(n * n, 0.0);
      if (!lreal) {
        for (I j = 0; j < n; ++j) bm[j * n] = bv[j];
        for (I j = 1; j < n; ++j) bm[j + j * n] = w;
      }
      auto op = [&](const T* tt, const double* bb, I i, I j) -> double {
        return ltran ? (tt ? double(tt[j + i * n]) : bb[j + i * n])
                     : (tt ? double(tt[i + j * n]) : bb[i + j * n]);
      };
      double worst = 0, scale_norm = 0;
      for (I i = 0; i < n; ++i) {
        double re = -scale * c[i], im = lreal ? 0 : -scale * c[n + i];
        for (I j = 0; j < n; ++j) {
          re += op(t.data(), nullptr, i, j) * x[j];
          if (!lreal) {
            re -= op(nullptr, bm.data(), i, j) * x[n + j];
            im += op(nullptr, bm.data(), i, j) * x[j] +
                  op(t.data(), nullptr, i, j) * x[n + j];
          }
        }
        worst = std::max({worst, std::abs(re), std::abs(im)});
      }
      scale_norm = std::max(1.0, MaxAbs(x)) * (MaxAbs(t) + MaxAbs(bv) + 1);
      EXPECT_LE(worst, 100 * n * eps * scale_norm)
          << "lreal=" << lreal << " ltran=" << ltran << " info=" << info;
    }
  }
}

// The blocked xSYTRF (xLASYF) chooses the pivots of the unblocked one, and
// xSYTRI inverts with them.
TYPED_TEST(ReferencePropertiesTest, SytrfBlockedAndSytri) {
  using T = TypeParam;
  const I n = 20;
  const double eps = std::numeric_limits<T>::epsilon();
  for (const char* uplo : {"U", "L"}) {
    for (int variant = 0; variant < 24; ++variant) {
      // Small diagonals, so that 2 x 2 pivots occur.
      Lcg g(60 + uplo[0] + 100 * variant);
      const double diag = (variant % 3 == 0   ? 0.03
                           : variant % 3 == 1 ? 0.15
                                              : 0.4);
      std::vector<T> a(n * n);
      for (I j = 0; j < n; ++j) {
        for (I i = 0; i < j; ++i) {
          a[i + j * n] = a[j + i * n] = static_cast<T>(g.Next());
        }
        a[j + j * n] = static_cast<T>(diag * g.Next());
      }
      I lwork = 64 * n, info = -1;
      std::vector<T> work(lwork);
      std::vector<T> f1 = a, f2 = a;
      std::vector<I> ipiv1(n), ipiv2(n);
      RV_CALL(T, sytrf, uplo, &n, f1.data(), &n, ipiv1.data(), work.data(),
              &lwork, &info);
      ASSERT_EQ(info, 0);
      for (I nb : {2, 3, 4}) {
        ScopedBlockSize blocks(nb, 0);
        f2 = a;
        RV_CALL(T, sytrf, uplo, &n, f2.data(), &n, ipiv2.data(), work.data(),
                &lwork, &info);
        ASSERT_EQ(info, 0);
        EXPECT_EQ(ipiv1, ipiv2)
            << uplo << " nb=" << nb << " variant " << variant;
        double worst = 0;
        for (size_t i = 0; i < f1.size(); ++i) {
          worst = std::max(worst, std::abs(double(f1[i]) - double(f2[i])));
        }
        EXPECT_LE(worst, 1e3 * eps * MaxAbs(f1)) << uplo << " nb=" << nb;
      }
      // The inverse.
      std::vector<T> inv = f1;
      RV_CALL(T, sytri, uplo, &n, inv.data(), &n, ipiv1.data(), work.data(),
              &info);
      ASSERT_EQ(info, 0);
      const bool upper = uplo[0] == 'U';
      for (I j = 0; j < n; ++j) {
        for (I i = 0; i < n; ++i) {
          if (upper ? i > j : i < j) inv[i + j * n] = inv[j + i * n];
        }
      }
      double worst = 0, norm = 0;
      for (I j = 0; j < n; ++j) {
        for (I i = 0; i < n; ++i) {
          double s = i == j ? -1.0 : 0.0;
          for (I k = 0; k < n; ++k) s += double(a[i + k * n]) * inv[k + j * n];
          worst = std::max(worst, std::abs(s));
        }
      }
      norm = MaxAbs(a) * MaxAbs(inv) * n;
      EXPECT_LE(worst, 100 * eps * norm) << uplo << " variant " << variant;
    }
  }
}

// The blocked xORMRQ applies the same Q as the unblocked one.
TYPED_TEST(ReferencePropertiesTest, OrmrqBlocked) {
  using T = TypeParam;
  const double eps = std::numeric_limits<T>::epsilon();
  const I k = 5, m = 7, n = 12;
  for (const char* side : {"L", "R"}) {
    for (const char* trans : {"N", "T"}) {
      const I nq = side[0] == 'L' ? m : n;
      Lcg g(70 + side[0] + trans[0]);
      std::vector<T> a = RandomMatrix<T>(g, k, nq), tau(k), work(64 * nq);
      // NaNs after the reflectors: a block applied to too many columns reads
      // them.
      a.resize(a.size() + static_cast<size_t>(k) * 20,
               std::numeric_limits<T>::quiet_NaN());
      I lwork = 64 * nq, info = -1;
      RV_CALL(T, gerqf, &k, &nq, a.data(), &k, tau.data(), work.data(), &lwork,
              &info);
      ASSERT_EQ(info, 0);
      const std::vector<T> c = RandomMatrix<T>(g, m, n);
      // A guard after C: a reflector block applied to too many columns
      // (the order of the block is taken from N) writes there.
      const T guard = T(7777);
      std::vector<T> c1 = c, c2 = c;
      c1.resize(c.size() + 8 * m, guard);
      c2.resize(c.size() + 8 * m, guard);
      lwork = 64 * std::max(m, n);
      work.assign(lwork, 0);
      RV_CALL(T, ormrq, side, trans, &m, &n, &k, a.data(), &k, tau.data(),
              c1.data(), &m, work.data(), &lwork, &info);
      ASSERT_EQ(info, 0);
      {
        ScopedBlockSize blocks(2, 0);
        // The blocked code needs the workspace of its query.
        I query_lwork = -1;
        T query = 0;
        RV_CALL(T, ormrq, side, trans, &m, &n, &k, a.data(), &k, tau.data(),
                c2.data(), &m, &query, &query_lwork, &info);
        work.assign(static_cast<size_t>(query), 0);
        lwork = static_cast<I>(work.size());
        RV_CALL(T, ormrq, side, trans, &m, &n, &k, a.data(), &k, tau.data(),
                c2.data(), &m, work.data(), &lwork, &info);
        ASSERT_EQ(info, 0);
      }
      double worst = 0;
      for (size_t i = 0; i < c.size(); ++i) {
        worst = std::max(worst, std::abs(double(c1[i]) - double(c2[i])));
      }
      for (size_t i = c.size(); i < c1.size(); ++i) {
        EXPECT_EQ(c1[i], guard) << side << trans;
        EXPECT_EQ(c2[i], guard) << side << trans;
      }
      c1.resize(c.size());
      EXPECT_LE(worst, 100 * eps * MaxAbs(c1)) << side << trans;
    }
  }
}

// Forces the blocks of xTGSYL to 2 x 2.
class ScopedTgsylBlocks {
 public:
  ScopedTgsylBlocks() { previous_ = hwyblas_set_ilaenv(&Ilaenv); }
  ~ScopedTgsylBlocks() { hwyblas_set_ilaenv(previous_); }
  ScopedTgsylBlocks(const ScopedTgsylBlocks&) = delete;
  ScopedTgsylBlocks& operator=(const ScopedTgsylBlocks&) = delete;

 private:
  static I Ilaenv(const I* ispec, const char* name, const char* opts,
                  const I* n1, const I* n2, const I* n3, const I* n4,
                  size_t name_len, size_t opts_len) {
    if (*ispec == 2 || *ispec == 5) return 2;
    return ilaenv_(ispec, name, opts, n1, n2, n3, n4, name_len, opts_len);
  }
  hwyblas_ilaenv_function previous_ = nullptr;
};

// xTGSYL scales a solution that would overflow, in the blocks other than the
// first as well: A R - L B = scale C and D R - L E = scale F.
TEST(ReferenceProperties, TgsylScaling) {
  const I n = 4;
  Lcg g(80);
  std::vector<double> a(n * n, 0.0), b(n * n, 0.0), d(n * n, 0.0),
      e(n * n, 0.0);
  for (I j = 0; j < n; ++j) {
    for (I i = 0; i < j; ++i) {
      a[i + j * n] = 0.1 * g.Next();
      b[i + j * n] = 0.1 * g.Next();
      d[i + j * n] = 0.05 * g.Next();
      e[i + j * n] = 0.05 * g.Next();
    }
    a[j + j * n] = j + 1.0;
    // Nearly singular where A and B coincide: in the second block only, so
    // that the scaling happens in a block that has rows above it.
    b[j + j * n] = j < 2 ? 1.7 * (j + 1.0) : (j + 1.0) * (1 + 1e-9);
    d[j + j * n] = e[j + j * n] = 1.0;
  }
  std::vector<double> c(n * n), f(n * n);
  for (double& v : c) v = 1e290 * g.Next();
  for (double& v : f) v = 1e290 * g.Next();
  const std::vector<double> c0 = c, f0 = f;
  double scale = 0, dif = 0;
  const I ijob = 0;
  I lwork = 4 * n * n + 16, info = -1;
  std::vector<double> work(lwork);
  std::vector<I> iwork(2 * n + 8);
  {
    ScopedTgsylBlocks blocks;
    dtgsyl_("N", &ijob, &n, &n, a.data(), &n, b.data(), &n, c.data(), &n,
            d.data(), &n, e.data(), &n, f.data(), &n, &scale, &dif, work.data(),
            &lwork, iwork.data(), &info);
  }
  ASSERT_GE(info, 0);
  EXPECT_LT(scale, 1.0) << "no scaling needed";
  // R = c and L = f now.
  double worst = 0;
  for (I j = 0; j < n; ++j) {
    for (I i = 0; i < n; ++i) {
      double r1 = -scale * c0[i + j * n], r2 = -scale * f0[i + j * n];
      for (I k = 0; k < n; ++k) {
        r1 += a[i + k * n] * c[k + j * n] - f[i + k * n] * b[k + j * n];
        r2 += d[i + k * n] * c[k + j * n] - f[i + k * n] * e[k + j * n];
      }
      worst = std::max({worst, std::abs(r1), std::abs(r2)});
    }
  }
  // The solution is large where A and B nearly coincide: compare with the
  // size of the terms.
  double terms = 0;
  for (double v : c) terms = std::max(terms, std::abs(v));
  EXPECT_LE(worst, 1e-6 * (terms * 4 + scale * 1e290)) << "scale " << scale;
}

}  // namespace
}  // namespace hwyblas_test

#endif
