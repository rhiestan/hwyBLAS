// The overflow protection of xLATRS, xLATBS and xTGEVC (further below).
//
// xLATRS and xLATBS: random triangular systems with diagonals and right-hand
// sides from the whole exponent range. The solution must be finite and satisfy
// op(A) * x = scale * b row by row.
//
// Off-diagonal elements within 30 binary orders of overflow, or spread over
// the whole range, are not drawn: with them the reference routines themselves
// return NaN (xLATBS) or inaccurate rows in about 1% of the cases, and so
// does hwyBLAS.
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "hwyblas/lapack.h"
#include "test_util.h"

namespace hwyblas_test {
namespace {

template <typename T>
class LatrsScalingTest : public ::testing::Test {};

using ScalarTypes =
    ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(LatrsScalingTest, ScalarTypes);

// A number m * 2**e, for sums and products that cannot overflow.
struct Wide {
  std::complex<double> m = 0;
  int e = std::numeric_limits<int>::min() / 4;
};

Wide MakeWide(std::complex<double> v) {
  const double big = std::max(std::abs(v.real()), std::abs(v.imag()));
  if (big == 0) return Wide();
  int e = 0;
  std::frexp(big, &e);
  return {{std::ldexp(v.real(), -e), std::ldexp(v.imag(), -e)}, e};
}
Wide Times(const Wide& a, const Wide& b) { return {a.m * b.m, a.e + b.e}; }
// m * 2**(e - e0), 0 if the term is zero.
std::complex<double> At2(const Wide& a, int e0) {
  const int e = std::max(a.e - e0, -2000);
  return {std::ldexp(a.m.real(), e), std::ldexp(a.m.imag(), e)};
}

// |sum_k a[k] x[k] - scale * b| relative to sum_k |a[k] x[k]| + |scale * b|,
// where underflow in x and scale * b is allowed for.
template <typename T>
double RowError(const std::vector<std::complex<double>>& a,
                const std::vector<T>& x, std::complex<double> b, double scale) {
  const Wide tiny = MakeWide(
      static_cast<double>(std::numeric_limits<RealT<T>>::min()) * Eps<T>());
  std::vector<Wide> terms, floor;
  for (size_t k = 0; k < a.size(); ++k) {
    const Wide ak = MakeWide(a[k]);
    terms.push_back(Times(ak, MakeWide(std::complex<double>(x[k]))));
    floor.push_back(Times(ak, tiny));
  }
  Wide rhs = Times(MakeWide(scale), MakeWide(b));
  rhs.m = -rhs.m;
  terms.push_back(rhs);
  floor.push_back(Times(MakeWide(b), tiny));
  floor.push_back(tiny);
  int e0 = std::numeric_limits<int>::min() / 4;
  for (const Wide& t : terms) e0 = std::max(e0, t.e);
  for (const Wide& t : floor) e0 = std::max(e0, t.e);
  std::complex<double> sum = 0;
  double abs_sum = 0, under = 0;
  for (const Wide& t : terms) {
    sum += At2(t, e0);
    abs_sum += std::abs(At2(t, e0));
  }
  for (const Wide& t : floor) under += std::abs(At2(t, e0));
  const double over = std::abs(sum) - 8 * static_cast<double>(a.size()) * under;
  return over <= 0 ? 0 : over / (abs_sum * Eps<T>() * (a.size() + 1));
}

// Draws values whose magnitudes come from one of a few ranges.
template <typename T>
class Extreme {
 public:
  using R = RealT<T>;
  explicit Extreme(uint64_t seed) : rng_(seed) {}

  // Not the distributions of <random>, which differ between standard
  // libraries: the cases are to be the same everywhere.
  int Int(int lo, int hi) {
    return lo + static_cast<int>(rng_() % static_cast<uint64_t>(hi - lo + 1));
  }

  // A range of binary exponents: moderate, near overflow, near underflow,
  // around the square roots of these, or everything.
  struct Range {
    int lo, hi;
  };
  // With `huge`, the ranges excluded for off-diagonal elements as well.
  Range AnyRange(bool huge) {
    const int max = std::numeric_limits<R>::max_exponent - 1;
    const int min = std::numeric_limits<R>::min_exponent;
    switch (Int(huge ? 0 : 3, 7)) {
      case 0:
        return {max - 3, max};
      case 1:
        return {max - 30, max};
      case 2:
        return {min, max};
      case 3:
        return {min - 3, min + 3};
      case 4:
        return {max / 2 - 3, max / 2 + 3};
      case 5:
        return {min / 2 - 3, min / 2 + 3};
      default:
        return {-2, 2};
    }
  }

  T Value(Range range) {
    const auto one = [&] {
      const double m = 0.5 + std::ldexp(static_cast<double>(rng_() >> 11), -54);
      const double v = std::ldexp(m, Int(range.lo, range.hi));
      return static_cast<R>(Int(0, 1) ? v : -v);
    };
    if constexpr (IsComplex<T>::value) {
      const R re = one();
      const R im = Int(0, 3) == 0 ? R(0) : one();
      return Int(0, 7) == 0 ? T(R(0), re) : T(re, im);
    } else {
      return one();
    }
  }

 private:
  std::mt19937_64 rng_;
};

// Solves with xLATRS (kd < 0) or xLATBS and checks the result.
template <typename T>
void Fuzz(bool band, int cases) {
  using R = RealT<T>;
  Extreme<T> rng(band ? 2 : 1);
  int failures = 0;
  for (int it = 0; it < cases && failures < 5; ++it) {
    const int n = rng.Int(1, 7);
    const int kd = band ? rng.Int(0, n - 1) : n - 1;
    const char uplo = "UL"[rng.Int(0, 1)];
    const char trans = "NTC"[rng.Int(0, IsComplex<T>::value ? 2 : 1)];
    const char diag = "NNNU"[rng.Int(0, 3)];
    const bool upper = uplo == 'U';
    const auto off = rng.AnyRange(false), on = rng.AnyRange(true),
               rhs = rng.AnyRange(true);
    const bool zeros = rng.Int(0, 3) == 0;

    std::vector<T> a(static_cast<size_t>(n) * n, T(0));
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const int d = upper ? j - i : i - j;
        if (d < 0 || d > kd) continue;
        if (zeros && rng.Int(0, 3) == 0) continue;
        a[i + static_cast<size_t>(j) * n] = rng.Value(d == 0 ? on : off);
      }
    }
    std::vector<T> b(n);
    for (T& e : b) e = rng.Value(rhs);

    std::vector<T> x = b;
    std::vector<R> cnorm(n);
    R scale = -1;
    int info = -99;
    const char no = 'N';
    if (band) {
      const int ldab = kd + 1;
      std::vector<T> ab(static_cast<size_t>(ldab) * n, T(0));
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          const int d = upper ? j - i : i - j;
          if (d < 0 || d > kd) continue;
          const int row = upper ? kd + i - j : i - j;
          ab[row + static_cast<size_t>(j) * ldab] =
              a[i + static_cast<size_t>(j) * n];
        }
      }
      HWYBLAS_CALL(T, latbs, &uplo, &trans, &diag, &no, &n, &kd, P(ab.data()),
                   &ldab, P(x.data()), &scale, cnorm.data(), &info);
    } else {
      HWYBLAS_CALL(T, latrs, &uplo, &trans, &diag, &no, &n, P(a.data()), &n,
                   P(x.data()), &scale, cnorm.data(), &info);
    }
    ASSERT_EQ(info, 0);

    bool ok = std::isfinite(scale) && scale >= 0;
    for (const T& e : x) ok = ok && std::isfinite(Abs(e * R(0.5)));
    double worst = 0;
    for (int i = 0; ok && i < n; ++i) {
      std::vector<std::complex<double>> row(n, 0.0);
      for (int k = 0; k < n; ++k) {
        const int r = trans == 'N' ? i : k, c = trans == 'N' ? k : i;
        std::complex<double> v(a[r + static_cast<size_t>(c) * n]);
        if (r == c && diag == 'U') v = 1;
        if (upper ? r > c : r < c) v = 0;
        row[k] = trans == 'C' ? std::conj(v) : v;
      }
      worst = std::max(worst, RowError(row, x, std::complex<double>(b[i]),
                                       static_cast<double>(scale)));
    }
    // scale = 0 is a null vector of a singular A, so x != 0; except that
    // scale underflows, with x = 0, for tiny diagonal elements.
    bool nonzero = false, tiny_diagonal = false;
    for (const T& e : x) nonzero = nonzero || e != T(0);
    for (int j = 0; j < n; ++j) {
      tiny_diagonal =
          tiny_diagonal ||
          (diag == 'N' && Abs(a[j + static_cast<size_t>(j) * n]) <
                              std::numeric_limits<R>::min() / Eps<T>());
    }
    if (!ok || worst > 30 || (scale == 0 && !nonzero && !tiny_diagonal)) {
      ++failures;
      ADD_FAILURE() << "case " << it << ": " << uplo << trans << diag
                    << " n=" << n << " kd=" << kd << " scale=" << scale
                    << " finite=" << ok << " row error " << worst;
    }
  }
}

// A column whose norm overflows, next to one of moderate size: CNORM returns
// the norms (infinity for the former).
TYPED_TEST(LatrsScalingTest, OverflowingColumnNorm) {
  using T = TypeParam;
  using R = RealT<T>;
  const R huge = std::numeric_limits<R>::max() * R(0.75);
  const int n = 4;
  for (const char uplo : {'U', 'L'}) {
    for (const char trans : {'N', 'T'}) {
      const bool upper = uplo == 'U';
      // The moderate column is the first one that has off-diagonal elements.
      const int moderate = upper ? 1 : 0, large = upper ? 3 : 1;
      std::vector<T> a(n * n, T(0));
      for (int j = 0; j < n; ++j) a[j + j * n] = T(1);
      for (int i = 0; i < n; ++i) {
        if (upper ? i < moderate : i > moderate) a[i + moderate * n] = T(3);
        if (upper ? i < large : i > large) a[i + large * n] = T(huge);
      }
      std::vector<T> x(n, T(1));
      std::vector<R> cnorm(n);
      R scale = -1;
      int info = -99;
      const char diag = 'N', normin = 'N';
      HWYBLAS_CALL(T, latrs, &uplo, &trans, &diag, &normin, &n, P(a.data()), &n,
                   P(x.data()), &scale, cnorm.data(), &info);
      ASSERT_EQ(info, 0);
      for (int j = 0; j < n; ++j) {
        R norm = 0;
        for (int i = 0; i < n; ++i) {
          if (i != j) {
            norm += std::abs(std::real(a[i + j * n])) +
                    std::abs(std::imag(a[i + j * n]));
          }
        }
        if (std::isinf(norm)) {
          EXPECT_TRUE(std::isinf(cnorm[j])) << uplo << trans << " " << j;
        } else {
          EXPECT_NEAR(cnorm[j], norm, 4 * Eps<T>() * norm)
              << uplo << trans << " " << j;
        }
      }
    }
  }
}

TYPED_TEST(LatrsScalingTest, Full) { Fuzz<TypeParam>(false, 40000); }
TYPED_TEST(LatrsScalingTest, Band) { Fuzz<TypeParam>(true, 40000); }

// xTGEVC on pencils (S, P), both upper triangular, with all eigenvalues real
// for real T: (beta S - alpha P) x = 0 for the right eigenvectors x of the
// eigenvalue (alpha, beta) = (S(j,j), P(j,j)), and y**H (beta S - alpha P)
// = 0 for the left ones y.
template <typename T>
void FuzzTgevc(int cases) {
  using R = RealT<T>;
  Extreme<T> rng(3);
  int failures = 0, vectors = 0, unusable = 0;
  for (int it = 0; it < cases && failures < 5; ++it) {
    const int n = rng.Int(1, 6);
    // As for xLATRS, ranges above 1 are not drawn off the diagonal: the
    // eigenvectors grow beyond the range, as in the reference.
    const auto little = [&] {
      auto range = rng.AnyRange(false);
      while (range.lo > 0) range = rng.AnyRange(false);
      return range;
    };
    const auto so = little(), po = little(), sd = rng.AnyRange(true),
               pd = rng.AnyRange(true);
    std::vector<T> s(static_cast<size_t>(n) * n, T(0)), p = s;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < j; ++i) {
        s[i + j * n] = rng.Value(so);
        p[i + j * n] = rng.Value(po);
      }
      s[j + j * n] = rng.Value(sd);
      p[j + j * n] = T(std::abs(std::real(rng.Value(pd))));
    }
    std::vector<T> vl(s.size()), vr(s.size()), work(6 * n);
    std::vector<R> rwork(2 * n);
    std::vector<int> select(n);
    int m = 0, info = -99;
    const char side = 'B', howmny = 'A';
    if constexpr (IsComplex<T>::value) {
      HWYBLAS_CALL_COMPLEX(T, tgevc, &side, &howmny, select.data(), &n,
                           P(s.data()), &n, P(p.data()), &n, P(vl.data()), &n,
                           P(vr.data()), &n, &n, &m, P(work.data()),
                           rwork.data(), &info);
    } else {
      HWYBLAS_CALL_REAL(T, tgevc, &side, &howmny, select.data(), &n, s.data(),
                        &n, p.data(), &n, vl.data(), &n, vr.data(), &n, &n, &m,
                        work.data(), &info);
    }
    ASSERT_EQ(info, 0);

    double smax = 0, pmax = 0;
    for (const T& e : s) smax = std::max(smax, Abs(e));
    for (const T& e : p) pmax = std::max(pmax, Abs(e));
    for (int j = 0; j < n; ++j) {
      const Wide alpha = MakeWide(std::complex<double>(s[j + j * n]));
      const Wide beta = MakeWide(std::complex<double>(p[j + j * n]));
      // Both below the smallest normal number: xTGEVC takes the pencil as
      // singular and returns a unit vector.
      const double safmin = std::numeric_limits<R>::min();
      if (Abs(s[j + j * n]) <= safmin && Abs(p[j + j * n]) <= safmin) continue;
      for (const bool left : {false, true}) {
        const T* x = (left ? vl : vr).data() + static_cast<size_t>(j) * n;
        double xmax = 0;
        for (int i = 0; i < n; ++i) xmax = std::max(xmax, Abs(x[i]));
        bool ok = xmax > 0;
        for (int i = 0; i < n; ++i) {
          ok = ok && std::isfinite(std::abs(std::complex<double>(x[i])));
        }
        ++vectors;
        if (!ok) ++unusable;
        double worst = 0;
        // The size of beta S - alpha P.
        const Wide bs = Times(beta, MakeWide(smax));
        const Wide ap =
            Times(MakeWide(std::abs(At2(alpha, alpha.e))), MakeWide(pmax));
        const int ap_e = ap.e + alpha.e;
        const int e0 = std::max(bs.e, ap_e);
        const double norm =
            std::abs(At2(bs, e0)) + std::abs(At2({ap.m, ap_e}, e0));
        for (int r = 0; ok && r < n && norm > 0; ++r) {
          std::complex<double> sum = 0;
          for (int k = 0; k < n; ++k) {
            const size_t at = left ? k + static_cast<size_t>(r) * n
                                   : r + static_cast<size_t>(k) * n;
            Wide sv = MakeWide(std::complex<double>(s[at]));
            Wide pv = MakeWide(std::complex<double>(p[at]));
            std::complex<double> xk(x[k]);
            Wide b = beta, a = alpha;
            if (left) {
              // The conjugate of y**H (beta S - alpha P).
              sv.m = std::conj(sv.m);
              pv.m = std::conj(pv.m);
              a.m = std::conj(a.m);
            }
            const Wide xw = MakeWide(xk / xmax);
            sum += At2(Times(Times(b, sv), xw), e0);
            sum -= At2(Times(Times(a, pv), xw), e0);
          }
          worst = std::max(worst, std::abs(sum) / (norm * Eps<T>() * n));
        }
        if (worst > 30) {
          ++failures;
          ADD_FAILURE() << "case " << it << (left ? " left " : " right ") << j
                        << " n=" << n << " xmax=" << xmax << " residual "
                        << worst;
        }
      }
    }
  }
  // Zero or non-finite vectors: the reference returns them too for a few
  // complex pencils, never for real ones.
  EXPECT_LE(unusable, IsComplex<T>::value ? vectors / 100 : 0);
}

template <typename T>
class TgevcScalingTest : public ::testing::Test {};
TYPED_TEST_SUITE(TgevcScalingTest, ScalarTypes);
TYPED_TEST(TgevcScalingTest, Triangular) { FuzzTgevc<TypeParam>(20000); }

}  // namespace
}  // namespace hwyblas_test
