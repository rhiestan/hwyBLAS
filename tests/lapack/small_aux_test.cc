// Tests of the routines of src/lapack/small_aux.cc: xGETF2, xLAPMR, xLACON,
// xLACRT, xLAESY, xLAEV2, xRSCL (complex scalar), xLARFY, xLARSCL2, xLASCL2,
// xLARMM, LSAMEN and the LAPACKE functions of xGETF2 and xLAPMR.
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "hwyblas/lapack.h"
#include "hwyblas/lapacke.h"
#include "lapack/lapack_test_util.h"
#include "test_util.h"

namespace hwyblas_test {
namespace {

template <typename T>
class SmallAuxTest : public ::testing::Test {};
using ScalarTypes =
    ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(SmallAuxTest, ScalarTypes);

template <typename T>
class SmallAuxComplexTest : public ::testing::Test {};
using ComplexTypes =
    ::testing::Types<std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(SmallAuxComplexTest, ComplexTypes);

// A deterministic value in (-1, 1) (both parts for complex T).
template <typename T>
T Value(int i) {
  // Not a smooth function of i: matrices of consecutive values have full rank.
  const auto part = [](int k) {
    const double x = 43758.5453 * std::sin(12.9898 * k + 0.3);
    return static_cast<RealT<T>>(2 * (x - std::floor(x)) - 1);
  };
  if constexpr (IsComplex<T>::value) {
    return T(part(i), part(i + 1000));
  } else {
    return part(i);
  }
}

template <typename T>
std::vector<T> Values(size_t n, int seed) {
  std::vector<T> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = Value<T>(seed + static_cast<int>(i));
  return x;
}

TYPED_TEST(SmallAuxTest, Getf2FactorsLikeGetrf) {
  using T = TypeParam;
  for (auto [m, n] : {std::pair<int, int>{1, 1}, {7, 7}, {9, 4}, {4, 9}}) {
    hwyblas_int mm = m, nn = n, lda = m + 2, info = -99, info2 = -99;
    std::vector<T> a = Values<T>(static_cast<size_t>(lda) * n, m * 31 + n);
    std::vector<T> b = a;
    std::vector<hwyblas_int> p1(std::min(m, n)), p2(p1);
    HWYBLAS_CALL(T, getf2, &mm, &nn, P(a.data()), &lda, p1.data(), &info);
    HWYBLAS_CALL(T, getrf, &mm, &nn, P(b.data()), &lda, p2.data(), &info2);
    EXPECT_EQ(info, info2);
    EXPECT_EQ(p1, p2) << m << "x" << n;
    for (size_t i = 0; i < a.size(); ++i) {
      EXPECT_LT(std::abs(a[i] - b[i]), 100 * Eps<T>()) << i;
    }
  }
}

TYPED_TEST(SmallAuxTest, Getf2SingularAndErrors) {
  using T = TypeParam;
  hwyblas_int n = 3, info = -99;
  std::vector<T> a(9, T(0));
  std::vector<hwyblas_int> ipiv(3);
  HWYBLAS_CALL(T, getf2, &n, &n, P(a.data()), &n, ipiv.data(), &info);
  EXPECT_EQ(info, 1);
  ErrorCapture errors;
  hwyblas_int bad = 2;
  HWYBLAS_CALL(T, getf2, &n, &n, P(a.data()), &bad, ipiv.data(), &info);
  EXPECT_EQ(info, -4);
}

TYPED_TEST(SmallAuxTest, LapmrPermutesRowsBothWays) {
  using T = TypeParam;
  const hwyblas_int m = 5, n = 3, ldx = 6;
  const std::vector<T> x = Values<T>(ldx * n, 5);
  const std::vector<hwyblas_int> k = {3, 5, 2, 1, 4};
  for (hwyblas_int forwrd : {1, 0}) {
    std::vector<T> y = x;
    std::vector<hwyblas_int> perm = k;
    HWYBLAS_CALL(T, lapmr, &forwrd, &m, &n, P(y.data()), &ldx, perm.data());
    EXPECT_EQ(perm, k);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        // Forward: row K(I) of X moves to row I; backward: the other way.
        if (forwrd != 0) {
          EXPECT_EQ(y[i + j * ldx], x[k[i] - 1 + j * ldx]);
        } else {
          EXPECT_EQ(y[k[i] - 1 + j * ldx], x[i + j * ldx]);
        }
      }
    }
  }
}

TYPED_TEST(SmallAuxTest, LarfyAppliesReflectorFromBothSides) {
  using T = TypeParam;
  const hwyblas_int n = 6, inc = 1;
  std::vector<T> c(n * n), v = Values<T>(n, 77), work(n);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i <= j; ++i) {
      T value = Value<T>(i * 13 + j);
      if (i == j) value = T(std::real(value));
      c[i + j * n] = value;
      c[j + i * n] = static_cast<T>(Conj(static_cast<RefT<T>>(value)));
    }
  }
  const T tau = Value<T>(3);
  Dense<T> h = Identity<T>(n);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      h(i, j) -= static_cast<RefT<T>>(tau) * static_cast<RefT<T>>(v[i]) *
                 Conj(static_cast<RefT<T>>(v[j]));
    }
  }
  const Dense<T> expected = Mul(Mul(h, ToDense(c, n, n, n)), Adjoint(h));
  for (char uplo : {'U', 'L'}) {
    std::vector<T> d = c;
    HWYBLAS_CALL(T, larfy, &uplo, &n, P(v.data()), &inc, P(&tau), P(d.data()),
                 &n, P(work.data()), 1);
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const bool stored = uplo == 'U' ? i <= j : i >= j;
        const T want = stored ? static_cast<T>(expected(i, j)) : c[i + j * n];
        EXPECT_LT(std::abs(d[i + j * n] - want), 200 * Eps<T>())
            << uplo << " " << i << "," << j;
      }
    }
  }
}

TYPED_TEST(SmallAuxTest, DiagonalScaling) {
  using T = TypeParam;
  using R = RealT<T>;
  const hwyblas_int m = 4, n = 3, ldx = 5;
  const std::vector<R> d = {R(2), R(-4), R(0.5), R(8)};
  const std::vector<T> x = Values<T>(ldx * n, 9);
  std::vector<T> y = x, z = x;
  HWYBLAS_CALL(T, lascl2, &m, &n, d.data(), P(y.data()), &ldx);
  HWYBLAS_CALL(T, larscl2, &m, &n, d.data(), P(z.data()), &ldx);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < ldx; ++i) {
      const T before = x[i + j * ldx];
      EXPECT_EQ(y[i + j * ldx], i < m ? before * d[i] : before);
      EXPECT_EQ(z[i + j * ldx], i < m ? before / d[i] : before);
    }
  }
}

// Estimates the 1-norm of the matrix a by ?lacon's reverse communication.
template <typename T>
RealT<T> Estimate(const Dense<T>& a) {
  using R = RealT<T>;
  const hwyblas_int n = static_cast<hwyblas_int>(a.rows);
  std::vector<T> v(n), x(n);
  std::vector<hwyblas_int> isgn(n);
  R est = 0;
  hwyblas_int kase = 0;
  for (int calls = 0; calls < 20; ++calls) {
    if constexpr (IsComplex<T>::value) {
      HWYBLAS_CALL_COMPLEX(T, lacon, &n, P(v.data()), P(x.data()), &est, &kase);
    } else {
      HWYBLAS_CALL_REAL(T, lacon, &n, v.data(), x.data(), isgn.data(), &est,
                        &kase);
    }
    if (kase == 0) return est;
    const Dense<T> op = kase == 1 ? a : Adjoint(a);
    std::vector<T> y(n);
    for (int i = 0; i < n; ++i) {
      RefT<T> sum = 0;
      for (int j = 0; j < n; ++j) {
        sum += op(i, j) * static_cast<RefT<T>>(x[j]);
      }
      y[i] = static_cast<T>(sum);
    }
    x = y;
  }
  ADD_FAILURE() << "?lacon does not stop";
  return 0;
}

TYPED_TEST(SmallAuxTest, LaconEstimatesTheOneNorm) {
  using T = TypeParam;
  for (size_t n : {1u, 2u, 9u}) {
    // Diagonally dominated by one column: the estimate is exact there.
    Dense<T> a(n, n);
    for (size_t j = 0; j < n; ++j) {
      for (size_t i = 0; i < n; ++i) {
        a(i, j) = static_cast<RefT<T>>(Value<T>(static_cast<int>(i + 11 * j)));
      }
    }
    for (size_t i = 0; i < n; ++i) a(i, n / 2) += RefT<T>(10);
    const double norm = Norm1(a);
    const double est = Estimate<T>(a);
    EXPECT_LE(est, norm * (1 + 100 * Eps<T>())) << n;
    EXPECT_GE(est, norm / 3) << n;
  }
}

TYPED_TEST(SmallAuxComplexTest, LacrtRotates) {
  using T = TypeParam;
  const hwyblas_int n = 5, incx = 2, incy = -1;
  const T c = Value<T>(1), s = Value<T>(2);
  const std::vector<T> x = Values<T>(10, 20), y = Values<T>(5, 40);
  std::vector<T> x2 = x, y2 = y;
  HWYBLAS_CALL_COMPLEX(T, lacrt, &n, P(x2.data()), &incx, P(y2.data()), &incy,
                       P(&c), P(&s));
  for (int i = 0; i < n; ++i) {
    const T xi = x[2 * i], yi = y[n - 1 - i];
    EXPECT_LT(std::abs(x2[2 * i] - (c * xi + s * yi)), 10 * Eps<T>());
    EXPECT_LT(std::abs(y2[n - 1 - i] - (c * yi - s * xi)), 10 * Eps<T>());
  }
}

TYPED_TEST(SmallAuxComplexTest, Laev2AndLaesyDiagonalize) {
  using T = TypeParam;
  using R = RealT<T>;
  const R tol = 50 * Eps<T>();
  for (int k = 0; k < 8; ++k) {
    const T a = Value<T>(k), c = Value<T>(k + 50);
    const T b = k == 3 ? T(0) : Value<T>(k + 100);
    // Hermitian [a b; conj(b) c] with real a and c.
    const T ha(a.real()), hc(c.real());
    R rt1, rt2, cs1;
    T sn1;
    HWYBLAS_CALL_COMPLEX(T, laev2, P(&ha), P(&b), P(&hc), &rt1, &rt2, &cs1,
                         P(&sn1));
    EXPECT_GE(std::abs(rt1), std::abs(rt2) - tol);
    // (cs1, sn1) is an eigenvector of [a b; conj(b) c] for rt1.
    EXPECT_LT(std::abs(ha * cs1 + b * sn1 - rt1 * cs1), tol) << k;
    EXPECT_LT(std::abs(std::conj(b) * cs1 + hc * sn1 - rt1 * sn1), tol) << k;

    // Complex symmetric [a b; b c].
    T e1, e2, scale, cs, sn;
    HWYBLAS_CALL_COMPLEX(T, laesy, P(&a), P(&b), P(&c), P(&e1), P(&e2),
                         P(&scale), P(&cs), P(&sn));
    EXPECT_GE(std::abs(e1), std::abs(e2) - tol);
    EXPECT_LT(std::abs(a * cs + b * sn - e1 * cs), tol) << k;
    EXPECT_LT(std::abs(b * cs + c * sn - e1 * sn), tol) << k;
    if (b != T(0)) EXPECT_LT(std::abs(cs * cs + sn * sn - T(1)), tol) << k;
  }
}

TYPED_TEST(SmallAuxComplexTest, RsclDividesByComplexScalar) {
  using T = TypeParam;
  using R = RealT<T>;
  const R big = std::numeric_limits<R>::max() / 4;
  const R small = std::numeric_limits<R>::min() * 2;
  const R inf = std::numeric_limits<R>::infinity();
  struct Case {
    T a;
    R x;  // The elements of x are about this size.
  };
  const Case cases[] = {{T(3, 0), 1},         {T(0, 2), 1},
                        {T(3, -4), 1},        {T(0, big), big},
                        {T(0, small), small}, {T(small, small), small},
                        {T(big, big), big},   {T(big, -small), big}};
  const hwyblas_int n = 3, inc = 2;
  for (const Case& c : cases) {
    std::vector<T> x(6, T(7));
    for (int i = 0; i < n; ++i) x[2 * i] = Value<T>(i) * c.x;
    std::vector<T> y = x;
    HWYBLAS_CALL_COMPLEX(T, rscl, &n, P(&c.a), P(y.data()), &inc);
    for (int i = 0; i < n; ++i) {
      // The quotient in higher precision.
      const std::complex<long double> want =
          std::complex<long double>(x[2 * i].real(), x[2 * i].imag()) /
          std::complex<long double>(c.a.real(), c.a.imag());
      const std::complex<long double> got(y[2 * i].real(), y[2 * i].imag());
      EXPECT_LE(std::abs(got - want), 10 * Eps<T>() * std::abs(want))
          << c.a << " " << i;
      EXPECT_EQ(y[2 * i + 1], T(7));
    }
  }
  // A scalar with two infinite parts gives NaN, as in LAPACK.
  std::vector<T> x(1, T(1));
  const hwyblas_int one = 1;
  const T a(inf, inf);
  HWYBLAS_CALL_COMPLEX(T, rscl, &one, P(&a), P(x.data()), &one);
  EXPECT_TRUE(std::isnan(x[0].real()));
}

TEST(SmallAuxRealTest, LarmmKeepsTheUpdateFinite) {
  const double big = std::numeric_limits<double>::max() / 8;
  const double one = 1, two = 2, zero = 0;
  EXPECT_EQ(dlarmm_(&one, &one, &one), 1.0);
  EXPECT_EQ(dlarmm_(&big, &one, &big), 0.5);
  EXPECT_EQ(dlarmm_(&big, &two, &zero), 0.25);
  const float fbig = std::numeric_limits<float>::max() / 8, ftwo = 2, fzero = 0;
  EXPECT_EQ(slarmm_(&fbig, &ftwo, &fzero), 0.25f);
}

TEST(SmallAuxRealTest, LsamenComparesWithoutCase) {
  const hwyblas_int three = 3, four = 4;
  EXPECT_EQ(lsamen_(&three, "Sym", "sYM", 3, 3), 1);
  EXPECT_EQ(lsamen_(&three, "SYM", "SYN", 3, 3), 0);
  EXPECT_EQ(lsamen_(&four, "SYM", "SYM", 3, 3), 0);
}

TYPED_TEST(SmallAuxTest, LapackeRowMajor) {
  using T = TypeParam;
  const lapack_int m = 3, n = 4;
  std::vector<T> col = Values<T>(m * n, 123), row(m * n);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) row[i * n + j] = col[i + j * m];
  }
  std::vector<lapack_int> p1(3), p2(3), k = {2, 3, 1};
  lapack_int info1, info2, perm1, perm2;
  const lapack_int forwrd = 1;
  auto run = [&](int layout, T* a, lapack_int ld, lapack_int* piv,
                 lapack_int* info, lapack_int* perm) {
    if constexpr (std::is_same_v<T, float>) {
      *info = LAPACKE_sgetf2(layout, m, n, a, ld, piv);
      *perm = LAPACKE_slapmr(layout, forwrd, m, n, a, ld, k.data());
    } else if constexpr (std::is_same_v<T, double>) {
      *info = LAPACKE_dgetf2(layout, m, n, a, ld, piv);
      *perm = LAPACKE_dlapmr(layout, forwrd, m, n, a, ld, k.data());
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
      *info = LAPACKE_cgetf2(layout, m, n, a, ld, piv);
      *perm = LAPACKE_clapmr(layout, forwrd, m, n, a, ld, k.data());
    } else {
      *info = LAPACKE_zgetf2(layout, m, n, a, ld, piv);
      *perm = LAPACKE_zlapmr(layout, forwrd, m, n, a, ld, k.data());
    }
  };
  run(LAPACK_COL_MAJOR, col.data(), m, p1.data(), &info1, &perm1);
  run(LAPACK_ROW_MAJOR, row.data(), n, p2.data(), &info2, &perm2);
  EXPECT_EQ(info1, 0);
  EXPECT_EQ(info2, 0);
  EXPECT_EQ(perm1, 0);
  EXPECT_EQ(perm2, 0);
  EXPECT_EQ(p1, p2);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) EXPECT_EQ(row[i * n + j], col[i + j * m]);
  }
}

}  // namespace
}  // namespace hwyblas_test
