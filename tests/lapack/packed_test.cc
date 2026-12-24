// Tests of the routines for matrices in packed storage (src/lapack/
// packed_aux.cc, ppsv.cc, spsv.cc, hpsv.cc and tptrs.cc) and their LAPACKE
// functions, against the routines for full storage.
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include "gtest/gtest.h"
#include "hwyblas/lapack.h"
#include "hwyblas/lapacke.h"
#include "lapack/lapack_test_util.h"
#include "lapack/solver_test_util.h"
#include "test_util.h"

// LAPACKE_?NAME of the complex types only.
#define LKC(NAME, ...)                                      \
  [&] {                                                     \
    if constexpr (std::is_same_v<T, std::complex<float>>) { \
      return LAPACKE_c##NAME(__VA_ARGS__);                  \
    } else {                                                \
      return LAPACKE_z##NAME(__VA_ARGS__);                  \
    }                                                       \
  }()

namespace hwyblas_test {
namespace {

constexpr int kCol = LAPACK_COL_MAJOR;
constexpr int kRow = LAPACK_ROW_MAJOR;

template <typename T>
class PackedTest : public ::testing::Test {};
using ScalarTypes =
    ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(PackedTest, ScalarTypes);

enum class Kind { kPositive, kSymmetric, kHermitian };

// A full n x n matrix of the kind. The indefinite ones have zeros on a part
// of the diagonal, so that the factorization takes 2 x 2 pivots.
template <typename T>
std::vector<T> Matrix(Kind kind, int n, int seed) {
  std::vector<T> a = Values<T>(static_cast<size_t>(n) * n, seed);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < j; ++i) {
      a[j + i * n] =
          kind == Kind::kSymmetric ? a[i + j * n] : Conjugate(a[i + j * n]);
    }
    if (kind == Kind::kPositive) {
      a[j + j * n] = T(static_cast<RealT<T>>(n));
    } else {
      if (kind == Kind::kHermitian) a[j + j * n] = T(RealPart(a[j + j * n]));
      if (j % 2 == 0) a[j + j * n] = T(0);
    }
  }
  return a;
}

// The triangle uplo of a in packed storage (column-major or row-major).
template <typename T>
std::vector<T> Pack(const std::vector<T>& a, int n, char uplo,
                    int layout = kCol) {
  std::vector<T> ap;
  const bool upper = uplo == 'U';
  if (layout == kCol) {
    for (int j = 0; j < n; ++j) {
      for (int i = upper ? 0 : j; i < (upper ? j + 1 : n); ++i) {
        ap.push_back(a[i + j * n]);
      }
    }
  } else {
    for (int i = 0; i < n; ++i) {
      for (int j = upper ? i : 0; j < (upper ? n : i + 1); ++j) {
        ap.push_back(a[i + j * n]);
      }
    }
  }
  return ap;
}

// The solve, condition, refinement and expert routines of one family:
// xPP (kPositive), xSP (kSymmetric) or xHP (kHermitian).
template <typename T, Kind kind>
void CheckFamily() {
  using R = RealT<T>;
  const int n = 9, nrhs = 2;
  const std::vector<T> a = Matrix<T>(kind, n, 7);
  const std::vector<T> xtrue = Values<T>(n * nrhs, 17);
  const std::vector<T> b = Apply('N', a, n, xtrue, nrhs);
  const std::vector<T> br = RowMajor(b, n, nrhs);
  const R want_rcond = DenseRcond(a, n, '1');
  for (char uplo : {'U', 'L'}) {
    SCOPED_TRACE(uplo);
    const std::vector<T> ap = Pack(a, n, uplo);
    const std::vector<T> apr = Pack(a, n, uplo, kRow);
    std::vector<T> x(n * nrhs), xr(n * nrhs), afp(ap.size()), afpr(ap.size());
    std::vector<hwyblas_int> ipiv(n), ipivr(n);
    std::vector<R> ferr(nrhs), berr(nrhs), s(n);
    R rcond = 0, rcondr = 0;
    char equed = '?';
    // The expert driver.
    if constexpr (kind == Kind::kPositive) {
      std::vector<T> a2 = ap, b2 = b, a2r = apr, b2r = br;
      ASSERT_EQ(LK(ppsvx, kCol, 'N', uplo, n, nrhs, a2.data(), afp.data(),
                   &equed, s.data(), b2.data(), n, x.data(), n, &rcond,
                   ferr.data(), berr.data()),
                0);
      ASSERT_EQ(LK(ppsvx, kRow, 'N', uplo, n, nrhs, a2r.data(), afpr.data(),
                   &equed, s.data(), b2r.data(), nrhs, xr.data(), nrhs, &rcondr,
                   ferr.data(), berr.data()),
                0);
    } else if constexpr (kind == Kind::kSymmetric) {
      ASSERT_EQ(LK(spsvx, kCol, 'N', uplo, n, nrhs, ap.data(), afp.data(),
                   ipiv.data(), b.data(), n, x.data(), n, &rcond, ferr.data(),
                   berr.data()),
                0);
      ASSERT_EQ(LK(spsvx, kRow, 'N', uplo, n, nrhs, apr.data(), afpr.data(),
                   ipivr.data(), br.data(), nrhs, xr.data(), nrhs, &rcondr,
                   ferr.data(), berr.data()),
                0);
    } else {
      ASSERT_EQ(LKC(hpsvx, kCol, 'N', uplo, n, nrhs, ap.data(), afp.data(),
                    ipiv.data(), b.data(), n, x.data(), n, &rcond, ferr.data(),
                    berr.data()),
                0);
      ASSERT_EQ(LKC(hpsvx, kRow, 'N', uplo, n, nrhs, apr.data(), afpr.data(),
                    ipivr.data(), br.data(), nrhs, xr.data(), nrhs, &rcondr,
                    ferr.data(), berr.data()),
                0);
    }
    CheckSolution(x, xtrue, n, nrhs, ferr, berr);
    ExpectNear(rcond, want_rcond, 0.5);
    EXPECT_EQ(rcond, rcondr);
    EXPECT_EQ(xr, RowMajor(x, n, nrhs));
    EXPECT_EQ(ipiv, ipivr);

    // The simple driver: factor and solve in one call.
    std::vector<T> f = ap, y = b;
    if constexpr (kind == Kind::kPositive) {
      ASSERT_EQ(LK(ppsv, kCol, uplo, n, nrhs, f.data(), y.data(), n), 0);
    } else if constexpr (kind == Kind::kSymmetric) {
      ASSERT_EQ(
          LK(spsv, kCol, uplo, n, nrhs, f.data(), ipiv.data(), y.data(), n), 0);
    } else {
      ASSERT_EQ(
          LKC(hpsv, kCol, uplo, n, nrhs, f.data(), ipiv.data(), y.data(), n),
          0);
    }
    EXPECT_EQ(f, afp);
    EXPECT_LT(ResidualRatio<T>(ToDense(xtrue, n, nrhs, n),
                               ToDense(y, n, nrhs, n), 100),
              kLapackThreshold);

    // The inverse.
    std::vector<T> inv = afp;
    if constexpr (kind == Kind::kPositive) {
      ASSERT_EQ(LK(pptri, kCol, uplo, n, inv.data()), 0);
    } else if constexpr (kind == Kind::kSymmetric) {
      ASSERT_EQ(LK(sptri, kCol, uplo, n, inv.data(), ipiv.data()), 0);
    } else {
      ASSERT_EQ(LKC(hptri, kCol, uplo, n, inv.data(), ipiv.data()), 0);
    }
    std::vector<T> full(n * n);
    for (int j = 0, k = 0; j < n; ++j) {
      for (int i = uplo == 'U' ? 0 : j; i < (uplo == 'U' ? j + 1 : n); ++i) {
        full[i + j * n] = inv[k++];
        full[j + i * n] = kind == Kind::kSymmetric ? full[i + j * n]
                                                   : Conjugate(full[i + j * n]);
      }
    }
    EXPECT_LT(
        ResidualRatio<T>(Identity<T>(n),
                         Mul(ToDense(a, n, n, n), ToDense(full, n, n, n)), 100),
        kLapackThreshold);
  }
}

TYPED_TEST(PackedTest, PositiveDefinite) {
  CheckFamily<TypeParam, Kind::kPositive>();
}

TYPED_TEST(PackedTest, SymmetricIndefinite) {
  CheckFamily<TypeParam, Kind::kSymmetric>();
}

TYPED_TEST(PackedTest, HermitianIndefinite) {
  if constexpr (IsComplex<TypeParam>::value) {
    CheckFamily<TypeParam, Kind::kHermitian>();
  }
}

TYPED_TEST(PackedTest, PositiveDefiniteEquilibrationAndFailures) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 8, nrhs = 2;
  std::vector<T> a = Matrix<T>(Kind::kPositive, n, 23);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      a[i + j * n] *= R(std::pow(8.0, i - 4) * std::pow(8.0, j - 4));
    }
  }
  const std::vector<T> xtrue = Values<T>(n * nrhs, 29);
  std::vector<T> b = Apply('N', a, n, xtrue, nrhs), x(n * nrhs);
  std::vector<T> br = RowMajor(b, n, nrhs), xr(n * nrhs);
  std::vector<T> ap = Pack(a, n, 'L'), apr = Pack(a, n, 'L', kRow);
  std::vector<T> afp(ap.size()), afpr(ap.size());
  std::vector<R> s(n), ferr(nrhs), berr(nrhs);
  R rcond = 0, scond = 0, amax = 0;
  ASSERT_EQ(LK(ppequ, kCol, 'L', n, ap.data(), s.data(), &scond, &amax), 0);
  EXPECT_LT(scond, R(0.1));
  char equed = '?';
  ASSERT_EQ(
      LK(ppsvx, kCol, 'E', 'L', n, nrhs, ap.data(), afp.data(), &equed,
         s.data(), b.data(), n, x.data(), n, &rcond, ferr.data(), berr.data()),
      0);
  EXPECT_EQ(equed, 'Y');
  CheckSolution(x, xtrue, n, nrhs, ferr, berr, false);
  ASSERT_EQ(LK(ppsvx, kRow, 'E', 'L', n, nrhs, apr.data(), afpr.data(), &equed,
               s.data(), br.data(), nrhs, xr.data(), nrhs, &rcond, ferr.data(),
               berr.data()),
            0);
  EXPECT_EQ(xr, RowMajor(x, n, nrhs));
  EXPECT_EQ(br, RowMajor(b, n, nrhs));

  // Not positive definite: the order of the first bad leading minor.
  std::vector<T> bad = Pack(Matrix<T>(Kind::kPositive, n, 23), n, 'U');
  bad[9] = T(-1);  // element (4, 4)
  EXPECT_EQ(LK(pptrf, kCol, 'U', n, bad.data()), 4);
  // Exactly singular indefinite matrices.
  std::vector<T> zero(n * (n + 1) / 2, T(0));
  std::vector<hwyblas_int> ipiv(n);
  EXPECT_GT(LK(sptrf, kCol, 'U', n, zero.data(), ipiv.data()), 0);
}

TYPED_TEST(PackedTest, Triangular) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 9, nrhs = 2;
  const std::vector<T> xtrue = Values<T>(n * nrhs, 31);
  for (char uplo : {'U', 'L'}) {
    for (char diag : {'N', 'U'}) {
      std::vector<T> a = Values<T>(n * n, 37);
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          if (uplo == 'U' ? i > j : i < j) a[i + j * n] = T(0);
          if (diag == 'U') a[i + j * n] *= R(0.125);
        }
        a[j + j * n] = diag == 'U' ? T(1) : a[j + j * n] + T(4);
      }
      const std::vector<T> ap = Pack(a, n, uplo);
      const std::vector<T> apr = Pack(a, n, uplo, kRow);
      for (char trans : {'N', 'T', 'C'}) {
        SCOPED_TRACE(std::string() + uplo + diag + trans);
        const std::vector<T> b = Apply(trans, a, n, xtrue, nrhs);
        std::vector<T> x = b, xr = RowMajor(b, n, nrhs);
        ASSERT_EQ(
            LK(tptrs, kCol, uplo, trans, diag, n, nrhs, ap.data(), x.data(), n),
            0);
        ASSERT_EQ(LK(tptrs, kRow, uplo, trans, diag, n, nrhs, apr.data(),
                     xr.data(), nrhs),
                  0);
        EXPECT_EQ(xr, RowMajor(x, n, nrhs));
        std::vector<R> ferr(nrhs), berr(nrhs);
        ASSERT_EQ(LK(tprfs, kCol, uplo, trans, diag, n, nrhs, ap.data(),
                     b.data(), n, x.data(), n, ferr.data(), berr.data()),
                  0);
        CheckSolution(x, xtrue, n, nrhs, ferr, berr);
      }
      for (char norm : {'1', 'I'}) {
        R rcond = 0, dense = 0, rcondr = 0;
        ASSERT_EQ(LK(tpcon, kCol, norm, uplo, diag, n, ap.data(), &rcond), 0);
        ASSERT_EQ(LK(tpcon, kRow, norm, uplo, diag, n, apr.data(), &rcondr), 0);
        ASSERT_EQ(LK(trcon, kCol, norm, uplo, diag, n, a.data(), n, &dense), 0);
        ExpectNear(rcond, dense, 0.5);
        EXPECT_EQ(rcond, rcondr);
      }
      std::vector<T> inv = ap, full = a, invr = apr;
      ASSERT_EQ(LK(tptri, kCol, uplo, diag, n, inv.data()), 0);
      ASSERT_EQ(LK(tptri, kRow, uplo, diag, n, invr.data()), 0);
      ASSERT_EQ(LK(trtri, kCol, uplo, diag, n, full.data(), n), 0);
      const std::vector<T> want = Pack(full, n, uplo);
      for (size_t k = 0; k < inv.size(); ++k) {
        EXPECT_LT(std::abs(inv[k] - want[k]), 100 * Eps<T>()) << k;
      }
    }
  }
}

TYPED_TEST(PackedTest, ConversionsAndNorms) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 6;
  const std::vector<T> a = Values<T>(n * n, 41);
  for (char uplo : {'U', 'L'}) {
    for (int layout : {kCol, kRow}) {
      // a holds a row-major matrix for kRow: its (i, j) is a[i * n + j].
      const std::vector<T> full = layout == kCol ? a : RowMajor(a, n, n);
      const std::vector<T> want = Pack(full, n, uplo, layout);
      std::vector<T> ap(want.size()), back = a;
      ASSERT_EQ(LK(trttp, layout, uplo, n, a.data(), n, ap.data()), 0);
      EXPECT_EQ(ap, want);
      for (T& v : back) v = T(9);
      ASSERT_EQ(LK(tpttr, layout, uplo, n, ap.data(), back.data(), n), 0);
      const std::vector<T> got = layout == kCol ? back : RowMajor(back, n, n);
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          const bool in = uplo == 'U' ? i <= j : i >= j;
          EXPECT_EQ(got[i + j * n], in ? full[i + j * n] : T(9));
        }
      }
    }
  }
  // Norms against the full-storage routines.
  const std::vector<T> s = Matrix<T>(Kind::kSymmetric, n, 43);
  for (char uplo : {'U', 'L'}) {
    const std::vector<T> ap = Pack(s, n, uplo);
    for (char norm : {'M', '1', 'I', 'F'}) {
      SCOPED_TRACE(std::string() + uplo + norm);
      const hwyblas_int nn = n;
      std::vector<R> work(n);
      R got = 0, tri = 0;
      const char diag = 'N';
      if constexpr (std::is_same_v<T, float>) {
        got = slansp_(&norm, &uplo, &nn, ap.data(), work.data(), 1, 1);
        tri =
            slantp_(&norm, &uplo, &diag, &nn, ap.data(), work.data(), 1, 1, 1);
      } else if constexpr (std::is_same_v<T, double>) {
        got = dlansp_(&norm, &uplo, &nn, ap.data(), work.data(), 1, 1);
        tri =
            dlantp_(&norm, &uplo, &diag, &nn, ap.data(), work.data(), 1, 1, 1);
      } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        got = clansp_(&norm, &uplo, &nn, P(ap.data()), work.data(), 1, 1);
        tri = clantp_(&norm, &uplo, &diag, &nn, P(ap.data()), work.data(), 1, 1,
                      1);
      } else {
        got = zlansp_(&norm, &uplo, &nn, P(ap.data()), work.data(), 1, 1);
        tri = zlantp_(&norm, &uplo, &diag, &nn, P(ap.data()), work.data(), 1, 1,
                      1);
      }
      ExpectNear<R>(got, LK(lansy, kCol, norm, uplo, n, s.data(), n),
                    20 * Eps<T>());
      ExpectNear<R>(tri, LK(lantr, kCol, norm, uplo, diag, n, n, s.data(), n),
                    20 * Eps<T>());
    }
  }
}

TYPED_TEST(PackedTest, ComplexSymmetricSpmvAndSpr) {
  using T = TypeParam;
  if constexpr (IsComplex<T>::value) {
    const hwyblas_int n = 7, incx = 2, incy = -1;
    const std::vector<T> a = Matrix<T>(Kind::kSymmetric, n, 47);
    const std::vector<T> x = Values<T>(n * 2, 53), y0 = Values<T>(n, 59);
    const T alpha(2, -1), beta(1, 3);
    for (char uplo : {'U', 'L'}) {
      SCOPED_TRACE(uplo);
      std::vector<T> ap = Pack(a, n, uplo), y = y0;
      HWYBLAS_CALL_COMPLEX(T, spmv, &uplo, &n, P(&alpha), P(ap.data()),
                           P(x.data()), &incx, P(&beta), P(y.data()), &incy, 1);
      for (int i = 0; i < n; ++i) {
        T want = beta * y0[n - 1 - i];
        for (int j = 0; j < n; ++j) want += alpha * a[i + j * n] * x[j * 2];
        EXPECT_LT(std::abs(y[n - 1 - i] - want), 500 * Eps<T>()) << i;
      }
      HWYBLAS_CALL_COMPLEX(T, spr, &uplo, &n, P(&alpha), P(x.data()), &incx,
                           P(ap.data()), 1);
      std::vector<T> want = a;
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          want[i + j * n] += alpha * x[i * 2] * x[j * 2];
        }
      }
      const std::vector<T> wantp = Pack(want, n, uplo);
      for (size_t k = 0; k < ap.size(); ++k) {
        EXPECT_LT(std::abs(ap[k] - wantp[k]), 100 * Eps<T>()) << k;
      }
    }
  }
}

TYPED_TEST(PackedTest, ArgumentErrors) {
  using T = TypeParam;
  using R = RealT<T>;
  ErrorCapture errors;
  std::vector<T> ap(10, T(1)), b(16, T(1));
  std::vector<hwyblas_int> ipiv(4, 1);
  R rcond = 0;
  EXPECT_EQ(LK(pptrf, kCol, 'X', 4, ap.data()), -2);
  EXPECT_EQ(LK(pptrs, kRow, 'U', 4, 2, ap.data(), b.data(), 1), -7);
  EXPECT_EQ(LK(sptrs, kCol, 'U', 4, 2, ap.data(), ipiv.data(), b.data(), 3),
            -8);
  EXPECT_EQ(LK(spcon, kCol, 'U', 4, ap.data(), ipiv.data(), R(-1), &rcond), -6);
  EXPECT_EQ(LK(tptri, 0, 'U', 'N', 4, ap.data()), -1);
  EXPECT_EQ(LK(tptri, kCol, 'U', 'X', 4, ap.data()), -3);
}

}  // namespace
}  // namespace hwyblas_test
