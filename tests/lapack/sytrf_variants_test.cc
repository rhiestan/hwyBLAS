// Tests of the symmetric (xSY*) and Hermitian (xHE*) indefinite variants: the
// factorizations with rook pivoting (xSYTRF_ROOK, xSYTRF_RK) and of Aasen
// (xSYTRF_AA), their solvers, drivers, condition estimators and inversions,
// the conversions xSYCONVF and xSYCONVF_ROOK, the blocked inversion xSYTRI2 /
// xSYTRI2X and xSYSWAPR.
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "hwyblas/lapack.h"
#include "hwyblas/lapacke.h"
#include "lapack/lapack_test_util.h"
#include "lapack/solver_test_util.h"
#include "test_util.h"

// LAPACKE_?sy<name>, or with herm LAPACKE_?he<name> (complex T only).
#define SYHE(NAME, ...)                           \
  [&]() -> lapack_int {                           \
    if constexpr (IsComplex<T>::value) {          \
      if (herm) return LK(he##NAME, __VA_ARGS__); \
    }                                             \
    return LK(sy##NAME, __VA_ARGS__);             \
  }()

// The Fortran routine ?sy<name> or ?he<name> (for those without LAPACKE).
#define SYHE_F(NAME, ...)                               \
  do {                                                  \
    if constexpr (IsComplex<T>::value) {                \
      if (herm) {                                       \
        HWYBLAS_CALL_COMPLEX(T, he##NAME, __VA_ARGS__); \
        break;                                          \
      }                                                 \
    }                                                   \
    HWYBLAS_CALL(T, sy##NAME, __VA_ARGS__);             \
  } while (0)

namespace hwyblas_test {
namespace {

template <typename T>
class SytrfVariantsTest : public ::testing::Test {};

using ScalarTypes =
    ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(SytrfVariantsTest, ScalarTypes);

constexpr int kCol = LAPACK_COL_MAJOR;
constexpr int kRow = LAPACK_ROW_MAJOR;

template <typename T>
std::vector<bool> Kinds() {
  if constexpr (IsComplex<T>::value) {
    return {false, true};
  } else {
    return {false};
  }
}

// A full symmetric or Hermitian n x n matrix; with zero_diagonal it forces
// 2 x 2 pivots.
template <typename T>
std::vector<T> Matrix(bool herm, int n, bool zero_diagonal) {
  std::vector<T> a = Values<T>(static_cast<size_t>(n) * n, 7 * n);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < j; ++i) {
      a[j + i * n] = herm ? Conjugate(a[i + j * n]) : a[i + j * n];
    }
    T& d = a[j + j * n];
    if (herm) d = T(RealPart(d));
    if (zero_diagonal) d = T(0);
  }
  return a;
}

// Sets the triangle that uplo does not name to NaN: it must not be read.
template <typename T>
std::vector<T> Triangle(const std::vector<T>& a, int n, char uplo) {
  std::vector<T> t = a;
  const T nan = T(std::numeric_limits<RealT<T>>::quiet_NaN());
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (uplo == 'U' ? i > j : i < j) t[i + j * n] = nan;
    }
  }
  return t;
}

// max |B - A X| / (max |A| max |X| n eps)
template <typename T>
double Residual(const std::vector<T>& a, const std::vector<T>& x,
                const std::vector<T>& b, int n, int nrhs) {
  double r = 0, an = 0, xn = 0;
  for (const T& v : a) an = std::max<double>(an, std::abs(v));
  for (const T& v : x) xn = std::max<double>(xn, std::abs(v));
  for (int k = 0; k < nrhs; ++k) {
    for (int i = 0; i < n; ++i) {
      T s = b[i + k * n];
      for (int j = 0; j < n; ++j) s -= a[i + j * n] * x[j + k * n];
      if (!(std::abs(s) <= r)) r = std::abs(s);
    }
  }
  return r / (an * xn * n * std::numeric_limits<RealT<T>>::epsilon());
}

// The inverse in the triangle uplo of inv, checked against A.
template <typename T>
void CheckInverse(bool herm, char uplo, const std::vector<T>& a,
                  const std::vector<T>& inv, int n) {
  std::vector<T> x = inv;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (uplo == 'U' ? i > j : i < j) {
        x[i + j * n] = herm ? Conjugate(inv[j + i * n]) : inv[j + i * n];
      }
    }
  }
  std::vector<T> one(static_cast<size_t>(n) * n, T(0));
  for (int i = 0; i < n; ++i) one[i + i * n] = T(1);
  EXPECT_LT(Residual(a, x, one, n, n), 30);
}

constexpr double kThreshold = 40;

TYPED_TEST(SytrfVariantsTest, FactorSolveAndInvert) {
  using T = TypeParam;
  const int nrhs = 3;
  for (const bool herm : Kinds<T>()) {
    for (const int n : {1, 2, 3, 9, 33, 70}) {
      for (const char uplo : {'U', 'L'}) {
        for (const int nb : {2, 5, 64}) {
          for (const bool zero_diagonal : {false, true}) {
            if (zero_diagonal && n == 1) continue;
            SCOPED_TRACE(testing::Message()
                         << "n=" << n << " uplo=" << uplo << " nb=" << nb
                         << " herm=" << herm << " zero=" << zero_diagonal);
            const ScopedBlockSize block(nb);
            const std::vector<T> a = Matrix<T>(herm, n, zero_diagonal);
            const std::vector<T> b =
                Values<T>(static_cast<size_t>(n) * nrhs, 5);
            const std::vector<T> tri = Triangle(a, n, uplo);
            std::vector<hwyblas_int> ipiv(n);
            std::vector<T> e(n);

            // Rook pivoting.
            std::vector<T> af = tri, x = b;
            ASSERT_EQ(SYHE(trf_rook, kCol, uplo, n, af.data(), n, ipiv.data()),
                      0);
            ASSERT_EQ(SYHE(trs_rook, kCol, uplo, n, nrhs, af.data(), n,
                           ipiv.data(), x.data(), n),
                      0);
            EXPECT_LT(Residual(a, x, b, n, nrhs), kThreshold);
            std::vector<T> inv = af, work(n);
            hwyblas_int info = -99;
            SYHE_F(tri_rook, &uplo, &n, P(inv.data()), &n, ipiv.data(),
                   P(work.data()), &info, 1);
            ASSERT_EQ(info, 0);
            CheckInverse(herm, uplo, a, inv, n);

            // The same factorization with D's off-diagonal in E.
            std::vector<T> rk = tri;
            std::vector<hwyblas_int> ipiv_rk(n);
            ASSERT_EQ(SYHE(trf_rk, kCol, uplo, n, rk.data(), n, e.data(),
                           ipiv_rk.data()),
                      0);
            x = b;
            ASSERT_EQ(SYHE(trs_3, kCol, uplo, n, nrhs, rk.data(), n, e.data(),
                           ipiv_rk.data(), x.data(), n),
                      0);
            EXPECT_LT(Residual(a, x, b, n, nrhs), kThreshold);
            inv = rk;
            ASSERT_EQ(SYHE(tri_3, kCol, uplo, n, inv.data(), n, e.data(),
                           ipiv_rk.data()),
                      0);
            CheckInverse(herm, uplo, a, inv, n);

            // Aasen.
            std::vector<T> aa = tri;
            std::vector<hwyblas_int> ipiv_aa(n);
            ASSERT_EQ(SYHE(trf_aa, kCol, uplo, n, aa.data(), n, ipiv_aa.data()),
                      0);
            x = b;
            ASSERT_EQ(SYHE(trs_aa, kCol, uplo, n, nrhs, aa.data(), n,
                           ipiv_aa.data(), x.data(), n),
                      0);
            EXPECT_LT(Residual(a, x, b, n, nrhs), kThreshold);

            // Bunch-Kaufman, then xSYTRI2 and, after xSYCONVF, xSYTRS_3.
            std::vector<T> bk = tri;
            std::vector<hwyblas_int> ipiv_bk(n);
            ASSERT_EQ(SYHE(trf, kCol, uplo, n, bk.data(), n, ipiv_bk.data()),
                      0);
            inv = bk;
            ASSERT_EQ(SYHE(tri2, kCol, uplo, n, inv.data(), n, ipiv_bk.data()),
                      0);
            CheckInverse(herm, uplo, a, inv, n);
            inv = bk;
            ASSERT_EQ(
                SYHE(tri2x, kCol, uplo, n, inv.data(), n, ipiv_bk.data(), nb),
                0);
            CheckInverse(herm, uplo, a, inv, n);
          }
        }
      }
    }
  }
}

TYPED_TEST(SytrfVariantsTest, Conversions) {
  using T = TypeParam;
  const int n = 17, nrhs = 2;
  const bool herm = false;  // For SYHE.
  for (const char uplo : {'U', 'L'}) {
    const std::vector<T> a = Matrix<T>(false, n, true);
    const std::vector<T> b = Values<T>(n * nrhs, 3);
    for (const bool rook : {false, true}) {
      SCOPED_TRACE(testing::Message() << uplo << " rook=" << rook);
      std::vector<T> f = a, e(n);
      std::vector<hwyblas_int> ipiv(n);
      if (rook) {
        ASSERT_EQ(SYHE(trf_rook, kCol, uplo, n, f.data(), n, ipiv.data()), 0);
      } else {
        ASSERT_EQ(SYHE(trf, kCol, uplo, n, f.data(), n, ipiv.data()), 0);
      }
      const std::vector<T> f0 = f;
      const std::vector<hwyblas_int> ipiv0 = ipiv;
      hwyblas_int info = -99;
      const auto convert = [&](char way) {
        if (rook) {
          HWYBLAS_CALL(T, syconvf_rook, &uplo, &way, &n, P(f.data()), &n,
                       P(e.data()), ipiv.data(), &info, 1, 1);
        } else {
          HWYBLAS_CALL(T, syconvf, &uplo, &way, &n, P(f.data()), &n,
                       P(e.data()), ipiv.data(), &info, 1, 1);
        }
        ASSERT_EQ(info, 0);
      };
      convert('C');
      // The converted factorization is the one xSYTRS_3 takes.
      std::vector<T> x = b;
      ASSERT_EQ(SYHE(trs_3, kCol, uplo, n, nrhs, f.data(), n, e.data(),
                     ipiv.data(), x.data(), n),
                0);
      EXPECT_LT(Residual(a, x, b, n, nrhs), kThreshold);
      // And the way back restores it exactly.
      convert('R');
      EXPECT_EQ(f, f0);
      EXPECT_EQ(ipiv, ipiv0);
    }
  }
}

TYPED_TEST(SytrfVariantsTest, DriversConditionAndRowMajor) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 12, nrhs = 3;
  for (const bool herm : Kinds<T>()) {
    for (const char uplo : {'U', 'L'}) {
      SCOPED_TRACE(testing::Message() << uplo << " herm=" << herm);
      const std::vector<T> a = Matrix<T>(herm, n, false);
      const std::vector<T> b = Values<T>(n * nrhs, 11);
      // The row-major form of the matrix (not symmetric storage: the
      // triangle uplo stays the same triangle).
      const std::vector<T> ar = RowMajor(a, n, n);
      std::vector<hwyblas_int> ipiv(n), ipiv_r(n);
      std::vector<T> e(n), er(n);

      std::vector<T> f = a, x = b, fr = ar, xr = RowMajor(b, n, nrhs);
      ASSERT_EQ(SYHE(sv_rk, kCol, uplo, n, nrhs, f.data(), n, e.data(),
                     ipiv.data(), x.data(), n),
                0);
      EXPECT_LT(Residual(a, x, b, n, nrhs), kThreshold);
      ASSERT_EQ(SYHE(sv_rk, kRow, uplo, n, nrhs, fr.data(), n, er.data(),
                     ipiv_r.data(), xr.data(), nrhs),
                0);
      EXPECT_EQ(xr, RowMajor(x, n, nrhs));
      EXPECT_EQ(ipiv_r, ipiv);

      // The condition estimate is an upper bound of the exact one, and close.
      R anorm = 0, rcond = -1, rcond_rook = -1;
      for (int j = 0; j < n; ++j) {
        R s = 0;
        for (int i = 0; i < n; ++i) s += std::abs(a[i + j * n]);
        anorm = std::max(anorm, s);
      }
      const R exact = DenseRcond(a, n, '1');
      ASSERT_EQ(SYHE(con_3, kCol, uplo, n, f.data(), n, e.data(), ipiv.data(),
                     anorm, &rcond),
                0);
      EXPECT_GT(rcond, exact * R(0.99));
      EXPECT_LT(rcond, exact * R(3));
      std::vector<T> g = a;
      ASSERT_EQ(SYHE(trf_rook, kCol, uplo, n, g.data(), n, ipiv.data()), 0);
      std::vector<T> work(2 * n);
      std::vector<hwyblas_int> iwork(n);
      hwyblas_int info = -99;
      if constexpr (IsComplex<T>::value) {
        if (herm) {
          HWYBLAS_CALL_COMPLEX(T, hecon_rook, &uplo, &n, P(g.data()), &n,
                               ipiv.data(), &anorm, &rcond_rook, P(work.data()),
                               &info, 1);
        } else {
          HWYBLAS_CALL_COMPLEX(T, sycon_rook, &uplo, &n, P(g.data()), &n,
                               ipiv.data(), &anorm, &rcond_rook, P(work.data()),
                               &info, 1);
        }
      } else {
        HWYBLAS_CALL_REAL(T, sycon_rook, &uplo, &n, P(g.data()), &n,
                          ipiv.data(), &anorm, &rcond_rook, P(work.data()),
                          iwork.data(), &info, 1);
      }
      ASSERT_EQ(info, 0);
      EXPECT_GT(rcond_rook, exact * R(0.99));
      EXPECT_LT(rcond_rook, exact * R(3));

      for (const bool aasen : {false, true}) {
        if (!aasen && herm) continue;  // LAPACKE has no xHESV_ROOK.
        f = a, x = b, fr = ar, xr = RowMajor(b, n, nrhs);
        const auto solve = [&](int layout, std::vector<T>& m,
                               std::vector<hwyblas_int>& p, std::vector<T>& y,
                               int ldb) -> lapack_int {
          if (aasen) {
            return SYHE(sv_aa, layout, uplo, n, nrhs, m.data(), n, p.data(),
                        y.data(), ldb);
          }
          return LK(sysv_rook, layout, uplo, n, nrhs, m.data(), n, p.data(),
                    y.data(), ldb);
        };
        ASSERT_EQ(solve(kCol, f, ipiv, x, n), 0);
        EXPECT_LT(Residual(a, x, b, n, nrhs), kThreshold);
        ASSERT_EQ(solve(kRow, fr, ipiv_r, xr, nrhs), 0);
        EXPECT_EQ(xr, RowMajor(x, n, nrhs));
      }

      // xHESV_ROOK, which has no LAPACKE function.
      if constexpr (IsComplex<T>::value) {
        if (herm) {
          f = a, x = b;
          std::vector<T> w(64 * n);
          const hwyblas_int lwork = 64 * n;
          HWYBLAS_CALL_COMPLEX(T, hesv_rook, &uplo, &n, &nrhs, P(f.data()), &n,
                               ipiv.data(), P(x.data()), &n, P(w.data()),
                               &lwork, &info, 1);
          ASSERT_EQ(info, 0);
          EXPECT_LT(Residual(a, x, b, n, nrhs), kThreshold);
        }
      }
    }
  }
}

// xSYSWAPR: P * A * P**T for the interchange of rows and columns i1 < i2.
TYPED_TEST(SytrfVariantsTest, Swapr) {
  using T = TypeParam;
  const int n = 8;
  for (const bool herm : Kinds<T>()) {
    // xHESWAPR exchanges the elements between i1 and i2 without conjugating
    // them (as LAPACK), so only real Hermitian entries permute exactly.
    std::vector<T> a = Matrix<T>(herm, n, false);
    if (herm) {
      for (T& v : a) v = T(RealPart(v));
    }
    for (const char uplo : {'U', 'L'}) {
      for (const int layout : {kCol, kRow}) {
        const int i1 = 2, i2 = 6;
        std::vector<T> b = a;
        ASSERT_EQ(SYHE(swapr, layout, uplo, n, b.data(), n, i1, i2), 0);
        const auto p = [&](int i) {
          return i == i1 - 1 ? i2 - 1 : i == i2 - 1 ? i1 - 1 : i;
        };
        for (int j = 0; j < n; ++j) {
          for (int i = 0; i < n; ++i) {
            const bool stored =
                (uplo == 'U') == (layout == kCol) ? i <= j : i >= j;
            EXPECT_EQ(b[i + j * n], stored ? a[p(i) + p(j) * n] : a[i + j * n])
                << uplo << " " << layout << " " << i << " " << j;
          }
        }
      }
    }
  }
}

TYPED_TEST(SytrfVariantsTest, SingularAndArgumentErrors) {
  using T = TypeParam;
  const bool herm = false;
  std::vector<T> a(9, T(0)), e(3), b(6, T(1)), work(100);
  std::vector<hwyblas_int> ipiv(3);
  // The zero matrix: INFO names the first zero pivot.
  EXPECT_EQ(SYHE(trf_rook, kCol, 'L', 3, a.data(), 3, ipiv.data()), 1);
  EXPECT_EQ(SYHE(trf_rk, kCol, 'L', 3, a.data(), 3, e.data(), ipiv.data()), 1);
  EXPECT_EQ(SYHE(trf_rook, kCol, 'x', 3, a.data(), 3, ipiv.data()), -2);
  EXPECT_EQ(SYHE(trf_rk, kCol, 'L', -1, a.data(), 3, e.data(), ipiv.data()),
            -3);
  EXPECT_EQ(SYHE(trf_aa, kCol, 'L', 3, a.data(), 2, ipiv.data()), -5);
  EXPECT_EQ(SYHE(trs_3, kRow, 'L', 3, 2, a.data(), 3, e.data(), ipiv.data(),
                 b.data(), 1),
            -10);
  EXPECT_EQ(SYHE(sv_aa, kRow, 'L', 3, 2, a.data(), 2, ipiv.data(), b.data(), 2),
            -6);
  EXPECT_EQ(SYHE(swapr, kRow, 'L', 3, a.data(), 2, 1, 2), -5);
  EXPECT_EQ(SYHE(tri2x, 0, 'L', 3, a.data(), 3, ipiv.data(), 2), -1);
  a[0] = T(std::numeric_limits<RealT<T>>::quiet_NaN());
  EXPECT_EQ(SYHE(trf_aa, kCol, 'L', 3, a.data(), 3, ipiv.data()), -4);

  // Workspace queries of the Aasen routines for small orders, where the real
  // and the complex routines differ.
  const auto query = [&](hwyblas_int n) {
    hwyblas_int info = -99;
    const hwyblas_int lwork = -1, ld = std::max<hwyblas_int>(1, n);
    const char uplo = 'U';
    SYHE_F(trf_aa, &uplo, &n, P(a.data()), &ld, ipiv.data(), P(work.data()),
           &lwork, &info, 1);
    EXPECT_EQ(info, 0);
    return static_cast<double>(std::real(work[0]));
  };
  EXPECT_EQ(query(0), IsComplex<T>::value ? 0 : 1);
  EXPECT_EQ(query(1), IsComplex<T>::value ? ((64 + 1) * 1) : 1);
}

// N = 0, also for the routines that the drivers do not call then: nothing is
// written. The arrays hold marks around the pointer passed (not null: the
// routines form addresses from it).
TYPED_TEST(SytrfVariantsTest, Empty) {
  using T = TypeParam;
  const T mark = T(7);
  for (const bool herm : Kinds<T>()) {
    for (const char uplo : {'U', 'L'}) {
      const hwyblas_int n = 0, ld = 1, nb = 4;
      hwyblas_int info = -99, kb = -99;
      std::vector<T> a(3, mark), e(3, mark), w(3, mark);
      std::vector<hwyblas_int> ipiv(3, 7);
      SYHE_F(tf2_rk, &uplo, &n, P(&a[1]), &ld, P(&e[1]), &ipiv[1], &info, 1);
      EXPECT_EQ(info, 0);
      SYHE_F(tf2_rook, &uplo, &n, P(&a[1]), &ld, &ipiv[1], &info, 1);
      EXPECT_EQ(info, 0);
      bool done = false;
      if constexpr (IsComplex<T>::value) {
        if (herm) {
          HWYBLAS_CALL_COMPLEX(T, lahef_rk, &uplo, &n, &nb, &kb, P(&a[1]), &ld,
                               P(&e[1]), &ipiv[1], P(&w[1]), &ld, &info, 1);
          done = true;
        }
      }
      if (!done) {
        HWYBLAS_CALL(T, lasyf_rk, &uplo, &n, &nb, &kb, P(&a[1]), &ld, P(&e[1]),
                     &ipiv[1], P(&w[1]), &ld, &info, 1);
      }
      EXPECT_EQ(info, 0);
      EXPECT_EQ(kb, 0);
      const std::vector<T> marks(3, mark);
      EXPECT_EQ(a, marks);
      EXPECT_EQ(e, marks);
      EXPECT_EQ(ipiv, std::vector<hwyblas_int>(3, 7));
    }
  }
}

// N = 0 through LAPACKE: the Aasen routines report a workspace of 0 there
// (complex) and still write WORK(1).
TYPED_TEST(SytrfVariantsTest, EmptyLapacke) {
  using T = TypeParam;
  T a[1] = {}, b[3] = {}, e[1] = {};
  hwyblas_int ipiv[1] = {};
  for (const bool herm : Kinds<T>()) {
    for (const int layout : {kCol, kRow}) {
      for (const int nrhs : {0, 2}) {
        const int ldb = layout == kCol ? 1 : std::max(1, nrhs);
        EXPECT_EQ(SYHE(sv_aa, layout, 'U', 0, nrhs, a, 1, ipiv, b, ldb), 0);
        EXPECT_EQ(SYHE(sv_rk, layout, 'U', 0, nrhs, a, 1, e, ipiv, b, ldb), 0);
        EXPECT_EQ(SYHE(trs_aa, layout, 'U', 0, nrhs, a, 1, ipiv, b, ldb), 0);
      }
      EXPECT_EQ(SYHE(trf_aa, layout, 'L', 0, a, 1, ipiv), 0);
      EXPECT_EQ(SYHE(trf_rk, layout, 'L', 0, a, 1, e, ipiv), 0);
      EXPECT_EQ(SYHE(trf_rook, layout, 'L', 0, a, 1, ipiv), 0);
      EXPECT_EQ(SYHE(tri2, layout, 'L', 0, a, 1, ipiv), 0);
    }
  }
}

}  // namespace
}  // namespace hwyblas_test
