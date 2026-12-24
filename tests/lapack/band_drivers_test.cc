// Tests of the band and tridiagonal routines of src/lapack/band_aux.cc,
// gbsvx.cc, gtsvx.cc, pbsvx.cc, tbrfs.cc and gbbrd.cc: norms,
// equilibration, xTBTRS, xLAGTM, the condition estimates, iterative
// refinement and expert drivers, xGBBRD, and their LAPACKE functions.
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

namespace hwyblas_test {
namespace {

constexpr int kCol = LAPACK_COL_MAJOR;
constexpr int kRow = LAPACK_ROW_MAJOR;

template <typename T>
class BandDriversTest : public ::testing::Test {};
using ScalarTypes =
    ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(BandDriversTest, ScalarTypes);

// An m x n matrix (column-major) with kl sub- and ku superdiagonals.
template <typename T>
std::vector<T> BandDense(int m, int n, int kl, int ku, int seed,
                         double shift = 0) {
  std::vector<T> a(static_cast<size_t>(m) * n, T(0));
  for (int j = 0; j < n; ++j) {
    for (int i = std::max(0, j - ku); i < std::min(m, j + kl + 1); ++i) {
      a[i + j * m] = Value<T>(seed + i + 37 * j);
      if (i == j) a[i + j * m] += T(static_cast<RealT<T>>(shift));
    }
  }
  return a;
}

// Its band storage with `top` extra rows above (kl for factorizations).
template <typename T>
std::vector<T> ToBand(const std::vector<T>& a, int m, int n, int kl, int ku,
                      int ld, int top = 0) {
  std::vector<T> ab(static_cast<size_t>(ld) * n, T(0));
  for (int j = 0; j < n; ++j) {
    for (int i = std::max(0, j - ku); i < std::min(m, j + kl + 1); ++i) {
      ab[top + ku + i - j + j * ld] = a[i + j * m];
    }
  }
  return ab;
}

// A Hermitian positive definite band matrix.
template <typename T>
std::vector<T> HpdDense(int n, int kd, int seed) {
  std::vector<T> a = BandDense<T>(n, n, kd, kd, seed);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < j; ++i) a[j + i * n] = Conjugate(a[i + j * n]);
    a[j + j * n] = T(RealPart(a[j + j * n]) + RealT<T>(3 * kd + 2));
  }
  return a;
}

TYPED_TEST(BandDriversTest, NormsMatchTheDenseNorms) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 7, kl = 2, ku = 1, ld = 5;
  const std::vector<T> a = BandDense<T>(n, n, kl, ku, 3);
  std::vector<T> ab = ToBand(a, n, n, kl, ku, ld);
  const double tol = 20 * Eps<T>();
  for (char norm : {'M', '1', 'I', 'F'}) {
    SCOPED_TRACE(norm);
    const R want = LK(lange, kCol, norm, n, n, a.data(), n);
    ExpectNear<R>(LK(langb, kCol, norm, n, kl, ku, ab.data(), ld), want, tol);
    const std::vector<T> rows = RowMajor(ab, ld, n);
    ExpectNear<R>(LK(langb, kRow, norm, n, kl, ku, rows.data(), n), want, tol);

    // Tridiagonal.
    const std::vector<T> g = BandDense<T>(n, n, 1, 1, 5);
    std::vector<T> dl, d, du;
    for (int i = 0; i < n; ++i) d.push_back(g[i + i * n]);
    for (int i = 0; i + 1 < n; ++i) {
      dl.push_back(g[i + 1 + i * n]);
      du.push_back(g[i + (i + 1) * n]);
    }
    const hwyblas_int nn = n;
    R got = 0;
    if constexpr (std::is_same_v<T, float>) {
      got = slangt_(&norm, &nn, dl.data(), d.data(), du.data(), 1);
    } else if constexpr (std::is_same_v<T, double>) {
      got = dlangt_(&norm, &nn, dl.data(), d.data(), du.data(), 1);
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
      got = clangt_(&norm, &nn, P(dl.data()), P(d.data()), P(du.data()), 1);
    } else {
      got = zlangt_(&norm, &nn, P(dl.data()), P(d.data()), P(du.data()), 1);
    }
    ExpectNear<R>(got, LK(lange, kCol, norm, n, n, g.data(), n), tol);
  }
}

TYPED_TEST(BandDriversTest, GbsvxSolvesAndEstimates) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 9, kl = 2, ku = 1, nrhs = 2, ld = 4, ldf = 6;
  const std::vector<T> a = BandDense<T>(n, n, kl, ku, 11, 4);
  const std::vector<T> xtrue = Values<T>(n * nrhs, 21);
  for (char trans : {'N', 'T', 'C'}) {
    SCOPED_TRACE(trans);
    std::vector<T> ab = ToBand(a, n, n, kl, ku, ld);
    std::vector<T> afb(ldf * n), b = Apply(trans, a, n, xtrue, nrhs);
    std::vector<T> x(n * nrhs);
    const std::vector<T> ab0 = ab, b0 = b;
    std::vector<hwyblas_int> ipiv(n);
    std::vector<R> r(n), c(n), ferr(nrhs), berr(nrhs);
    char equed = '?';
    R rcond = 0, rpivot = 0;
    ASSERT_EQ(
        LK(gbsvx, kCol, 'N', trans, n, kl, ku, nrhs, ab.data(), ld, afb.data(),
           ldf, ipiv.data(), &equed, r.data(), c.data(), b.data(), n, x.data(),
           n, &rcond, ferr.data(), berr.data(), &rpivot),
        0);
    EXPECT_EQ(equed, 'N');
    CheckSolution(x, xtrue, n, nrhs, ferr, berr);
    const char norm = trans == 'N' ? '1' : 'I';
    ExpectNear(rcond, DenseRcond(a, n, norm), 0.5);
    EXPECT_GT(rpivot, R(0.1));

    // FACT = 'F' reuses the factorization.
    std::vector<T> x2(n * nrhs);
    std::vector<R> ferr2(nrhs), berr2(nrhs);
    R rcond2 = 0;
    ASSERT_EQ(
        LK(gbsvx, kCol, 'F', trans, n, kl, ku, nrhs, ab.data(), ld, afb.data(),
           ldf, ipiv.data(), &equed, r.data(), c.data(), b.data(), n, x2.data(),
           n, &rcond2, ferr2.data(), berr2.data(), &rpivot),
        0);
    EXPECT_EQ(x, x2);
    EXPECT_EQ(rcond, rcond2);

    // Row-major gives the same results.
    std::vector<T> abr = RowMajor(ab0, ld, n), afbr(ldf * n);
    std::vector<T> br = RowMajor(b0, n, nrhs), xr(n * nrhs);
    std::vector<hwyblas_int> ipivr(n);
    ASSERT_EQ(
        LK(gbsvx, kRow, 'N', trans, n, kl, ku, nrhs, abr.data(), n, afbr.data(),
           n, ipivr.data(), &equed, r.data(), c.data(), br.data(), nrhs,
           xr.data(), nrhs, &rcond2, ferr2.data(), berr2.data(), &rpivot),
        0);
    EXPECT_EQ(xr, RowMajor(x, n, nrhs));
    EXPECT_EQ(ipivr, ipiv);
  }
}

TYPED_TEST(BandDriversTest, GbsvxEquilibratesBadlyScaledRows) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 8, kl = 1, ku = 2, nrhs = 2, ld = 4, ldf = 5;
  std::vector<T> a = BandDense<T>(n, n, kl, ku, 31, 4);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) a[i + j * n] *= R(std::pow(8.0, i - 4));
  }
  const std::vector<T> xtrue = Values<T>(n * nrhs, 41);
  std::vector<T> ab = ToBand(a, n, n, kl, ku, ld), afb(ldf * n);
  std::vector<T> b = Apply('N', a, n, xtrue, nrhs), x(n * nrhs);
  std::vector<T> abr = RowMajor(ab, ld, n), afbr(ldf * n);
  std::vector<T> br = RowMajor(b, n, nrhs), xr(n * nrhs);
  std::vector<hwyblas_int> ipiv(n);
  std::vector<R> r(n), c(n), ferr(nrhs), berr(nrhs);
  char equed = '?';
  R rcond = 0, rpivot = 0;
  ASSERT_EQ(
      LK(gbsvx, kCol, 'E', 'N', n, kl, ku, nrhs, ab.data(), ld, afb.data(), ldf,
         ipiv.data(), &equed, r.data(), c.data(), b.data(), n, x.data(), n,
         &rcond, ferr.data(), berr.data(), &rpivot),
      0);
  EXPECT_TRUE(equed == 'R' || equed == 'B') << equed;
  CheckSolution(x, xtrue, n, nrhs, ferr, berr);
  // Row-major: the equilibrated B is copied back as in column-major layout.
  ASSERT_EQ(
      LK(gbsvx, kRow, 'E', 'N', n, kl, ku, nrhs, abr.data(), n, afbr.data(), n,
         ipiv.data(), &equed, r.data(), c.data(), br.data(), nrhs, xr.data(),
         nrhs, &rcond, ferr.data(), berr.data(), &rpivot),
      0);
  EXPECT_EQ(br, RowMajor(b, n, nrhs));
  EXPECT_EQ(xr, RowMajor(x, n, nrhs));
}

TYPED_TEST(BandDriversTest, GtsvxSolvesAndEstimates) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 9, nrhs = 2;
  const std::vector<T> a = BandDense<T>(n, n, 1, 1, 51, 3);
  const std::vector<T> xtrue = Values<T>(n * nrhs, 61);
  std::vector<T> dl, d, du;
  for (int i = 0; i < n; ++i) d.push_back(a[i + i * n]);
  for (int i = 0; i + 1 < n; ++i) {
    dl.push_back(a[i + 1 + i * n]);
    du.push_back(a[i + (i + 1) * n]);
  }
  for (char trans : {'N', 'T', 'C'}) {
    SCOPED_TRACE(trans);
    const std::vector<T> b = Apply(trans, a, n, xtrue, nrhs);
    std::vector<T> x(n * nrhs), dlf(n - 1), df(n), duf(n - 1), du2(n - 2);
    std::vector<hwyblas_int> ipiv(n);
    std::vector<R> ferr(nrhs), berr(nrhs);
    R rcond = 0;
    ASSERT_EQ(
        LK(gtsvx, kCol, 'N', trans, n, nrhs, dl.data(), d.data(), du.data(),
           dlf.data(), df.data(), duf.data(), du2.data(), ipiv.data(), b.data(),
           n, x.data(), n, &rcond, ferr.data(), berr.data()),
        0);
    CheckSolution(x, xtrue, n, nrhs, ferr, berr);
    ExpectNear(rcond, DenseRcond(a, n, trans == 'N' ? '1' : 'I'), 0.5);

    const std::vector<T> br = RowMajor(b, n, nrhs);
    std::vector<T> xr(n * nrhs);
    ASSERT_EQ(
        LK(gtsvx, kRow, 'F', trans, n, nrhs, dl.data(), d.data(), du.data(),
           dlf.data(), df.data(), duf.data(), du2.data(), ipiv.data(),
           br.data(), nrhs, xr.data(), nrhs, &rcond, ferr.data(), berr.data()),
        0);
    EXPECT_EQ(xr, RowMajor(x, n, nrhs));
  }
}

TYPED_TEST(BandDriversTest, PtsvxSolvesAndEstimates) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 9, nrhs = 2;
  const std::vector<T> a = HpdDense<T>(n, 1, 71);
  const std::vector<T> xtrue = Values<T>(n * nrhs, 81);
  const std::vector<T> b = Apply('N', a, n, xtrue, nrhs);
  std::vector<R> d, df(n), ferr(nrhs), berr(nrhs);
  std::vector<T> e, ef(n - 1), x(n * nrhs);
  for (int i = 0; i < n; ++i) d.push_back(RealPart(a[i + i * n]));
  for (int i = 0; i + 1 < n; ++i) e.push_back(a[i + 1 + i * n]);
  R rcond = 0;
  ASSERT_EQ(
      LK(ptsvx, kCol, 'N', n, nrhs, d.data(), e.data(), df.data(), ef.data(),
         b.data(), n, x.data(), n, &rcond, ferr.data(), berr.data()),
      0);
  CheckSolution(x, xtrue, n, nrhs, ferr, berr);
  ExpectNear(rcond, DenseRcond(a, n, '1'), 0.5);

  const std::vector<T> br = RowMajor(b, n, nrhs);
  std::vector<T> xr(n * nrhs);
  ASSERT_EQ(
      LK(ptsvx, kRow, 'F', n, nrhs, d.data(), e.data(), df.data(), ef.data(),
         br.data(), nrhs, xr.data(), nrhs, &rcond, ferr.data(), berr.data()),
      0);
  EXPECT_EQ(xr, RowMajor(x, n, nrhs));

  // A matrix that is not positive definite.
  d[3] = R(-1);
  EXPECT_EQ(
      LK(ptsvx, kCol, 'N', n, nrhs, d.data(), e.data(), df.data(), ef.data(),
         b.data(), n, x.data(), n, &rcond, ferr.data(), berr.data()),
      4);
  EXPECT_EQ(rcond, R(0));
}

TYPED_TEST(BandDriversTest, PbsvxSolvesAndEstimates) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 9, kd = 2, nrhs = 2, ld = 3;
  const std::vector<T> a = HpdDense<T>(n, kd, 91);
  const std::vector<T> xtrue = Values<T>(n * nrhs, 101);
  for (char uplo : {'U', 'L'}) {
    for (char fact : {'N', 'E'}) {
      SCOPED_TRACE(std::string() + uplo + fact);
      // For FACT = 'E', a symmetric scaling that the driver should undo.
      std::vector<T> as = a;
      if (fact == 'E') {
        for (int j = 0; j < n; ++j) {
          for (int i = 0; i < n; ++i) {
            as[i + j * n] *= R(std::pow(8.0, i - 4) * std::pow(8.0, j - 4));
          }
        }
      }
      std::vector<T> ab = uplo == 'U' ? ToBand(as, n, n, 0, kd, ld)
                                      : ToBand(as, n, n, kd, 0, ld);
      std::vector<T> afb(ld * n), b = Apply('N', as, n, xtrue, nrhs);
      std::vector<T> x(n * nrhs);
      std::vector<T> abr = RowMajor(ab, ld, n), afbr(ld * n);
      std::vector<T> br = RowMajor(b, n, nrhs), xr(n * nrhs);
      std::vector<R> s(n), ferr(nrhs), berr(nrhs);
      char equed = '?';
      R rcond = 0;
      ASSERT_EQ(LK(pbsvx, kCol, fact, uplo, n, kd, nrhs, ab.data(), ld,
                   afb.data(), ld, &equed, s.data(), b.data(), n, x.data(), n,
                   &rcond, ferr.data(), berr.data()),
                0);
      EXPECT_EQ(equed, fact == 'E' ? 'Y' : 'N');
      // After equilibration, the bound is divided by SCOND (here about
      // 1e-7), as in LAPACK.
      CheckSolution(x, xtrue, n, nrhs, ferr, berr, fact == 'N');
      if (fact == 'N') ExpectNear(rcond, DenseRcond(a, n, '1'), 0.5);
      ASSERT_EQ(LK(pbsvx, kRow, fact, uplo, n, kd, nrhs, abr.data(), n,
                   afbr.data(), n, &equed, s.data(), br.data(), nrhs, xr.data(),
                   nrhs, &rcond, ferr.data(), berr.data()),
                0);
      EXPECT_EQ(xr, RowMajor(x, n, nrhs));
    }
  }
}

TYPED_TEST(BandDriversTest, TriangularBandSolveBoundsAndCondition) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 9, kd = 2, nrhs = 2, ld = 3;
  const std::vector<T> xtrue = Values<T>(n * nrhs, 111);
  for (char uplo : {'U', 'L'}) {
    for (char diag : {'N', 'U'}) {
      std::vector<T> a = uplo == 'U' ? BandDense<T>(n, n, 0, kd, 121, 4)
                                     : BandDense<T>(n, n, kd, 0, 121, 4);
      std::vector<T> ab =
          uplo == 'U' ? ToBand(a, n, n, 0, kd, ld) : ToBand(a, n, n, kd, 0, ld);
      if (diag == 'U') {
        // The diagonal is not referenced; the elements off it are made
        // small to keep the matrix well conditioned.
        for (T& v : ab) v *= R(0.25);
        for (T& v : a) v *= R(0.25);
        for (int i = 0; i < n; ++i) a[i + i * n] = T(1);
      }
      for (char trans : {'N', 'T', 'C'}) {
        SCOPED_TRACE(std::string() + uplo + diag + trans);
        const std::vector<T> b = Apply(trans, a, n, xtrue, nrhs);
        std::vector<T> x = b;
        ASSERT_EQ(LK(tbtrs, kCol, uplo, trans, diag, n, kd, nrhs, ab.data(), ld,
                     x.data(), n),
                  0);
        std::vector<R> ferr(nrhs), berr(nrhs);
        ASSERT_EQ(LK(tbrfs, kCol, uplo, trans, diag, n, kd, nrhs, ab.data(), ld,
                     b.data(), n, x.data(), n, ferr.data(), berr.data()),
                  0);
        CheckSolution(x, xtrue, n, nrhs, ferr, berr);
        const std::vector<T> abr = RowMajor(ab, ld, n);
        std::vector<T> xr = RowMajor(b, n, nrhs);
        ASSERT_EQ(LK(tbtrs, kRow, uplo, trans, diag, n, kd, nrhs, abr.data(), n,
                     xr.data(), nrhs),
                  0);
        EXPECT_EQ(xr, RowMajor(x, n, nrhs));
      }
      for (char norm : {'1', 'I'}) {
        R rcond = 0, dense = 0;
        ASSERT_EQ(
            LK(tbcon, kCol, norm, uplo, diag, n, kd, ab.data(), ld, &rcond), 0);
        ASSERT_EQ(LK(trcon, kCol, norm, uplo, diag, n, a.data(), n, &dense), 0);
        ExpectNear(rcond, dense, 0.5);
      }
    }
  }
  // A zero on the diagonal.
  std::vector<T> ab(ld * n, T(1)), x(n, T(1));
  ab[kd + 4 * ld] = T(0);
  EXPECT_EQ(
      LK(tbtrs, kCol, 'U', 'N', 'N', n, kd, 1, ab.data(), ld, x.data(), n), 5);
}

TYPED_TEST(BandDriversTest, GbbrdReducesToBidiagonalForm) {
  using T = TypeParam;
  using R = RealT<T>;
  struct Shape {
    int m, n, kl, ku;
  };
  for (const Shape& s :
       {Shape{8, 8, 2, 3}, Shape{9, 6, 3, 1}, Shape{6, 9, 1, 3},
        Shape{7, 7, 3, 0}, Shape{7, 7, 0, 2}, Shape{6, 8, 0, 1},
        Shape{8, 6, 1, 0}, Shape{5, 5, 0, 0}}) {
    SCOPED_TRACE(std::to_string(s.m) + "x" + std::to_string(s.n) + " kl " +
                 std::to_string(s.kl) + " ku " + std::to_string(s.ku));
    const int m = s.m, n = s.n, k = std::min(m, n), ncc = 2;
    const int ld = s.kl + s.ku + 1;
    const std::vector<T> a = BandDense<T>(m, n, s.kl, s.ku, 131);
    std::vector<T> ab = ToBand(a, m, n, s.kl, s.ku, ld);
    const std::vector<T> ab0 = ab, c0 = Values<T>(m * ncc, 141);
    std::vector<T> q(m * m), pt(n * n), c = c0;
    std::vector<R> d(k), e(k);
    ASSERT_EQ(LK(gbbrd, kCol, 'B', m, n, ncc, s.kl, s.ku, ab.data(), ld,
                 d.data(), e.data(), q.data(), m, pt.data(), n, c.data(), m),
              0);
    Dense<T> qd = ToDense(q, m, m, m), ptd = ToDense(pt, n, n, n);
    Dense<T> bd(m, n);
    for (int i = 0; i < k; ++i) bd(i, i) = d[i];
    for (int i = 0; i + 1 < k; ++i) bd(i, i + 1) = e[i];
    EXPECT_LT(OrthogonalityRatio(qd), kLapackThreshold);
    EXPECT_LT(OrthogonalityRatio(ptd), kLapackThreshold);
    EXPECT_LT(ResidualRatio<T>(ToDense(a, m, n, m), Mul(Mul(qd, bd), ptd),
                               std::max(m, n)),
              kLapackThreshold);
    EXPECT_LT(ResidualRatio<T>(Mul(Adjoint(qd), ToDense(c0, m, ncc, m)),
                               ToDense(c, m, ncc, m), m),
              kLapackThreshold);

    std::vector<T> abr = RowMajor(ab0, ld, n), qr(m * m), ptr(n * n);
    std::vector<T> cr = RowMajor(c0, m, ncc);
    std::vector<R> dr(k), er(k);
    ASSERT_EQ(
        LK(gbbrd, kRow, 'B', m, n, ncc, s.kl, s.ku, abr.data(), n, dr.data(),
           er.data(), qr.data(), m, ptr.data(), n, cr.data(), ncc),
        0);
    EXPECT_EQ(dr, d);
    EXPECT_EQ(qr, RowMajor(q, m, m));
    EXPECT_EQ(ptr, RowMajor(pt, n, n));
    EXPECT_EQ(cr, RowMajor(c, m, ncc));
  }
}

TYPED_TEST(BandDriversTest, EquilibrationMatchesTheDenseRoutines) {
  using T = TypeParam;
  using R = RealT<T>;
  const int n = 7, kl = 2, ku = 1, ld = 4;
  std::vector<T> a = BandDense<T>(n, n, kl, ku, 151, 3);
  const std::vector<T> ab = ToBand(a, n, n, kl, ku, ld);
  std::vector<R> r(n), c(n), r2(n), c2(n);
  R rowcnd = 0, colcnd = 0, amax = 0, rowcnd2 = 0, colcnd2 = 0, amax2 = 0;
  ASSERT_EQ(LK(gbequ, kCol, n, n, kl, ku, ab.data(), ld, r.data(), c.data(),
               &rowcnd, &colcnd, &amax),
            0);
  ASSERT_EQ(LK(geequ, kCol, n, n, a.data(), n, r2.data(), c2.data(), &rowcnd2,
               &colcnd2, &amax2),
            0);
  EXPECT_EQ(r, r2);
  EXPECT_EQ(c, c2);
  EXPECT_EQ(amax, amax2);

  const std::vector<T> h = HpdDense<T>(n, 2, 161);
  const std::vector<T> hb = ToBand(h, n, n, 0, 2, 3);
  R scond = 0, scond2 = 0;
  ASSERT_EQ(LK(pbequ, kCol, 'U', n, 2, hb.data(), 3, r.data(), &scond, &amax),
            0);
  ASSERT_EQ(LK(poequ, kCol, n, h.data(), n, r2.data(), &scond2, &amax2), 0);
  EXPECT_EQ(r, r2);
  EXPECT_EQ(scond, scond2);
}

TYPED_TEST(BandDriversTest, ArgumentErrors) {
  using T = TypeParam;
  using R = RealT<T>;
  ErrorCapture errors;
  std::vector<T> ab(64, T(1)), b(16, T(1));
  R rcond = 0;
  EXPECT_EQ(LK(tbtrs, kCol, 'X', 'N', 'N', 4, 1, 1, ab.data(), 2, b.data(), 4),
            -2);
  EXPECT_EQ(LK(tbtrs, kRow, 'U', 'N', 'N', 4, 1, 1, ab.data(), 3, b.data(), 1),
            -9);
  EXPECT_EQ(LK(tbcon, kCol, '1', 'U', 'N', 4, 2, ab.data(), 2, &rcond), -8);
  // Real xPTRFS has no UPLO: its argument positions are one less.
  std::vector<R> d(4, R(4)), ferr(1), berr(1);
  if constexpr (IsComplex<T>::value) {
    EXPECT_EQ(LK(ptrfs, kCol, 'U', -1, 1, d.data(), ab.data(), d.data(),
                 ab.data(), b.data(), 4, b.data(), 4, ferr.data(), berr.data()),
              -3);
    EXPECT_EQ(LK(ptrfs, kCol, 'U', 4, 1, d.data(), ab.data(), d.data(),
                 ab.data(), b.data(), 3, b.data(), 4, ferr.data(), berr.data()),
              -10);
  } else {
    EXPECT_EQ(LK(ptrfs, kCol, -1, 1, d.data(), ab.data(), d.data(), ab.data(),
                 b.data(), 4, b.data(), 4, ferr.data(), berr.data()),
              -2);
    EXPECT_EQ(LK(ptrfs, kCol, 4, 1, d.data(), ab.data(), d.data(), ab.data(),
                 b.data(), 3, b.data(), 4, ferr.data(), berr.data()),
              -9);
  }
  EXPECT_EQ(LK(langb, 0, 'M', 4, 1, 1, ab.data(), 3), R(-1));
  EXPECT_EQ(LK(langb, kRow, 'M', 4, 1, 1, ab.data(), 3), R(-7));
}

// LAPACKE_xGTCON and xPTCON have no matrix_layout: INFO is the argument's
// position (-1 is the first), as in the reference.
TEST(BandDriversArgumentTest, InfoOfTheFunctionsWithoutALayout) {
  double d[3] = {4, 4, 4}, e[2] = {1, 1}, du2[1] = {0}, rcond = 0;
  hwyblas_int ipiv[3] = {1, 2, 3};
  EXPECT_EQ(LAPACKE_dgtcon('X', 3, e, d, e, du2, ipiv, 1.0, &rcond), -1);
  EXPECT_EQ(LAPACKE_dgtcon('1', -1, e, d, e, du2, ipiv, 1.0, &rcond), -2);
  EXPECT_EQ(LAPACKE_dptcon(-1, d, e, 1.0, &rcond), -1);
}

}  // namespace
}  // namespace hwyblas_test
