// Shared by the tests of the solvers for band, tridiagonal and packed
// matrices: values, layouts, products and the checks of computed solutions.
#ifndef HWYBLAS_TESTS_LAPACK_SOLVER_TEST_UTIL_H_
#define HWYBLAS_TESTS_LAPACK_SOLVER_TEST_UTIL_H_

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include "gtest/gtest.h"
#include "hwyblas/lapacke.h"
#include "lapack/lapack_test_util.h"
#include "test_util.h"

// LAPACKE_?NAME for T's precision.
#define LK(NAME, ...)                                              \
  [&] {                                                            \
    if constexpr (std::is_same_v<T, float>) {                      \
      return LAPACKE_s##NAME(__VA_ARGS__);                         \
    } else if constexpr (std::is_same_v<T, double>) {              \
      return LAPACKE_d##NAME(__VA_ARGS__);                         \
    } else if constexpr (std::is_same_v<T, std::complex<float>>) { \
      return LAPACKE_c##NAME(__VA_ARGS__);                         \
    } else {                                                       \
      return LAPACKE_z##NAME(__VA_ARGS__);                         \
    }                                                              \
  }()

namespace hwyblas_test {

// A deterministic value in (-1, 1) (both parts for complex T).
template <typename T>
T Value(int i) {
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

template <typename T>
T Conjugate(T x) {
  if constexpr (IsComplex<T>::value) {
    return std::conj(x);
  } else {
    return x;
  }
}

template <typename T>
RealT<T> RealPart(T x) {
  return std::real(x);
}

// The transpose of a column-major rows x cols array: its row-major form.
template <typename T>
std::vector<T> RowMajor(const std::vector<T>& a, int rows, int cols) {
  std::vector<T> t(a.size());
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) t[i * cols + j] = a[i + j * rows];
  }
  return t;
}

template <typename T>
std::vector<T> Apply(char trans, const std::vector<T>& a, int n,
                     const std::vector<T>& x, int nrhs) {
  std::vector<T> b(static_cast<size_t>(n) * nrhs, T(0));
  for (int k = 0; k < nrhs; ++k) {
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        T aij = trans == 'N' ? a[i + j * n] : a[j + i * n];
        if (trans == 'C') aij = Conjugate(aij);
        b[i + k * n] += aij * x[j + k * n];
      }
    }
  }
  return b;
}

// The computed solutions x are close to xtrue, and the error bounds ferr and
// the backward errors berr describe them.
template <typename T>
void CheckSolution(const std::vector<T>& x, const std::vector<T>& xtrue, int n,
                   int nrhs, const std::vector<RealT<T>>& ferr,
                   const std::vector<RealT<T>>& berr, bool sharp_bound = true) {
  const double eps = Eps<T>();
  for (int k = 0; k < nrhs; ++k) {
    double err = 0, norm = 0;
    for (int i = 0; i < n; ++i) {
      err = std::max<double>(err, std::abs(x[i + k * n] - xtrue[i + k * n]));
      norm = std::max<double>(norm, std::abs(x[i + k * n]));
    }
    // Without sharp_bound (a badly scaled matrix), only the bounds are
    // checked.
    if (sharp_bound) EXPECT_LT(err / norm, 1000 * eps) << "rhs " << k;
    EXPECT_LE(err / norm, 2 * ferr[k] + 4 * eps) << "rhs " << k;
    if (sharp_bound) EXPECT_LT(ferr[k], 3000 * eps) << "rhs " << k;
    EXPECT_LT(berr[k], 8 * eps) << "rhs " << k;
  }
}

template <typename T>
RealT<T> DenseRcond(const std::vector<T>& a, int n, char norm) {
  std::vector<T> lu = a;
  std::vector<hwyblas_int> ipiv(n);
  RealT<T> rcond = 0;
  const RealT<T> anorm = LK(lange, LAPACK_COL_MAJOR, norm, n, n, lu.data(), n);
  EXPECT_EQ(LK(getrf, LAPACK_COL_MAJOR, n, n, lu.data(), n, ipiv.data()), 0);
  EXPECT_EQ(LK(gecon, LAPACK_COL_MAJOR, norm, n, lu.data(), n, anorm, &rcond),
            0);
  return rcond;
}

template <typename R>
void ExpectNear(R got, R want, double tol) {
  EXPECT_NEAR(got, want, tol * std::abs(want));
}

}  // namespace hwyblas_test

#endif  // HWYBLAS_TESTS_LAPACK_SOLVER_TEST_UTIL_H_
