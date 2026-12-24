// Norms, scaling and small computations for band and tridiagonal matrices:
// xLANGB, xLANSB / xLANHB, xLANTB, xLANGT, xLANHT (complex; xLANST is in
// steqr.cc), xLAQGB, xLAQSB / xLAQHB, xGBEQU, xPBEQU, xTBTRS and xLAGTM.
//
// Derived from LAPACK 3.12.1, Copyright (c) 1992-2023 The University of
// Tennessee and The University of Tennessee Research Foundation, The
// University of California Berkeley, and The University of Colorado Denver.
// Modified BSD license, see LICENSE-LAPACK.
#include <cmath>
#include <complex>

#include "hwyblas/lapack.h"
#include "src/lapack/blas.h"
#include "src/lapack/lapack_common.h"
#include "src/lapack/lapack_routines.h"

namespace hwyblas {
namespace lapack {

template <typename T>
RealT<T> Langb(char norm, blasint n, blasint kl, blasint ku, const T* ab,
               blasint ldab, RealT<T>* work) {
  using R = RealT<T>;

  const R one = R(1);
  const R zero = R(0);
  const Matrix<const T> AB(ab, ldab);
  const Vector<R> WORK(work);
  blasint i, j, k, l;
  R scale, sum, temp, value = R(0);
  if (n == 0) {
    value = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    value = zero;
    for (j = 1; j <= n; ++j) {
      for (i = Max<blasint>(ku + 2 - j, 1);
           i <= Min<blasint>(n + ku + 1 - j, kl + ku + 1); ++i) {
        temp = std::abs(AB(i, j));
        if (value < temp || std::isnan(temp)) value = temp;
      }
    }
  } else if ((Lsame(norm, 'O')) || (norm == '1')) {
    // Find norm1(A).
    value = zero;
    for (j = 1; j <= n; ++j) {
      sum = zero;
      for (i = Max<blasint>(ku + 2 - j, 1);
           i <= Min<blasint>(n + ku + 1 - j, kl + ku + 1); ++i) {
        sum = sum + std::abs(AB(i, j));
      }
      if (value < sum || std::isnan(sum)) value = sum;
    }
  } else if (Lsame(norm, 'I')) {
    // Find normI(A).
    for (i = 1; i <= n; ++i) {
      WORK(i) = zero;
    }
    for (j = 1; j <= n; ++j) {
      k = ku + 1 - j;
      for (i = Max<blasint>(1, j - ku); i <= Min<blasint>(n, j + kl); ++i) {
        WORK(i) = WORK(i) + std::abs(AB(k + i, j));
      }
    }
    value = zero;
    for (i = 1; i <= n; ++i) {
      temp = WORK(i);
      if (value < temp || std::isnan(temp)) value = temp;
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    scale = zero;
    sum = one;
    for (j = 1; j <= n; ++j) {
      l = Max<blasint>(1, j - ku);
      k = ku + 1 - j + l;
      Lassq(Min<blasint>(n, j + kl) - l + 1, AB.ptr(k, j), 1, &scale, &sum);
    }
    value = scale * std::sqrt(sum);
  }
  return value;
}

template <typename T>
RealT<T> Lansb(char norm, char uplo, blasint n, blasint k, const T* ab,
               blasint ldab, RealT<T>* work) {
  using R = RealT<T>;

  const R one = R(1);
  const R zero = R(0);
  const Matrix<const T> AB(ab, ldab);
  const Vector<R> WORK(work);
  blasint i, j, l;
  R absa, scale, sum, value = R(0);
  if (n == 0) {
    value = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    value = zero;
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        for (i = Max<blasint>(k + 2 - j, 1); i <= k + 1; ++i) {
          sum = std::abs(AB(i, j));
          if (value < sum || std::isnan(sum)) value = sum;
        }
      }
    } else {
      for (j = 1; j <= n; ++j) {
        for (i = 1; i <= Min<blasint>(n + 1 - j, k + 1); ++i) {
          sum = std::abs(AB(i, j));
          if (value < sum || std::isnan(sum)) value = sum;
        }
      }
    }
  } else if ((Lsame(norm, 'I')) || (Lsame(norm, 'O')) || (norm == '1')) {
    // Find normI(A) ( = norm1(A), since A is symmetric).
    value = zero;
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        sum = zero;
        l = k + 1 - j;
        for (i = Max<blasint>(1, j - k); i <= j - 1; ++i) {
          absa = std::abs(AB(l + i, j));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
        }
        WORK(j) = sum + std::abs(AB(k + 1, j));
      }
      for (i = 1; i <= n; ++i) {
        sum = WORK(i);
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      for (i = 1; i <= n; ++i) {
        WORK(i) = zero;
      }
      for (j = 1; j <= n; ++j) {
        sum = WORK(j) + std::abs(AB(1, j));
        l = 1 - j;
        for (i = j + 1; i <= Min<blasint>(n, j + k); ++i) {
          absa = std::abs(AB(l + i, j));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
        }
        if (value < sum || std::isnan(sum)) value = sum;
      }
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    scale = zero;
    sum = one;
    if (k > 0) {
      if (Lsame(uplo, 'U')) {
        for (j = 2; j <= n; ++j) {
          Lassq(Min<blasint>(j - 1, k), AB.ptr(Max<blasint>(k + 2 - j, 1), j),
                1, &scale, &sum);
        }
        l = k + 1;
      } else {
        for (j = 1; j <= n - 1; ++j) {
          Lassq(Min<blasint>(n - j, k), AB.ptr(2, j), 1, &scale, &sum);
        }
        l = 1;
      }
      sum = 2 * sum;
    } else {
      l = 1;
    }
    Lassq(n, AB.ptr(l, 1), ldab, &scale, &sum);
    value = scale * std::sqrt(sum);
  }
  return value;
}

template <typename T>
RealT<T> Lanhb(char norm, char uplo, blasint n, blasint k, const T* ab,
               blasint ldab, RealT<T>* work) {
  using R = RealT<T>;

  const R one = R(1);
  const R zero = R(0);
  const Matrix<const T> AB(ab, ldab);
  const Vector<R> WORK(work);
  blasint i, j, l;
  R absa, scale, sum, value = R(0);
  if (n == 0) {
    value = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    value = zero;
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        for (i = Max<blasint>(k + 2 - j, 1); i <= k; ++i) {
          sum = std::abs(AB(i, j));
          if (value < sum || std::isnan(sum)) value = sum;
        }
        sum = std::abs(std::real(AB(k + 1, j)));
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      for (j = 1; j <= n; ++j) {
        sum = std::abs(std::real(AB(1, j)));
        if (value < sum || std::isnan(sum)) value = sum;
        for (i = 2; i <= Min<blasint>(n + 1 - j, k + 1); ++i) {
          sum = std::abs(AB(i, j));
          if (value < sum || std::isnan(sum)) value = sum;
        }
      }
    }
  } else if ((Lsame(norm, 'I')) || (Lsame(norm, 'O')) || (norm == '1')) {
    // Find normI(A) ( = norm1(A), since A is hermitian).
    value = zero;
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        sum = zero;
        l = k + 1 - j;
        for (i = Max<blasint>(1, j - k); i <= j - 1; ++i) {
          absa = std::abs(AB(l + i, j));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
        }
        WORK(j) = sum + std::abs(std::real(AB(k + 1, j)));
      }
      for (i = 1; i <= n; ++i) {
        sum = WORK(i);
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      for (i = 1; i <= n; ++i) {
        WORK(i) = zero;
      }
      for (j = 1; j <= n; ++j) {
        sum = WORK(j) + std::abs(std::real(AB(1, j)));
        l = 1 - j;
        for (i = j + 1; i <= Min<blasint>(n, j + k); ++i) {
          absa = std::abs(AB(l + i, j));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
        }
        if (value < sum || std::isnan(sum)) value = sum;
      }
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    scale = zero;
    sum = one;
    if (k > 0) {
      if (Lsame(uplo, 'U')) {
        for (j = 2; j <= n; ++j) {
          Lassq(Min<blasint>(j - 1, k), AB.ptr(Max<blasint>(k + 2 - j, 1), j),
                1, &scale, &sum);
        }
        l = k + 1;
      } else {
        for (j = 1; j <= n - 1; ++j) {
          Lassq(Min<blasint>(n - j, k), AB.ptr(2, j), 1, &scale, &sum);
        }
        l = 1;
      }
      sum = 2 * sum;
    } else {
      l = 1;
    }
    for (j = 1; j <= n; ++j) {
      if (std::real(AB(l, j)) != zero) {
        absa = std::abs(std::real(AB(l, j)));
        if (scale < absa) {
          sum = one + sum * ((scale / absa) * (scale / absa));
          scale = absa;
        } else {
          sum = sum + ((absa / scale) * (absa / scale));
        }
      }
    }
    value = scale * std::sqrt(sum);
  }
  return value;
}

template <typename T>
RealT<T> Lantb(char norm, char uplo, char diag, blasint n, blasint k,
               const T* ab, blasint ldab, RealT<T>* work) {
  using R = RealT<T>;

  const R one = R(1);
  const R zero = R(0);
  const Matrix<const T> AB(ab, ldab);
  const Vector<R> WORK(work);
  blasint i, j, l;
  bool udiag;
  R scale, sum, value = R(0);
  if (n == 0) {
    value = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    if (Lsame(diag, 'U')) {
      value = one;
      if (Lsame(uplo, 'U')) {
        for (j = 1; j <= n; ++j) {
          for (i = Max<blasint>(k + 2 - j, 1); i <= k; ++i) {
            sum = std::abs(AB(i, j));
            if (value < sum || std::isnan(sum)) value = sum;
          }
        }
      } else {
        for (j = 1; j <= n; ++j) {
          for (i = 2; i <= Min<blasint>(n + 1 - j, k + 1); ++i) {
            sum = std::abs(AB(i, j));
            if (value < sum || std::isnan(sum)) value = sum;
          }
        }
      }
    } else {
      value = zero;
      if (Lsame(uplo, 'U')) {
        for (j = 1; j <= n; ++j) {
          for (i = Max<blasint>(k + 2 - j, 1); i <= k + 1; ++i) {
            sum = std::abs(AB(i, j));
            if (value < sum || std::isnan(sum)) value = sum;
          }
        }
      } else {
        for (j = 1; j <= n; ++j) {
          for (i = 1; i <= Min<blasint>(n + 1 - j, k + 1); ++i) {
            sum = std::abs(AB(i, j));
            if (value < sum || std::isnan(sum)) value = sum;
          }
        }
      }
    }
  } else if ((Lsame(norm, 'O')) || (norm == '1')) {
    // Find norm1(A).
    value = zero;
    udiag = Lsame(diag, 'U');
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        if (udiag) {
          sum = one;
          for (i = Max<blasint>(k + 2 - j, 1); i <= k; ++i) {
            sum = sum + std::abs(AB(i, j));
          }
        } else {
          sum = zero;
          for (i = Max<blasint>(k + 2 - j, 1); i <= k + 1; ++i) {
            sum = sum + std::abs(AB(i, j));
          }
        }
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      for (j = 1; j <= n; ++j) {
        if (udiag) {
          sum = one;
          for (i = 2; i <= Min<blasint>(n + 1 - j, k + 1); ++i) {
            sum = sum + std::abs(AB(i, j));
          }
        } else {
          sum = zero;
          for (i = 1; i <= Min<blasint>(n + 1 - j, k + 1); ++i) {
            sum = sum + std::abs(AB(i, j));
          }
        }
        if (value < sum || std::isnan(sum)) value = sum;
      }
    }
  } else if (Lsame(norm, 'I')) {
    // Find normI(A).
    value = zero;
    if (Lsame(uplo, 'U')) {
      if (Lsame(diag, 'U')) {
        for (i = 1; i <= n; ++i) {
          WORK(i) = one;
        }
        for (j = 1; j <= n; ++j) {
          l = k + 1 - j;
          for (i = Max<blasint>(1, j - k); i <= j - 1; ++i) {
            WORK(i) = WORK(i) + std::abs(AB(l + i, j));
          }
        }
      } else {
        for (i = 1; i <= n; ++i) {
          WORK(i) = zero;
        }
        for (j = 1; j <= n; ++j) {
          l = k + 1 - j;
          for (i = Max<blasint>(1, j - k); i <= j; ++i) {
            WORK(i) = WORK(i) + std::abs(AB(l + i, j));
          }
        }
      }
    } else {
      if (Lsame(diag, 'U')) {
        for (i = 1; i <= n; ++i) {
          WORK(i) = one;
        }
        for (j = 1; j <= n; ++j) {
          l = 1 - j;
          for (i = j + 1; i <= Min<blasint>(n, j + k); ++i) {
            WORK(i) = WORK(i) + std::abs(AB(l + i, j));
          }
        }
      } else {
        for (i = 1; i <= n; ++i) {
          WORK(i) = zero;
        }
        for (j = 1; j <= n; ++j) {
          l = 1 - j;
          for (i = j; i <= Min<blasint>(n, j + k); ++i) {
            WORK(i) = WORK(i) + std::abs(AB(l + i, j));
          }
        }
      }
    }
    for (i = 1; i <= n; ++i) {
      sum = WORK(i);
      if (value < sum || std::isnan(sum)) value = sum;
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    if (Lsame(uplo, 'U')) {
      if (Lsame(diag, 'U')) {
        scale = one;
        sum = n;
        if (k > 0) {
          for (j = 2; j <= n; ++j) {
            Lassq(Min<blasint>(j - 1, k), AB.ptr(Max<blasint>(k + 2 - j, 1), j),
                  1, &scale, &sum);
          }
        }
      } else {
        scale = zero;
        sum = one;
        for (j = 1; j <= n; ++j) {
          Lassq(Min<blasint>(j, k + 1), AB.ptr(Max<blasint>(k + 2 - j, 1), j),
                1, &scale, &sum);
        }
      }
    } else {
      if (Lsame(diag, 'U')) {
        scale = one;
        sum = n;
        if (k > 0) {
          for (j = 1; j <= n - 1; ++j) {
            Lassq(Min<blasint>(n - j, k), AB.ptr(2, j), 1, &scale, &sum);
          }
        }
      } else {
        scale = zero;
        sum = one;
        for (j = 1; j <= n; ++j) {
          Lassq(Min<blasint>(n - j + 1, k + 1), AB.ptr(1, j), 1, &scale, &sum);
        }
      }
    }
    value = scale * std::sqrt(sum);
  }
  return value;
}

template <typename T>
RealT<T> Langt(char norm, blasint n, const T* dl, const T* d, const T* du) {
  using R = RealT<T>;

  const R one = R(1);
  const R zero = R(0);
  const Vector<const T> D(d);
  const Vector<const T> DL(dl);
  const Vector<const T> DU(du);
  blasint i;
  R anorm = R(0), scale, sum, temp;
  if (n <= 0) {
    anorm = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    anorm = std::abs(D(n));
    for (i = 1; i <= n - 1; ++i) {
      if (anorm < std::abs(DL(i)) || std::isnan(std::abs(DL(i))))
        anorm = std::abs(DL(i));
      if (anorm < std::abs(D(i)) || std::isnan(std::abs(D(i))))
        anorm = std::abs(D(i));
      if (anorm < std::abs(DU(i)) || std::isnan(std::abs(DU(i))))
        anorm = std::abs(DU(i));
    }
  } else if (Lsame(norm, 'O') || norm == '1') {
    // Find norm1(A).
    if (n == 1) {
      anorm = std::abs(D(1));
    } else {
      anorm = std::abs(D(1)) + std::abs(DL(1));
      temp = std::abs(D(n)) + std::abs(DU(n - 1));
      if (anorm < temp || std::isnan(temp)) anorm = temp;
      for (i = 2; i <= n - 1; ++i) {
        temp = std::abs(D(i)) + std::abs(DL(i)) + std::abs(DU(i - 1));
        if (anorm < temp || std::isnan(temp)) anorm = temp;
      }
    }
  } else if (Lsame(norm, 'I')) {
    // Find normI(A).
    if (n == 1) {
      anorm = std::abs(D(1));
    } else {
      anorm = std::abs(D(1)) + std::abs(DU(1));
      temp = std::abs(D(n)) + std::abs(DL(n - 1));
      if (anorm < temp || std::isnan(temp)) anorm = temp;
      for (i = 2; i <= n - 1; ++i) {
        temp = std::abs(D(i)) + std::abs(DU(i)) + std::abs(DL(i - 1));
        if (anorm < temp || std::isnan(temp)) anorm = temp;
      }
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    scale = zero;
    sum = one;
    Lassq(n, d, 1, &scale, &sum);
    if (n > 1) {
      Lassq(n - 1, dl, 1, &scale, &sum);
      Lassq(n - 1, du, 1, &scale, &sum);
    }
    anorm = scale * std::sqrt(sum);
  }
  return anorm;
}

template <typename T>
RealT<T> Lanht(char norm, blasint n, const RealT<T>* d, const T* e) {
  using R = RealT<T>;

  const R one = R(1);
  const R zero = R(0);
  const Vector<const R> D(d);
  const Vector<const T> E(e);
  blasint i;
  R anorm = R(0), scale, sum;
  if (n <= 0) {
    anorm = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    anorm = std::abs(D(n));
    for (i = 1; i <= n - 1; ++i) {
      sum = std::abs(D(i));
      if (anorm < sum || std::isnan(sum)) anorm = sum;
      sum = std::abs(E(i));
      if (anorm < sum || std::isnan(sum)) anorm = sum;
    }
  } else if (Lsame(norm, 'O') || norm == '1' || Lsame(norm, 'I')) {
    // Find norm1(A).
    if (n == 1) {
      anorm = std::abs(D(1));
    } else {
      anorm = std::abs(D(1)) + std::abs(E(1));
      sum = std::abs(E(n - 1)) + std::abs(D(n));
      if (anorm < sum || std::isnan(sum)) anorm = sum;
      for (i = 2; i <= n - 1; ++i) {
        sum = std::abs(D(i)) + std::abs(E(i)) + std::abs(E(i - 1));
        if (anorm < sum || std::isnan(sum)) anorm = sum;
      }
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    scale = zero;
    sum = one;
    if (n > 1) {
      Lassq(n - 1, e, 1, &scale, &sum);
      sum = 2 * sum;
    }
    Lassq<R>(n, d, 1, &scale, &sum);
    anorm = scale * std::sqrt(sum);
  }
  return anorm;
}

template <typename T>
void Laqgb(blasint m, blasint n, blasint kl, blasint ku, T* ab, blasint ldab,
           const RealT<T>* r, const RealT<T>* c, RealT<T> rowcnd,
           RealT<T> colcnd, RealT<T> amax, char* equed) {
  using R = RealT<T>;

  const R one = R(1);
  const R thresh = R(0.1e+0);
  const Matrix<T> AB(ab, ldab);
  const Vector<const R> COL(c);
  const Vector<const R> ROW(r);
  blasint i, j;
  R cj, large, small;
  if (m <= 0 || n <= 0) {
    *equed = 'N';
    return;
  }
  // Initialize LARGE and SMALL.
  small = Lamch<R>('S') / Lamch<R>('P');
  large = one / small;
  if (rowcnd >= thresh && amax >= small && amax <= large) {
    // No row scaling
    if (colcnd >= thresh) {
      // No column scaling
      *equed = 'N';
    } else {
      // Column scaling
      for (j = 1; j <= n; ++j) {
        cj = COL(j);
        for (i = Max<blasint>(1, j - ku); i <= Min<blasint>(m, j + kl); ++i) {
          AB(ku + 1 + i - j, j) = cj * AB(ku + 1 + i - j, j);
        }
      }
      *equed = 'C';
    }
  } else if (colcnd >= thresh) {
    // Row scaling, no column scaling
    for (j = 1; j <= n; ++j) {
      for (i = Max<blasint>(1, j - ku); i <= Min<blasint>(m, j + kl); ++i) {
        AB(ku + 1 + i - j, j) = ROW(i) * AB(ku + 1 + i - j, j);
      }
    }
    *equed = 'R';
  } else {
    // Row and column scaling
    for (j = 1; j <= n; ++j) {
      cj = COL(j);
      for (i = Max<blasint>(1, j - ku); i <= Min<blasint>(m, j + kl); ++i) {
        AB(ku + 1 + i - j, j) = cj * ROW(i) * AB(ku + 1 + i - j, j);
      }
    }
    *equed = 'B';
  }
}

template <typename T>
void Laqsb(char uplo, blasint n, blasint kd, T* ab, blasint ldab,
           const RealT<T>* s, RealT<T> scond, RealT<T> amax, char* equed) {
  using R = RealT<T>;

  const R one = R(1);
  const R thresh = R(0.1e+0);
  const Matrix<T> AB(ab, ldab);
  const Vector<const R> S(s);
  blasint i, j;
  R cj, large, small;
  if (n <= 0) {
    *equed = 'N';
    return;
  }
  // Initialize LARGE and SMALL.
  small = Lamch<R>('S') / Lamch<R>('P');
  large = one / small;
  if (scond >= thresh && amax >= small && amax <= large) {
    // No equilibration
    *equed = 'N';
  } else {
    // Replace A by diag(S) * A * diag(S).
    if (Lsame(uplo, 'U')) {
      // Upper triangle of A is stored in band format.
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        for (i = Max<blasint>(1, j - kd); i <= j; ++i) {
          AB(kd + 1 + i - j, j) = cj * S(i) * AB(kd + 1 + i - j, j);
        }
      }
    } else {
      // Lower triangle of A is stored.
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        for (i = j; i <= Min<blasint>(n, j + kd); ++i) {
          AB(1 + i - j, j) = cj * S(i) * AB(1 + i - j, j);
        }
      }
    }
    *equed = 'Y';
  }
}

template <typename T>
void Laqhb(char uplo, blasint n, blasint kd, T* ab, blasint ldab,
           const RealT<T>* s, RealT<T> scond, RealT<T> amax, char* equed) {
  using R = RealT<T>;

  const R one = R(1);
  const R thresh = R(0.1e+0);
  const Matrix<T> AB(ab, ldab);
  const Vector<const R> S(s);
  blasint i, j;
  R cj, large, small;
  if (n <= 0) {
    *equed = 'N';
    return;
  }
  // Initialize LARGE and SMALL.
  small = Lamch<R>('S') / Lamch<R>('P');
  large = one / small;
  if (scond >= thresh && amax >= small && amax <= large) {
    // No equilibration
    *equed = 'N';
  } else {
    // Replace A by diag(S) * A * diag(S).
    if (Lsame(uplo, 'U')) {
      // Upper triangle of A is stored in band format.
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        for (i = Max<blasint>(1, j - kd); i <= j - 1; ++i) {
          AB(kd + 1 + i - j, j) = cj * S(i) * AB(kd + 1 + i - j, j);
        }
        AB(kd + 1, j) = cj * cj * std::real(AB(kd + 1, j));
      }
    } else {
      // Lower triangle of A is stored.
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        AB(1, j) = cj * cj * std::real(AB(1, j));
        for (i = j + 1; i <= Min<blasint>(n, j + kd); ++i) {
          AB(1 + i - j, j) = cj * S(i) * AB(1 + i - j, j);
        }
      }
    }
    *equed = 'Y';
  }
}

template <typename T>
blasint Gbequ(blasint m, blasint n, blasint kl, blasint ku, const T* ab,
              blasint ldab, RealT<T>* r, RealT<T>* c, RealT<T>* rowcnd_out,
              RealT<T>* colcnd_out, RealT<T>* amax_out) {
  using R = RealT<T>;

  const R one = R(1);
  const R zero = R(0);
  const Matrix<const T> AB(ab, ldab);
  const Vector<R> COL(c);
  const Vector<R> ROW(r);
  blasint i, j, kd;
  R bignum, rcmax, rcmin, smlnum;
  blasint info = 0;
  if (m < 0) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (kl < 0) {
    info = -3;
  } else if (ku < 0) {
    info = -4;
  } else if (ldab < kl + ku + 1) {
    info = -6;
  }
  if (info != 0) {
    Xerbla<T>("GBEQU", -info);
    return info;
  }
  // Quick return if possible
  if (m == 0 || n == 0) {
    *rowcnd_out = one;
    *colcnd_out = one;
    *amax_out = zero;
    return info;
  }
  // Get machine constants.
  smlnum = Lamch<R>('S');
  bignum = one / smlnum;
  // Compute row scale factors.
  for (i = 1; i <= m; ++i) {
    ROW(i) = zero;
  }
  // Find the maximum element in each row.
  kd = ku + 1;
  for (j = 1; j <= n; ++j) {
    for (i = Max<blasint>(j - ku, 1); i <= Min<blasint>(j + kl, m); ++i) {
      ROW(i) = Max(ROW(i), Cabs1(AB(kd + i - j, j)));
    }
  }
  // Find the maximum and minimum scale factors.
  rcmin = bignum;
  rcmax = zero;
  for (i = 1; i <= m; ++i) {
    rcmax = Max(rcmax, ROW(i));
    rcmin = Min(rcmin, ROW(i));
  }
  *amax_out = rcmax;
  if (rcmin == zero) {
    // Find the first zero scale factor and return an error code.
    for (i = 1; i <= m; ++i) {
      if (ROW(i) == zero) {
        info = i;
        return info;
      }
    }
  } else {
    // Invert the scale factors.
    for (i = 1; i <= m; ++i) {
      ROW(i) = one / Min(Max(ROW(i), smlnum), bignum);
    }
    // Compute ROWCND = min(R(I)) / max(R(I))
    *rowcnd_out = Max(rcmin, smlnum) / Min(rcmax, bignum);
  }
  // Compute column scale factors
  for (j = 1; j <= n; ++j) {
    COL(j) = zero;
  }
  // Find the maximum element in each column,
  // assuming the row scaling computed above.
  kd = ku + 1;
  for (j = 1; j <= n; ++j) {
    for (i = Max<blasint>(j - ku, 1); i <= Min<blasint>(j + kl, m); ++i) {
      COL(j) = Max(COL(j), Cabs1(AB(kd + i - j, j)) * ROW(i));
    }
  }
  // Find the maximum and minimum scale factors.
  rcmin = bignum;
  rcmax = zero;
  for (j = 1; j <= n; ++j) {
    rcmin = Min(rcmin, COL(j));
    rcmax = Max(rcmax, COL(j));
  }
  if (rcmin == zero) {
    // Find the first zero scale factor and return an error code.
    for (j = 1; j <= n; ++j) {
      if (COL(j) == zero) {
        info = m + j;
        return info;
      }
    }
  } else {
    // Invert the scale factors.
    for (j = 1; j <= n; ++j) {
      COL(j) = one / Min(Max(COL(j), smlnum), bignum);
    }
    // Compute COLCND = min(C(J)) / max(C(J))
    *colcnd_out = Max(rcmin, smlnum) / Min(rcmax, bignum);
  }
  return info;
}

template <typename T>
blasint Pbequ(char uplo, blasint n, blasint kd, const T* ab, blasint ldab,
              RealT<T>* s, RealT<T>* scond_out, RealT<T>* amax_out) {
  using R = RealT<T>;

  const R zero = R(0);
  const R one = R(1);
  const Matrix<const T> AB(ab, ldab);
  const Vector<R> S(s);
  blasint i, j;
  bool upper;
  R smin;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (kd < 0) {
    info = -3;
  } else if (ldab < kd + 1) {
    info = -5;
  }
  if (info != 0) {
    Xerbla<T>("PBEQU", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) {
    *scond_out = one;
    *amax_out = zero;
    return info;
  }
  if (upper) {
    j = kd + 1;
  } else {
    j = 1;
  }
  // Initialize SMIN and AMAX.
  S(1) = std::real(AB(j, 1));
  smin = S(1);
  *amax_out = S(1);
  // Find the minimum and maximum diagonal elements.
  for (i = 2; i <= n; ++i) {
    S(i) = std::real(AB(j, i));
    smin = Min(smin, S(i));
    *amax_out = Max(*amax_out, S(i));
  }
  if (smin <= zero) {
    // Find the first non-positive diagonal element and return.
    for (i = 1; i <= n; ++i) {
      if (S(i) <= zero) {
        info = i;
        return info;
      }
    }
  } else {
    // Set the scale factors to the reciprocals
    // of the diagonal elements.
    for (i = 1; i <= n; ++i) {
      S(i) = one / std::sqrt(S(i));
    }
    // Compute SCOND = min(S(I)) / max(S(I))
    *scond_out = std::sqrt(smin) / std::sqrt(*amax_out);
  }
  return info;
}

template <typename T>
blasint Tbtrs(char uplo, char trans, char diag, blasint n, blasint kd,
              blasint nrhs, const T* ab, blasint ldab, T* b, blasint ldb) {
  const T zero = T(0);
  const Matrix<const T> AB(ab, ldab);
  const Matrix<T> B(b, ldb);
  blasint j;
  bool nounit, upper;
  blasint info = 0;
  nounit = Lsame(diag, 'N');
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!Lsame(trans, 'N') && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -2;
  } else if (!nounit && !Lsame(diag, 'U')) {
    info = -3;
  } else if (n < 0) {
    info = -4;
  } else if (kd < 0) {
    info = -5;
  } else if (nrhs < 0) {
    info = -6;
  } else if (ldab < kd + 1) {
    info = -8;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -10;
  }
  if (info != 0) {
    Xerbla<T>("TBTRS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Check for singularity.
  if (nounit) {
    if (upper) {
      for (info = 1; info <= n; ++info) {
        if (AB(kd + 1, info) == zero) return info;
      }
    } else {
      for (info = 1; info <= n; ++info) {
        if (AB(1, info) == zero) return info;
      }
    }
  }
  info = 0;
  // Solve A * X = B,  A**T * X = B,  or  A**H * X = B.
  for (j = 1; j <= nrhs; ++j) {
    Tbsv(uplo, trans, diag, n, kd, ab, ldab, B.ptr(1, j), 1);
  }
  return info;
}

// xLAGTM: B := alpha * op(A) * X + beta * B for the tridiagonal matrix A with
// alpha and beta 0, 1 or -1 (other values of alpha count as 0, of beta as 1).
template <typename T>
void Lagtm(char trans, blasint n, blasint nrhs, RealT<T> alpha, const T* dl,
           const T* d, const T* du, const T* x, blasint ldx, RealT<T> beta,
           T* b, blasint ldb) {
  using R = RealT<T>;
  const R zero = R(0), one = R(1);
  const Vector<const T> DL(dl), D(d), DU(du);
  const Matrix<const T> X(x, ldx);
  const Matrix<T> B(b, ldb);

  if (n == 0) return;

  // Multiply B by BETA if BETA.NE.1.
  if (beta == zero) {
    for (blasint j = 1; j <= nrhs; ++j) {
      for (blasint i = 1; i <= n; ++i) B(i, j) = T(0);
    }
  } else if (beta == -one) {
    for (blasint j = 1; j <= nrhs; ++j) {
      for (blasint i = 1; i <= n; ++i) B(i, j) = -B(i, j);
    }
  }
  if (alpha != one && alpha != -one) return;

  // B := B + op(A) * X (add) or B := B - op(A) * X. `lo` and `up` are the
  // subdiagonal and superdiagonal of op(A), `op` conjugates for op = A**H.
  const auto apply = [&](const Vector<const T>& lo, const Vector<const T>& up,
                         const auto& op) {
    const bool add = alpha == one;
    const auto acc = [add](T& sum, T term) {
      sum = add ? sum + term : sum - term;
    };
    for (blasint j = 1; j <= nrhs; ++j) {
      if (n == 1) {
        acc(B(1, j), op(D(1)) * X(1, j));
      } else {
        T s = B(1, j);
        acc(s, op(D(1)) * X(1, j));
        acc(s, op(up(1)) * X(2, j));
        B(1, j) = s;
        s = B(n, j);
        acc(s, op(lo(n - 1)) * X(n - 1, j));
        acc(s, op(D(n)) * X(n, j));
        B(n, j) = s;
        for (blasint i = 2; i <= n - 1; ++i) {
          s = B(i, j);
          acc(s, op(lo(i - 1)) * X(i - 1, j));
          acc(s, op(D(i)) * X(i, j));
          acc(s, op(up(i)) * X(i + 1, j));
          B(i, j) = s;
        }
      }
    }
  };
  const auto same = [](T a) { return a; };
  // As LAPACK, which has two equal branches.
  // NOLINTBEGIN(bugprone-branch-clone)
  if (Lsame(trans, 'N')) {
    apply(DL, DU, same);
  } else if constexpr (!IsComplex<T>::value) {
    apply(DU, DL, same);
  } else if (Lsame(trans, 'T')) {
    apply(DU, DL, same);
  } else if (Lsame(trans, 'C')) {
    apply(DU, DL, [](T a) { return std::conj(a); });
  }
  // NOLINTEND(bugprone-branch-clone)
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                          \
  template RealT<T> Langb<T>(char, blasint, blasint, blasint, const T*,        \
                             blasint, RealT<T>*);                              \
  template RealT<T> Lansb<T>(char, char, blasint, blasint, const T*, blasint,  \
                             RealT<T>*);                                       \
  template RealT<T> Lantb<T>(char, char, char, blasint, blasint, const T*,     \
                             blasint, RealT<T>*);                              \
  template RealT<T> Langt<T>(char, blasint, const T*, const T*, const T*);     \
  template void Laqgb<T>(blasint, blasint, blasint, blasint, T*, blasint,      \
                         const RealT<T>*, const RealT<T>*, RealT<T>, RealT<T>, \
                         RealT<T>, char*);                                     \
  template void Laqsb<T>(char, blasint, blasint, T*, blasint, const RealT<T>*, \
                         RealT<T>, RealT<T>, char*);                           \
  template blasint Gbequ<T>(blasint, blasint, blasint, blasint, const T*,      \
                            blasint, RealT<T>*, RealT<T>*, RealT<T>*,          \
                            RealT<T>*, RealT<T>*);                             \
  template blasint Pbequ<T>(char, blasint, blasint, const T*, blasint,         \
                            RealT<T>*, RealT<T>*, RealT<T>*);                  \
  template blasint Tbtrs<T>(char, char, char, blasint, blasint, blasint,       \
                            const T*, blasint, T*, blasint);                   \
  template void Lagtm<T>(char, blasint, blasint, RealT<T>, const T*, const T*, \
                         const T*, const T*, blasint, RealT<T>, T*, blasint);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

#define HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(T)                                  \
  template RealT<T> Lanhb<T>(char, char, blasint, blasint, const T*, blasint,  \
                             RealT<T>*);                                       \
  template RealT<T> Lanht<T>(char, blasint, const RealT<T>*, const T*);        \
  template void Laqhb<T>(char, blasint, blasint, T*, blasint, const RealT<T>*, \
                         RealT<T>, RealT<T>, char*);
HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(c32)
HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(c64)
#undef HWYBLAS_LAPACK_INSTANTIATE_COMPLEX

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API float slangb_(const char* norm, const hwyblas_int* n,
                          const hwyblas_int* kl, const hwyblas_int* ku,
                          const float* ab, const hwyblas_int* ldab, float* work,
                          size_t /*norm_len*/) {
  return lapack::Langb<float>(*norm, *n, *kl, *ku,
                              As<float>(const_cast<float*>(ab)), *ldab, work);
}

HWYBLAS_API float slansb_(const char* norm, const char* uplo,
                          const hwyblas_int* n, const hwyblas_int* k,
                          const float* ab, const hwyblas_int* ldab, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lansb<float>(*norm, *uplo, *n, *k,
                              As<float>(const_cast<float*>(ab)), *ldab, work);
}

HWYBLAS_API float slantb_(const char* norm, const char* uplo, const char* diag,
                          const hwyblas_int* n, const hwyblas_int* k,
                          const float* ab, const hwyblas_int* ldab, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/,
                          size_t /*diag_len*/) {
  return lapack::Lantb<float>(*norm, *uplo, *diag, *n, *k,
                              As<float>(const_cast<float*>(ab)), *ldab, work);
}

HWYBLAS_API float slangt_(const char* norm, const hwyblas_int* n,
                          const float* dl, const float* d, const float* du,
                          size_t /*norm_len*/) {
  return lapack::Langt<float>(*norm, *n, As<float>(const_cast<float*>(dl)),
                              As<float>(const_cast<float*>(d)),
                              As<float>(const_cast<float*>(du)));
}

HWYBLAS_API void slaqgb_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         float* ab, const hwyblas_int* ldab, const float* r,
                         const float* c, const float* rowcnd,
                         const float* colcnd, const float* amax, char* equed,
                         size_t /*equed_len*/) {
  lapack::Laqgb<float>(*m, *n, *kl, *ku, As<float>(ab), *ldab, r, c, *rowcnd,
                       *colcnd, *amax, equed);
}

HWYBLAS_API void slaqsb_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, float* ab,
                         const hwyblas_int* ldab, const float* s,
                         const float* scond, const float* amax, char* equed,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  lapack::Laqsb<float>(*uplo, *n, *kd, As<float>(ab), *ldab, s, *scond, *amax,
                       equed);
}

HWYBLAS_API void sgbequ_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const float* ab, const hwyblas_int* ldab, float* r,
                         float* c, float* rowcnd, float* colcnd, float* amax,
                         hwyblas_int* info) {
  *info =
      lapack::Gbequ<float>(*m, *n, *kl, *ku, As<float>(const_cast<float*>(ab)),
                           *ldab, r, c, rowcnd, colcnd, amax);
}

HWYBLAS_API void spbequ_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const float* ab,
                         const hwyblas_int* ldab, float* s, float* scond,
                         float* amax, hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pbequ<float>(
      *uplo, *n, *kd, As<float>(const_cast<float*>(ab)), *ldab, s, scond, amax);
}

HWYBLAS_API void stbtrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const float* ab,
                         const hwyblas_int* ldab, float* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbtrs<float>(*uplo, *trans, *diag, *n, *kd, *nrhs,
                               As<float>(const_cast<float*>(ab)), *ldab,
                               As<float>(b), *ldb);
}

HWYBLAS_API void slagtm_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* alpha,
                         const float* dl, const float* d, const float* du,
                         const float* x, const hwyblas_int* ldx,
                         const float* beta, float* b, const hwyblas_int* ldb,
                         size_t /*trans_len*/) {
  lapack::Lagtm<float>(
      *trans, *n, *nrhs, *alpha, As<float>(const_cast<float*>(dl)),
      As<float>(const_cast<float*>(d)), As<float>(const_cast<float*>(du)),
      As<float>(const_cast<float*>(x)), *ldx, *beta, As<float>(b), *ldb);
}

HWYBLAS_API double dlangb_(const char* norm, const hwyblas_int* n,
                           const hwyblas_int* kl, const hwyblas_int* ku,
                           const double* ab, const hwyblas_int* ldab,
                           double* work, size_t /*norm_len*/) {
  return lapack::Langb<double>(
      *norm, *n, *kl, *ku, As<double>(const_cast<double*>(ab)), *ldab, work);
}

HWYBLAS_API double dlansb_(const char* norm, const char* uplo,
                           const hwyblas_int* n, const hwyblas_int* k,
                           const double* ab, const hwyblas_int* ldab,
                           double* work, size_t /*norm_len*/,
                           size_t /*uplo_len*/) {
  return lapack::Lansb<double>(
      *norm, *uplo, *n, *k, As<double>(const_cast<double*>(ab)), *ldab, work);
}

HWYBLAS_API double dlantb_(const char* norm, const char* uplo, const char* diag,
                           const hwyblas_int* n, const hwyblas_int* k,
                           const double* ab, const hwyblas_int* ldab,
                           double* work, size_t /*norm_len*/,
                           size_t /*uplo_len*/, size_t /*diag_len*/) {
  return lapack::Lantb<double>(*norm, *uplo, *diag, *n, *k,
                               As<double>(const_cast<double*>(ab)), *ldab,
                               work);
}

HWYBLAS_API double dlangt_(const char* norm, const hwyblas_int* n,
                           const double* dl, const double* d, const double* du,
                           size_t /*norm_len*/) {
  return lapack::Langt<double>(*norm, *n, As<double>(const_cast<double*>(dl)),
                               As<double>(const_cast<double*>(d)),
                               As<double>(const_cast<double*>(du)));
}

HWYBLAS_API void dlaqgb_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         double* ab, const hwyblas_int* ldab, const double* r,
                         const double* c, const double* rowcnd,
                         const double* colcnd, const double* amax, char* equed,
                         size_t /*equed_len*/) {
  lapack::Laqgb<double>(*m, *n, *kl, *ku, As<double>(ab), *ldab, r, c, *rowcnd,
                        *colcnd, *amax, equed);
}

HWYBLAS_API void dlaqsb_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, double* ab,
                         const hwyblas_int* ldab, const double* s,
                         const double* scond, const double* amax, char* equed,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  lapack::Laqsb<double>(*uplo, *n, *kd, As<double>(ab), *ldab, s, *scond, *amax,
                        equed);
}

HWYBLAS_API void dgbequ_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const double* ab, const hwyblas_int* ldab, double* r,
                         double* c, double* rowcnd, double* colcnd,
                         double* amax, hwyblas_int* info) {
  *info = lapack::Gbequ<double>(*m, *n, *kl, *ku,
                                As<double>(const_cast<double*>(ab)), *ldab, r,
                                c, rowcnd, colcnd, amax);
}

HWYBLAS_API void dpbequ_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const double* ab,
                         const hwyblas_int* ldab, double* s, double* scond,
                         double* amax, hwyblas_int* info, size_t /*uplo_len*/) {
  *info =
      lapack::Pbequ<double>(*uplo, *n, *kd, As<double>(const_cast<double*>(ab)),
                            *ldab, s, scond, amax);
}

HWYBLAS_API void dtbtrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const double* ab,
                         const hwyblas_int* ldab, double* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbtrs<double>(*uplo, *trans, *diag, *n, *kd, *nrhs,
                                As<double>(const_cast<double*>(ab)), *ldab,
                                As<double>(b), *ldb);
}

HWYBLAS_API void dlagtm_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* alpha,
                         const double* dl, const double* d, const double* du,
                         const double* x, const hwyblas_int* ldx,
                         const double* beta, double* b, const hwyblas_int* ldb,
                         size_t /*trans_len*/) {
  lapack::Lagtm<double>(
      *trans, *n, *nrhs, *alpha, As<double>(const_cast<double*>(dl)),
      As<double>(const_cast<double*>(d)), As<double>(const_cast<double*>(du)),
      As<double>(const_cast<double*>(x)), *ldx, *beta, As<double>(b), *ldb);
}

HWYBLAS_API float clangb_(const char* norm, const hwyblas_int* n,
                          const hwyblas_int* kl, const hwyblas_int* ku,
                          const float* ab, const hwyblas_int* ldab, float* work,
                          size_t /*norm_len*/) {
  return lapack::Langb<c32>(*norm, *n, *kl, *ku,
                            As<c32>(const_cast<float*>(ab)), *ldab, work);
}

HWYBLAS_API float clansb_(const char* norm, const char* uplo,
                          const hwyblas_int* n, const hwyblas_int* k,
                          const float* ab, const hwyblas_int* ldab, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lansb<c32>(*norm, *uplo, *n, *k,
                            As<c32>(const_cast<float*>(ab)), *ldab, work);
}

HWYBLAS_API float clantb_(const char* norm, const char* uplo, const char* diag,
                          const hwyblas_int* n, const hwyblas_int* k,
                          const float* ab, const hwyblas_int* ldab, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/,
                          size_t /*diag_len*/) {
  return lapack::Lantb<c32>(*norm, *uplo, *diag, *n, *k,
                            As<c32>(const_cast<float*>(ab)), *ldab, work);
}

HWYBLAS_API float clangt_(const char* norm, const hwyblas_int* n,
                          const float* dl, const float* d, const float* du,
                          size_t /*norm_len*/) {
  return lapack::Langt<c32>(*norm, *n, As<c32>(const_cast<float*>(dl)),
                            As<c32>(const_cast<float*>(d)),
                            As<c32>(const_cast<float*>(du)));
}

HWYBLAS_API float clanhb_(const char* norm, const char* uplo,
                          const hwyblas_int* n, const hwyblas_int* k,
                          const float* ab, const hwyblas_int* ldab, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lanhb<c32>(*norm, *uplo, *n, *k,
                            As<c32>(const_cast<float*>(ab)), *ldab, work);
}

HWYBLAS_API float clanht_(const char* norm, const hwyblas_int* n,
                          const float* d, const float* e, size_t /*norm_len*/) {
  return lapack::Lanht<c32>(*norm, *n, d, As<c32>(const_cast<float*>(e)));
}

HWYBLAS_API void claqgb_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         float* ab, const hwyblas_int* ldab, const float* r,
                         const float* c, const float* rowcnd,
                         const float* colcnd, const float* amax, char* equed,
                         size_t /*equed_len*/) {
  lapack::Laqgb<c32>(*m, *n, *kl, *ku, As<c32>(ab), *ldab, r, c, *rowcnd,
                     *colcnd, *amax, equed);
}

HWYBLAS_API void claqsb_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, float* ab,
                         const hwyblas_int* ldab, const float* s,
                         const float* scond, const float* amax, char* equed,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  lapack::Laqsb<c32>(*uplo, *n, *kd, As<c32>(ab), *ldab, s, *scond, *amax,
                     equed);
}

HWYBLAS_API void claqhb_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, float* ab,
                         const hwyblas_int* ldab, const float* s,
                         const float* scond, const float* amax, char* equed,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  lapack::Laqhb<c32>(*uplo, *n, *kd, As<c32>(ab), *ldab, s, *scond, *amax,
                     equed);
}

HWYBLAS_API void cgbequ_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const float* ab, const hwyblas_int* ldab, float* r,
                         float* c, float* rowcnd, float* colcnd, float* amax,
                         hwyblas_int* info) {
  *info = lapack::Gbequ<c32>(*m, *n, *kl, *ku, As<c32>(const_cast<float*>(ab)),
                             *ldab, r, c, rowcnd, colcnd, amax);
}

HWYBLAS_API void cpbequ_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const float* ab,
                         const hwyblas_int* ldab, float* s, float* scond,
                         float* amax, hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pbequ<c32>(*uplo, *n, *kd, As<c32>(const_cast<float*>(ab)),
                             *ldab, s, scond, amax);
}

HWYBLAS_API void ctbtrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const float* ab,
                         const hwyblas_int* ldab, float* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbtrs<c32>(*uplo, *trans, *diag, *n, *kd, *nrhs,
                             As<c32>(const_cast<float*>(ab)), *ldab, As<c32>(b),
                             *ldb);
}

HWYBLAS_API void clagtm_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* alpha,
                         const float* dl, const float* d, const float* du,
                         const float* x, const hwyblas_int* ldx,
                         const float* beta, float* b, const hwyblas_int* ldb,
                         size_t /*trans_len*/) {
  lapack::Lagtm<c32>(
      *trans, *n, *nrhs, *alpha, As<c32>(const_cast<float*>(dl)),
      As<c32>(const_cast<float*>(d)), As<c32>(const_cast<float*>(du)),
      As<c32>(const_cast<float*>(x)), *ldx, *beta, As<c32>(b), *ldb);
}

HWYBLAS_API double zlangb_(const char* norm, const hwyblas_int* n,
                           const hwyblas_int* kl, const hwyblas_int* ku,
                           const double* ab, const hwyblas_int* ldab,
                           double* work, size_t /*norm_len*/) {
  return lapack::Langb<c64>(*norm, *n, *kl, *ku,
                            As<c64>(const_cast<double*>(ab)), *ldab, work);
}

HWYBLAS_API double zlansb_(const char* norm, const char* uplo,
                           const hwyblas_int* n, const hwyblas_int* k,
                           const double* ab, const hwyblas_int* ldab,
                           double* work, size_t /*norm_len*/,
                           size_t /*uplo_len*/) {
  return lapack::Lansb<c64>(*norm, *uplo, *n, *k,
                            As<c64>(const_cast<double*>(ab)), *ldab, work);
}

HWYBLAS_API double zlantb_(const char* norm, const char* uplo, const char* diag,
                           const hwyblas_int* n, const hwyblas_int* k,
                           const double* ab, const hwyblas_int* ldab,
                           double* work, size_t /*norm_len*/,
                           size_t /*uplo_len*/, size_t /*diag_len*/) {
  return lapack::Lantb<c64>(*norm, *uplo, *diag, *n, *k,
                            As<c64>(const_cast<double*>(ab)), *ldab, work);
}

HWYBLAS_API double zlangt_(const char* norm, const hwyblas_int* n,
                           const double* dl, const double* d, const double* du,
                           size_t /*norm_len*/) {
  return lapack::Langt<c64>(*norm, *n, As<c64>(const_cast<double*>(dl)),
                            As<c64>(const_cast<double*>(d)),
                            As<c64>(const_cast<double*>(du)));
}

HWYBLAS_API double zlanhb_(const char* norm, const char* uplo,
                           const hwyblas_int* n, const hwyblas_int* k,
                           const double* ab, const hwyblas_int* ldab,
                           double* work, size_t /*norm_len*/,
                           size_t /*uplo_len*/) {
  return lapack::Lanhb<c64>(*norm, *uplo, *n, *k,
                            As<c64>(const_cast<double*>(ab)), *ldab, work);
}

HWYBLAS_API double zlanht_(const char* norm, const hwyblas_int* n,
                           const double* d, const double* e,
                           size_t /*norm_len*/) {
  return lapack::Lanht<c64>(*norm, *n, d, As<c64>(const_cast<double*>(e)));
}

HWYBLAS_API void zlaqgb_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         double* ab, const hwyblas_int* ldab, const double* r,
                         const double* c, const double* rowcnd,
                         const double* colcnd, const double* amax, char* equed,
                         size_t /*equed_len*/) {
  lapack::Laqgb<c64>(*m, *n, *kl, *ku, As<c64>(ab), *ldab, r, c, *rowcnd,
                     *colcnd, *amax, equed);
}

HWYBLAS_API void zlaqsb_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, double* ab,
                         const hwyblas_int* ldab, const double* s,
                         const double* scond, const double* amax, char* equed,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  lapack::Laqsb<c64>(*uplo, *n, *kd, As<c64>(ab), *ldab, s, *scond, *amax,
                     equed);
}

HWYBLAS_API void zlaqhb_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, double* ab,
                         const hwyblas_int* ldab, const double* s,
                         const double* scond, const double* amax, char* equed,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  lapack::Laqhb<c64>(*uplo, *n, *kd, As<c64>(ab), *ldab, s, *scond, *amax,
                     equed);
}

HWYBLAS_API void zgbequ_(const hwyblas_int* m, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const double* ab, const hwyblas_int* ldab, double* r,
                         double* c, double* rowcnd, double* colcnd,
                         double* amax, hwyblas_int* info) {
  *info = lapack::Gbequ<c64>(*m, *n, *kl, *ku, As<c64>(const_cast<double*>(ab)),
                             *ldab, r, c, rowcnd, colcnd, amax);
}

HWYBLAS_API void zpbequ_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const double* ab,
                         const hwyblas_int* ldab, double* s, double* scond,
                         double* amax, hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pbequ<c64>(*uplo, *n, *kd, As<c64>(const_cast<double*>(ab)),
                             *ldab, s, scond, amax);
}

HWYBLAS_API void ztbtrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const double* ab,
                         const hwyblas_int* ldab, double* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbtrs<c64>(*uplo, *trans, *diag, *n, *kd, *nrhs,
                             As<c64>(const_cast<double*>(ab)), *ldab,
                             As<c64>(b), *ldb);
}

HWYBLAS_API void zlagtm_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* alpha,
                         const double* dl, const double* d, const double* du,
                         const double* x, const hwyblas_int* ldx,
                         const double* beta, double* b, const hwyblas_int* ldb,
                         size_t /*trans_len*/) {
  lapack::Lagtm<c64>(
      *trans, *n, *nrhs, *alpha, As<c64>(const_cast<double*>(dl)),
      As<c64>(const_cast<double*>(d)), As<c64>(const_cast<double*>(du)),
      As<c64>(const_cast<double*>(x)), *ldx, *beta, As<c64>(b), *ldb);
}

}  // extern "C"
