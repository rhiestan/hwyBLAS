// Smaller LAPACK routines outside the driver families: xGETF2, xLACON, CLACRT /
// ZLACRT, CLAESY / ZLAESY, CLAEV2 / ZLAEV2, xLAPMR, xLARFY, xLARSCL2,
// xLASCL2, xLARMM, CRSCL / ZRSCL, xLABAD, LSAMEN and XERBLA_ARRAY.
//
// Derived from LAPACK 3.12.1, Copyright (c) 1992-2023 The University of
// Tennessee and The University of Tennessee Research Foundation, The
// University of California Berkeley, and The University of Colorado Denver.
// Modified BSD license, see LICENSE-LAPACK.
#include <cmath>
#include <complex>

#include "hwyblas/hwyblas.h"
#include "hwyblas/lapack.h"
#include "src/lapack/blas.h"
#include "src/lapack/lapack_common.h"
#include "src/lapack/lapack_routines.h"

namespace hwyblas {
namespace lapack {

// CRSCL / ZRSCL: multiplies the complex vector X by 1/A for complex A, without
// intermediate overflow or underflow. Complex T only.
template <typename T>
void RsclComplex(blasint n, T a, T* x, blasint incx) {
  using R = RealT<T>;
  const R zero = R(0), one = R(1);
  if (n <= 0) return;

  // Get machine parameters.
  const R safmin = Lamch<R>('S');
  const R safmax = one / safmin;
  const R ov = Lamch<R>('O');

  // Initialize constants related to A.
  const R ar = a.real();
  const R ai = a.imag();
  const R absr = std::abs(ar);
  const R absi = std::abs(ai);

  if (ai == zero) {
    // If alpha is real, then we can use csrscl.
    Rscl(n, ar, x, incx);
  } else if (ar == zero) {
    // If alpha has a zero real part, then we follow the same rules as if
    // alpha were real.
    if (absi > safmax) {
      Rscal(n, safmin, x, incx);
      Scal(n, T(zero, -safmax / ai), x, incx);
    } else if (absi < safmin) {
      Scal(n, T(zero, -safmin / ai), x, incx);
      Rscal(n, safmax, x, incx);
    } else {
      Scal(n, T(zero, -one / ai), x, incx);
    }
  } else {
    // The following numbers can be computed.
    // They are the inverse of the real and imaginary parts of 1/alpha.
    // Note that a and b are always different from zero.
    // NaNs are only possible if either:
    // 1. alpha is a NaN.
    // 2. alphar and alphai are both infinite, in which case it makes sense
    //    to propagate a NaN.
    R ur = ar + ai * (ai / ar);
    R ui = ai + ar * (ar / ai);

    if ((std::abs(ur) < safmin) || (std::abs(ui) < safmin)) {
      // This means that both alphar and alphai are very small.
      Scal(n, T(safmin / ur, -safmin / ui), x, incx);
      Rscal(n, safmax, x, incx);
    } else if ((std::abs(ur) > safmax) || (std::abs(ui) > safmax)) {
      if ((absr > ov) || (absi > ov)) {
        // This means that a and b are both Inf. No need for scaling.
        Scal(n, T(one / ur, -one / ui), x, incx);
      } else {
        Rscal(n, safmin, x, incx);
        if ((std::abs(ur) > ov) || (std::abs(ui) > ov)) {
          // Infs were generated. We do proper scaling to avoid them.
          if (absr >= absi) {
            // ABS( UR ) <= ABS( UI )
            ur = (safmin * ar) + safmin * (ai * (ai / ar));
            ui = (safmin * ai) + ar * ((safmin * ar) / ai);
          } else {
            // ABS( UR ) > ABS( UI )
            ur = (safmin * ar) + ai * ((safmin * ai) / ar);
            ui = (safmin * ai) + safmin * (ar * (ar / ai));
          }
          Scal(n, T(one / ur, -one / ui), x, incx);
        } else {
          Scal(n, T(safmax / ur, -safmax / ui), x, incx);
        }
      }
    } else {
      Scal(n, T(one / ur, -one / ui), x, incx);
    }
  }
}

// xGETF2: the unblocked LU factorization with partial pivoting, as the
// reference computes it (xGETRF uses its own leaf kernel).
template <typename T>
blasint Getf2(blasint m, blasint n, T* a, blasint lda, blasint* ipiv) {
  using R = RealT<T>;
  const Matrix<T> A(a, lda);
  const Vector<blasint> IPIV(ipiv);
  const T zero = T(0);
  blasint info = 0;

  if (m < 0) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, m)) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("GETF2", -info);
    return info;
  }
  if (m == 0 || n == 0) return info;

  // Compute machine safe minimum.
  const R sfmin = Lamch<R>('S');

  for (blasint j = 1; j <= Min(m, n); ++j) {
    // Find pivot and test for singularity.
    const blasint jp = j - 1 + Iamax(m - j + 1, A.ptr(j, j), 1);
    IPIV(j) = jp;
    if (A(jp, j) != zero) {
      // Apply the interchange to columns 1:N.
      if (jp != j) Swap(n, A.ptr(j, 1), lda, A.ptr(jp, 1), lda);

      // Compute elements J+1:M of J-th column.
      if (j < m) {
        if constexpr (IsComplex<T>::value) {
          RsclComplex(m - j, A(j, j), A.ptr(j + 1, j), 1);
        } else {
          if (std::abs(A(j, j)) >= sfmin) {
            Scal(m - j, T(1) / A(j, j), A.ptr(j + 1, j), 1);
          } else {
            for (blasint i = 1; i <= m - j; ++i) {
              A(j + i, j) = A(j + i, j) / A(j, j);
            }
          }
        }
      }
    } else if (info == 0) {
      info = j;
    }

    // Update trailing submatrix.
    if (j < Min(m, n)) {
      Geru(m - j, n - j, -T(1), A.ptr(j + 1, j), 1, A.ptr(j, j + 1), lda,
           A.ptr(j + 1, j + 1), lda);
    }
  }
  return info;
}

// xLACON: estimates the 1-norm of a square matrix by reverse communication.
// As the Fortran (SAVE), the state between the calls is static; here one per
// thread. xLACN2 is the reentrant version. Real T.
template <typename R>
void Lacon(blasint n, R* v, R* x, blasint* isgn, R* est, blasint* kase) {
  constexpr blasint kItmax = 5;
  const R zero = R(0), one = R(1), two = R(2);
  const Vector<R> V(v), X(x);
  const Vector<blasint> ISGN(isgn);
  thread_local blasint i, iter, j, jlast, jump;
  thread_local R altsgn, estold, temp;

  if (*kase == 0) {
    for (i = 1; i <= n; ++i) X(i) = one / static_cast<R>(n);
    *kase = 1;
    jump = 1;
    return;
  }

  // As LAPACK: no other values occur.
  // NOLINTNEXTLINE(bugprone-switch-missing-default-case)
  switch (jump) {
    case 1:
      goto L20;
    case 2:
      goto L40;
    case 3:
      goto L70;
    case 4:
      goto L110;
    case 5:
      goto L140;
  }

L20:
  // ITER = 1. X has been overwritten by A*X.
  if (n == 1) {
    V(1) = X(1);
    *est = std::abs(V(1));
    goto L150;
  }
  *est = Asum(n, x, 1);
  for (i = 1; i <= n; ++i) {
    X(i) = std::copysign(one, X(i));
    ISGN(i) = Nint(X(i));
  }
  *kase = 2;
  jump = 2;
  return;

L40:
  // ITER = 1. X has been overwritten by TRANSPOSE(A)*X.
  j = Iamax(n, x, 1);
  iter = 2;

  // MAIN LOOP - ITERATIONS 2,3,...,ITMAX.
L50:
  for (i = 1; i <= n; ++i) X(i) = zero;
  X(j) = one;
  *kase = 1;
  jump = 3;
  return;

L70:
  // X has been overwritten by A*X.
  Copy(n, x, 1, v, 1);
  estold = *est;
  *est = Asum(n, v, 1);
  for (i = 1; i <= n; ++i) {
    if (Nint(std::copysign(one, X(i))) != ISGN(i)) goto L90;
  }
  // REPEATED SIGN VECTOR DETECTED, HENCE ALGORITHM HAS CONVERGED.
  goto L120;
L90:
  // TEST FOR CYCLING.
  if (*est <= estold) goto L120;
  for (i = 1; i <= n; ++i) {
    X(i) = std::copysign(one, X(i));
    ISGN(i) = Nint(X(i));
  }
  *kase = 2;
  jump = 4;
  return;

L110:
  // X has been overwritten by TRANSPOSE(A)*X.
  jlast = j;
  j = Iamax(n, x, 1);
  if ((X(jlast) != std::abs(X(j))) && (iter < kItmax)) {
    iter = iter + 1;
    goto L50;
  }

  // ITERATION COMPLETE. FINAL STAGE.
L120:
  altsgn = one;
  for (i = 1; i <= n; ++i) {
    X(i) = altsgn * (one + static_cast<R>(i - 1) / static_cast<R>(n - 1));
    altsgn = -altsgn;
  }
  *kase = 1;
  jump = 5;
  return;

L140:
  // X has been overwritten by A*X.
  temp = two * (Asum(n, x, 1) / static_cast<R>(3 * n));
  if (temp > *est) {
    Copy(n, x, 1, v, 1);
    *est = temp;
  }

L150:
  *kase = 0;
}

// CLACON / ZLACON: the complex xLACON.
template <typename T>
void Lacon(blasint n, T* v, T* x, RealT<T>* est, blasint* kase) {
  using R = RealT<T>;
  constexpr blasint kItmax = 5;
  const R one = R(1), two = R(2);
  const T czero = T(0), cone = T(1);
  const Vector<T> V(v), X(x);
  thread_local blasint i, iter, j, jlast, jump;
  thread_local R altsgn, estold, temp;
  R absxi;

  const R safmin = Lamch<R>('S');
  if (*kase == 0) {
    for (i = 1; i <= n; ++i) X(i) = T(one / static_cast<R>(n));
    *kase = 1;
    jump = 1;
    return;
  }

  // As LAPACK: no other values occur.
  // NOLINTNEXTLINE(bugprone-switch-missing-default-case)
  switch (jump) {
    case 1:
      goto L20;
    case 2:
      goto L40;
    case 3:
      goto L70;
    case 4:
      goto L90;
    case 5:
      goto L120;
  }

L20:
  // ITER = 1. X has been overwritten by A*X.
  if (n == 1) {
    V(1) = X(1);
    *est = std::abs(V(1));
    goto L130;
  }
  *est = Sum1(n, x, 1);
  for (i = 1; i <= n; ++i) {
    absxi = std::abs(X(i));
    if (absxi > safmin) {
      X(i) = T(X(i).real() / absxi, X(i).imag() / absxi);
    } else {
      X(i) = cone;
    }
  }
  *kase = 2;
  jump = 2;
  return;

L40:
  // ITER = 1. X has been overwritten by CTRANS(A)*X.
  j = Imax1(n, x, 1);
  iter = 2;

  // MAIN LOOP - ITERATIONS 2,3,...,ITMAX.
L50:
  for (i = 1; i <= n; ++i) X(i) = czero;
  X(j) = cone;
  *kase = 1;
  jump = 3;
  return;

L70:
  // X has been overwritten by A*X.
  Copy(n, x, 1, v, 1);
  estold = *est;
  *est = Sum1(n, v, 1);

  // TEST FOR CYCLING.
  if (*est <= estold) goto L100;
  for (i = 1; i <= n; ++i) {
    absxi = std::abs(X(i));
    if (absxi > safmin) {
      X(i) = T(X(i).real() / absxi, X(i).imag() / absxi);
    } else {
      X(i) = cone;
    }
  }
  *kase = 2;
  jump = 4;
  return;

L90:
  // X has been overwritten by CTRANS(A)*X.
  jlast = j;
  j = Imax1(n, x, 1);
  if ((std::abs(X(jlast)) != std::abs(X(j))) && (iter < kItmax)) {
    iter = iter + 1;
    goto L50;
  }

  // ITERATION COMPLETE. FINAL STAGE.
L100:
  altsgn = one;
  for (i = 1; i <= n; ++i) {
    X(i) = T(altsgn * (one + static_cast<R>(i - 1) / static_cast<R>(n - 1)));
    altsgn = -altsgn;
  }
  *kase = 1;
  jump = 5;
  return;

L120:
  // X has been overwritten by A*X.
  temp = two * (Sum1(n, x, 1) / static_cast<R>(3 * n));
  if (temp > *est) {
    Copy(n, x, 1, v, 1);
    *est = temp;
  }

L130:
  *kase = 0;
}

// CLACRT / ZLACRT: applies the transformation [c s; -s c] with complex c and
// s to the vectors CX and CY. Complex T only.
template <typename T>
void Lacrt(blasint n, T* cx, blasint incx, T* cy, blasint incy, T c, T s) {
  const Vector<T> CX(cx), CY(cy);
  if (n <= 0) return;
  ptrdiff_t ix = 1, iy = 1;
  if (incx < 0) ix = static_cast<ptrdiff_t>(-n + 1) * incx + 1;
  if (incy < 0) iy = static_cast<ptrdiff_t>(-n + 1) * incy + 1;
  for (blasint i = 1; i <= n; ++i) {
    const T ctemp = c * CX(ix) + s * CY(iy);
    CY(iy) = c * CY(iy) - s * CX(ix);
    CX(ix) = ctemp;
    ix = ix + incx;
    iy = iy + incy;
  }
}

// CLAESY / ZLAESY: the eigendecomposition of the 2-by-2 complex symmetric
// matrix [a b; b c]. Complex T only.
template <typename T>
void Laesy(T a, T b, T c, T* rt1, T* rt2, T* evscal, T* cs1, T* sn1) {
  using R = RealT<T>;
  const R zero = R(0), one = R(1), half = R(0.5), thresh = R(0.1);
  const T cone = T(1);

  // Special case: The matrix is actually diagonal. To avoid divide by zero
  // later, we treat this case separately.
  if (std::abs(b) == zero) {
    *rt1 = a;
    *rt2 = c;
    if (std::abs(*rt1) < std::abs(*rt2)) {
      const T tmp = *rt1;
      *rt1 = *rt2;
      *rt2 = tmp;
      *cs1 = zero;
      *sn1 = one;
    } else {
      *cs1 = one;
      *sn1 = zero;
    }
  } else {
    // Compute the eigenvalues and eigenvectors. The characteristic equation
    // is lambda**2 - (A+C) lambda + (A*C - B*B) and we solve it using the
    // quadratic formula.
    const T s = (a + c) * half;
    T t = (a - c) * half;

    // Take the square root carefully to avoid over/under flow.
    const R babs = std::abs(b);
    R tabs = std::abs(t);
    const R z = Max(babs, tabs);
    if (z > zero) {
      const T tz = t / z, bz = b / z;
      t = z * std::sqrt(tz * tz + bz * bz);
    }

    // Compute the two eigenvalues. RT1 and RT2 are exchanged if necessary so
    // that RT1 will have the greater magnitude.
    *rt1 = s + t;
    *rt2 = s - t;
    if (std::abs(*rt1) < std::abs(*rt2)) {
      const T tmp = *rt1;
      *rt1 = *rt2;
      *rt2 = tmp;
    }

    // Choose CS1 = 1 and SN1 to satisfy the first equation, then scale the
    // components of this eigenvector so that the matrix of eigenvectors X
    // satisfies X * X**T = I. If the norm of the eigenvalue matrix is less
    // than THRESH, set EVSCAL, the scalar constant which normalizes the
    // eigenvector matrix, to zero.
    *sn1 = (*rt1 - a) / b;
    tabs = std::abs(*sn1);
    if (tabs > one) {
      const T sn = *sn1 / tabs;
      t = tabs * std::sqrt((one / tabs) * (one / tabs) + sn * sn);
    } else {
      t = std::sqrt(cone + *sn1 * *sn1);
    }
    const R evnorm = std::abs(t);
    if (evnorm >= thresh) {
      *evscal = cone / t;
      *cs1 = *evscal;
      *sn1 = *sn1 * *evscal;
    } else {
      *evscal = zero;
    }
  }
}

// CLAEV2 / ZLAEV2: the eigendecomposition of the 2-by-2 Hermitian matrix
// [a b; conj(b) c]. Complex T only.
template <typename T>
void Laev2Complex(T a, T b, T c, RealT<T>* rt1, RealT<T>* rt2, RealT<T>* cs1,
                  T* sn1) {
  using R = RealT<T>;
  const R zero = R(0);
  T w;
  if (std::abs(b) == zero) {
    w = T(1);
  } else {
    w = std::conj(b) / std::abs(b);
  }
  R t;
  Laev2<R>(a.real(), std::abs(b), c.real(), rt1, rt2, cs1, &t);
  *sn1 = w * t;
}

// xLAPMR: rearranges the rows of the M-by-N matrix X as specified by the
// permutation K(1:M). K is used as scratch and restored.
template <typename T>
void Lapmr(bool forwrd, blasint m, blasint n, T* x, blasint ldx, blasint* k) {
  const Matrix<T> X(x, ldx);
  const Vector<blasint> K(k);
  blasint i, in, j, jj;

  if (m <= 1) return;
  for (i = 1; i <= m; ++i) K(i) = -K(i);

  if (forwrd) {
    // Forward permutation.
    for (i = 1; i <= m; ++i) {
      if (K(i) > 0) continue;
      j = i;
      K(j) = -K(j);
      in = K(j);
      while (K(in) <= 0) {
        for (jj = 1; jj <= n; ++jj) {
          const T temp = X(j, jj);
          X(j, jj) = X(in, jj);
          X(in, jj) = temp;
        }
        K(in) = -K(in);
        j = in;
        in = K(in);
      }
    }
  } else {
    // Backward permutation.
    for (i = 1; i <= m; ++i) {
      if (K(i) > 0) continue;
      K(i) = -K(i);
      j = K(i);
      while (j != i) {
        for (jj = 1; jj <= n; ++jj) {
          const T temp = X(i, jj);
          X(i, jj) = X(j, jj);
          X(j, jj) = temp;
        }
        K(j) = -K(j);
        j = K(j);
      }
    }
  }
}

// xLARFY: applies an elementary reflector to both sides of the symmetric (real
// T) or Hermitian (complex T) matrix C.
template <typename T>
void Larfy(char uplo, blasint n, const T* v, blasint incv, T tau, T* c,
           blasint ldc, T* work) {
  const T zero = T(0), one = T(1), half = T(0.5);
  if (tau == zero) return;

  // Form  w:= C * v
  Hemv(uplo, n, one, c, ldc, v, incv, zero, work, 1);
  const T alpha = -half * tau * Dotc(n, work, 1, v, incv);
  Axpy(n, alpha, v, incv, work, 1);

  // C := C - v * w**H - w * v**H
  Her2(uplo, n, -tau, v, incv, work, 1, c, ldc);
}

// xLARSCL2: X := D**-1 * X for the diagonal matrix D.
template <typename T>
void Larscl2(blasint m, blasint n, const RealT<T>* d, T* x, blasint ldx) {
  const Vector<const RealT<T>> D(d);
  const Matrix<T> X(x, ldx);
  for (blasint j = 1; j <= n; ++j) {
    for (blasint i = 1; i <= m; ++i) X(i, j) = X(i, j) / D(i);
  }
}

// xLASCL2: X := D * X for the diagonal matrix D.
template <typename T>
void Lascl2(blasint m, blasint n, const RealT<T>* d, T* x, blasint ldx) {
  const Vector<const RealT<T>> D(d);
  const Matrix<T> X(x, ldx);
  for (blasint j = 1; j <= n; ++j) {
    for (blasint i = 1; i <= m; ++i) X(i, j) = X(i, j) * D(i);
  }
}

// xLARMM: a factor s in (0, 1] such that C - (s A) B or C - A (s B) does not
// overflow, given the infinity norms of A, B and C. Real T.
template <typename R>
R Larmm(R anorm, R bnorm, R cnorm) {
  const R one = R(1), half = R(0.5), four = R(4);

  // Determine machine dependent parameters to control overflow.
  const R smlnum = Lamch<R>('S') / Lamch<R>('P');
  const R bignum = (one / smlnum) / four;

  // Compute a scale factor.
  R result = one;
  if (bnorm <= one) {
    if (anorm * bnorm > bignum - cnorm) result = half;
  } else {
    if (anorm > (bignum - cnorm) / bnorm) result = half / bnorm;
  }
  return result;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                       \
  template blasint Getf2<T>(blasint, blasint, T*, blasint, blasint*);       \
  template void Lapmr<T>(bool, blasint, blasint, T*, blasint, blasint*);    \
  template void Larfy<T>(char, blasint, const T*, blasint, T, T*, blasint,  \
                         T*);                                               \
  template void Larscl2<T>(blasint, blasint, const RealT<T>*, T*, blasint); \
  template void Lascl2<T>(blasint, blasint, const RealT<T>*, T*, blasint);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

#define HWYBLAS_SMALL(prefix, P, R, T)                                         \
  HWYBLAS_API void prefix##getf2_(const hwyblas_int* m, const hwyblas_int* n,  \
                                  P* a, const hwyblas_int* lda,                \
                                  hwyblas_int* ipiv, hwyblas_int* info) {      \
    *info = lapack::Getf2(*m, *n, As<T>(const_cast<R*>(a)), *lda, ipiv);       \
  }                                                                            \
  HWYBLAS_API void prefix##lapmr_(                                             \
      const hwyblas_int* forwrd, const hwyblas_int* m, const hwyblas_int* n,   \
      P* x, const hwyblas_int* ldx, hwyblas_int* k) {                          \
    lapack::Lapmr(*forwrd != 0, *m, *n, As<T>(x), *ldx, k);                    \
  }                                                                            \
  HWYBLAS_API void prefix##larfy_(const char* uplo, const hwyblas_int* n,      \
                                  const P* v, const hwyblas_int* incv,         \
                                  const P* tau, P* c, const hwyblas_int* ldc,  \
                                  P* work, size_t /*uplo_len*/) {              \
    lapack::Larfy(*uplo, *n, As<T>(const_cast<P*>(v)), *incv,                  \
                  *As<T>(const_cast<P*>(tau)), As<T>(c), *ldc, As<T>(work));   \
  }                                                                            \
  HWYBLAS_API void prefix##larscl2_(const hwyblas_int* m,                      \
                                    const hwyblas_int* n, const R* d, P* x,    \
                                    const hwyblas_int* ldx) {                  \
    lapack::Larscl2<T>(*m, *n, d, As<T>(x), *ldx);                             \
  }                                                                            \
  HWYBLAS_API void prefix##lascl2_(const hwyblas_int* m, const hwyblas_int* n, \
                                   const R* d, P* x, const hwyblas_int* ldx) { \
    lapack::Lascl2<T>(*m, *n, d, As<T>(x), *ldx);                              \
  }

HWYBLAS_SMALL(s, float, float, float)
HWYBLAS_SMALL(d, double, double, double)
HWYBLAS_SMALL(c, float, float, c32)
HWYBLAS_SMALL(z, double, double, c64)

#undef HWYBLAS_SMALL

#define HWYBLAS_SMALL_REAL(prefix, R)                               \
  HWYBLAS_API void prefix##lacon_(const hwyblas_int* n, R* v, R* x, \
                                  hwyblas_int* isgn, R* est,        \
                                  hwyblas_int* kase) {              \
    lapack::Lacon<R>(*n, v, x, isgn, est, kase);                    \
  }                                                                 \
  HWYBLAS_API R prefix##larmm_(const R* anorm, const R* bnorm,      \
                               const R* cnorm) {                    \
    return lapack::Larmm(*anorm, *bnorm, *cnorm);                   \
  }                                                                 \
  /* xLABAD does nothing since LAPACK 3.11. */                      \
  HWYBLAS_API void prefix##labad_(R* /*small*/, R* /*large*/) {}

HWYBLAS_SMALL_REAL(s, float)
HWYBLAS_SMALL_REAL(d, double)

#undef HWYBLAS_SMALL_REAL

#define HWYBLAS_SMALL_COMPLEX(prefix, R, T)                                    \
  HWYBLAS_API void prefix##lacon_(const hwyblas_int* n, R* v, R* x, R* est,    \
                                  hwyblas_int* kase) {                         \
    lapack::Lacon(*n, As<T>(v), As<T>(x), est, kase);                          \
  }                                                                            \
  HWYBLAS_API void prefix##lacrt_(                                             \
      const hwyblas_int* n, R* cx, const hwyblas_int* incx, R* cy,             \
      const hwyblas_int* incy, const R* c, const R* s) {                       \
    lapack::Lacrt(*n, As<T>(cx), *incx, As<T>(cy), *incy,                      \
                  *As<T>(const_cast<R*>(c)), *As<T>(const_cast<R*>(s)));       \
  }                                                                            \
  HWYBLAS_API void prefix##laesy_(const R* a, const R* b, const R* c, R* rt1,  \
                                  R* rt2, R* evscal, R* cs1, R* sn1) {         \
    lapack::Laesy(*As<T>(const_cast<R*>(a)), *As<T>(const_cast<R*>(b)),        \
                  *As<T>(const_cast<R*>(c)), As<T>(rt1), As<T>(rt2),           \
                  As<T>(evscal), As<T>(cs1), As<T>(sn1));                      \
  }                                                                            \
  HWYBLAS_API void prefix##laev2_(const R* a, const R* b, const R* c, R* rt1,  \
                                  R* rt2, R* cs1, R* sn1) {                    \
    lapack::Laev2Complex(*As<T>(const_cast<R*>(a)), *As<T>(const_cast<R*>(b)), \
                         *As<T>(const_cast<R*>(c)), rt1, rt2, cs1,             \
                         As<T>(sn1));                                          \
  }                                                                            \
  HWYBLAS_API void prefix##rscl_(const hwyblas_int* n, const R* a, R* x,       \
                                 const hwyblas_int* incx) {                    \
    lapack::RsclComplex(*n, *As<T>(const_cast<R*>(a)), As<T>(x), *incx);       \
  }

HWYBLAS_SMALL_COMPLEX(c, float, c32)
HWYBLAS_SMALL_COMPLEX(z, double, c64)

#undef HWYBLAS_SMALL_COMPLEX

HWYBLAS_API hwyblas_int lsamen_(const hwyblas_int* n, const char* ca,
                                const char* cb, size_t ca_len, size_t cb_len) {
  const hwyblas_int len = *n;
  if (static_cast<ptrdiff_t>(ca_len) < len ||
      static_cast<ptrdiff_t>(cb_len) < len) {
    return 0;
  }
  for (hwyblas_int i = 0; i < len; ++i) {
    if (!lapack::Lsame(ca[i], cb[i])) return 0;
  }
  return 1;
}

HWYBLAS_API void xerbla_array_(const char* srname_array,
                               const hwyblas_int* srname_len,
                               const hwyblas_int* info, size_t /*len*/) {
  char srname[32];
  for (char& ch : srname) ch = ' ';
  for (hwyblas_int i = 0; i < *srname_len && i < 32; ++i) {
    srname[i] = srname_array[i];
  }
  xerbla_(srname, info, sizeof(srname));
}

}  // extern "C"
