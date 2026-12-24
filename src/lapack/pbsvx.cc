// Positive definite band matrices: condition estimate (xPBCON), iterative
// refinement (xPBRFS) and the expert driver (xPBSVX).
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
blasint Pbcon(char uplo, blasint n, blasint kd, const T* ab, blasint ldab,
              RealT<T> anorm, RealT<T>* rcond_out, T* work, RealT<T>* rwork,
              blasint* iwork) {
  using R = RealT<T>;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) rw = work + 2 * n;
  const auto lacn2 = [&](T* v, T* xv, R* est, blasint* kase_p, blasint* save) {
    if constexpr (IsComplex<T>::value) {
      Lacn2(n, v, xv, est, kase_p, save);
    } else {
      Lacn2(n, v, xv, iwork, est, kase_p, save);
    }
  };

  const R one = R(1.0);
  const R zero = R(0.0);
  const Matrix<const T> AB(ab, ldab);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(work);
  blasint ix, kase;
  bool upper;
  R ainvnm, scale, scalel, scaleu, smlnum;
  char normin;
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
  } else if (anorm < zero) {
    info = -6;
  }
  if (info != 0) {
    Xerbla<T>("PBCON", -info);
    return info;
  }
  // Quick return if possible
  *rcond_out = zero;
  if (n == 0) {
    *rcond_out = one;
    return info;
  } else if (anorm == zero) {
    return info;
  }
  smlnum = Lamch<R>('S');
  // Estimate the 1-norm of the inverse.
  kase = 0;
  normin = 'N';
L10:
  lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
  if (kase != 0) {
    if (upper) {
      // Multiply by inv(U**H).
      info = Latbs('U', 'C', 'N', normin, n, kd, ab, ldab, work, &scalel, rw);
      normin = 'Y';
      // Multiply by inv(U).
      info = Latbs('U', 'N', 'N', normin, n, kd, ab, ldab, work, &scaleu, rw);
    } else {
      // Multiply by inv(L).
      info = Latbs('L', 'N', 'N', normin, n, kd, ab, ldab, work, &scalel, rw);
      normin = 'Y';
      // Multiply by inv(L**H).
      info = Latbs('L', 'C', 'N', normin, n, kd, ab, ldab, work, &scaleu, rw);
    }
    // Multiply by 1/SCALE if doing so will not cause overflow.
    scale = scalel * scaleu;
    if (scale != one) {
      ix = Iamax(n, work, 1);
      if (scale < Cabs1(WORK(ix)) * smlnum || scale == zero) goto L20;
      Rscl(n, scale, work, 1);
    }
    goto L10;
  }
  // Compute the estimate of the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
L20:
  return info;
}

template <typename T>
blasint Pbrfs(char uplo, blasint n, blasint kd, blasint nrhs, const T* ab,
              blasint ldab, const T* afb, blasint ldafb, const T* b,
              blasint ldb, T* x, blasint ldx, RealT<T>* ferr, RealT<T>* berr,
              T* work, RealT<T>* rwork, blasint* iwork) {
  using R = RealT<T>;
  T* wk = work;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) {
    wk = work + n;
    rw = work;
  }
  const auto lacn2 = [&](T* v, T* xv, R* est, blasint* kase_p, blasint* save) {
    if constexpr (IsComplex<T>::value) {
      Lacn2(n, v, xv, est, kase_p, save);
    } else {
      Lacn2(n, v, xv, iwork, est, kase_p, save);
    }
  };

  const blasint itmax = 5;
  const R zero = R(0.0);
  const T one = T(1);
  const R two = R(2.0);
  const R three = R(3.0);
  const Matrix<const T> AB(ab, ldab);
  const Matrix<const T> AFB(afb, ldafb);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<T> X(x, ldx);
  blasint count, i, j, k, kase, l, nz;
  bool upper;
  R eps, lstres, s, safe1, safe2, safmin, xk;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (kd < 0) {
    info = -3;
  } else if (nrhs < 0) {
    info = -4;
  } else if (ldab < kd + 1) {
    info = -6;
  } else if (ldafb < kd + 1) {
    info = -8;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -10;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -12;
  }
  if (info != 0) {
    Xerbla<T>("PBRFS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) {
    for (j = 1; j <= nrhs; ++j) {
      FERR(j) = zero;
      BERR(j) = zero;
    }
    return info;
  }
  // NZ = maximum number of nonzero elements in each row of A, plus 1
  nz = Min<blasint>(n + 1, 2 * kd + 2);
  eps = Lamch<R>('E');
  safmin = Lamch<R>('S');
  safe1 = nz * safmin;
  safe2 = safe1 / eps;
  // Do for each right hand side
  for (j = 1; j <= nrhs; ++j) {
    count = 1;
    lstres = three;
  L20:
    // Loop until stopping criterion is satisfied.
    // Compute residual R = B - A * X
    Copy(n, B.ptr(1, j), 1, wk, 1);
    Hbmv(uplo, n, kd, -one, ab, ldab, X.ptr(1, j), 1, one, wk, 1);
    // Compute componentwise relative backward error from formula
    // max(i) ( abs(R(i)) / ( abs(A)*abs(X) + abs(B) )(i) )
    // where abs(Z) is the componentwise absolute value of the matrix
    // or vector Z.  If the i-th component of the denominator is less
    // than SAFE2, then SAFE1 is added to the i-th components of the
    // numerator and denominator before dividing.
    for (i = 1; i <= n; ++i) {
      RWORK(i) = Cabs1(B(i, j));
    }
    // Compute abs(A)*abs(X) + abs(B).
    if (upper) {
      for (k = 1; k <= n; ++k) {
        s = zero;
        xk = Cabs1(X(k, j));
        l = kd + 1 - k;
        for (i = Max<blasint>(1, k - kd); i <= k - 1; ++i) {
          RWORK(i) = RWORK(i) + Cabs1(AB(l + i, k)) * xk;
          s = s + Cabs1(AB(l + i, k)) * Cabs1(X(i, j));
        }
        RWORK(k) = RWORK(k) + std::abs(std::real(AB(kd + 1, k))) * xk + s;
      }
    } else {
      for (k = 1; k <= n; ++k) {
        s = zero;
        xk = Cabs1(X(k, j));
        RWORK(k) = RWORK(k) + std::abs(std::real(AB(1, k))) * xk;
        l = 1 - k;
        for (i = k + 1; i <= Min<blasint>(n, k + kd); ++i) {
          RWORK(i) = RWORK(i) + Cabs1(AB(l + i, k)) * xk;
          s = s + Cabs1(AB(l + i, k)) * Cabs1(X(i, j));
        }
        RWORK(k) = RWORK(k) + s;
      }
    }
    s = zero;
    for (i = 1; i <= n; ++i) {
      if (RWORK(i) > safe2) {
        s = Max(s, Cabs1(WORK(i)) / RWORK(i));
      } else {
        s = Max(s, (Cabs1(WORK(i)) + safe1) / (RWORK(i) + safe1));
      }
    }
    BERR(j) = s;
    // Test stopping criterion. Continue iterating if
    // 1) The residual BERR(J) is larger than machine epsilon, and
    // 2) BERR(J) decreased by at least a factor of 2 during the
    // last iteration, and
    // 3) At most ITMAX iterations tried.
    if (BERR(j) > eps && two * BERR(j) <= lstres && count <= itmax) {
      // Update solution and try again.
      info = Pbtrs(uplo, n, kd, 1, afb, ldafb, wk, n);
      Axpy(n, one, wk, 1, X.ptr(1, j), 1);
      lstres = BERR(j);
      count = count + 1;
      goto L20;
    }
    // Bound error from formula
    // norm(X - XTRUE) / norm(X) .le. FERR =
    // norm( abs(inv(A))*
    // ( abs(R) + NZ*EPS*( abs(A)*abs(X)+abs(B) ))) / norm(X)
    // where
    // norm(Z) is the magnitude of the largest component of Z
    // inv(A) is the inverse of A
    // abs(Z) is the componentwise absolute value of the matrix or
    // vector Z
    // NZ is the maximum number of nonzeros in any row of A, plus 1
    // EPS is machine epsilon
    // The i-th component of abs(R)+NZ*EPS*(abs(A)*abs(X)+abs(B))
    // is incremented by SAFE1 if the i-th component of
    // abs(A)*abs(X) + abs(B) is less than SAFE2.
    // Use ZLACN2 to estimate the infinity-norm of the matrix
    // inv(A) * diag(W),
    // where W = abs(R) + NZ*EPS*( abs(A)*abs(X)+abs(B) )))
    for (i = 1; i <= n; ++i) {
      if (RWORK(i) > safe2) {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i);
      } else {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i) + safe1;
      }
    }
    kase = 0;
  L100:
    lacn2(WORK.ptr(n + 1), wk, FERR.ptr(j), &kase, isave);
    if (kase != 0) {
      if (kase == 1) {
        // Multiply by diag(W)*inv(A**H).
        info = Pbtrs(uplo, n, kd, 1, afb, ldafb, wk, n);
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
      } else if (kase == 2) {
        // Multiply by inv(A)*diag(W).
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
        info = Pbtrs(uplo, n, kd, 1, afb, ldafb, wk, n);
      }
      goto L100;
    }
    // Normalize error.
    lstres = zero;
    for (i = 1; i <= n; ++i) {
      lstres = Max(lstres, Cabs1(X(i, j)));
    }
    if (lstres != zero) FERR(j) = FERR(j) / lstres;
  }
  return info;
}

template <typename T>
blasint Pbsvx(char fact, char uplo, blasint n, blasint kd, blasint nrhs, T* ab,
              blasint ldab, T* afb, blasint ldafb, char* equed, RealT<T>* s,
              T* b, blasint ldb, T* x, blasint ldx, RealT<T>* rcond_out,
              RealT<T>* ferr, RealT<T>* berr, T* work, RealT<T>* rwork,
              blasint* iwork) {
  using R = RealT<T>;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) rw = work;

  const R zero = R(0.0);
  const R one = R(1.0);
  const Matrix<T> AB(ab, ldab);
  const Matrix<T> AFB(afb, ldafb);
  const Matrix<T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  const Vector<R> RWORK(rw);
  const Vector<R> S(s);
  const Vector<T> WORK(work);
  const Matrix<T> X(x, ldx);
  blasint i, infequ, j, j1, j2;
  bool equil, nofact, rcequ, upper;
  R amax, anorm, bignum, scond, smax, smin, smlnum;
  blasint info = 0;
  nofact = Lsame(fact, 'N');
  equil = Lsame(fact, 'E');
  upper = Lsame(uplo, 'U');
  if (nofact || equil) {
    *equed = 'N';
    rcequ = false;
  } else {
    rcequ = Lsame(*equed, 'Y');
    smlnum = Lamch<R>('S');
    bignum = one / smlnum;
  }
  // Test the input parameters.
  if (!nofact && !equil && !Lsame(fact, 'F')) {
    info = -1;
  } else if (!upper && !Lsame(uplo, 'L')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (kd < 0) {
    info = -4;
  } else if (nrhs < 0) {
    info = -5;
  } else if (ldab < kd + 1) {
    info = -7;
  } else if (ldafb < kd + 1) {
    info = -9;
  } else if (Lsame(fact, 'F') && !(rcequ || Lsame(*equed, 'N'))) {
    info = -10;
  } else {
    if (rcequ) {
      smin = bignum;
      smax = zero;
      for (j = 1; j <= n; ++j) {
        smin = Min(smin, S(j));
        smax = Max(smax, S(j));
      }
      if (smin <= zero) {
        info = -11;
      } else if (n > 0) {
        scond = Max(smin, smlnum) / Min(smax, bignum);
      } else {
        scond = one;
      }
    }
    if (info == 0) {
      if (ldb < Max<blasint>(1, n)) {
        info = -13;
      } else if (ldx < Max<blasint>(1, n)) {
        info = -15;
      }
    }
  }
  if (info != 0) {
    Xerbla<T>("PBSVX", -info);
    return info;
  }
  if (equil) {
    // Compute row and column scalings to equilibrate the matrix A.
    infequ = Pbequ(uplo, n, kd, ab, ldab, s, &scond, &amax);
    if (infequ == 0) {
      // Equilibrate the matrix.
      if constexpr (IsComplex<T>::value) {
        Laqhb<T>(uplo, n, kd, ab, ldab, s, scond, amax, equed);
      } else {
        Laqsb<T>(uplo, n, kd, ab, ldab, s, scond, amax, equed);
      }
      rcequ = Lsame(*equed, 'Y');
    }
  }
  // Scale the right-hand side.
  if (rcequ) {
    for (j = 1; j <= nrhs; ++j) {
      for (i = 1; i <= n; ++i) {
        B(i, j) = S(i) * B(i, j);
      }
    }
  }
  if (nofact || equil) {
    // Compute the Cholesky factorization A = U**H *U or A = L*L**H.
    if (upper) {
      for (j = 1; j <= n; ++j) {
        j1 = Max<blasint>(j - kd, 1);
        Copy(j - j1 + 1, AB.ptr(kd + 1 - j + j1, j), 1,
             AFB.ptr(kd + 1 - j + j1, j), 1);
      }
    } else {
      for (j = 1; j <= n; ++j) {
        j2 = Min<blasint>(j + kd, n);
        Copy(j2 - j + 1, AB.ptr(1, j), 1, AFB.ptr(1, j), 1);
      }
    }
    info = Pbtrf(uplo, n, kd, afb, ldafb);
    // Return if INFO is non-zero.
    if (info > 0) {
      *rcond_out = zero;
      return info;
    }
  }
  // Compute the norm of the matrix A.
  if constexpr (IsComplex<T>::value) {
    anorm = Lanhb<T>('1', uplo, n, kd, ab, ldab, rw);
  } else {
    anorm = Lansb<T>('1', uplo, n, kd, ab, ldab, rw);
  }
  // Compute the reciprocal of the condition number of A.
  info = Pbcon(uplo, n, kd, afb, ldafb, anorm, rcond_out, work, rwork, iwork);
  // Compute the solution matrix X.
  Lacpy('F', n, nrhs, b, ldb, x, ldx);
  info = Pbtrs(uplo, n, kd, nrhs, afb, ldafb, x, ldx);
  // Use iterative refinement to improve the computed solution and
  // compute error bounds and backward error estimates for it.
  info = Pbrfs(uplo, n, kd, nrhs, ab, ldab, afb, ldafb, b, ldb, x, ldx, ferr,
               berr, work, rwork, iwork);
  // Transform the solution matrix X to a solution of the original
  // system.
  if (rcequ) {
    for (j = 1; j <= nrhs; ++j) {
      for (i = 1; i <= n; ++i) {
        X(i, j) = S(i) * X(i, j);
      }
    }
    for (j = 1; j <= nrhs; ++j) {
      FERR(j) = FERR(j) / scond;
    }
  }
  // Set INFO = N+1 if the matrix is singular to working precision.
  if (*rcond_out < Lamch<R>('E')) info = n + 1;
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                          \
  template blasint Pbcon<T>(char, blasint, blasint, const T*, blasint,         \
                            RealT<T>, RealT<T>*, T*, RealT<T>*, blasint*);     \
  template blasint Pbrfs<T>(char, blasint, blasint, blasint, const T*,         \
                            blasint, const T*, blasint, const T*, blasint, T*, \
                            blasint, RealT<T>*, RealT<T>*, T*, RealT<T>*,      \
                            blasint*);                                         \
  template blasint Pbsvx<T>(char, char, blasint, blasint, blasint, T*,         \
                            blasint, T*, blasint, char*, RealT<T>*, T*,        \
                            blasint, T*, blasint, RealT<T>*, RealT<T>*,        \
                            RealT<T>*, T*, RealT<T>*, blasint*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void spbcon_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const float* ab,
                         const hwyblas_int* ldab, const float* anorm,
                         float* rcond, float* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pbcon<float>(*uplo, *n, *kd, ab, *ldab, *anorm, rcond, work,
                               nullptr, iwork);
}

HWYBLAS_API void dpbcon_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const double* ab,
                         const hwyblas_int* ldab, const double* anorm,
                         double* rcond, double* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pbcon<double>(*uplo, *n, *kd, ab, *ldab, *anorm, rcond, work,
                                nullptr, iwork);
}

HWYBLAS_API void cpbcon_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const float* ab,
                         const hwyblas_int* ldab, const float* anorm,
                         float* rcond, float* work, float* rwork,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info =
      lapack::Pbcon<c32>(*uplo, *n, *kd, As<c32>(const_cast<float*>(ab)), *ldab,
                         *anorm, rcond, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zpbcon_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const double* ab,
                         const hwyblas_int* ldab, const double* anorm,
                         double* rcond, double* work, double* rwork,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info =
      lapack::Pbcon<c64>(*uplo, *n, *kd, As<c64>(const_cast<double*>(ab)),
                         *ldab, *anorm, rcond, As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void spbrfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const hwyblas_int* nrhs,
                         const float* ab, const hwyblas_int* ldab,
                         const float* afb, const hwyblas_int* ldafb,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pbrfs<float>(*uplo, *n, *kd, *nrhs, ab, *ldab, afb, *ldafb, b,
                               *ldb, x, *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dpbrfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const hwyblas_int* nrhs,
                         const double* ab, const hwyblas_int* ldab,
                         const double* afb, const hwyblas_int* ldafb,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info =
      lapack::Pbrfs<double>(*uplo, *n, *kd, *nrhs, ab, *ldab, afb, *ldafb, b,
                            *ldb, x, *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void cpbrfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const hwyblas_int* nrhs,
                         const float* ab, const hwyblas_int* ldab,
                         const float* afb, const hwyblas_int* ldafb,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pbrfs<c32>(
      *uplo, *n, *kd, *nrhs, As<c32>(const_cast<float*>(ab)), *ldab,
      As<c32>(const_cast<float*>(afb)), *ldafb, As<c32>(const_cast<float*>(b)),
      *ldb, As<c32>(x), *ldx, ferr, berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zpbrfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* kd, const hwyblas_int* nrhs,
                         const double* ab, const hwyblas_int* ldab,
                         const double* afb, const hwyblas_int* ldafb,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pbrfs<c64>(*uplo, *n, *kd, *nrhs,
                             As<c64>(const_cast<double*>(ab)), *ldab,
                             As<c64>(const_cast<double*>(afb)), *ldafb,
                             As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x),
                             *ldx, ferr, berr, As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void spbsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, float* ab,
                         const hwyblas_int* ldab, float* afb,
                         const hwyblas_int* ldafb, char* equed, float* s,
                         float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info = lapack::Pbsvx<float>(*fact, *uplo, *n, *kd, *nrhs, ab, *ldab, afb,
                               *ldafb, equed, s, b, *ldb, x, *ldx, rcond, ferr,
                               berr, work, nullptr, iwork);
}

HWYBLAS_API void dpbsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, double* ab,
                         const hwyblas_int* ldab, double* afb,
                         const hwyblas_int* ldafb, char* equed, double* s,
                         double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info = lapack::Pbsvx<double>(*fact, *uplo, *n, *kd, *nrhs, ab, *ldab, afb,
                                *ldafb, equed, s, b, *ldb, x, *ldx, rcond, ferr,
                                berr, work, nullptr, iwork);
}

HWYBLAS_API void cpbsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, float* ab,
                         const hwyblas_int* ldab, float* afb,
                         const hwyblas_int* ldafb, char* equed, float* s,
                         float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, float* rwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info = lapack::Pbsvx<c32>(*fact, *uplo, *n, *kd, *nrhs, As<c32>(ab), *ldab,
                             As<c32>(afb), *ldafb, equed, s, As<c32>(b), *ldb,
                             As<c32>(x), *ldx, rcond, ferr, berr, As<c32>(work),
                             rwork, nullptr);
}

HWYBLAS_API void zpbsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, double* ab,
                         const hwyblas_int* ldab, double* afb,
                         const hwyblas_int* ldafb, char* equed, double* s,
                         double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, double* rwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info = lapack::Pbsvx<c64>(*fact, *uplo, *n, *kd, *nrhs, As<c64>(ab), *ldab,
                             As<c64>(afb), *ldafb, equed, s, As<c64>(b), *ldb,
                             As<c64>(x), *ldx, rcond, ferr, berr, As<c64>(work),
                             rwork, nullptr);
}

}  // extern "C"
