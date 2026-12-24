// Triangular band matrices: condition estimate (xTBCON) and error bounds
// (xTBRFS).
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
blasint Tbcon(char norm, char uplo, char diag, blasint n, blasint kd,
              const T* ab, blasint ldab, RealT<T>* rcond_out, T* work,
              RealT<T>* rwork, blasint* iwork) {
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
  blasint ix, kase, kase1;
  bool nounit, onenrm, upper;
  R ainvnm, anorm, scale, smlnum, xnorm;
  char normin;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  onenrm = norm == '1' || Lsame(norm, 'O');
  nounit = Lsame(diag, 'N');
  if (!onenrm && !Lsame(norm, 'I')) {
    info = -1;
  } else if (!upper && !Lsame(uplo, 'L')) {
    info = -2;
  } else if (!nounit && !Lsame(diag, 'U')) {
    info = -3;
  } else if (n < 0) {
    info = -4;
  } else if (kd < 0) {
    info = -5;
  } else if (ldab < kd + 1) {
    info = -7;
  }
  if (info != 0) {
    Xerbla<T>("TBCON", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) {
    *rcond_out = one;
    return info;
  }
  *rcond_out = zero;
  smlnum = Lamch<R>('S') * R(Max<blasint>(n, 1));
  // Compute the 1-norm of the triangular matrix A or A**H.
  anorm = Lantb(norm, uplo, diag, n, kd, ab, ldab, rw);
  // Continue only if ANORM > 0.
  if (anorm > zero) {
    // Estimate the 1-norm of the inverse of A.
    ainvnm = zero;
    normin = 'N';
    if (onenrm) {
      kase1 = 1;
    } else {
      kase1 = 2;
    }
    kase = 0;
  L10:
    lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
    if (kase != 0) {
      if (kase == kase1) {
        // Multiply by inv(A).
        info =
            Latbs(uplo, 'N', diag, normin, n, kd, ab, ldab, work, &scale, rw);
      } else {
        // Multiply by inv(A**H).
        info =
            Latbs(uplo, 'C', diag, normin, n, kd, ab, ldab, work, &scale, rw);
      }
      normin = 'Y';
      // Multiply by 1/SCALE if doing so will not cause overflow.
      if (scale != one) {
        ix = Iamax(n, work, 1);
        xnorm = Cabs1(WORK(ix));
        if (scale < xnorm * smlnum || scale == zero) goto L20;
        Rscl(n, scale, work, 1);
      }
      goto L10;
    }
    // Compute the estimate of the reciprocal condition number.
    if (ainvnm != zero) *rcond_out = (one / anorm) / ainvnm;
  }
L20:
  return info;
}

template <typename T>
blasint Tbrfs(char uplo, char trans, char diag, blasint n, blasint kd,
              blasint nrhs, const T* ab, blasint ldab, const T* b, blasint ldb,
              const T* x, blasint ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
              RealT<T>* rwork, blasint* iwork) {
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

  const R zero = R(0.0);
  const T one = T(1);
  const Matrix<const T> AB(ab, ldab);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<const T> X(x, ldx);
  blasint i, j, k, kase, nz;
  bool notran, nounit, upper;
  R eps, lstres, s, safe1, safe2, safmin, xk;
  char transn, transt;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  notran = Lsame(trans, 'N');
  nounit = Lsame(diag, 'N');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!notran && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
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
  } else if (ldx < Max<blasint>(1, n)) {
    info = -12;
  }
  if (info != 0) {
    Xerbla<T>("TBRFS", -info);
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
  if (notran) {
    transn = 'N';
    transt = 'C';
  } else {
    transn = 'C';
    transt = 'N';
  }
  // NZ = maximum number of nonzero elements in each row of A, plus 1
  nz = kd + 2;
  eps = Lamch<R>('E');
  safmin = Lamch<R>('S');
  safe1 = nz * safmin;
  safe2 = safe1 / eps;
  // Do for each right hand side
  for (j = 1; j <= nrhs; ++j) {
    // Compute residual R = B - op(A) * X,
    // where op(A) = A, A**T, or A**H, depending on TRANS.
    Copy(n, X.ptr(1, j), 1, wk, 1);
    Tbmv(uplo, trans, diag, n, kd, ab, ldab, wk, 1);
    Axpy(n, -one, B.ptr(1, j), 1, wk, 1);
    // Compute componentwise relative backward error from formula
    // max(i) ( abs(R(i)) / ( abs(op(A))*abs(X) + abs(B) )(i) )
    // where abs(Z) is the componentwise absolute value of the matrix
    // or vector Z.  If the i-th component of the denominator is less
    // than SAFE2, then SAFE1 is added to the i-th components of the
    // numerator and denominator before dividing.
    for (i = 1; i <= n; ++i) {
      RWORK(i) = Cabs1(B(i, j));
    }
    if (notran) {
      // Compute abs(A)*abs(X) + abs(B).
      if (upper) {
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = Max<blasint>(1, k - kd); i <= k; ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AB(kd + 1 + i - k, k)) * xk;
            }
          }
        } else {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = Max<blasint>(1, k - kd); i <= k - 1; ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AB(kd + 1 + i - k, k)) * xk;
            }
            RWORK(k) = RWORK(k) + xk;
          }
        }
      } else {
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = k; i <= Min<blasint>(n, k + kd); ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AB(1 + i - k, k)) * xk;
            }
          }
        } else {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = k + 1; i <= Min<blasint>(n, k + kd); ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AB(1 + i - k, k)) * xk;
            }
            RWORK(k) = RWORK(k) + xk;
          }
        }
      }
    } else {
      // Compute abs(A**H)*abs(X) + abs(B).
      if (upper) {
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            s = zero;
            for (i = Max<blasint>(1, k - kd); i <= k; ++i) {
              s = s + Cabs1(AB(kd + 1 + i - k, k)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
          }
        } else {
          for (k = 1; k <= n; ++k) {
            s = Cabs1(X(k, j));
            for (i = Max<blasint>(1, k - kd); i <= k - 1; ++i) {
              s = s + Cabs1(AB(kd + 1 + i - k, k)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
          }
        }
      } else {
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            s = zero;
            for (i = k; i <= Min<blasint>(n, k + kd); ++i) {
              s = s + Cabs1(AB(1 + i - k, k)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
          }
        } else {
          for (k = 1; k <= n; ++k) {
            s = Cabs1(X(k, j));
            for (i = k + 1; i <= Min<blasint>(n, k + kd); ++i) {
              s = s + Cabs1(AB(1 + i - k, k)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
          }
        }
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
    // Bound error from formula
    // norm(X - XTRUE) / norm(X) .le. FERR =
    // norm( abs(inv(op(A)))*
    // ( abs(R) + NZ*EPS*( abs(op(A))*abs(X)+abs(B) ))) / norm(X)
    // where
    // norm(Z) is the magnitude of the largest component of Z
    // inv(op(A)) is the inverse of op(A)
    // abs(Z) is the componentwise absolute value of the matrix or
    // vector Z
    // NZ is the maximum number of nonzeros in any row of A, plus 1
    // EPS is machine epsilon
    // The i-th component of abs(R)+NZ*EPS*(abs(op(A))*abs(X)+abs(B))
    // is incremented by SAFE1 if the i-th component of
    // abs(op(A))*abs(X) + abs(B) is less than SAFE2.
    // Use ZLACN2 to estimate the infinity-norm of the matrix
    // inv(op(A)) * diag(W),
    // where W = abs(R) + NZ*EPS*( abs(op(A))*abs(X)+abs(B) )))
    for (i = 1; i <= n; ++i) {
      if (RWORK(i) > safe2) {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i);
      } else {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i) + safe1;
      }
    }
    kase = 0;
  L210:
    lacn2(WORK.ptr(n + 1), wk, FERR.ptr(j), &kase, isave);
    if (kase != 0) {
      if (kase == 1) {
        // Multiply by diag(W)*inv(op(A)**H).
        Tbsv(uplo, transt, diag, n, kd, ab, ldab, wk, 1);
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
      } else {
        // Multiply by inv(op(A))*diag(W).
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
        Tbsv(uplo, transn, diag, n, kd, ab, ldab, wk, 1);
      }
      goto L210;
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

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                       \
  template blasint Tbcon<T>(char, char, char, blasint, blasint, const T*,   \
                            blasint, RealT<T>*, T*, RealT<T>*, blasint*);   \
  template blasint Tbrfs<T>(char, char, char, blasint, blasint, blasint,    \
                            const T*, blasint, const T*, blasint, const T*, \
                            blasint, RealT<T>*, RealT<T>*, T*, RealT<T>*,   \
                            blasint*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void stbcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const float* ab, const hwyblas_int* ldab, float* rcond,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*norm_len*/, size_t /*uplo_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbcon<float>(*norm, *uplo, *diag, *n, *kd, ab, *ldab, rcond,
                               work, nullptr, iwork);
}

HWYBLAS_API void dtbcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const double* ab, const hwyblas_int* ldab,
                         double* rcond, double* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*norm_len*/,
                         size_t /*uplo_len*/, size_t /*diag_len*/) {
  *info = lapack::Tbcon<double>(*norm, *uplo, *diag, *n, *kd, ab, *ldab, rcond,
                                work, nullptr, iwork);
}

HWYBLAS_API void ctbcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const float* ab, const hwyblas_int* ldab, float* rcond,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*norm_len*/, size_t /*uplo_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbcon<c32>(*norm, *uplo, *diag, *n, *kd,
                             As<c32>(const_cast<float*>(ab)), *ldab, rcond,
                             As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void ztbcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const double* ab, const hwyblas_int* ldab,
                         double* rcond, double* work, double* rwork,
                         hwyblas_int* info, size_t /*norm_len*/,
                         size_t /*uplo_len*/, size_t /*diag_len*/) {
  *info = lapack::Tbcon<c64>(*norm, *uplo, *diag, *n, *kd,
                             As<c64>(const_cast<double*>(ab)), *ldab, rcond,
                             As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void stbrfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const float* ab,
                         const hwyblas_int* ldab, const float* b,
                         const hwyblas_int* ldb, const float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info =
      lapack::Tbrfs<float>(*uplo, *trans, *diag, *n, *kd, *nrhs, ab, *ldab, b,
                           *ldb, x, *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dtbrfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const double* ab,
                         const hwyblas_int* ldab, const double* b,
                         const hwyblas_int* ldb, const double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info =
      lapack::Tbrfs<double>(*uplo, *trans, *diag, *n, *kd, *nrhs, ab, *ldab, b,
                            *ldb, x, *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void ctbrfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const float* ab,
                         const hwyblas_int* ldab, const float* b,
                         const hwyblas_int* ldb, const float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbrfs<c32>(*uplo, *trans, *diag, *n, *kd, *nrhs,
                             As<c32>(const_cast<float*>(ab)), *ldab,
                             As<c32>(const_cast<float*>(b)), *ldb,
                             As<c32>(const_cast<float*>(x)), *ldx, ferr, berr,
                             As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void ztbrfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* kd,
                         const hwyblas_int* nrhs, const double* ab,
                         const hwyblas_int* ldab, const double* b,
                         const hwyblas_int* ldb, const double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tbrfs<c64>(*uplo, *trans, *diag, *n, *kd, *nrhs,
                             As<c64>(const_cast<double*>(ab)), *ldab,
                             As<c64>(const_cast<double*>(b)), *ldb,
                             As<c64>(const_cast<double*>(x)), *ldx, ferr, berr,
                             As<c64>(work), rwork, nullptr);
}

}  // extern "C"
