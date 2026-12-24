// Triangular matrices in packed storage: xTPTRI, xTPTRS, xTPCON, xTPRFS.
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
blasint Tptri(char uplo, char diag, blasint n, T* ap) {
  const T one = T(1);
  const T zero = T(0);
  const Vector<T> AP(ap);
  blasint j, jc, jclast, jj;
  bool nounit, upper;
  T ajj;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  nounit = Lsame(diag, 'N');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!nounit && !Lsame(diag, 'U')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  }
  if (info != 0) {
    Xerbla<T>("TPTRI", -info);
    return info;
  }
  // Check for singularity if non-unit.
  if (nounit) {
    if (upper) {
      jj = 0;
      for (info = 1; info <= n; ++info) {
        jj = jj + info;
        if (AP(jj) == zero) return info;
      }
    } else {
      jj = 1;
      for (info = 1; info <= n; ++info) {
        if (AP(jj) == zero) return info;
        jj = jj + n - info + 1;
      }
    }
    info = 0;
  }
  if (upper) {
    // Compute inverse of upper triangular matrix.
    jc = 1;
    for (j = 1; j <= n; ++j) {
      if (nounit) {
        AP(jc + j - 1) = one / AP(jc + j - 1);
        ajj = -AP(jc + j - 1);
      } else {
        ajj = -one;
      }
      // Compute elements 1:j-1 of j-th column.
      Tpmv('U', 'N', diag, j - 1, ap, AP.ptr(jc), 1);
      Scal(j - 1, ajj, AP.ptr(jc), 1);
      jc = jc + j;
    }
  } else {
    // Compute inverse of lower triangular matrix.
    jc = n * (n + 1) / 2;
    for (j = n; j >= 1; --j) {
      if (nounit) {
        AP(jc) = one / AP(jc);
        ajj = -AP(jc);
      } else {
        ajj = -one;
      }
      if (j < n) {
        // Compute elements j+1:n of j-th column.
        Tpmv('L', 'N', diag, n - j, AP.ptr(jclast), AP.ptr(jc + 1), 1);
        Scal(n - j, ajj, AP.ptr(jc + 1), 1);
      }
      jclast = jc;
      jc = jc - n + j - 2;
    }
  }
  return info;
}

template <typename T>
blasint Tptrs(char uplo, char trans, char diag, blasint n, blasint nrhs,
              const T* ap, T* b, blasint ldb) {
  const T zero = T(0);
  const Vector<const T> AP(ap);
  const Matrix<T> B(b, ldb);
  blasint j, jc;
  bool nounit, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  nounit = Lsame(diag, 'N');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!Lsame(trans, 'N') && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -2;
  } else if (!nounit && !Lsame(diag, 'U')) {
    info = -3;
  } else if (n < 0) {
    info = -4;
  } else if (nrhs < 0) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  }
  if (info != 0) {
    Xerbla<T>("TPTRS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Check for singularity.
  if (nounit) {
    if (upper) {
      jc = 1;
      for (info = 1; info <= n; ++info) {
        if (AP(jc + info - 1) == zero) return info;
        jc = jc + info;
      }
    } else {
      jc = 1;
      for (info = 1; info <= n; ++info) {
        if (AP(jc) == zero) return info;
        jc = jc + n - info + 1;
      }
    }
  }
  info = 0;
  // Solve  A * x = b,  A**T * x = b,  or  A**H * x = b.
  for (j = 1; j <= nrhs; ++j) {
    Tpsv(uplo, trans, diag, n, ap, B.ptr(1, j), 1);
  }
  return info;
}

template <typename T>
blasint Tpcon(char norm, char uplo, char diag, blasint n, const T* ap,
              RealT<T>* rcond_out, T* work, RealT<T>* rwork, blasint* iwork) {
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
  const Vector<const T> AP(ap);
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
  }
  if (info != 0) {
    Xerbla<T>("TPCON", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) {
    *rcond_out = one;
    return info;
  }
  *rcond_out = zero;
  smlnum = Lamch<R>('S') * R(Max<blasint>(1, n));
  // Compute the norm of the triangular matrix A.
  anorm = Lantp(norm, uplo, diag, n, ap, rw);
  // Continue only if ANORM > 0.
  if (anorm > zero) {
    // Estimate the norm of the inverse of A.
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
        info = Latps(uplo, 'N', diag, normin, n, ap, work, &scale, rw);
      } else {
        // Multiply by inv(A**H).
        info = Latps(uplo, 'C', diag, normin, n, ap, work, &scale, rw);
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
blasint Tprfs(char uplo, char trans, char diag, blasint n, blasint nrhs,
              const T* ap, const T* b, blasint ldb, const T* x, blasint ldx,
              RealT<T>* ferr, RealT<T>* berr, T* work, RealT<T>* rwork,
              blasint* iwork) {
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
  const Vector<const T> AP(ap);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<const T> X(x, ldx);
  blasint i, j, k, kase, kc, nz;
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
  } else if (nrhs < 0) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -10;
  }
  if (info != 0) {
    Xerbla<T>("TPRFS", -info);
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
  nz = n + 1;
  eps = Lamch<R>('E');
  safmin = Lamch<R>('S');
  safe1 = nz * safmin;
  safe2 = safe1 / eps;
  // Do for each right hand side
  for (j = 1; j <= nrhs; ++j) {
    // Compute residual R = B - op(A) * X,
    // where op(A) = A, A**T, or A**H, depending on TRANS.
    Copy(n, X.ptr(1, j), 1, wk, 1);
    Tpmv(uplo, trans, diag, n, ap, wk, 1);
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
        kc = 1;
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = 1; i <= k; ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AP(kc + i - 1)) * xk;
            }
            kc = kc + k;
          }
        } else {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = 1; i <= k - 1; ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AP(kc + i - 1)) * xk;
            }
            RWORK(k) = RWORK(k) + xk;
            kc = kc + k;
          }
        }
      } else {
        kc = 1;
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = k; i <= n; ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AP(kc + i - k)) * xk;
            }
            kc = kc + n - k + 1;
          }
        } else {
          for (k = 1; k <= n; ++k) {
            xk = Cabs1(X(k, j));
            for (i = k + 1; i <= n; ++i) {
              RWORK(i) = RWORK(i) + Cabs1(AP(kc + i - k)) * xk;
            }
            RWORK(k) = RWORK(k) + xk;
            kc = kc + n - k + 1;
          }
        }
      }
    } else {
      // Compute abs(A**H)*abs(X) + abs(B).
      if (upper) {
        kc = 1;
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            s = zero;
            for (i = 1; i <= k; ++i) {
              s = s + Cabs1(AP(kc + i - 1)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
            kc = kc + k;
          }
        } else {
          for (k = 1; k <= n; ++k) {
            s = Cabs1(X(k, j));
            for (i = 1; i <= k - 1; ++i) {
              s = s + Cabs1(AP(kc + i - 1)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
            kc = kc + k;
          }
        }
      } else {
        kc = 1;
        if (nounit) {
          for (k = 1; k <= n; ++k) {
            s = zero;
            for (i = k; i <= n; ++i) {
              s = s + Cabs1(AP(kc + i - k)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
            kc = kc + n - k + 1;
          }
        } else {
          for (k = 1; k <= n; ++k) {
            s = Cabs1(X(k, j));
            for (i = k + 1; i <= n; ++i) {
              s = s + Cabs1(AP(kc + i - k)) * Cabs1(X(i, j));
            }
            RWORK(k) = RWORK(k) + s;
            kc = kc + n - k + 1;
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
        Tpsv(uplo, transt, diag, n, ap, wk, 1);
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
      } else {
        // Multiply by inv(op(A))*diag(W).
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
        Tpsv(uplo, transn, diag, n, ap, wk, 1);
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

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                         \
  template blasint Tptri<T>(char, char, blasint, T*);                         \
  template blasint Tptrs<T>(char, char, char, blasint, blasint, const T*, T*, \
                            blasint);                                         \
  template blasint Tpcon<T>(char, char, char, blasint, const T*, RealT<T>*,   \
                            T*, RealT<T>*, blasint*);                         \
  template blasint Tprfs<T>(char, char, char, blasint, blasint, const T*,     \
                            const T*, blasint, const T*, blasint, RealT<T>*,  \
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

HWYBLAS_API void stptri_(const char* uplo, const char* diag,
                         const hwyblas_int* n, float* ap, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*diag_len*/) {
  *info = lapack::Tptri<float>(*uplo, *diag, *n, ap);
}

HWYBLAS_API void dtptri_(const char* uplo, const char* diag,
                         const hwyblas_int* n, double* ap, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*diag_len*/) {
  *info = lapack::Tptri<double>(*uplo, *diag, *n, ap);
}

HWYBLAS_API void ctptri_(const char* uplo, const char* diag,
                         const hwyblas_int* n, float* ap, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*diag_len*/) {
  *info = lapack::Tptri<c32>(*uplo, *diag, *n, As<c32>(ap));
}

HWYBLAS_API void ztptri_(const char* uplo, const char* diag,
                         const hwyblas_int* n, double* ap, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*diag_len*/) {
  *info = lapack::Tptri<c64>(*uplo, *diag, *n, As<c64>(ap));
}

HWYBLAS_API void stptrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const float* ap, float* b, const hwyblas_int* ldb,
                         hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/) {
  *info = lapack::Tptrs<float>(*uplo, *trans, *diag, *n, *nrhs, ap, b, *ldb);
}

HWYBLAS_API void dtptrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* ap, double* b, const hwyblas_int* ldb,
                         hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/) {
  *info = lapack::Tptrs<double>(*uplo, *trans, *diag, *n, *nrhs, ap, b, *ldb);
}

HWYBLAS_API void ctptrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const float* ap, float* b, const hwyblas_int* ldb,
                         hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/) {
  *info = lapack::Tptrs<c32>(*uplo, *trans, *diag, *n, *nrhs,
                             As<c32>(const_cast<float*>(ap)), As<c32>(b), *ldb);
}

HWYBLAS_API void ztptrs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* ap, double* b, const hwyblas_int* ldb,
                         hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/) {
  *info =
      lapack::Tptrs<c64>(*uplo, *trans, *diag, *n, *nrhs,
                         As<c64>(const_cast<double*>(ap)), As<c64>(b), *ldb);
}

HWYBLAS_API void stpcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const float* ap, float* rcond,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*norm_len*/, size_t /*uplo_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tpcon<float>(*norm, *uplo, *diag, *n, ap, rcond, work,
                               nullptr, iwork);
}

HWYBLAS_API void dtpcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const double* ap, double* rcond,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*norm_len*/, size_t /*uplo_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tpcon<double>(*norm, *uplo, *diag, *n, ap, rcond, work,
                                nullptr, iwork);
}

HWYBLAS_API void ctpcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const float* ap, float* rcond,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*norm_len*/, size_t /*uplo_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tpcon<c32>(*norm, *uplo, *diag, *n,
                             As<c32>(const_cast<float*>(ap)), rcond,
                             As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void ztpcon_(const char* norm, const char* uplo, const char* diag,
                         const hwyblas_int* n, const double* ap, double* rcond,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*norm_len*/, size_t /*uplo_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tpcon<c64>(*norm, *uplo, *diag, *n,
                             As<c64>(const_cast<double*>(ap)), rcond,
                             As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void stprfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const float* ap, const float* b,
                         const hwyblas_int* ldb, const float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tprfs<float>(*uplo, *trans, *diag, *n, *nrhs, ap, b, *ldb, x,
                               *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dtprfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* ap, const double* b,
                         const hwyblas_int* ldb, const double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tprfs<double>(*uplo, *trans, *diag, *n, *nrhs, ap, b, *ldb, x,
                                *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void ctprfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const float* ap, const float* b,
                         const hwyblas_int* ldb, const float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tprfs<c32>(
      *uplo, *trans, *diag, *n, *nrhs, As<c32>(const_cast<float*>(ap)),
      As<c32>(const_cast<float*>(b)), *ldb, As<c32>(const_cast<float*>(x)),
      *ldx, ferr, berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void ztprfs_(const char* uplo, const char* trans, const char* diag,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* ap, const double* b,
                         const hwyblas_int* ldb, const double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/, size_t /*trans_len*/,
                         size_t /*diag_len*/) {
  *info = lapack::Tprfs<c64>(
      *uplo, *trans, *diag, *n, *nrhs, As<c64>(const_cast<double*>(ap)),
      As<c64>(const_cast<double*>(b)), *ldb, As<c64>(const_cast<double*>(x)),
      *ldx, ferr, berr, As<c64>(work), rwork, nullptr);
}

}  // extern "C"
