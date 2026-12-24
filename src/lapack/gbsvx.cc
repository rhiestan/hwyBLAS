// General band matrices: iterative refinement (xGBRFS) and the expert driver
// (xGBSVX).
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
blasint Gbrfs(char trans, blasint n, blasint kl, blasint ku, blasint nrhs,
              const T* ab, blasint ldab, const T* afb, blasint ldafb,
              const blasint* ipiv, const T* b, blasint ldb, T* x, blasint ldx,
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

  const blasint itmax = 5;
  const R zero = R(0.0);
  const T cone = T(1);
  const R two = R(2.0);
  const R three = R(3.0);
  const Matrix<const T> AB(ab, ldab);
  const Matrix<const T> AFB(afb, ldafb);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<T> X(x, ldx);
  blasint count, i, j, k, kase, kk, nz;
  bool notran;
  R eps, lstres, s, safe1, safe2, safmin, xk;
  char transn, transt;
  blasint info = 0;
  notran = Lsame(trans, 'N');
  if (!notran && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (kl < 0) {
    info = -3;
  } else if (ku < 0) {
    info = -4;
  } else if (nrhs < 0) {
    info = -5;
  } else if (ldab < kl + ku + 1) {
    info = -7;
  } else if (ldafb < 2 * kl + ku + 1) {
    info = -9;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -12;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -14;
  }
  if (info != 0) {
    Xerbla<T>("GBRFS", -info);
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
  nz = Min<blasint>(kl + ku + 2, n + 1);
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
    // Compute residual R = B - op(A) * X,
    // where op(A) = A, A**T, or A**H, depending on TRANS.
    Copy(n, B.ptr(1, j), 1, wk, 1);
    Gbmv(trans, n, n, kl, ku, -cone, ab, ldab, X.ptr(1, j), 1, cone, wk, 1);
    // Compute componentwise relative backward error from formula
    // max(i) ( abs(R(i)) / ( abs(op(A))*abs(X) + abs(B) )(i) )
    // where abs(Z) is the componentwise absolute value of the matrix
    // or vector Z.  If the i-th component of the denominator is less
    // than SAFE2, then SAFE1 is added to the i-th components of the
    // numerator and denominator before dividing.
    for (i = 1; i <= n; ++i) {
      RWORK(i) = Cabs1(B(i, j));
    }
    // Compute abs(op(A))*abs(X) + abs(B).
    if (notran) {
      for (k = 1; k <= n; ++k) {
        kk = ku + 1 - k;
        xk = Cabs1(X(k, j));
        for (i = Max<blasint>(1, k - ku); i <= Min<blasint>(n, k + kl); ++i) {
          RWORK(i) = RWORK(i) + Cabs1(AB(kk + i, k)) * xk;
        }
      }
    } else {
      for (k = 1; k <= n; ++k) {
        s = zero;
        kk = ku + 1 - k;
        for (i = Max<blasint>(1, k - ku); i <= Min<blasint>(n, k + kl); ++i) {
          s = s + Cabs1(AB(kk + i, k)) * Cabs1(X(i, j));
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
      info = Gbtrs(trans, n, kl, ku, 1, afb, ldafb, ipiv, wk, n);
      Axpy(n, cone, wk, 1, X.ptr(1, j), 1);
      lstres = BERR(j);
      count = count + 1;
      goto L20;
    }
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
  L100:
    lacn2(WORK.ptr(n + 1), wk, FERR.ptr(j), &kase, isave);
    if (kase != 0) {
      if (kase == 1) {
        // Multiply by diag(W)*inv(op(A)**H).
        info = Gbtrs(transt, n, kl, ku, 1, afb, ldafb, ipiv, wk, n);
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
      } else {
        // Multiply by inv(op(A))*diag(W).
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
        info = Gbtrs(transn, n, kl, ku, 1, afb, ldafb, ipiv, wk, n);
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
blasint Gbsvx(char fact, char trans, blasint n, blasint kl, blasint ku,
              blasint nrhs, T* ab, blasint ldab, T* afb, blasint ldafb,
              blasint* ipiv, char* equed, RealT<T>* r, RealT<T>* c, T* b,
              blasint ldb, T* x, blasint ldx, RealT<T>* rcond_out,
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
  const Vector<R> COL(c);
  const Vector<R> FERR(ferr);
  const Vector<blasint> IPIV(ipiv);
  const Vector<R> ROW(r);
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(work);
  const Matrix<T> X(x, ldx);
  blasint i, infequ, j, j1, j2;
  bool colequ, equil, nofact, notran, rowequ;
  R amax, anorm, bignum, colcnd, rcmax, rcmin, rowcnd, rpvgrw, smlnum;
  char norm;
  blasint info = 0;
  nofact = Lsame(fact, 'N');
  equil = Lsame(fact, 'E');
  notran = Lsame(trans, 'N');
  if (nofact || equil) {
    *equed = 'N';
    rowequ = false;
    colequ = false;
  } else {
    rowequ = Lsame(*equed, 'R') || Lsame(*equed, 'B');
    colequ = Lsame(*equed, 'C') || Lsame(*equed, 'B');
    smlnum = Lamch<R>('S');
    bignum = one / smlnum;
  }
  // Test the input parameters.
  if (!nofact && !equil && !Lsame(fact, 'F')) {
    info = -1;
  } else if (!notran && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (kl < 0) {
    info = -4;
  } else if (ku < 0) {
    info = -5;
  } else if (nrhs < 0) {
    info = -6;
  } else if (ldab < kl + ku + 1) {
    info = -8;
  } else if (ldafb < 2 * kl + ku + 1) {
    info = -10;
  } else if (Lsame(fact, 'F') && !(rowequ || colequ || Lsame(*equed, 'N'))) {
    info = -12;
  } else {
    if (rowequ) {
      rcmin = bignum;
      rcmax = zero;
      for (j = 1; j <= n; ++j) {
        rcmin = Min(rcmin, ROW(j));
        rcmax = Max(rcmax, ROW(j));
      }
      if (rcmin <= zero) {
        info = -13;
      } else if (n > 0) {
        rowcnd = Max(rcmin, smlnum) / Min(rcmax, bignum);
      } else {
        rowcnd = one;
      }
    }
    if (colequ && info == 0) {
      rcmin = bignum;
      rcmax = zero;
      for (j = 1; j <= n; ++j) {
        rcmin = Min(rcmin, COL(j));
        rcmax = Max(rcmax, COL(j));
      }
      if (rcmin <= zero) {
        info = -14;
      } else if (n > 0) {
        colcnd = Max(rcmin, smlnum) / Min(rcmax, bignum);
      } else {
        colcnd = one;
      }
    }
    if (info == 0) {
      if (ldb < Max<blasint>(1, n)) {
        info = -16;
      } else if (ldx < Max<blasint>(1, n)) {
        info = -18;
      }
    }
  }
  if (info != 0) {
    Xerbla<T>("GBSVX", -info);
    return info;
  }
  if (equil) {
    // Compute row and column scalings to equilibrate the matrix A.
    infequ = Gbequ(n, n, kl, ku, ab, ldab, r, c, &rowcnd, &colcnd, &amax);
    if (infequ == 0) {
      // Equilibrate the matrix.
      Laqgb(n, n, kl, ku, ab, ldab, r, c, rowcnd, colcnd, amax, equed);
      rowequ = Lsame(*equed, 'R') || Lsame(*equed, 'B');
      colequ = Lsame(*equed, 'C') || Lsame(*equed, 'B');
    }
  }
  // Scale the right hand side.
  if (notran) {
    if (rowequ) {
      for (j = 1; j <= nrhs; ++j) {
        for (i = 1; i <= n; ++i) {
          B(i, j) = ROW(i) * B(i, j);
        }
      }
    }
  } else if (colequ) {
    for (j = 1; j <= nrhs; ++j) {
      for (i = 1; i <= n; ++i) {
        B(i, j) = COL(i) * B(i, j);
      }
    }
  }
  if (nofact || equil) {
    // Compute the LU factorization of the band matrix A.
    for (j = 1; j <= n; ++j) {
      j1 = Max<blasint>(j - ku, 1);
      j2 = Min<blasint>(j + kl, n);
      Copy(j2 - j1 + 1, AB.ptr(ku + 1 - j + j1, j), 1,
           AFB.ptr(kl + ku + 1 - j + j1, j), 1);
    }
    info = Gbtrf(n, n, kl, ku, afb, ldafb, ipiv);
    // Return if INFO is non-zero.
    if (info > 0) {
      // Compute the reciprocal pivot growth factor of the
      // leading rank-deficient INFO columns of A.
      anorm = zero;
      for (j = 1; j <= info; ++j) {
        for (i = Max<blasint>(ku + 2 - j, 1);
             i <= Min<blasint>(n + ku + 1 - j, kl + ku + 1); ++i) {
          anorm = Max(anorm, std::abs(AB(i, j)));
        }
      }
      rpvgrw =
          Lantb('M', 'U', 'N', info, Min<blasint>(info - 1, kl + ku),
                AFB.ptr(Max<blasint>(1, kl + ku + 2 - info), 1), ldafb, rw);
      if (rpvgrw == zero) {
        rpvgrw = one;
      } else {
        rpvgrw = anorm / rpvgrw;
      }
      RWORK(1) = rpvgrw;
      *rcond_out = zero;
      return info;
    }
  }
  // Compute the norm of the matrix A and the
  // reciprocal pivot growth factor RPVGRW.
  if (notran) {
    norm = '1';
  } else {
    norm = 'I';
  }
  anorm = Langb(norm, n, kl, ku, ab, ldab, rw);
  rpvgrw = Lantb('M', 'U', 'N', n, kl + ku, afb, ldafb, rw);
  if (rpvgrw == zero) {
    rpvgrw = one;
  } else {
    rpvgrw = Langb('M', n, kl, ku, ab, ldab, rw) / rpvgrw;
  }
  // Compute the reciprocal of the condition number of A.
  info = Gbcon(norm, n, kl, ku, afb, ldafb, ipiv, anorm, rcond_out, work, rwork,
               iwork);
  // Compute the solution matrix X.
  Lacpy('F', n, nrhs, b, ldb, x, ldx);
  info = Gbtrs(trans, n, kl, ku, nrhs, afb, ldafb, ipiv, x, ldx);
  // Use iterative refinement to improve the computed solution and
  // compute error bounds and backward error estimates for it.
  info = Gbrfs(trans, n, kl, ku, nrhs, ab, ldab, afb, ldafb, ipiv, b, ldb, x,
               ldx, ferr, berr, work, rwork, iwork);
  // Transform the solution matrix X to a solution of the original
  // system.
  if (notran) {
    if (colequ) {
      for (j = 1; j <= nrhs; ++j) {
        for (i = 1; i <= n; ++i) {
          X(i, j) = COL(i) * X(i, j);
        }
      }
      for (j = 1; j <= nrhs; ++j) {
        FERR(j) = FERR(j) / colcnd;
      }
    }
  } else if (rowequ) {
    for (j = 1; j <= nrhs; ++j) {
      for (i = 1; i <= n; ++i) {
        X(i, j) = ROW(i) * X(i, j);
      }
    }
    for (j = 1; j <= nrhs; ++j) {
      FERR(j) = FERR(j) / rowcnd;
    }
  }
  // Set INFO = N+1 if the matrix is singular to working precision.
  if (*rcond_out < Lamch<R>('E')) info = n + 1;
  RWORK(1) = rpvgrw;
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                       \
  template blasint Gbrfs<T>(char, blasint, blasint, blasint, blasint,       \
                            const T*, blasint, const T*, blasint,           \
                            const blasint*, const T*, blasint, T*, blasint, \
                            RealT<T>*, RealT<T>*, T*, RealT<T>*, blasint*); \
  template blasint Gbsvx<T>(                                                \
      char, char, blasint, blasint, blasint, blasint, T*, blasint, T*,      \
      blasint, blasint*, char*, RealT<T>*, RealT<T>*, T*, blasint, T*,      \
      blasint, RealT<T>*, RealT<T>*, RealT<T>*, T*, RealT<T>*, blasint*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void sgbrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const hwyblas_int* nrhs, const float* ab,
                         const hwyblas_int* ldab, const float* afb,
                         const hwyblas_int* ldafb, const hwyblas_int* ipiv,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gbrfs<float>(*trans, *n, *kl, *ku, *nrhs, ab, *ldab, afb,
                               *ldafb, ipiv, b, *ldb, x, *ldx, ferr, berr, work,
                               nullptr, iwork);
}

HWYBLAS_API void dgbrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const hwyblas_int* nrhs, const double* ab,
                         const hwyblas_int* ldab, const double* afb,
                         const hwyblas_int* ldafb, const hwyblas_int* ipiv,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gbrfs<double>(*trans, *n, *kl, *ku, *nrhs, ab, *ldab, afb,
                                *ldafb, ipiv, b, *ldb, x, *ldx, ferr, berr,
                                work, nullptr, iwork);
}

HWYBLAS_API void cgbrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const hwyblas_int* nrhs, const float* ab,
                         const hwyblas_int* ldab, const float* afb,
                         const hwyblas_int* ldafb, const hwyblas_int* ipiv,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gbrfs<c32>(*trans, *n, *kl, *ku, *nrhs,
                             As<c32>(const_cast<float*>(ab)), *ldab,
                             As<c32>(const_cast<float*>(afb)), *ldafb, ipiv,
                             As<c32>(const_cast<float*>(b)), *ldb, As<c32>(x),
                             *ldx, ferr, berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zgbrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         const hwyblas_int* nrhs, const double* ab,
                         const hwyblas_int* ldab, const double* afb,
                         const hwyblas_int* ldafb, const hwyblas_int* ipiv,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gbrfs<c64>(*trans, *n, *kl, *ku, *nrhs,
                             As<c64>(const_cast<double*>(ab)), *ldab,
                             As<c64>(const_cast<double*>(afb)), *ldafb, ipiv,
                             As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x),
                             *ldx, ferr, berr, As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void sgbsvx_(const char* fact, const char* trans,
                         const hwyblas_int* n, const hwyblas_int* kl,
                         const hwyblas_int* ku, const hwyblas_int* nrhs,
                         float* ab, const hwyblas_int* ldab, float* afb,
                         const hwyblas_int* ldafb, hwyblas_int* ipiv,
                         char* equed, float* r, float* c, float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*trans_len*/, size_t /*equed_len*/) {
  *info = lapack::Gbsvx<float>(*fact, *trans, *n, *kl, *ku, *nrhs, ab, *ldab,
                               afb, *ldafb, ipiv, equed, r, c, b, *ldb, x, *ldx,
                               rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dgbsvx_(const char* fact, const char* trans,
                         const hwyblas_int* n, const hwyblas_int* kl,
                         const hwyblas_int* ku, const hwyblas_int* nrhs,
                         double* ab, const hwyblas_int* ldab, double* afb,
                         const hwyblas_int* ldafb, hwyblas_int* ipiv,
                         char* equed, double* r, double* c, double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*trans_len*/, size_t /*equed_len*/) {
  *info = lapack::Gbsvx<double>(*fact, *trans, *n, *kl, *ku, *nrhs, ab, *ldab,
                                afb, *ldafb, ipiv, equed, r, c, b, *ldb, x,
                                *ldx, rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void cgbsvx_(
    const char* fact, const char* trans, const hwyblas_int* n,
    const hwyblas_int* kl, const hwyblas_int* ku, const hwyblas_int* nrhs,
    float* ab, const hwyblas_int* ldab, float* afb, const hwyblas_int* ldafb,
    hwyblas_int* ipiv, char* equed, float* r, float* c, float* b,
    const hwyblas_int* ldb, float* x, const hwyblas_int* ldx, float* rcond,
    float* ferr, float* berr, float* work, float* rwork, hwyblas_int* info,
    size_t /*fact_len*/, size_t /*trans_len*/, size_t /*equed_len*/) {
  *info = lapack::Gbsvx<c32>(*fact, *trans, *n, *kl, *ku, *nrhs, As<c32>(ab),
                             *ldab, As<c32>(afb), *ldafb, ipiv, equed, r, c,
                             As<c32>(b), *ldb, As<c32>(x), *ldx, rcond, ferr,
                             berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zgbsvx_(
    const char* fact, const char* trans, const hwyblas_int* n,
    const hwyblas_int* kl, const hwyblas_int* ku, const hwyblas_int* nrhs,
    double* ab, const hwyblas_int* ldab, double* afb, const hwyblas_int* ldafb,
    hwyblas_int* ipiv, char* equed, double* r, double* c, double* b,
    const hwyblas_int* ldb, double* x, const hwyblas_int* ldx, double* rcond,
    double* ferr, double* berr, double* work, double* rwork, hwyblas_int* info,
    size_t /*fact_len*/, size_t /*trans_len*/, size_t /*equed_len*/) {
  *info = lapack::Gbsvx<c64>(*fact, *trans, *n, *kl, *ku, *nrhs, As<c64>(ab),
                             *ldab, As<c64>(afb), *ldafb, ipiv, equed, r, c,
                             As<c64>(b), *ldb, As<c64>(x), *ldx, rcond, ferr,
                             berr, As<c64>(work), rwork, nullptr);
}

}  // extern "C"
