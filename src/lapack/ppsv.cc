// Symmetric (Hermitian) positive definite matrices in packed storage: the
// xPP routines.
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
blasint Pptrf(char uplo, blasint n, T* ap) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R one = R(1.0);
  const Vector<T> AP(ap);
  blasint j, jc, jj;
  bool upper;
  R ajj;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  }
  if (info != 0) {
    Xerbla<T>("PPTRF", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  if (upper) {
    // Compute the Cholesky factorization A = U**H * U.
    jj = 0;
    for (j = 1; j <= n; ++j) {
      jc = jj + 1;
      jj = jj + j;
      // Compute elements 1:J-1 of column J.
      if (j > 1) Tpsv('U', 'C', 'N', j - 1, ap, AP.ptr(jc), 1);
      // Compute U(J,J) and test for non-positive-definiteness.
      ajj = std::real(AP(jj)) -
            std::real(Dotc(j - 1, AP.ptr(jc), 1, AP.ptr(jc), 1));
      if (ajj <= zero) {
        AP(jj) = ajj;
        goto L30;
      }
      AP(jj) = std::sqrt(ajj);
    }
  } else {
    // Compute the Cholesky factorization A = L * L**H.
    jj = 1;
    for (j = 1; j <= n; ++j) {
      // Compute L(J,J) and test for non-positive-definiteness.
      ajj = std::real(AP(jj));
      if (ajj <= zero) {
        AP(jj) = ajj;
        goto L30;
      }
      ajj = std::sqrt(ajj);
      AP(jj) = ajj;
      // Compute elements J+1:N of column J and update the trailing
      // submatrix.
      if (j < n) {
        Rscal(n - j, one / ajj, AP.ptr(jj + 1), 1);
        Hpr('L', n - j, -one, AP.ptr(jj + 1), 1, AP.ptr(jj + n - j + 1));
        jj = jj + n - j + 1;
      }
    }
  }
  goto L40;
L30:
  info = j;
L40:
  return info;
}

template <typename T>
blasint Pptrs(char uplo, blasint n, blasint nrhs, const T* ap, T* b,
              blasint ldb) {
  const Vector<const T> AP(ap);
  const Matrix<T> B(b, ldb);
  blasint i;
  bool upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -6;
  }
  if (info != 0) {
    Xerbla<T>("PPTRS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) return info;
  if (upper) {
    // Solve A*X = B where A = U**H * U.
    for (i = 1; i <= nrhs; ++i) {
      // Solve U**H *X = B, overwriting B with X.
      Tpsv('U', 'C', 'N', n, ap, B.ptr(1, i), 1);
      // Solve U*X = B, overwriting B with X.
      Tpsv('U', 'N', 'N', n, ap, B.ptr(1, i), 1);
    }
  } else {
    // Solve A*X = B where A = L * L**H.
    for (i = 1; i <= nrhs; ++i) {
      // Solve L*Y = B, overwriting B with X.
      Tpsv('L', 'N', 'N', n, ap, B.ptr(1, i), 1);
      // Solve L**H *X = Y, overwriting B with X.
      Tpsv('L', 'C', 'N', n, ap, B.ptr(1, i), 1);
    }
  }
  return info;
}

template <typename T>
blasint Pptri(char uplo, blasint n, T* ap) {
  using R = RealT<T>;
  const R one = R(1.0);
  const Vector<T> AP(ap);
  blasint j, jc, jj, jjn;
  bool upper;
  R ajj;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  }
  if (info != 0) {
    Xerbla<T>("PPTRI", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Invert the triangular Cholesky factor U or L.
  info = Tptri(uplo, 'N', n, ap);
  if (info > 0) return info;
  if (upper) {
    // Compute the product inv(U) * inv(U)**H.
    jj = 0;
    for (j = 1; j <= n; ++j) {
      jc = jj + 1;
      jj = jj + j;
      if (j > 1) Hpr('U', j - 1, one, AP.ptr(jc), 1, ap);
      ajj = std::real(AP(jj));
      Rscal(j, ajj, AP.ptr(jc), 1);
    }
  } else {
    // Compute the product inv(L)**H * inv(L).
    jj = 1;
    for (j = 1; j <= n; ++j) {
      jjn = jj + n - j + 1;
      AP(jj) = std::real(Dotc(n - j + 1, AP.ptr(jj), 1, AP.ptr(jj), 1));
      if (j < n) Tpmv('L', 'C', 'N', n - j, AP.ptr(jjn), AP.ptr(jj + 1), 1);
      jj = jjn;
    }
  }
  return info;
}

template <typename T>
blasint Ppsv(char uplo, blasint n, blasint nrhs, T* ap, T* b, blasint ldb) {
  const Vector<T> AP(ap);
  const Matrix<T> B(b, ldb);
  blasint info = 0;
  if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -6;
  }
  if (info != 0) {
    Xerbla<T>("PPSV", -info);
    return info;
  }
  // Compute the Cholesky factorization A = U**H *U or A = L*L**H.
  info = Pptrf(uplo, n, ap);
  if (info == 0) {
    // Solve the system A*X = B, overwriting B with X.
    info = Pptrs(uplo, n, nrhs, ap, b, ldb);
  }
  return info;
}

template <typename T>
blasint Ppcon(char uplo, blasint n, const T* ap, RealT<T> anorm,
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
  } else if (anorm < zero) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("PPCON", -info);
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
      info = Latps('U', 'C', 'N', normin, n, ap, work, &scalel, rw);
      normin = 'Y';
      // Multiply by inv(U).
      info = Latps('U', 'N', 'N', normin, n, ap, work, &scaleu, rw);
    } else {
      // Multiply by inv(L).
      info = Latps('L', 'N', 'N', normin, n, ap, work, &scalel, rw);
      normin = 'Y';
      // Multiply by inv(L**H).
      info = Latps('L', 'C', 'N', normin, n, ap, work, &scaleu, rw);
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
blasint Ppequ(char uplo, blasint n, const T* ap, RealT<T>* s,
              RealT<T>* scond_out, RealT<T>* amax_out) {
  using R = RealT<T>;
  const R one = R(1.0);
  const R zero = R(0.0);
  const Vector<const T> AP(ap);
  const Vector<R> S(s);
  blasint i, jj;
  bool upper;
  R smin;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  }
  if (info != 0) {
    Xerbla<T>("PPEQU", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) {
    *scond_out = one;
    *amax_out = zero;
    return info;
  }
  // Initialize SMIN and AMAX.
  S(1) = std::real(AP(1));
  smin = S(1);
  *amax_out = S(1);
  if (upper) {
    // UPLO = 'U':  Upper triangle of A is stored.
    // Find the minimum and maximum diagonal elements.
    jj = 1;
    for (i = 2; i <= n; ++i) {
      jj = jj + i;
      S(i) = std::real(AP(jj));
      smin = Min(smin, S(i));
      *amax_out = Max(*amax_out, S(i));
    }
  } else {
    // UPLO = 'L':  Lower triangle of A is stored.
    // Find the minimum and maximum diagonal elements.
    jj = 1;
    for (i = 2; i <= n; ++i) {
      jj = jj + n - i + 2;
      S(i) = std::real(AP(jj));
      smin = Min(smin, S(i));
      *amax_out = Max(*amax_out, S(i));
    }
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
blasint Pprfs(char uplo, blasint n, blasint nrhs, const T* ap, const T* afp,
              const T* b, blasint ldb, T* x, blasint ldx, RealT<T>* ferr,
              RealT<T>* berr, T* work, RealT<T>* rwork, blasint* iwork) {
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
  const Vector<const T> AFP(afp);
  const Vector<const T> AP(ap);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<T> X(x, ldx);
  blasint count, i, ik, j, k, kase, kk, nz;
  bool upper;
  R eps, lstres, s, safe1, safe2, safmin, xk;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -7;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -9;
  }
  if (info != 0) {
    Xerbla<T>("PPRFS", -info);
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
  nz = n + 1;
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
    Hpmv(uplo, n, -cone, ap, X.ptr(1, j), 1, cone, wk, 1);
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
    kk = 1;
    if (upper) {
      for (k = 1; k <= n; ++k) {
        s = zero;
        xk = Cabs1(X(k, j));
        ik = kk;
        for (i = 1; i <= k - 1; ++i) {
          RWORK(i) = RWORK(i) + Cabs1(AP(ik)) * xk;
          s = s + Cabs1(AP(ik)) * Cabs1(X(i, j));
          ik = ik + 1;
        }
        RWORK(k) = RWORK(k) + std::abs(std::real(AP(kk + k - 1))) * xk + s;
        kk = kk + k;
      }
    } else {
      for (k = 1; k <= n; ++k) {
        s = zero;
        xk = Cabs1(X(k, j));
        RWORK(k) = RWORK(k) + std::abs(std::real(AP(kk))) * xk;
        ik = kk + 1;
        for (i = k + 1; i <= n; ++i) {
          RWORK(i) = RWORK(i) + Cabs1(AP(ik)) * xk;
          s = s + Cabs1(AP(ik)) * Cabs1(X(i, j));
          ik = ik + 1;
        }
        RWORK(k) = RWORK(k) + s;
        kk = kk + (n - k + 1);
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
      info = Pptrs(uplo, n, 1, afp, wk, n);
      Axpy(n, cone, wk, 1, X.ptr(1, j), 1);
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
        info = Pptrs(uplo, n, 1, afp, wk, n);
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
      } else if (kase == 2) {
        // Multiply by inv(A)*diag(W).
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
        info = Pptrs(uplo, n, 1, afp, wk, n);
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
blasint Ppsvx(char fact, char uplo, blasint n, blasint nrhs, T* ap, T* afp,
              char* equed, RealT<T>* s, T* b, blasint ldb, T* x, blasint ldx,
              RealT<T>* rcond_out, RealT<T>* ferr, RealT<T>* berr, T* work,
              RealT<T>* rwork, blasint* iwork) {
  using R = RealT<T>;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) rw = work;
  const R zero = R(0.0);
  const R one = R(1.0);
  const Vector<T> AFP(afp);
  const Vector<T> AP(ap);
  const Matrix<T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  const Vector<R> RWORK(rw);
  const Vector<R> S(s);
  const Vector<T> WORK(work);
  const Matrix<T> X(x, ldx);
  blasint i, infequ, j;
  bool equil, nofact, rcequ;
  R amax, anorm, bignum, scond, smax, smin, smlnum;
  blasint info = 0;
  nofact = Lsame(fact, 'N');
  equil = Lsame(fact, 'E');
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
  } else if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (nrhs < 0) {
    info = -4;
  } else if (Lsame(fact, 'F') && !(rcequ || Lsame(*equed, 'N'))) {
    info = -7;
  } else {
    if (rcequ) {
      smin = bignum;
      smax = zero;
      for (j = 1; j <= n; ++j) {
        smin = Min(smin, S(j));
        smax = Max(smax, S(j));
      }
      if (smin <= zero) {
        info = -8;
      } else if (n > 0) {
        scond = Max(smin, smlnum) / Min(smax, bignum);
      } else {
        scond = one;
      }
    }
    if (info == 0) {
      if (ldb < Max<blasint>(1, n)) {
        info = -10;
      } else if (ldx < Max<blasint>(1, n)) {
        info = -12;
      }
    }
  }
  if (info != 0) {
    Xerbla<T>("PPSVX", -info);
    return info;
  }
  if (equil) {
    // Compute row and column scalings to equilibrate the matrix A.
    infequ = Ppequ(uplo, n, ap, s, &scond, &amax);
    if (infequ == 0) {
      // Equilibrate the matrix.
      if constexpr (IsComplex<T>::value) {
        // False positive: the path that would leave it unset cannot occur.
        // NOLINTNEXTLINE(clang-analyzer-*)
        Laqhp<T>(uplo, n, ap, s, scond, amax, equed);
      } else {
        // False positive: the path that would leave it unset cannot occur.
        // NOLINTNEXTLINE(clang-analyzer-*)
        Laqsp<T>(uplo, n, ap, s, scond, amax, equed);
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
    // Compute the Cholesky factorization A = U**H * U or A = L * L**H.
    Copy(n * (n + 1) / 2, ap, 1, afp, 1);
    info = Pptrf(uplo, n, afp);
    // Return if INFO is non-zero.
    if (info > 0) {
      *rcond_out = zero;
      return info;
    }
  }
  // Compute the norm of the matrix A.
  if constexpr (IsComplex<T>::value) {
    anorm = Lanhp<T>('I', uplo, n, ap, rw);
  } else {
    anorm = Lansp<T>('I', uplo, n, ap, rw);
  }
  // Compute the reciprocal of the condition number of A.
  info = Ppcon(uplo, n, afp, anorm, rcond_out, work, rwork, iwork);
  // Compute the solution matrix X.
  Lacpy('F', n, nrhs, b, ldb, x, ldx);
  info = Pptrs(uplo, n, nrhs, afp, x, ldx);
  // Use iterative refinement to improve the computed solution and
  // compute error bounds and backward error estimates for it.
  info = Pprfs(uplo, n, nrhs, ap, afp, b, ldb, x, ldx, ferr, berr, work, rwork,
               iwork);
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

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                         \
  template blasint Pptrf<T>(char, blasint, T*);                               \
  template blasint Pptrs<T>(char, blasint, blasint, const T*, T*, blasint);   \
  template blasint Pptri<T>(char, blasint, T*);                               \
  template blasint Ppsv<T>(char, blasint, blasint, T*, T*, blasint);          \
  template blasint Ppcon<T>(char, blasint, const T*, RealT<T>, RealT<T>*, T*, \
                            RealT<T>*, blasint*);                             \
  template blasint Ppequ<T>(char, blasint, const T*, RealT<T>*, RealT<T>*,    \
                            RealT<T>*);                                       \
  template blasint Pprfs<T>(char, blasint, blasint, const T*, const T*,       \
                            const T*, blasint, T*, blasint, RealT<T>*,        \
                            RealT<T>*, T*, RealT<T>*, blasint*);              \
  template blasint Ppsvx<T>(char, char, blasint, blasint, T*, T*, char*,      \
                            RealT<T>*, T*, blasint, T*, blasint, RealT<T>*,   \
                            RealT<T>*, RealT<T>*, T*, RealT<T>*, blasint*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void spptrf_(const char* uplo, const hwyblas_int* n, float* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptrf<float>(*uplo, *n, ap);
}

HWYBLAS_API void dpptrf_(const char* uplo, const hwyblas_int* n, double* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptrf<double>(*uplo, *n, ap);
}

HWYBLAS_API void cpptrf_(const char* uplo, const hwyblas_int* n, float* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptrf<c32>(*uplo, *n, As<c32>(ap));
}

HWYBLAS_API void zpptrf_(const char* uplo, const hwyblas_int* n, double* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptrf<c64>(*uplo, *n, As<c64>(ap));
}

HWYBLAS_API void spptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap, float* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pptrs<float>(*uplo, *n, *nrhs, ap, b, *ldb);
}

HWYBLAS_API void dpptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap, double* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pptrs<double>(*uplo, *n, *nrhs, ap, b, *ldb);
}

HWYBLAS_API void cpptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap, float* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pptrs<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(ap)),
                             As<c32>(b), *ldb);
}

HWYBLAS_API void zpptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap, double* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pptrs<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(ap)),
                             As<c64>(b), *ldb);
}

HWYBLAS_API void spptri_(const char* uplo, const hwyblas_int* n, float* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptri<float>(*uplo, *n, ap);
}

HWYBLAS_API void dpptri_(const char* uplo, const hwyblas_int* n, double* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptri<double>(*uplo, *n, ap);
}

HWYBLAS_API void cpptri_(const char* uplo, const hwyblas_int* n, float* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptri<c32>(*uplo, *n, As<c32>(ap));
}

HWYBLAS_API void zpptri_(const char* uplo, const hwyblas_int* n, double* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Pptri<c64>(*uplo, *n, As<c64>(ap));
}

HWYBLAS_API void sppsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, float* ap, float* b,
                        const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info = lapack::Ppsv<float>(*uplo, *n, *nrhs, ap, b, *ldb);
}

HWYBLAS_API void dppsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, double* ap, double* b,
                        const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info = lapack::Ppsv<double>(*uplo, *n, *nrhs, ap, b, *ldb);
}

HWYBLAS_API void cppsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, float* ap, float* b,
                        const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info = lapack::Ppsv<c32>(*uplo, *n, *nrhs, As<c32>(ap), As<c32>(b), *ldb);
}

HWYBLAS_API void zppsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, double* ap, double* b,
                        const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info = lapack::Ppsv<c64>(*uplo, *n, *nrhs, As<c64>(ap), As<c64>(b), *ldb);
}

HWYBLAS_API void sppcon_(const char* uplo, const hwyblas_int* n,
                         const float* ap, const float* anorm, float* rcond,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info =
      lapack::Ppcon<float>(*uplo, *n, ap, *anorm, rcond, work, nullptr, iwork);
}

HWYBLAS_API void dppcon_(const char* uplo, const hwyblas_int* n,
                         const double* ap, const double* anorm, double* rcond,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info =
      lapack::Ppcon<double>(*uplo, *n, ap, *anorm, rcond, work, nullptr, iwork);
}

HWYBLAS_API void cppcon_(const char* uplo, const hwyblas_int* n,
                         const float* ap, const float* anorm, float* rcond,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Ppcon<c32>(*uplo, *n, As<c32>(const_cast<float*>(ap)), *anorm,
                             rcond, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zppcon_(const char* uplo, const hwyblas_int* n,
                         const double* ap, const double* anorm, double* rcond,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Ppcon<c64>(*uplo, *n, As<c64>(const_cast<double*>(ap)),
                             *anorm, rcond, As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void sppequ_(const char* uplo, const hwyblas_int* n,
                         const float* ap, float* s, float* scond, float* amax,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Ppequ<float>(*uplo, *n, ap, s, scond, amax);
}

HWYBLAS_API void dppequ_(const char* uplo, const hwyblas_int* n,
                         const double* ap, double* s, double* scond,
                         double* amax, hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Ppequ<double>(*uplo, *n, ap, s, scond, amax);
}

HWYBLAS_API void cppequ_(const char* uplo, const hwyblas_int* n,
                         const float* ap, float* s, float* scond, float* amax,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Ppequ<c32>(*uplo, *n, As<c32>(const_cast<float*>(ap)), s,
                             scond, amax);
}

HWYBLAS_API void zppequ_(const char* uplo, const hwyblas_int* n,
                         const double* ap, double* s, double* scond,
                         double* amax, hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Ppequ<c64>(*uplo, *n, As<c64>(const_cast<double*>(ap)), s,
                             scond, amax);
}

HWYBLAS_API void spprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap,
                         const float* afp, const float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pprfs<float>(*uplo, *n, *nrhs, ap, afp, b, *ldb, x, *ldx,
                               ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dpprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap,
                         const double* afp, const double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pprfs<double>(*uplo, *n, *nrhs, ap, afp, b, *ldb, x, *ldx,
                                ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void cpprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap,
                         const float* afp, const float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pprfs<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(ap)),
                             As<c32>(const_cast<float*>(afp)),
                             As<c32>(const_cast<float*>(b)), *ldb, As<c32>(x),
                             *ldx, ferr, berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zpprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap,
                         const double* afp, const double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Pprfs<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(ap)),
                             As<c64>(const_cast<double*>(afp)),
                             As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x),
                             *ldx, ferr, berr, As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void sppsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         float* ap, float* afp, char* equed, float* s, float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info =
      lapack::Ppsvx<float>(*fact, *uplo, *n, *nrhs, ap, afp, equed, s, b, *ldb,
                           x, *ldx, rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dppsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         double* ap, double* afp, char* equed, double* s,
                         double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info =
      lapack::Ppsvx<double>(*fact, *uplo, *n, *nrhs, ap, afp, equed, s, b, *ldb,
                            x, *ldx, rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void cppsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         float* ap, float* afp, char* equed, float* s, float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, float* rwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info = lapack::Ppsvx<c32>(*fact, *uplo, *n, *nrhs, As<c32>(ap), As<c32>(afp),
                             equed, s, As<c32>(b), *ldb, As<c32>(x), *ldx,
                             rcond, ferr, berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zppsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         double* ap, double* afp, char* equed, double* s,
                         double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, double* rwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/, size_t /*equed_len*/) {
  *info = lapack::Ppsvx<c64>(*fact, *uplo, *n, *nrhs, As<c64>(ap), As<c64>(afp),
                             equed, s, As<c64>(b), *ldb, As<c64>(x), *ldx,
                             rcond, ferr, berr, As<c64>(work), rwork, nullptr);
}

}  // extern "C"
