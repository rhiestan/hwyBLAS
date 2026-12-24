// Tridiagonal matrices: condition estimate, iterative refinement and expert
// drivers of the general (xGTCON, xGTRFS, xGTSVX) and positive definite
// (xPTCON, xPTRFS, xPTSVX) routines.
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
blasint Gtcon(char norm, blasint n, const T* dl, const T* d, const T* du,
              const T* du2, const blasint* ipiv, RealT<T> anorm,
              RealT<T>* rcond_out, T* work, blasint* iwork) {
  using R = RealT<T>;
  const auto lacn2 = [&](T* v, T* xv, R* est, blasint* kase_p, blasint* save) {
    if constexpr (IsComplex<T>::value) {
      Lacn2(n, v, xv, est, kase_p, save);
    } else {
      Lacn2(n, v, xv, iwork, est, kase_p, save);
    }
  };

  const R one = R(1.0);
  const R zero = R(0.0);
  const Vector<const T> D(d);
  const Vector<const T> DL(dl);
  const Vector<const T> DU(du);
  const Vector<const T> DU2(du2);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<T> WORK(work);
  blasint i, kase, kase1;
  bool onenrm;
  R ainvnm;
  blasint info = 0;
  onenrm = norm == '1' || Lsame(norm, 'O');
  if (!onenrm && !Lsame(norm, 'I')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (anorm < zero) {
    info = -8;
  }
  if (info != 0) {
    Xerbla<T>("GTCON", -info);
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
  // Check that D(1:N) is non-zero.
  for (i = 1; i <= n; ++i) {
    if (D(i) == T(zero)) return info;
  }
  ainvnm = zero;
  if (onenrm) {
    kase1 = 1;
  } else {
    kase1 = 2;
  }
  kase = 0;
L20:
  lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
  if (kase != 0) {
    if (kase == kase1) {
      // Multiply by inv(U)*inv(L).
      info = Gttrs('N', n, 1, dl, d, du, du2, ipiv, work, n);
    } else {
      // Multiply by inv(L**H)*inv(U**H).
      info = Gttrs('C', n, 1, dl, d, du, du2, ipiv, work, n);
    }
    goto L20;
  }
  // Compute the estimate of the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
  return info;
}

template <typename T>
blasint Gtrfs(char trans, blasint n, blasint nrhs, const T* dl, const T* d,
              const T* du, const T* dlf, const T* df, const T* duf,
              const T* du2, const blasint* ipiv, const T* b, blasint ldb, T* x,
              blasint ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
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

  const blasint itmax = 5;
  const R zero = R(0.0);
  const R one = R(1.0);
  const R two = R(2.0);
  const R three = R(3.0);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<const T> D(d);
  const Vector<const T> DF(df);
  const Vector<const T> DL(dl);
  const Vector<const T> DLF(dlf);
  const Vector<const T> DU(du);
  const Vector<const T> DU2(du2);
  const Vector<const T> DUF(duf);
  const Vector<R> FERR(ferr);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<T> X(x, ldx);
  blasint count, i, j, kase, nz;
  bool notran;
  R eps, lstres, s, safe1, safe2, safmin;
  char transn, transt;
  blasint info = 0;
  notran = Lsame(trans, 'N');
  if (!notran && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -13;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -15;
  }
  if (info != 0) {
    Xerbla<T>("GTRFS", -info);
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
  nz = 4;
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
    Lagtm(trans, n, 1, -one, dl, d, du, X.ptr(1, j), ldx, one, wk, n);
    // Compute abs(op(A))*abs(x) + abs(b) for use in the backward
    // error bound.
    if (notran) {
      if (n == 1) {
        RWORK(1) = Cabs1(B(1, j)) + Cabs1(D(1)) * Cabs1(X(1, j));
      } else {
        RWORK(1) = Cabs1(B(1, j)) + Cabs1(D(1)) * Cabs1(X(1, j)) +
                   Cabs1(DU(1)) * Cabs1(X(2, j));
        for (i = 2; i <= n - 1; ++i) {
          RWORK(i) = Cabs1(B(i, j)) + Cabs1(DL(i - 1)) * Cabs1(X(i - 1, j)) +
                     Cabs1(D(i)) * Cabs1(X(i, j)) +
                     Cabs1(DU(i)) * Cabs1(X(i + 1, j));
        }
        RWORK(n) = Cabs1(B(n, j)) + Cabs1(DL(n - 1)) * Cabs1(X(n - 1, j)) +
                   Cabs1(D(n)) * Cabs1(X(n, j));
      }
    } else {
      if (n == 1) {
        RWORK(1) = Cabs1(B(1, j)) + Cabs1(D(1)) * Cabs1(X(1, j));
      } else {
        RWORK(1) = Cabs1(B(1, j)) + Cabs1(D(1)) * Cabs1(X(1, j)) +
                   Cabs1(DL(1)) * Cabs1(X(2, j));
        for (i = 2; i <= n - 1; ++i) {
          RWORK(i) = Cabs1(B(i, j)) + Cabs1(DU(i - 1)) * Cabs1(X(i - 1, j)) +
                     Cabs1(D(i)) * Cabs1(X(i, j)) +
                     Cabs1(DL(i)) * Cabs1(X(i + 1, j));
        }
        RWORK(n) = Cabs1(B(n, j)) + Cabs1(DU(n - 1)) * Cabs1(X(n - 1, j)) +
                   Cabs1(D(n)) * Cabs1(X(n, j));
      }
    }
    // Compute componentwise relative backward error from formula
    // max(i) ( abs(R(i)) / ( abs(op(A))*abs(X) + abs(B) )(i) )
    // where abs(Z) is the componentwise absolute value of the matrix
    // or vector Z.  If the i-th component of the denominator is less
    // than SAFE2, then SAFE1 is added to the i-th components of the
    // numerator and denominator before dividing.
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
      info = Gttrs(trans, n, 1, dlf, df, duf, du2, ipiv, wk, n);
      Axpy(n, T(one), wk, 1, X.ptr(1, j), 1);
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
  L70:
    lacn2(WORK.ptr(n + 1), wk, FERR.ptr(j), &kase, isave);
    if (kase != 0) {
      if (kase == 1) {
        // Multiply by diag(W)*inv(op(A)**H).
        info = Gttrs(transt, n, 1, dlf, df, duf, du2, ipiv, wk, n);
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
      } else {
        // Multiply by inv(op(A))*diag(W).
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
        info = Gttrs(transn, n, 1, dlf, df, duf, du2, ipiv, wk, n);
      }
      goto L70;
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
blasint Gtsvx(char fact, char trans, blasint n, blasint nrhs, const T* dl,
              const T* d, const T* du, T* dlf, T* df, T* duf, T* du2,
              blasint* ipiv, const T* b, blasint ldb, T* x, blasint ldx,
              RealT<T>* rcond_out, RealT<T>* ferr, RealT<T>* berr, T* work,
              RealT<T>* rwork, blasint* iwork) {
  using R = RealT<T>;

  const R zero = R(0.0);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<const T> D(d);
  const Vector<T> DF(df);
  const Vector<const T> DL(dl);
  const Vector<T> DLF(dlf);
  const Vector<const T> DU(du);
  const Vector<T> DU2(du2);
  const Vector<T> DUF(duf);
  const Vector<R> FERR(ferr);
  const Vector<blasint> IPIV(ipiv);
  const Vector<R> RWORK(rwork);
  const Vector<T> WORK(work);
  const Matrix<T> X(x, ldx);
  bool nofact, notran;
  R anorm;
  char norm;
  blasint info = 0;
  nofact = Lsame(fact, 'N');
  notran = Lsame(trans, 'N');
  if (!nofact && !Lsame(fact, 'F')) {
    info = -1;
  } else if (!notran && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (nrhs < 0) {
    info = -4;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -14;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -16;
  }
  if (info != 0) {
    Xerbla<T>("GTSVX", -info);
    return info;
  }
  if (nofact) {
    // Compute the LU factorization of A.
    Copy(n, d, 1, df, 1);
    if (n > 1) {
      Copy(n - 1, dl, 1, dlf, 1);
      Copy(n - 1, du, 1, duf, 1);
    }
    info = Gttrf(n, dlf, df, duf, du2, ipiv);
    // Return if INFO is non-zero.
    if (info > 0) {
      *rcond_out = zero;
      return info;
    }
  }
  // Compute the norm of the matrix A.
  if (notran) {
    norm = '1';
  } else {
    norm = 'I';
  }
  anorm = Langt(norm, n, dl, d, du);
  // Compute the reciprocal of the condition number of A.
  info = Gtcon(norm, n, dlf, df, duf, du2, ipiv, anorm, rcond_out, work, iwork);
  // Compute the solution vectors X.
  Lacpy('F', n, nrhs, b, ldb, x, ldx);
  info = Gttrs(trans, n, nrhs, dlf, df, duf, du2, ipiv, x, ldx);
  // Use iterative refinement to improve the computed solutions and
  // compute error bounds and backward error estimates for them.
  info = Gtrfs(trans, n, nrhs, dl, d, du, dlf, df, duf, du2, ipiv, b, ldb, x,
               ldx, ferr, berr, work, rwork, iwork);
  // Set INFO = N+1 if the matrix is singular to working precision.
  if (*rcond_out < Lamch<R>('E')) info = n + 1;
  return info;
}

template <typename T>
blasint Ptcon(blasint n, const RealT<T>* d, const T* e, RealT<T> anorm,
              RealT<T>* rcond_out, RealT<T>* rwork) {
  using R = RealT<T>;

  const R one = R(1.0);
  const R zero = R(0.0);
  const Vector<const R> D(d);
  const Vector<const T> E(e);
  const Vector<R> RWORK(rwork);
  blasint i, ix;
  R ainvnm;
  blasint info = 0;
  if (n < 0) {
    info = -1;
  } else if (anorm < zero) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("PTCON", -info);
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
  // Check that D(1:N) is positive.
  for (i = 1; i <= n; ++i) {
    if (D(i) <= zero) return info;
  }
  // Solve M(A) * x = e, where M(A) = (m(i,j)) is given by
  // m(i,j) =  abs(A(i,j)), i = j,
  // m(i,j) = -abs(A(i,j)), i .ne. j,
  // and e = [ 1, 1, ..., 1 ]**T.  Note M(A) = M(L)*D*M(L)**H.
  // Solve M(L) * x = e.
  RWORK(1) = one;
  for (i = 2; i <= n; ++i) {
    RWORK(i) = one + RWORK(i - 1) * std::abs(E(i - 1));
  }
  // Solve D * M(L)**H * x = b.
  RWORK(n) = RWORK(n) / D(n);
  for (i = n - 1; i >= 1; --i) {
    RWORK(i) = RWORK(i) / D(i) + RWORK(i + 1) * std::abs(E(i));
  }
  // Compute AINVNM = max(x(i)), 1<=i<=n.
  ix = Iamax(n, rwork, 1);
  ainvnm = std::abs(RWORK(ix));
  // Compute the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
  return info;
}

template <typename T>
blasint Ptrfs(char uplo, blasint n, blasint nrhs, const RealT<T>* d, const T* e,
              const RealT<T>* df, const T* ef, const T* b, blasint ldb, T* x,
              blasint ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
              RealT<T>* rwork) {
  using R = RealT<T>;
  T* wk = work;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) {
    wk = work + n;
    rw = work;
  }

  const blasint itmax = 5;
  const R zero = R(0.0);
  const R one = R(1.0);
  const R two = R(2.0);
  const R three = R(3.0);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<const R> D(d);
  const Vector<const R> DF(df);
  const Vector<const T> E(e);
  const Vector<const T> EF(ef);
  const Vector<R> FERR(ferr);
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<T> X(x, ldx);
  blasint count, i, ix, j, nz;
  bool upper;
  R eps, lstres, s, safe1, safe2, safmin;
  T bi, cx, dx, ex;
  // The real routine has no UPLO argument (the callers pass 'L'), so its
  // argument positions are one less.
  constexpr blasint shift = IsComplex<T>::value ? 0 : 1;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2 + shift;
  } else if (nrhs < 0) {
    info = -3 + shift;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -9 + shift;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -11 + shift;
  }
  if (info != 0) {
    Xerbla<T>("PTRFS", -info);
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
  nz = 4;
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
    // Compute residual R = B - A * X.  Also compute
    // abs(A)*abs(x) + abs(b) for use in the backward error bound.
    if (upper) {
      if (n == 1) {
        bi = B(1, j);
        dx = D(1) * X(1, j);
        WORK(1) = bi - dx;
        RWORK(1) = Cabs1(bi) + Cabs1(dx);
      } else {
        bi = B(1, j);
        dx = D(1) * X(1, j);
        ex = E(1) * X(2, j);
        WORK(1) = bi - dx - ex;
        RWORK(1) = Cabs1(bi) + Cabs1(dx) + Cabs1(E(1)) * Cabs1(X(2, j));
        for (i = 2; i <= n - 1; ++i) {
          bi = B(i, j);
          cx = Conj(E(i - 1)) * X(i - 1, j);
          dx = D(i) * X(i, j);
          ex = E(i) * X(i + 1, j);
          WORK(i) = bi - cx - dx - ex;
          RWORK(i) = Cabs1(bi) + Cabs1(E(i - 1)) * Cabs1(X(i - 1, j)) +
                     Cabs1(dx) + Cabs1(E(i)) * Cabs1(X(i + 1, j));
        }
        bi = B(n, j);
        cx = Conj(E(n - 1)) * X(n - 1, j);
        dx = D(n) * X(n, j);
        WORK(n) = bi - cx - dx;
        RWORK(n) = Cabs1(bi) + Cabs1(E(n - 1)) * Cabs1(X(n - 1, j)) + Cabs1(dx);
      }
    } else {
      if (n == 1) {
        bi = B(1, j);
        dx = D(1) * X(1, j);
        WORK(1) = bi - dx;
        RWORK(1) = Cabs1(bi) + Cabs1(dx);
      } else {
        bi = B(1, j);
        dx = D(1) * X(1, j);
        ex = Conj(E(1)) * X(2, j);
        WORK(1) = bi - dx - ex;
        RWORK(1) = Cabs1(bi) + Cabs1(dx) + Cabs1(E(1)) * Cabs1(X(2, j));
        for (i = 2; i <= n - 1; ++i) {
          bi = B(i, j);
          cx = E(i - 1) * X(i - 1, j);
          dx = D(i) * X(i, j);
          ex = Conj(E(i)) * X(i + 1, j);
          WORK(i) = bi - cx - dx - ex;
          RWORK(i) = Cabs1(bi) + Cabs1(E(i - 1)) * Cabs1(X(i - 1, j)) +
                     Cabs1(dx) + Cabs1(E(i)) * Cabs1(X(i + 1, j));
        }
        bi = B(n, j);
        cx = E(n - 1) * X(n - 1, j);
        dx = D(n) * X(n, j);
        WORK(n) = bi - cx - dx;
        RWORK(n) = Cabs1(bi) + Cabs1(E(n - 1)) * Cabs1(X(n - 1, j)) + Cabs1(dx);
      }
    }
    // Compute componentwise relative backward error from formula
    // max(i) ( abs(R(i)) / ( abs(A)*abs(X) + abs(B) )(i) )
    // where abs(Z) is the componentwise absolute value of the matrix
    // or vector Z.  If the i-th component of the denominator is less
    // than SAFE2, then SAFE1 is added to the i-th components of the
    // numerator and denominator before dividing.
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
      if constexpr (IsComplex<T>::value) {
        info = Pttrs(uplo, n, 1, df, ef, wk, n);
      } else {
        info = Pttrs(n, 1, df, ef, wk, n);
      }
      Axpy(n, T(one), wk, 1, X.ptr(1, j), 1);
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
    for (i = 1; i <= n; ++i) {
      if (RWORK(i) > safe2) {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i);
      } else {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i) + safe1;
      }
    }
    ix = Iamax(n, rw, 1);
    FERR(j) = RWORK(ix);
    // Estimate the norm of inv(A).
    // Solve M(A) * x = e, where M(A) = (m(i,j)) is given by
    // m(i,j) =  abs(A(i,j)), i = j,
    // m(i,j) = -abs(A(i,j)), i .ne. j,
    // and e = [ 1, 1, ..., 1 ]**T.  Note M(A) = M(L)*D*M(L)**H.
    // Solve M(L) * x = e.
    RWORK(1) = one;
    for (i = 2; i <= n; ++i) {
      RWORK(i) = one + RWORK(i - 1) * std::abs(EF(i - 1));
    }
    // Solve D * M(L)**H * x = b.
    RWORK(n) = RWORK(n) / DF(n);
    for (i = n - 1; i >= 1; --i) {
      RWORK(i) = RWORK(i) / DF(i) + RWORK(i + 1) * std::abs(EF(i));
    }
    // Compute norm(inv(A)) = max(x(i)), 1<=i<=n.
    ix = Iamax(n, rw, 1);
    FERR(j) = FERR(j) * std::abs(RWORK(ix));
    // Normalize error.
    lstres = zero;
    for (i = 1; i <= n; ++i) {
      lstres = Max(lstres, std::abs(X(i, j)));
    }
    if (lstres != zero) FERR(j) = FERR(j) / lstres;
  }
  return info;
}

template <typename T>
blasint Ptsvx(char fact, blasint n, blasint nrhs, const RealT<T>* d, const T* e,
              RealT<T>* df, T* ef, const T* b, blasint ldb, T* x, blasint ldx,
              RealT<T>* rcond_out, RealT<T>* ferr, RealT<T>* berr, T* work,
              RealT<T>* rwork) {
  using R = RealT<T>;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) rw = work;

  const R zero = R(0.0);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<const R> D(d);
  const Vector<R> DF(df);
  const Vector<const T> E(e);
  const Vector<T> EF(ef);
  const Vector<R> FERR(ferr);
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(work);
  const Matrix<T> X(x, ldx);
  bool nofact;
  R anorm;
  blasint info = 0;
  nofact = Lsame(fact, 'N');
  if (!nofact && !Lsame(fact, 'F')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -9;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -11;
  }
  if (info != 0) {
    Xerbla<T>("PTSVX", -info);
    return info;
  }
  if (nofact) {
    // Compute the L*D*L**H (or U**H*D*U) factorization of A.
    Copy(n, d, 1, df, 1);
    if (n > 1) Copy(n - 1, e, 1, ef, 1);
    info = Pttrf(n, df, ef);
    // Return if INFO is non-zero.
    if (info > 0) {
      *rcond_out = zero;
      return info;
    }
  }
  // Compute the norm of the matrix A.
  if constexpr (IsComplex<T>::value) {
    anorm = Lanht<T>('1', n, d, e);
  } else {
    anorm = Lanst('1', n, d, e);
  }
  // Compute the reciprocal of the condition number of A.
  info = Ptcon<T>(n, df, ef, anorm, rcond_out, rw);
  // Compute the solution vectors X.
  Lacpy('F', n, nrhs, b, ldb, x, ldx);
  if constexpr (IsComplex<T>::value) {
    info = Pttrs('L', n, nrhs, df, ef, x, ldx);
  } else {
    info = Pttrs(n, nrhs, df, ef, x, ldx);
  }
  // Use iterative refinement to improve the computed solutions and
  // compute error bounds and backward error estimates for them.
  info = Ptrfs<T>('L', n, nrhs, d, e, df, ef, b, ldb, x, ldx, ferr, berr, work,
                  rw);
  // Set INFO = N+1 if the matrix is singular to working precision.
  if (*rcond_out < Lamch<R>('E')) info = n + 1;
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                          \
  template blasint Gtcon<T>(char, blasint, const T*, const T*, const T*,       \
                            const T*, const blasint*, RealT<T>, RealT<T>*, T*, \
                            blasint*);                                         \
  template blasint Gtrfs<T>(char, blasint, blasint, const T*, const T*,        \
                            const T*, const T*, const T*, const T*, const T*,  \
                            const blasint*, const T*, blasint, T*, blasint,    \
                            RealT<T>*, RealT<T>*, T*, RealT<T>*, blasint*);    \
  template blasint Gtsvx<T>(char, char, blasint, blasint, const T*, const T*,  \
                            const T*, T*, T*, T*, T*, blasint*, const T*,      \
                            blasint, T*, blasint, RealT<T>*, RealT<T>*,        \
                            RealT<T>*, T*, RealT<T>*, blasint*);               \
  template blasint Ptcon<T>(blasint, const RealT<T>*, const T*, RealT<T>,      \
                            RealT<T>*, RealT<T>*);                             \
  template blasint Ptrfs<T>(char, blasint, blasint, const RealT<T>*, const T*, \
                            const RealT<T>*, const T*, const T*, blasint, T*,  \
                            blasint, RealT<T>*, RealT<T>*, T*, RealT<T>*);     \
  template blasint Ptsvx<T>(char, blasint, blasint, const RealT<T>*, const T*, \
                            RealT<T>*, T*, const T*, blasint, T*, blasint,     \
                            RealT<T>*, RealT<T>*, RealT<T>*, T*, RealT<T>*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void sgtcon_(const char* norm, const hwyblas_int* n,
                         const float* dl, const float* d, const float* du,
                         const float* du2, const hwyblas_int* ipiv,
                         const float* anorm, float* rcond, float* work,
                         hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*norm_len*/) {
  *info = lapack::Gtcon<float>(*norm, *n, dl, d, du, du2, ipiv, *anorm, rcond,
                               work, iwork);
}

HWYBLAS_API void dgtcon_(const char* norm, const hwyblas_int* n,
                         const double* dl, const double* d, const double* du,
                         const double* du2, const hwyblas_int* ipiv,
                         const double* anorm, double* rcond, double* work,
                         hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*norm_len*/) {
  *info = lapack::Gtcon<double>(*norm, *n, dl, d, du, du2, ipiv, *anorm, rcond,
                                work, iwork);
}

HWYBLAS_API void cgtcon_(const char* norm, const hwyblas_int* n,
                         const float* dl, const float* d, const float* du,
                         const float* du2, const hwyblas_int* ipiv,
                         const float* anorm, float* rcond, float* work,
                         hwyblas_int* info, size_t /*norm_len*/) {
  *info = lapack::Gtcon<c32>(*norm, *n, As<c32>(const_cast<float*>(dl)),
                             As<c32>(const_cast<float*>(d)),
                             As<c32>(const_cast<float*>(du)),
                             As<c32>(const_cast<float*>(du2)), ipiv, *anorm,
                             rcond, As<c32>(work), nullptr);
}

HWYBLAS_API void zgtcon_(const char* norm, const hwyblas_int* n,
                         const double* dl, const double* d, const double* du,
                         const double* du2, const hwyblas_int* ipiv,
                         const double* anorm, double* rcond, double* work,
                         hwyblas_int* info, size_t /*norm_len*/) {
  *info = lapack::Gtcon<c64>(*norm, *n, As<c64>(const_cast<double*>(dl)),
                             As<c64>(const_cast<double*>(d)),
                             As<c64>(const_cast<double*>(du)),
                             As<c64>(const_cast<double*>(du2)), ipiv, *anorm,
                             rcond, As<c64>(work), nullptr);
}

HWYBLAS_API void sgtrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* dl,
                         const float* d, const float* du, const float* dlf,
                         const float* df, const float* duf, const float* du2,
                         const hwyblas_int* ipiv, const float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gtrfs<float>(*trans, *n, *nrhs, dl, d, du, dlf, df, duf, du2,
                               ipiv, b, *ldb, x, *ldx, ferr, berr, work,
                               nullptr, iwork);
}

HWYBLAS_API void dgtrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* dl,
                         const double* d, const double* du, const double* dlf,
                         const double* df, const double* duf, const double* du2,
                         const hwyblas_int* ipiv, const double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gtrfs<double>(*trans, *n, *nrhs, dl, d, du, dlf, df, duf, du2,
                                ipiv, b, *ldb, x, *ldx, ferr, berr, work,
                                nullptr, iwork);
}

HWYBLAS_API void cgtrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* dl,
                         const float* d, const float* du, const float* dlf,
                         const float* df, const float* duf, const float* du2,
                         const hwyblas_int* ipiv, const float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gtrfs<c32>(
      *trans, *n, *nrhs, As<c32>(const_cast<float*>(dl)),
      As<c32>(const_cast<float*>(d)), As<c32>(const_cast<float*>(du)),
      As<c32>(const_cast<float*>(dlf)), As<c32>(const_cast<float*>(df)),
      As<c32>(const_cast<float*>(duf)), As<c32>(const_cast<float*>(du2)), ipiv,
      As<c32>(const_cast<float*>(b)), *ldb, As<c32>(x), *ldx, ferr, berr,
      As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zgtrfs_(const char* trans, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* dl,
                         const double* d, const double* du, const double* dlf,
                         const double* df, const double* duf, const double* du2,
                         const hwyblas_int* ipiv, const double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*trans_len*/) {
  *info = lapack::Gtrfs<c64>(
      *trans, *n, *nrhs, As<c64>(const_cast<double*>(dl)),
      As<c64>(const_cast<double*>(d)), As<c64>(const_cast<double*>(du)),
      As<c64>(const_cast<double*>(dlf)), As<c64>(const_cast<double*>(df)),
      As<c64>(const_cast<double*>(duf)), As<c64>(const_cast<double*>(du2)),
      ipiv, As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x), *ldx, ferr, berr,
      As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void sgtsvx_(
    const char* fact, const char* trans, const hwyblas_int* n,
    const hwyblas_int* nrhs, const float* dl, const float* d, const float* du,
    float* dlf, float* df, float* duf, float* du2, hwyblas_int* ipiv,
    const float* b, const hwyblas_int* ldb, float* x, const hwyblas_int* ldx,
    float* rcond, float* ferr, float* berr, float* work, hwyblas_int* iwork,
    hwyblas_int* info, size_t /*fact_len*/, size_t /*trans_len*/) {
  *info = lapack::Gtsvx<float>(*fact, *trans, *n, *nrhs, dl, d, du, dlf, df,
                               duf, du2, ipiv, b, *ldb, x, *ldx, rcond, ferr,
                               berr, work, nullptr, iwork);
}

HWYBLAS_API void dgtsvx_(const char* fact, const char* trans,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* dl, const double* d, const double* du,
                         double* dlf, double* df, double* duf, double* du2,
                         hwyblas_int* ipiv, const double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*trans_len*/) {
  *info = lapack::Gtsvx<double>(*fact, *trans, *n, *nrhs, dl, d, du, dlf, df,
                                duf, du2, ipiv, b, *ldb, x, *ldx, rcond, ferr,
                                berr, work, nullptr, iwork);
}

HWYBLAS_API void cgtsvx_(
    const char* fact, const char* trans, const hwyblas_int* n,
    const hwyblas_int* nrhs, const float* dl, const float* d, const float* du,
    float* dlf, float* df, float* duf, float* du2, hwyblas_int* ipiv,
    const float* b, const hwyblas_int* ldb, float* x, const hwyblas_int* ldx,
    float* rcond, float* ferr, float* berr, float* work, float* rwork,
    hwyblas_int* info, size_t /*fact_len*/, size_t /*trans_len*/) {
  *info = lapack::Gtsvx<c32>(
      *fact, *trans, *n, *nrhs, As<c32>(const_cast<float*>(dl)),
      As<c32>(const_cast<float*>(d)), As<c32>(const_cast<float*>(du)),
      As<c32>(dlf), As<c32>(df), As<c32>(duf), As<c32>(du2), ipiv,
      As<c32>(const_cast<float*>(b)), *ldb, As<c32>(x), *ldx, rcond, ferr, berr,
      As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zgtsvx_(const char* fact, const char* trans,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* dl, const double* d, const double* du,
                         double* dlf, double* df, double* duf, double* du2,
                         hwyblas_int* ipiv, const double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, double* rwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*trans_len*/) {
  *info = lapack::Gtsvx<c64>(
      *fact, *trans, *n, *nrhs, As<c64>(const_cast<double*>(dl)),
      As<c64>(const_cast<double*>(d)), As<c64>(const_cast<double*>(du)),
      As<c64>(dlf), As<c64>(df), As<c64>(duf), As<c64>(du2), ipiv,
      As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x), *ldx, rcond, ferr,
      berr, As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void sptcon_(const hwyblas_int* n, const float* d, const float* e,
                         const float* anorm, float* rcond, float* work,
                         hwyblas_int* info) {
  *info = lapack::Ptcon<float>(*n, d, e, *anorm, rcond, work);
}

HWYBLAS_API void dptcon_(const hwyblas_int* n, const double* d, const double* e,
                         const double* anorm, double* rcond, double* work,
                         hwyblas_int* info) {
  *info = lapack::Ptcon<double>(*n, d, e, *anorm, rcond, work);
}

HWYBLAS_API void cptcon_(const hwyblas_int* n, const float* d, const float* e,
                         const float* anorm, float* rcond, float* rwork,
                         hwyblas_int* info) {
  *info = lapack::Ptcon<c32>(*n, d, As<c32>(const_cast<float*>(e)), *anorm,
                             rcond, rwork);
}

HWYBLAS_API void zptcon_(const hwyblas_int* n, const double* d, const double* e,
                         const double* anorm, double* rcond, double* rwork,
                         hwyblas_int* info) {
  *info = lapack::Ptcon<c64>(*n, d, As<c64>(const_cast<double*>(e)), *anorm,
                             rcond, rwork);
}

HWYBLAS_API void sptrfs_(const hwyblas_int* n, const hwyblas_int* nrhs,
                         const float* d, const float* e, const float* df,
                         const float* ef, const float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* info) {
  *info = lapack::Ptrfs<float>('L', *n, *nrhs, d, e, df, ef, b, *ldb, x, *ldx,
                               ferr, berr, work, nullptr);
}

HWYBLAS_API void dptrfs_(const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* d, const double* e, const double* df,
                         const double* ef, const double* b,
                         const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* info) {
  *info = lapack::Ptrfs<double>('L', *n, *nrhs, d, e, df, ef, b, *ldb, x, *ldx,
                                ferr, berr, work, nullptr);
}

HWYBLAS_API void cptrfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* d,
                         const float* e, const float* df, const float* ef,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Ptrfs<c32>(
      *uplo, *n, *nrhs, d, As<c32>(const_cast<float*>(e)), df,
      As<c32>(const_cast<float*>(ef)), As<c32>(const_cast<float*>(b)), *ldb,
      As<c32>(x), *ldx, ferr, berr, As<c32>(work), rwork);
}

HWYBLAS_API void zptrfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* d,
                         const double* e, const double* df, const double* ef,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Ptrfs<c64>(
      *uplo, *n, *nrhs, d, As<c64>(const_cast<double*>(e)), df,
      As<c64>(const_cast<double*>(ef)), As<c64>(const_cast<double*>(b)), *ldb,
      As<c64>(x), *ldx, ferr, berr, As<c64>(work), rwork);
}

HWYBLAS_API void sptsvx_(const char* fact, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* d,
                         const float* e, float* df, float* ef, const float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, hwyblas_int* info,
                         size_t /*fact_len*/) {
  *info = lapack::Ptsvx<float>(*fact, *n, *nrhs, d, e, df, ef, b, *ldb, x, *ldx,
                               rcond, ferr, berr, work, nullptr);
}

HWYBLAS_API void dptsvx_(const char* fact, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* d,
                         const double* e, double* df, double* ef,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, hwyblas_int* info,
                         size_t /*fact_len*/) {
  *info = lapack::Ptsvx<double>(*fact, *n, *nrhs, d, e, df, ef, b, *ldb, x,
                                *ldx, rcond, ferr, berr, work, nullptr);
}

HWYBLAS_API void cptsvx_(const char* fact, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* d,
                         const float* e, float* df, float* ef, const float* b,
                         const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, float* rwork,
                         hwyblas_int* info, size_t /*fact_len*/) {
  *info = lapack::Ptsvx<c32>(*fact, *n, *nrhs, d,
                             As<c32>(const_cast<float*>(e)), df, As<c32>(ef),
                             As<c32>(const_cast<float*>(b)), *ldb, As<c32>(x),
                             *ldx, rcond, ferr, berr, As<c32>(work), rwork);
}

HWYBLAS_API void zptsvx_(const char* fact, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* d,
                         const double* e, double* df, double* ef,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, double* rwork,
                         hwyblas_int* info, size_t /*fact_len*/) {
  *info = lapack::Ptsvx<c64>(*fact, *n, *nrhs, d,
                             As<c64>(const_cast<double*>(e)), df, As<c64>(ef),
                             As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x),
                             *ldx, rcond, ferr, berr, As<c64>(work), rwork);
}

}  // extern "C"
