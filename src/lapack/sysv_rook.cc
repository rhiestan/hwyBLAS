// Solving, inversion and condition estimation with the "rook"
// factorization: xSYTRS_ROOK, xSYTRI_ROOK, xSYCON_ROOK, xSYSV_ROOK and the
// xHE routines.
//
// Derived from LAPACK 3.12.1, Copyright (c) 1992-2023 The University of
// Tennessee and The University of Tennessee Research Foundation, The
// University of California Berkeley, and The University of Colorado Denver.
// Modified BSD license, see LICENSE-LAPACK.
#include <cmath>
#include <cstdlib>

#include "hwyblas/lapack.h"
#include "src/lapack/blas.h"
#include "src/lapack/lapack_common.h"
#include "src/lapack/lapack_routines.h"

namespace hwyblas {
namespace lapack {

template <typename T>
blasint SytrsRook(char uplo, blasint n, blasint nrhs, const T* a, blasint lda,
                  const blasint* ipiv, T* b, blasint ldb) {
  const T cone = T(1);
  const Matrix<const T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<const blasint> IPIV(ipiv);
  blasint j, k, kp;
  bool upper;
  T ak, akm1, akm1k, bk, bkm1, denom;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  }
  if (info != 0) {
    Xerbla<T>("SYTRS_ROOK", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) return info;
  if (upper) {
    // Solve A*X = B, where A = U*D*U**T.
    // First solve U*D*X = B, overwriting B with X.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
  L10:
    // If K < 1, exit from loop.
    if (k < 1) goto L30;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(U(K)), where U(K) is the transformation
      // stored in column K of A.
      Geru(k - 1, nrhs, -cone, A.ptr(1, k), 1, B.ptr(k, 1), ldb, B.ptr(1, 1),
           ldb);
      // Multiply by the inverse of the diagonal block.
      Scal(nrhs, cone / A(k, k), B.ptr(k, 1), ldb);
      k = k - 1;
    } else {
      // 2 x 2 diagonal block
      // Interchange rows K and -IPIV(K) THEN K-1 and -IPIV(K-1)
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k - 1);
      if (kp != k - 1) Swap(nrhs, B.ptr(k - 1, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(U(K)), where U(K) is the transformation
      // stored in columns K-1 and K of A.
      if (k > 2) {
        Geru(k - 2, nrhs, -cone, A.ptr(1, k), 1, B.ptr(k, 1), ldb, B.ptr(1, 1),
             ldb);
        Geru(k - 2, nrhs, -cone, A.ptr(1, k - 1), 1, B.ptr(k - 1, 1), ldb,
             B.ptr(1, 1), ldb);
      }
      // Multiply by the inverse of the diagonal block.
      akm1k = A(k - 1, k);
      akm1 = A(k - 1, k - 1) / akm1k;
      ak = A(k, k) / akm1k;
      denom = akm1 * ak - cone;
      for (j = 1; j <= nrhs; ++j) {
        bkm1 = B(k - 1, j) / akm1k;
        bk = B(k, j) / akm1k;
        B(k - 1, j) = (ak * bkm1 - bk) / denom;
        B(k, j) = (akm1 * bk - bkm1) / denom;
      }
      k = k - 2;
    }
    goto L10;
  L30:
    // Next solve U**T *X = B, overwriting B with X.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
  L40:
    // If K > N, exit from loop.
    if (k > n) goto L50;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Multiply by inv(U**T(K)), where U(K) is the transformation
      // stored in column K of A.
      if (k > 1)
        Gemv('T', k - 1, nrhs, -cone, b, ldb, A.ptr(1, k), 1, cone, B.ptr(k, 1),
             ldb);
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      k = k + 1;
    } else {
      // 2 x 2 diagonal block
      // Multiply by inv(U**T(K+1)), where U(K+1) is the transformation
      // stored in columns K and K+1 of A.
      if (k > 1) {
        Gemv('T', k - 1, nrhs, -cone, b, ldb, A.ptr(1, k), 1, cone, B.ptr(k, 1),
             ldb);
        Gemv('T', k - 1, nrhs, -cone, b, ldb, A.ptr(1, k + 1), 1, cone,
             B.ptr(k + 1, 1), ldb);
      }
      // Interchange rows K and -IPIV(K) THEN K+1 and -IPIV(K+1).
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k + 1);
      if (kp != k + 1) Swap(nrhs, B.ptr(k + 1, 1), ldb, B.ptr(kp, 1), ldb);
      k = k + 2;
    }
    goto L40;
  L50:;
  } else {
    // Solve A*X = B, where A = L*D*L**T.
    // First solve L*D*X = B, overwriting B with X.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
  L60:
    // If K > N, exit from loop.
    if (k > n) goto L80;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(L(K)), where L(K) is the transformation
      // stored in column K of A.
      if (k < n)
        Geru(n - k, nrhs, -cone, A.ptr(k + 1, k), 1, B.ptr(k, 1), ldb,
             B.ptr(k + 1, 1), ldb);
      // Multiply by the inverse of the diagonal block.
      Scal(nrhs, cone / A(k, k), B.ptr(k, 1), ldb);
      k = k + 1;
    } else {
      // 2 x 2 diagonal block
      // Interchange rows K and -IPIV(K) THEN K+1 and -IPIV(K+1)
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k + 1);
      if (kp != k + 1) Swap(nrhs, B.ptr(k + 1, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(L(K)), where L(K) is the transformation
      // stored in columns K and K+1 of A.
      if (k < n - 1) {
        Geru(n - k - 1, nrhs, -cone, A.ptr(k + 2, k), 1, B.ptr(k, 1), ldb,
             B.ptr(k + 2, 1), ldb);
        Geru(n - k - 1, nrhs, -cone, A.ptr(k + 2, k + 1), 1, B.ptr(k + 1, 1),
             ldb, B.ptr(k + 2, 1), ldb);
      }
      // Multiply by the inverse of the diagonal block.
      akm1k = A(k + 1, k);
      akm1 = A(k, k) / akm1k;
      ak = A(k + 1, k + 1) / akm1k;
      denom = akm1 * ak - cone;
      for (j = 1; j <= nrhs; ++j) {
        bkm1 = B(k, j) / akm1k;
        bk = B(k + 1, j) / akm1k;
        B(k, j) = (ak * bkm1 - bk) / denom;
        B(k + 1, j) = (akm1 * bk - bkm1) / denom;
      }
      k = k + 2;
    }
    goto L60;
  L80:
    // Next solve L**T *X = B, overwriting B with X.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
  L90:
    // If K < 1, exit from loop.
    if (k < 1) goto L100;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Multiply by inv(L**T(K)), where L(K) is the transformation
      // stored in column K of A.
      if (k < n)
        Gemv('T', n - k, nrhs, -cone, B.ptr(k + 1, 1), ldb, A.ptr(k + 1, k), 1,
             cone, B.ptr(k, 1), ldb);
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      k = k - 1;
    } else {
      // 2 x 2 diagonal block
      // Multiply by inv(L**T(K-1)), where L(K-1) is the transformation
      // stored in columns K-1 and K of A.
      if (k < n) {
        Gemv('T', n - k, nrhs, -cone, B.ptr(k + 1, 1), ldb, A.ptr(k + 1, k), 1,
             cone, B.ptr(k, 1), ldb);
        Gemv('T', n - k, nrhs, -cone, B.ptr(k + 1, 1), ldb, A.ptr(k + 1, k - 1),
             1, cone, B.ptr(k - 1, 1), ldb);
      }
      // Interchange rows K and -IPIV(K) THEN K-1 and -IPIV(K-1)
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k - 1);
      if (kp != k - 1) Swap(nrhs, B.ptr(k - 1, 1), ldb, B.ptr(kp, 1), ldb);
      k = k - 2;
    }
    goto L90;
  L100:;
  }
  return info;
}

template <typename T>
blasint SytriRook(char uplo, blasint n, T* a, blasint lda, const blasint* ipiv,
                  T* work) {
  const T cone = T(1);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint k, kp, kstep;
  bool upper;
  T ak, akkp1, akp1, d, t, temp;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("SYTRI_ROOK", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (info = n; info >= 1; --info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (info = 1; info <= n; ++info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  }
  info = 0;
  if (upper) {
    // Compute inv(A) from the factorization A = U*D*U**T.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
  L30:
    // If K > N, exit from loop.
    if (k > n) goto L40;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Invert the diagonal block.
      A(k, k) = cone / A(k, k);
      // Compute column K of the inverse.
      if (k > 1) {
        Copy(k - 1, A.ptr(1, k), 1, work, 1);
        Symv(uplo, k - 1, -cone, a, lda, work, 1, czero, A.ptr(1, k), 1);
        A(k, k) = A(k, k) - Dotu(k - 1, work, 1, A.ptr(1, k), 1);
      }
      kstep = 1;
    } else {
      // 2 x 2 diagonal block
      // Invert the diagonal block.
      t = A(k, k + 1);
      if constexpr (!IsComplex<T>::value) t = std::abs(t);
      ak = A(k, k) / t;
      akp1 = A(k + 1, k + 1) / t;
      akkp1 = A(k, k + 1) / t;
      d = t * (ak * akp1 - cone);
      A(k, k) = akp1 / d;
      A(k + 1, k + 1) = ak / d;
      A(k, k + 1) = -akkp1 / d;
      // Compute columns K and K+1 of the inverse.
      if (k > 1) {
        Copy(k - 1, A.ptr(1, k), 1, work, 1);
        Symv(uplo, k - 1, -cone, a, lda, work, 1, czero, A.ptr(1, k), 1);
        A(k, k) = A(k, k) - Dotu(k - 1, work, 1, A.ptr(1, k), 1);
        A(k, k + 1) =
            A(k, k + 1) - Dotu(k - 1, A.ptr(1, k), 1, A.ptr(1, k + 1), 1);
        Copy(k - 1, A.ptr(1, k + 1), 1, work, 1);
        Symv(uplo, k - 1, -cone, a, lda, work, 1, czero, A.ptr(1, k + 1), 1);
        A(k + 1, k + 1) =
            A(k + 1, k + 1) - Dotu(k - 1, work, 1, A.ptr(1, k + 1), 1);
      }
      kstep = 2;
    }
    if (kstep == 1) {
      // Interchange rows and columns K and IPIV(K) in the leading
      // submatrix A(1:k+1,1:k+1)
      kp = IPIV(k);
      if (kp != k) {
        if (kp > 1) Swap(kp - 1, A.ptr(1, k), 1, A.ptr(1, kp), 1);
        Swap(k - kp - 1, A.ptr(kp + 1, k), 1, A.ptr(kp, kp + 1), lda);
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    } else {
      // Interchange rows and columns K and K+1 with -IPIV(K) and
      // -IPIV(K+1)in the leading submatrix A(1:k+1,1:k+1)
      kp = -IPIV(k);
      if (kp != k) {
        if (kp > 1) Swap(kp - 1, A.ptr(1, k), 1, A.ptr(1, kp), 1);
        Swap(k - kp - 1, A.ptr(kp + 1, k), 1, A.ptr(kp, kp + 1), lda);
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
        temp = A(k, k + 1);
        A(k, k + 1) = A(kp, k + 1);
        A(kp, k + 1) = temp;
      }
      k = k + 1;
      kp = -IPIV(k);
      if (kp != k) {
        if (kp > 1) Swap(kp - 1, A.ptr(1, k), 1, A.ptr(1, kp), 1);
        Swap(k - kp - 1, A.ptr(kp + 1, k), 1, A.ptr(kp, kp + 1), lda);
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    }
    k = k + 1;
    goto L30;
  L40:;
  } else {
    // Compute inv(A) from the factorization A = L*D*L**T.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
  L50:
    // If K < 1, exit from loop.
    if (k < 1) goto L60;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Invert the diagonal block.
      A(k, k) = cone / A(k, k);
      // Compute column K of the inverse.
      if (k < n) {
        Copy(n - k, A.ptr(k + 1, k), 1, work, 1);
        Symv(uplo, n - k, -cone, A.ptr(k + 1, k + 1), lda, work, 1, czero,
             A.ptr(k + 1, k), 1);
        A(k, k) = A(k, k) - Dotu(n - k, work, 1, A.ptr(k + 1, k), 1);
      }
      kstep = 1;
    } else {
      // 2 x 2 diagonal block
      // Invert the diagonal block.
      t = A(k, k - 1);
      if constexpr (!IsComplex<T>::value) t = std::abs(t);
      ak = A(k - 1, k - 1) / t;
      akp1 = A(k, k) / t;
      akkp1 = A(k, k - 1) / t;
      d = t * (ak * akp1 - cone);
      A(k - 1, k - 1) = akp1 / d;
      A(k, k) = ak / d;
      A(k, k - 1) = -akkp1 / d;
      // Compute columns K-1 and K of the inverse.
      if (k < n) {
        Copy(n - k, A.ptr(k + 1, k), 1, work, 1);
        Symv(uplo, n - k, -cone, A.ptr(k + 1, k + 1), lda, work, 1, czero,
             A.ptr(k + 1, k), 1);
        A(k, k) = A(k, k) - Dotu(n - k, work, 1, A.ptr(k + 1, k), 1);
        A(k, k - 1) = A(k, k - 1) -
                      Dotu(n - k, A.ptr(k + 1, k), 1, A.ptr(k + 1, k - 1), 1);
        Copy(n - k, A.ptr(k + 1, k - 1), 1, work, 1);
        Symv(uplo, n - k, -cone, A.ptr(k + 1, k + 1), lda, work, 1, czero,
             A.ptr(k + 1, k - 1), 1);
        A(k - 1, k - 1) =
            A(k - 1, k - 1) - Dotu(n - k, work, 1, A.ptr(k + 1, k - 1), 1);
      }
      kstep = 2;
    }
    if (kstep == 1) {
      // Interchange rows and columns K and IPIV(K) in the trailing
      // submatrix A(k-1:n,k-1:n)
      kp = IPIV(k);
      if (kp != k) {
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, k), 1, A.ptr(kp + 1, kp), 1);
        Swap(kp - k - 1, A.ptr(k + 1, k), 1, A.ptr(kp, k + 1), lda);
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    } else {
      // Interchange rows and columns K and K-1 with -IPIV(K) and
      // -IPIV(K-1) in the trailing submatrix A(k-1:n,k-1:n)
      kp = -IPIV(k);
      if (kp != k) {
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, k), 1, A.ptr(kp + 1, kp), 1);
        Swap(kp - k - 1, A.ptr(k + 1, k), 1, A.ptr(kp, k + 1), lda);
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
        temp = A(k, k - 1);
        A(k, k - 1) = A(kp, k - 1);
        A(kp, k - 1) = temp;
      }
      k = k - 1;
      kp = -IPIV(k);
      if (kp != k) {
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, k), 1, A.ptr(kp + 1, kp), 1);
        Swap(kp - k - 1, A.ptr(k + 1, k), 1, A.ptr(kp, k + 1), lda);
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    }
    k = k - 1;
    goto L50;
  L60:;
  }
  return info;
}

template <typename T>
blasint SyconRook(char uplo, blasint n, const T* a, blasint lda,
                  const blasint* ipiv, RealT<T> anorm, RealT<T>* rcond_out,
                  T* work, blasint* iwork) {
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
  const T czero = T(0);
  const Matrix<const T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<T> WORK(work);
  blasint i, kase;
  bool upper;
  R ainvnm;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (anorm < zero) {
    info = -6;
  }
  if (info != 0) {
    Xerbla<T>("SYCON_ROOK", -info);
    return info;
  }
  // Quick return if possible
  *rcond_out = zero;
  if (n == 0) {
    *rcond_out = one;
    return info;
  } else if (anorm <= zero) {
    return info;
  }
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (i = n; i >= 1; --i) {
      if (IPIV(i) > 0 && A(i, i) == czero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (i = 1; i <= n; ++i) {
      if (IPIV(i) > 0 && A(i, i) == czero) return info;
    }
  }
  // Estimate the 1-norm of the inverse.
  kase = 0;
L30:
  lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
  if (kase != 0) {
    // Multiply by inv(L*D*L**T) or inv(U*D*U**T).
    info = SytrsRook(uplo, n, 1, a, lda, ipiv, work, n);
    goto L30;
  }
  // Compute the estimate of the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
  return info;
}

template <typename T>
blasint SysvRook(char uplo, blasint n, blasint nrhs, T* a, blasint lda,
                 blasint* ipiv, T* b, blasint ldb, T* work, blasint lwork) {
  Wsize lwkopt = 0;
  const Matrix<T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  bool lquery;
  blasint info = 0;
  lquery = (lwork == -1);
  if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (lwork < 1 && !lquery) {
    info = -10;
  }
  if (info == 0) {
    if (n == 0) {
      lwkopt = 1;
    } else {
      info = SytrfRook(uplo, n, a, lda, ipiv, work, -1);
      lwkopt = static_cast<Wsize>(std::real(WORK(1)));
    }
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("SYSV_ROOK", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Compute the factorization A = U*D*U**T or A = L*D*L**T.
  info = SytrfRook(uplo, n, a, lda, ipiv, work, lwork);
  if (info == 0) {
    // Solve the system A*X = B, overwriting B with X.
    // Solve with TRS_ROOK ( Use Level 2 BLAS)
    info = SytrsRook(uplo, n, nrhs, a, lda, ipiv, b, ldb);
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
blasint HetrsRook(char uplo, blasint n, blasint nrhs, const T* a, blasint lda,
                  const blasint* ipiv, T* b, blasint ldb) {
  using R = RealT<T>;
  const T one = T(1);
  const Matrix<const T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<const blasint> IPIV(ipiv);
  blasint j, k, kp;
  bool upper;
  R s;
  T ak, akm1, akm1k, bk, bkm1, denom;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  }
  if (info != 0) {
    Xerbla<T>("HETRS_ROOK", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) return info;
  if (upper) {
    // Solve A*X = B, where A = U*D*U**H.
    // First solve U*D*X = B, overwriting B with X.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
  L10:
    // If K < 1, exit from loop.
    if (k < 1) goto L30;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(U(K)), where U(K) is the transformation
      // stored in column K of A.
      Geru(k - 1, nrhs, -one, A.ptr(1, k), 1, B.ptr(k, 1), ldb, B.ptr(1, 1),
           ldb);
      // Multiply by the inverse of the diagonal block.
      s = std::real(one) / std::real(A(k, k));
      Rscal(nrhs, s, B.ptr(k, 1), ldb);
      k = k - 1;
    } else {
      // 2 x 2 diagonal block
      // Interchange rows K and -IPIV(K), then K-1 and -IPIV(K-1)
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k - 1);
      if (kp != k - 1) Swap(nrhs, B.ptr(k - 1, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(U(K)), where U(K) is the transformation
      // stored in columns K-1 and K of A.
      Geru(k - 2, nrhs, -one, A.ptr(1, k), 1, B.ptr(k, 1), ldb, B.ptr(1, 1),
           ldb);
      Geru(k - 2, nrhs, -one, A.ptr(1, k - 1), 1, B.ptr(k - 1, 1), ldb,
           B.ptr(1, 1), ldb);
      // Multiply by the inverse of the diagonal block.
      akm1k = A(k - 1, k);
      akm1 = A(k - 1, k - 1) / akm1k;
      ak = A(k, k) / Conj(akm1k);
      denom = akm1 * ak - one;
      for (j = 1; j <= nrhs; ++j) {
        bkm1 = B(k - 1, j) / akm1k;
        bk = B(k, j) / Conj(akm1k);
        B(k - 1, j) = (ak * bkm1 - bk) / denom;
        B(k, j) = (akm1 * bk - bkm1) / denom;
      }
      k = k - 2;
    }
    goto L10;
  L30:
    // Next solve U**H *X = B, overwriting B with X.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
  L40:
    // If K > N, exit from loop.
    if (k > n) goto L50;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Multiply by inv(U**H(K)), where U(K) is the transformation
      // stored in column K of A.
      if (k > 1) {
        Lacgv(nrhs, B.ptr(k, 1), ldb);
        Gemv('C', k - 1, nrhs, -one, b, ldb, A.ptr(1, k), 1, one, B.ptr(k, 1),
             ldb);
        Lacgv(nrhs, B.ptr(k, 1), ldb);
      }
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      k = k + 1;
    } else {
      // 2 x 2 diagonal block
      // Multiply by inv(U**H(K+1)), where U(K+1) is the transformation
      // stored in columns K and K+1 of A.
      if (k > 1) {
        Lacgv(nrhs, B.ptr(k, 1), ldb);
        Gemv('C', k - 1, nrhs, -one, b, ldb, A.ptr(1, k), 1, one, B.ptr(k, 1),
             ldb);
        Lacgv(nrhs, B.ptr(k, 1), ldb);
        Lacgv(nrhs, B.ptr(k + 1, 1), ldb);
        Gemv('C', k - 1, nrhs, -one, b, ldb, A.ptr(1, k + 1), 1, one,
             B.ptr(k + 1, 1), ldb);
        Lacgv(nrhs, B.ptr(k + 1, 1), ldb);
      }
      // Interchange rows K and -IPIV(K), then K+1 and -IPIV(K+1)
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k + 1);
      if (kp != k + 1) Swap(nrhs, B.ptr(k + 1, 1), ldb, B.ptr(kp, 1), ldb);
      k = k + 2;
    }
    goto L40;
  L50:;
  } else {
    // Solve A*X = B, where A = L*D*L**H.
    // First solve L*D*X = B, overwriting B with X.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
  L60:
    // If K > N, exit from loop.
    if (k > n) goto L80;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(L(K)), where L(K) is the transformation
      // stored in column K of A.
      if (k < n)
        Geru(n - k, nrhs, -one, A.ptr(k + 1, k), 1, B.ptr(k, 1), ldb,
             B.ptr(k + 1, 1), ldb);
      // Multiply by the inverse of the diagonal block.
      s = std::real(one) / std::real(A(k, k));
      Rscal(nrhs, s, B.ptr(k, 1), ldb);
      k = k + 1;
    } else {
      // 2 x 2 diagonal block
      // Interchange rows K and -IPIV(K), then K+1 and -IPIV(K+1)
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k + 1);
      if (kp != k + 1) Swap(nrhs, B.ptr(k + 1, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(L(K)), where L(K) is the transformation
      // stored in columns K and K+1 of A.
      if (k < n - 1) {
        Geru(n - k - 1, nrhs, -one, A.ptr(k + 2, k), 1, B.ptr(k, 1), ldb,
             B.ptr(k + 2, 1), ldb);
        Geru(n - k - 1, nrhs, -one, A.ptr(k + 2, k + 1), 1, B.ptr(k + 1, 1),
             ldb, B.ptr(k + 2, 1), ldb);
      }
      // Multiply by the inverse of the diagonal block.
      akm1k = A(k + 1, k);
      akm1 = A(k, k) / Conj(akm1k);
      ak = A(k + 1, k + 1) / akm1k;
      denom = akm1 * ak - one;
      for (j = 1; j <= nrhs; ++j) {
        bkm1 = B(k, j) / Conj(akm1k);
        bk = B(k + 1, j) / akm1k;
        B(k, j) = (ak * bkm1 - bk) / denom;
        B(k + 1, j) = (akm1 * bk - bkm1) / denom;
      }
      k = k + 2;
    }
    goto L60;
  L80:
    // Next solve L**H *X = B, overwriting B with X.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
  L90:
    // If K < 1, exit from loop.
    if (k < 1) goto L100;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Multiply by inv(L**H(K)), where L(K) is the transformation
      // stored in column K of A.
      if (k < n) {
        Lacgv(nrhs, B.ptr(k, 1), ldb);
        Gemv('C', n - k, nrhs, -one, B.ptr(k + 1, 1), ldb, A.ptr(k + 1, k), 1,
             one, B.ptr(k, 1), ldb);
        Lacgv(nrhs, B.ptr(k, 1), ldb);
      }
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      k = k - 1;
    } else {
      // 2 x 2 diagonal block
      // Multiply by inv(L**H(K-1)), where L(K-1) is the transformation
      // stored in columns K-1 and K of A.
      if (k < n) {
        Lacgv(nrhs, B.ptr(k, 1), ldb);
        Gemv('C', n - k, nrhs, -one, B.ptr(k + 1, 1), ldb, A.ptr(k + 1, k), 1,
             one, B.ptr(k, 1), ldb);
        Lacgv(nrhs, B.ptr(k, 1), ldb);
        Lacgv(nrhs, B.ptr(k - 1, 1), ldb);
        Gemv('C', n - k, nrhs, -one, B.ptr(k + 1, 1), ldb, A.ptr(k + 1, k - 1),
             1, one, B.ptr(k - 1, 1), ldb);
        Lacgv(nrhs, B.ptr(k - 1, 1), ldb);
      }
      // Interchange rows K and -IPIV(K), then K-1 and -IPIV(K-1)
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kp = -IPIV(k - 1);
      if (kp != k - 1) Swap(nrhs, B.ptr(k - 1, 1), ldb, B.ptr(kp, 1), ldb);
      k = k - 2;
    }
    goto L90;
  L100:;
  }
  return info;
}

template <typename T>
blasint HetriRook(char uplo, blasint n, T* a, blasint lda, const blasint* ipiv,
                  T* work) {
  using R = RealT<T>;
  const R one = R(1.0);
  const T cone = T(1);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint j, k, kp, kstep;
  bool upper;
  R ak, akp1, d, t;
  T akkp1, temp;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("HETRI_ROOK", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (info = n; info >= 1; --info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (info = 1; info <= n; ++info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  }
  info = 0;
  if (upper) {
    // Compute inv(A) from the factorization A = U*D*U**H.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
  L30:
    // If K > N, exit from loop.
    if (k > n) goto L70;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Invert the diagonal block.
      A(k, k) = one / std::real(A(k, k));
      // Compute column K of the inverse.
      if (k > 1) {
        Copy(k - 1, A.ptr(1, k), 1, work, 1);
        Hemv(uplo, k - 1, -cone, a, lda, work, 1, czero, A.ptr(1, k), 1);
        A(k, k) = A(k, k) - std::real(Dotc(k - 1, work, 1, A.ptr(1, k), 1));
      }
      kstep = 1;
    } else {
      // 2 x 2 diagonal block
      // Invert the diagonal block.
      t = std::abs(A(k, k + 1));
      ak = std::real(A(k, k)) / t;
      akp1 = std::real(A(k + 1, k + 1)) / t;
      akkp1 = A(k, k + 1) / t;
      d = t * (ak * akp1 - one);
      A(k, k) = akp1 / d;
      A(k + 1, k + 1) = ak / d;
      A(k, k + 1) = -akkp1 / d;
      // Compute columns K and K+1 of the inverse.
      if (k > 1) {
        Copy(k - 1, A.ptr(1, k), 1, work, 1);
        Hemv(uplo, k - 1, -cone, a, lda, work, 1, czero, A.ptr(1, k), 1);
        A(k, k) = A(k, k) - std::real(Dotc(k - 1, work, 1, A.ptr(1, k), 1));
        A(k, k + 1) =
            A(k, k + 1) - Dotc(k - 1, A.ptr(1, k), 1, A.ptr(1, k + 1), 1);
        Copy(k - 1, A.ptr(1, k + 1), 1, work, 1);
        Hemv(uplo, k - 1, -cone, a, lda, work, 1, czero, A.ptr(1, k + 1), 1);
        A(k + 1, k + 1) = A(k + 1, k + 1) -
                          std::real(Dotc(k - 1, work, 1, A.ptr(1, k + 1), 1));
      }
      kstep = 2;
    }
    if (kstep == 1) {
      // Interchange rows and columns K and IPIV(K) in the leading
      // submatrix A(1:k,1:k)
      kp = IPIV(k);
      if (kp != k) {
        if (kp > 1) Swap(kp - 1, A.ptr(1, k), 1, A.ptr(1, kp), 1);
        for (j = kp + 1; j <= k - 1; ++j) {
          temp = Conj(A(j, k));
          A(j, k) = Conj(A(kp, j));
          A(kp, j) = temp;
        }
        A(kp, k) = Conj(A(kp, k));
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    } else {
      // Interchange rows and columns K and K+1 with -IPIV(K) and
      // -IPIV(K+1) in the leading submatrix A(k+1:n,k+1:n)
      // (1) Interchange rows and columns K and -IPIV(K)
      kp = -IPIV(k);
      if (kp != k) {
        if (kp > 1) Swap(kp - 1, A.ptr(1, k), 1, A.ptr(1, kp), 1);
        for (j = kp + 1; j <= k - 1; ++j) {
          temp = Conj(A(j, k));
          A(j, k) = Conj(A(kp, j));
          A(kp, j) = temp;
        }
        A(kp, k) = Conj(A(kp, k));
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
        temp = A(k, k + 1);
        A(k, k + 1) = A(kp, k + 1);
        A(kp, k + 1) = temp;
      }
      // (2) Interchange rows and columns K+1 and -IPIV(K+1)
      k = k + 1;
      kp = -IPIV(k);
      if (kp != k) {
        if (kp > 1) Swap(kp - 1, A.ptr(1, k), 1, A.ptr(1, kp), 1);
        for (j = kp + 1; j <= k - 1; ++j) {
          temp = Conj(A(j, k));
          A(j, k) = Conj(A(kp, j));
          A(kp, j) = temp;
        }
        A(kp, k) = Conj(A(kp, k));
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    }
    k = k + 1;
    goto L30;
  L70:;
  } else {
    // Compute inv(A) from the factorization A = L*D*L**H.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
  L80:
    // If K < 1, exit from loop.
    if (k < 1) goto L120;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Invert the diagonal block.
      A(k, k) = one / std::real(A(k, k));
      // Compute column K of the inverse.
      if (k < n) {
        Copy(n - k, A.ptr(k + 1, k), 1, work, 1);
        Hemv(uplo, n - k, -cone, A.ptr(k + 1, k + 1), lda, work, 1, czero,
             A.ptr(k + 1, k), 1);
        A(k, k) = A(k, k) - std::real(Dotc(n - k, work, 1, A.ptr(k + 1, k), 1));
      }
      kstep = 1;
    } else {
      // 2 x 2 diagonal block
      // Invert the diagonal block.
      t = std::abs(A(k, k - 1));
      ak = std::real(A(k - 1, k - 1)) / t;
      akp1 = std::real(A(k, k)) / t;
      akkp1 = A(k, k - 1) / t;
      d = t * (ak * akp1 - one);
      A(k - 1, k - 1) = akp1 / d;
      A(k, k) = ak / d;
      A(k, k - 1) = -akkp1 / d;
      // Compute columns K-1 and K of the inverse.
      if (k < n) {
        Copy(n - k, A.ptr(k + 1, k), 1, work, 1);
        Hemv(uplo, n - k, -cone, A.ptr(k + 1, k + 1), lda, work, 1, czero,
             A.ptr(k + 1, k), 1);
        A(k, k) = A(k, k) - std::real(Dotc(n - k, work, 1, A.ptr(k + 1, k), 1));
        A(k, k - 1) = A(k, k - 1) -
                      Dotc(n - k, A.ptr(k + 1, k), 1, A.ptr(k + 1, k - 1), 1);
        Copy(n - k, A.ptr(k + 1, k - 1), 1, work, 1);
        Hemv(uplo, n - k, -cone, A.ptr(k + 1, k + 1), lda, work, 1, czero,
             A.ptr(k + 1, k - 1), 1);
        A(k - 1, k - 1) =
            A(k - 1, k - 1) -
            std::real(Dotc(n - k, work, 1, A.ptr(k + 1, k - 1), 1));
      }
      kstep = 2;
    }
    if (kstep == 1) {
      // Interchange rows and columns K and IPIV(K) in the trailing
      // submatrix A(k:n,k:n)
      kp = IPIV(k);
      if (kp != k) {
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, k), 1, A.ptr(kp + 1, kp), 1);
        for (j = k + 1; j <= kp - 1; ++j) {
          temp = Conj(A(j, k));
          A(j, k) = Conj(A(kp, j));
          A(kp, j) = temp;
        }
        A(kp, k) = Conj(A(kp, k));
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    } else {
      // Interchange rows and columns K and K-1 with -IPIV(K) and
      // -IPIV(K-1) in the trailing submatrix A(k-1:n,k-1:n)
      // (1) Interchange rows and columns K and -IPIV(K)
      kp = -IPIV(k);
      if (kp != k) {
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, k), 1, A.ptr(kp + 1, kp), 1);
        for (j = k + 1; j <= kp - 1; ++j) {
          temp = Conj(A(j, k));
          A(j, k) = Conj(A(kp, j));
          A(kp, j) = temp;
        }
        A(kp, k) = Conj(A(kp, k));
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
        temp = A(k, k - 1);
        A(k, k - 1) = A(kp, k - 1);
        A(kp, k - 1) = temp;
      }
      // (2) Interchange rows and columns K-1 and -IPIV(K-1)
      k = k - 1;
      kp = -IPIV(k);
      if (kp != k) {
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, k), 1, A.ptr(kp + 1, kp), 1);
        for (j = k + 1; j <= kp - 1; ++j) {
          temp = Conj(A(j, k));
          A(j, k) = Conj(A(kp, j));
          A(kp, j) = temp;
        }
        A(kp, k) = Conj(A(kp, k));
        temp = A(k, k);
        A(k, k) = A(kp, kp);
        A(kp, kp) = temp;
      }
    }
    k = k - 1;
    goto L80;
  L120:;
  }
  return info;
}

template <typename T>
blasint HeconRook(char uplo, blasint n, const T* a, blasint lda,
                  const blasint* ipiv, RealT<T> anorm, RealT<T>* rcond_out,
                  T* work, blasint* iwork) {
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
  const Matrix<const T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<T> WORK(work);
  blasint i, kase;
  bool upper;
  R ainvnm;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (anorm < zero) {
    info = -6;
  }
  if (info != 0) {
    Xerbla<T>("HECON_ROOK", -info);
    return info;
  }
  // Quick return if possible
  *rcond_out = zero;
  if (n == 0) {
    *rcond_out = one;
    return info;
  } else if (anorm <= zero) {
    return info;
  }
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (i = n; i >= 1; --i) {
      if (IPIV(i) > 0 && A(i, i) == zero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (i = 1; i <= n; ++i) {
      if (IPIV(i) > 0 && A(i, i) == zero) return info;
    }
  }
  // Estimate the 1-norm of the inverse.
  kase = 0;
L30:
  lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
  if (kase != 0) {
    // Multiply by inv(L*D*L**H) or inv(U*D*U**H).
    info = HetrsRook(uplo, n, 1, a, lda, ipiv, work, n);
    goto L30;
  }
  // Compute the estimate of the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
  return info;
}

template <typename T>
blasint HesvRook(char uplo, blasint n, blasint nrhs, T* a, blasint lda,
                 blasint* ipiv, T* b, blasint ldb, T* work, blasint lwork) {
  Wsize lwkopt = 0;
  const char opts[2] = {uplo, '\0'};
  const Matrix<T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint nb;
  bool lquery;
  blasint info = 0;
  lquery = (lwork == -1);
  if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (lwork < 1 && !lquery) {
    info = -10;
  }
  if (info == 0) {
    if (n == 0) {
      lwkopt = 1;
    } else {
      nb = Ilaenv<T>(1, "HETRF_ROOK", opts, n, -1, -1, -1);
      lwkopt = static_cast<Wsize>(n) * nb;
    }
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("HESV_ROOK", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Compute the factorization A = U*D*U**H or A = L*D*L**H.
  info = HetrfRook(uplo, n, a, lda, ipiv, work, lwork);
  if (info == 0) {
    // Solve the system A*X = B, overwriting B with X.
    // Solve with TRS ( Use Level BLAS 2)
    info = HetrsRook(uplo, n, nrhs, a, lda, ipiv, b, ldb);
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                         \
  template blasint SytrsRook<T>(char, blasint, blasint, const T*, blasint,    \
                                const blasint*, T*, blasint);                 \
  template blasint SytriRook<T>(char, blasint, T*, blasint, const blasint*,   \
                                T*);                                          \
  template blasint SyconRook<T>(char, blasint, const T*, blasint,             \
                                const blasint*, RealT<T>, RealT<T>*, T*,      \
                                blasint*);                                    \
  template blasint SysvRook<T>(char, blasint, blasint, T*, blasint, blasint*, \
                               T*, blasint, T*, blasint);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

#define HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(T)                                 \
  template blasint HetrsRook<T>(char, blasint, blasint, const T*, blasint,    \
                                const blasint*, T*, blasint);                 \
  template blasint HetriRook<T>(char, blasint, T*, blasint, const blasint*,   \
                                T*);                                          \
  template blasint HeconRook<T>(char, blasint, const T*, blasint,             \
                                const blasint*, RealT<T>, RealT<T>*, T*,      \
                                blasint*);                                    \
  template blasint HesvRook<T>(char, blasint, blasint, T*, blasint, blasint*, \
                               T*, blasint, T*, blasint);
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

HWYBLAS_API void ssytrs_rook_(const char* uplo, const hwyblas_int* n,
                              const hwyblas_int* nrhs, const float* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              float* b, const hwyblas_int* ldb,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrsRook<float>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb);
}

HWYBLAS_API void dsytrs_rook_(const char* uplo, const hwyblas_int* n,
                              const hwyblas_int* nrhs, const double* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              double* b, const hwyblas_int* ldb,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrsRook<double>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb);
}

HWYBLAS_API void csytrs_rook_(const char* uplo, const hwyblas_int* n,
                              const hwyblas_int* nrhs, const float* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              float* b, const hwyblas_int* ldb,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info =
      lapack::SytrsRook<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(a)),
                             *lda, ipiv, As<c32>(b), *ldb);
}

HWYBLAS_API void zsytrs_rook_(const char* uplo, const hwyblas_int* n,
                              const hwyblas_int* nrhs, const double* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              double* b, const hwyblas_int* ldb,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info =
      lapack::SytrsRook<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(a)),
                             *lda, ipiv, As<c64>(b), *ldb);
}

HWYBLAS_API void ssytri_rook_(const char* uplo, const hwyblas_int* n, float* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              float* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info = lapack::SytriRook<float>(*uplo, *n, a, *lda, ipiv, work);
}

HWYBLAS_API void dsytri_rook_(const char* uplo, const hwyblas_int* n, double* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              double* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info = lapack::SytriRook<double>(*uplo, *n, a, *lda, ipiv, work);
}

HWYBLAS_API void csytri_rook_(const char* uplo, const hwyblas_int* n, float* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              float* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::SytriRook<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work));
}

HWYBLAS_API void zsytri_rook_(const char* uplo, const hwyblas_int* n, double* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              double* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::SytriRook<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work));
}

HWYBLAS_API void ssycon_rook_(const char* uplo, const hwyblas_int* n,
                              const float* a, const hwyblas_int* lda,
                              const hwyblas_int* ipiv, const float* anorm,
                              float* rcond, float* work, hwyblas_int* iwork,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SyconRook<float>(*uplo, *n, a, *lda, ipiv, *anorm, rcond,
                                   work, iwork);
}

HWYBLAS_API void dsycon_rook_(const char* uplo, const hwyblas_int* n,
                              const double* a, const hwyblas_int* lda,
                              const hwyblas_int* ipiv, const double* anorm,
                              double* rcond, double* work, hwyblas_int* iwork,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SyconRook<double>(*uplo, *n, a, *lda, ipiv, *anorm, rcond,
                                    work, iwork);
}

HWYBLAS_API void csycon_rook_(const char* uplo, const hwyblas_int* n,
                              const float* a, const hwyblas_int* lda,
                              const hwyblas_int* ipiv, const float* anorm,
                              float* rcond, float* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::SyconRook<c32>(*uplo, *n, As<c32>(const_cast<float*>(a)), *lda,
                             ipiv, *anorm, rcond, As<c32>(work), nullptr);
}

HWYBLAS_API void zsycon_rook_(const char* uplo, const hwyblas_int* n,
                              const double* a, const hwyblas_int* lda,
                              const hwyblas_int* ipiv, const double* anorm,
                              double* rcond, double* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::SyconRook<c64>(*uplo, *n, As<c64>(const_cast<double*>(a)), *lda,
                             ipiv, *anorm, rcond, As<c64>(work), nullptr);
}

HWYBLAS_API void ssysv_rook_(const char* uplo, const hwyblas_int* n,
                             const hwyblas_int* nrhs, float* a,
                             const hwyblas_int* lda, hwyblas_int* ipiv,
                             float* b, const hwyblas_int* ldb, float* work,
                             const hwyblas_int* lwork, hwyblas_int* info,
                             size_t /*uplo_len*/) {
  *info = lapack::SysvRook<float>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb,
                                  work, *lwork);
}

HWYBLAS_API void dsysv_rook_(const char* uplo, const hwyblas_int* n,
                             const hwyblas_int* nrhs, double* a,
                             const hwyblas_int* lda, hwyblas_int* ipiv,
                             double* b, const hwyblas_int* ldb, double* work,
                             const hwyblas_int* lwork, hwyblas_int* info,
                             size_t /*uplo_len*/) {
  *info = lapack::SysvRook<double>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb,
                                   work, *lwork);
}

HWYBLAS_API void csysv_rook_(const char* uplo, const hwyblas_int* n,
                             const hwyblas_int* nrhs, float* a,
                             const hwyblas_int* lda, hwyblas_int* ipiv,
                             float* b, const hwyblas_int* ldb, float* work,
                             const hwyblas_int* lwork, hwyblas_int* info,
                             size_t /*uplo_len*/) {
  *info = lapack::SysvRook<c32>(*uplo, *n, *nrhs, As<c32>(a), *lda, ipiv,
                                As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zsysv_rook_(const char* uplo, const hwyblas_int* n,
                             const hwyblas_int* nrhs, double* a,
                             const hwyblas_int* lda, hwyblas_int* ipiv,
                             double* b, const hwyblas_int* ldb, double* work,
                             const hwyblas_int* lwork, hwyblas_int* info,
                             size_t /*uplo_len*/) {
  *info = lapack::SysvRook<c64>(*uplo, *n, *nrhs, As<c64>(a), *lda, ipiv,
                                As<c64>(b), *ldb, As<c64>(work), *lwork);
}

HWYBLAS_API void chetrs_rook_(const char* uplo, const hwyblas_int* n,
                              const hwyblas_int* nrhs, const float* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              float* b, const hwyblas_int* ldb,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info =
      lapack::HetrsRook<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(a)),
                             *lda, ipiv, As<c32>(b), *ldb);
}

HWYBLAS_API void zhetrs_rook_(const char* uplo, const hwyblas_int* n,
                              const hwyblas_int* nrhs, const double* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              double* b, const hwyblas_int* ldb,
                              hwyblas_int* info, size_t /*uplo_len*/) {
  *info =
      lapack::HetrsRook<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(a)),
                             *lda, ipiv, As<c64>(b), *ldb);
}

HWYBLAS_API void chetri_rook_(const char* uplo, const hwyblas_int* n, float* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              float* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::HetriRook<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work));
}

HWYBLAS_API void zhetri_rook_(const char* uplo, const hwyblas_int* n, double* a,
                              const hwyblas_int* lda, const hwyblas_int* ipiv,
                              double* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::HetriRook<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work));
}

HWYBLAS_API void checon_rook_(const char* uplo, const hwyblas_int* n,
                              const float* a, const hwyblas_int* lda,
                              const hwyblas_int* ipiv, const float* anorm,
                              float* rcond, float* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::HeconRook<c32>(*uplo, *n, As<c32>(const_cast<float*>(a)), *lda,
                             ipiv, *anorm, rcond, As<c32>(work), nullptr);
}

HWYBLAS_API void zhecon_rook_(const char* uplo, const hwyblas_int* n,
                              const double* a, const hwyblas_int* lda,
                              const hwyblas_int* ipiv, const double* anorm,
                              double* rcond, double* work, hwyblas_int* info,
                              size_t /*uplo_len*/) {
  *info =
      lapack::HeconRook<c64>(*uplo, *n, As<c64>(const_cast<double*>(a)), *lda,
                             ipiv, *anorm, rcond, As<c64>(work), nullptr);
}

HWYBLAS_API void chesv_rook_(const char* uplo, const hwyblas_int* n,
                             const hwyblas_int* nrhs, float* a,
                             const hwyblas_int* lda, hwyblas_int* ipiv,
                             float* b, const hwyblas_int* ldb, float* work,
                             const hwyblas_int* lwork, hwyblas_int* info,
                             size_t /*uplo_len*/) {
  *info = lapack::HesvRook<c32>(*uplo, *n, *nrhs, As<c32>(a), *lda, ipiv,
                                As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zhesv_rook_(const char* uplo, const hwyblas_int* n,
                             const hwyblas_int* nrhs, double* a,
                             const hwyblas_int* lda, hwyblas_int* ipiv,
                             double* b, const hwyblas_int* ldb, double* work,
                             const hwyblas_int* lwork, hwyblas_int* info,
                             size_t /*uplo_len*/) {
  *info = lapack::HesvRook<c64>(*uplo, *n, *nrhs, As<c64>(a), *lda, ipiv,
                                As<c64>(b), *ldb, As<c64>(work), *lwork);
}

}  // extern "C"
